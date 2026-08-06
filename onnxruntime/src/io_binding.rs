//! Binding tensors to a session's inputs and outputs once, instead of handing
//! them over on every call.
//!
//! [`Session::run`](crate::session::Session::run) and
//! [`Session::run_into`](crate::session::Session::run_into) already cover the
//! ordinary cases, including reusing an output buffer -- plain `Run` accepts a
//! non-null output slot and writes into it (`onnxruntime_c_api.h:1418-1420`).
//! An [`IoBinding`] is not a faster spelling of those. It exists for the two
//! things they cannot do:
//!
//! * **bindings that persist across runs.** A decode loop binds its KV cache
//!   once and runs many times; nothing is re-validated, re-named or re-copied
//!   per step;
//! * **one tensor serving as both an input and an output of the same run.**
//!   `run_into` takes inputs as `&Value` and outputs as `&mut Value`, so the
//!   borrow checker forbids it -- recorded as the second half of `ISS-006`.
//!   [`IoBinding::bind_input_output`] is the shape that expresses it, and it
//!   expresses it *because* the binding owns the tensor, so there is no second
//!   Rust reference for the runtime's write to race.
//!
//! # Why the binding owns the tensors it binds
//!
//! This is the load-bearing decision of the whole module, and it is forced.
//!
//! `BindInput` does **not** deep-copy on the common path. It routes through
//! `utils::CopyOneInputAcrossDevices` (`IOBinding.cc:33`), which short-circuits
//! when the source device can satisfy the target:
//!
//! ```text
//! // No data transfer needed if devices are identical, or the source can satisfy the target
//! if (CanSourceSatisfyTarget(copy_info.source_device, copy_info.target_device)) {
//!   target_mlvalue = source_mlvalue;
//!   return Status::OK();
//! }
//! ```
//!
//! -- `core/framework/utils.cc:212-217`. That assignment bumps a refcount on the
//! `OrtValue`; it does **not** touch the Rust allocation the tensor points at,
//! because `CreateTensorWithDataAsOrtValue` only borrows -- "`ReleaseValue`
//! won't release `p_data`" (`onnxruntime_c_api.h:1894`).
//!
//! So a `bind_input(&mut self, name, &Value)` that let the caller keep the
//! `Value` and drop it would leave the runtime holding a pointer into a freed
//! `Box<Vec<T>>`, and the refcount ONNX Runtime *does* hold would not prevent
//! it. The binding therefore takes the [`Value`] **by value** and keeps it for
//! as long as it is bound. The caller reaches it again through
//! [`input`](IoBinding::input) / [`input_mut`](IoBinding::input_mut), which is
//! what makes a decode loop able to rewrite the same buffer per step.
//!
//! # Why the lifetime
//!
//! `IOBinding` holds `const SessionState& session_state_` (`IOBinding.h:101`) --
//! a raw C++ reference with no refcount and no ownership. A binding that
//! outlived its session would be holding a dangling reference, and nothing in
//! the C API prevents it. [`IoBinding<'s>`] is borrowed from `&'s Session`, so
//! the borrow checker does. `tests/ui/io_binding_outlives_session.rs` is the
//! compile-fail fixture.
//!
//! # Threading
//!
//! `IoBinding` is neither `Send` nor `Sync`, and both halves are deliberate.
//!
//! **Not `Sync`, and that half has a citation.** `RunWithBinding` is declared
//! `_In_ const OrtIoBinding*` (`onnxruntime_c_api.h`), and that `const` is a
//! misdescription: the run reaches the binding's `outputs_` through the
//! *non-const* `IOBinding::GetOutputs()` overload (`IOBinding.h:79`,
//! `inference_session.cc`) and assigns the results into it. A run mutates the
//! binding, which is why [`run`](IoBinding::run) takes `&mut self` rather than
//! `&self` even though the C signature would have allowed the latter.
//!
//! **Not `Send`, and that half is a conservative inference, not a cited
//! guarantee.** Nothing in the C API headers says an `OrtIoBinding` may not
//! move between threads, and nothing says it may. The binding retains
//! [`Value`]s, and `Value` itself is deliberately neither `Send` nor `Sync` for
//! exactly that reason (`value.rs`, "Thread safety"); asserting `Send` here
//! would assert on `Value`'s behalf something `Value` declines to assert. Adding
//! an auto trait later is a backwards-compatible change and removing one is not,
//! so it stays off.

use std::{
    ffi::{CString, c_void},
    marker::PhantomData,
    ops::Index,
    os::raw::c_char,
    ptr::NonNull,
};

use tracing::error;

use onnxruntime_sys as sys;

use crate::{
    AllocatorType, MemType, Value, api,
    error::{OrtApiError, OrtError, Result, status_to_result},
    memory::MemoryInfo,
    run_options::RunOptions,
};

/// Which half of a binding a retained [`Value`] is serving.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Input,
    Output,
}

/// A [`Value`] the binding keeps alive because ONNX Runtime is pointing at it.
///
/// One `Value` can serve both roles at once -- that is
/// [`IoBinding::bind_input_output`], the in-place case -- so the two names are
/// recorded separately and the tensor is released only when it serves neither.
struct Retained {
    /// The model input this tensor is currently bound to, if any.
    input: Option<String>,
    /// The model output this tensor is currently bound to, if any.
    output: Option<String>,
    value: Value,
}

impl Retained {
    fn name(&self, role: Role) -> Option<&str> {
        match role {
            Role::Input => self.input.as_deref(),
            Role::Output => self.output.as_deref(),
        }
    }

    fn clear(&mut self, role: Role) {
        match role {
            Role::Input => self.input = None,
            Role::Output => self.output = None,
        }
    }

    fn is_unbound(&self) -> bool {
        self.input.is_none() && self.output.is_none()
    }
}

/// Tensors bound to a session's inputs and outputs, reusable across runs.
///
/// Created with [`Session::io_binding`](crate::session::Session::io_binding) and
/// borrowed from that session for its whole life -- see the module
/// documentation for why that borrow is not optional.
///
/// # Example
///
/// ```no_run
/// # use std::error::Error;
/// # use onnxruntime::{environment::Environment, Value};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # let environment = Environment::builder().with_name("example").build()?;
/// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
/// let mut binding = session.io_binding()?;
///
/// // Bound once; the binding owns the tensor from here on.
/// binding.bind_input("input", Value::from_vec(vec![0.0_f32; 6], [1, 6])?)?;
/// binding.bind_output_to_device("output")?;
///
/// for step in 0..4 {
///     // Rewrite the same buffer in place -- no reallocation, no rebinding.
///     binding
///         .input_mut("input")
///         .expect("bound just above")
///         .try_view_mut::<f32>()?[[0, 0]] = step as f32;
///
///     let outputs = binding.run()?;
///     let scores = outputs.get("output")?.try_view::<f32>()?;
///     # let _ = scores;
/// }
/// # Ok(())
/// # }
/// ```
pub struct IoBinding<'s> {
    /// The `OrtIoBinding` this type owns. Released exactly once, by [`Drop`].
    ptr: NonNull<sys::OrtIoBinding>,
    /// The session the binding was created from. Borrowed, never released here:
    /// `'s` is what keeps it alive.
    session_ptr: *mut sys::OrtSession,
    /// The allocator `GetBoundOutputNames` and `GetBoundOutputValues` allocate
    /// their bookkeeping arrays with, and that the same arrays must be freed
    /// with.
    ///
    /// The session's own, i.e. `GetAllocatorWithDefaultOptions` -- process-wide,
    /// and documented as one that must not be freed. Held as a field rather than
    /// re-fetched so that a test can substitute a counting allocator and observe
    /// the two-level free; see `tests::the_bookkeeping_arrays_are_freed`.
    allocator: *mut sys::OrtAllocator,
    /// The model's input names, copied from the session at construction, so a
    /// misspelled bind is [`OrtError::UnknownInputName`] naming the real ones
    /// rather than whatever the runtime makes of it.
    model_inputs: Vec<String>,
    /// The model's output names, for the same reason.
    model_outputs: Vec<String>,
    /// A default `OrtRunOptions`, so [`run`](Self::run) never hands
    /// `RunWithBinding` a null one.
    ///
    /// `RunWithBinding` is declared `_In_ const OrtRunOptions*`, **without**
    /// `_opt_`, so null is not a documented input -- unlike plain `Run`, whose
    /// `_In_opt_` and "will use a default ::OrtRunOptions"
    /// (`onnxruntime_c_api.h:1412`) is what `Session::run` relies on. ONNX
    /// Runtime 1.28.0's implementation does handle null, by constructing exactly
    /// this object (`onnxruntime_c_api.cc:1226-1228`), but that is the
    /// implementation and not the contract. Constructing it here costs one
    /// allocation per binding and relies on nothing.
    default_options: RunOptions,
    /// Every tensor ONNX Runtime is pointing at, kept alive for as long as it is
    /// bound.
    ///
    /// Declared *after* `ptr` so that field-drop order runs it after [`Drop`]'s
    /// `ReleaseIoBinding` -- the runtime must stop referring to these buffers
    /// before they are freed.
    retained: Vec<Retained>,
    /// The borrow of the session. `IOBinding` holds `const SessionState&` with
    /// no refcount (`IOBinding.h:101`), so this is what makes outliving it a
    /// compile error.
    _session: PhantomData<&'s ()>,
}

impl<'s> IoBinding<'s> {
    /// Creates a binding over a session.
    ///
    /// # Safety
    ///
    /// `session_ptr` must be a live `OrtSession` that this process owns, and it
    /// must stay alive for the whole of `'s` -- the caller chooses `'s`, and
    /// nothing in this function can check it. `allocator_ptr` must be a live
    /// `OrtAllocator` that outlives the returned binding.
    ///
    /// [`Session::io_binding`](crate::session::Session::io_binding) is the only
    /// caller and discharges both by taking `&'s self`.
    pub(crate) unsafe fn new(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        model_inputs: Vec<String>,
        model_outputs: Vec<String>,
    ) -> Result<Self> {
        let api = api()?;
        let default_options = RunOptions::new()?;

        let mut ptr: *mut sys::OrtIoBinding = std::ptr::null_mut();
        // SAFETY: `session_ptr` is the live `OrtSession` this function's own
        // contract promises, and `ptr` is a valid out-parameter this frame owns.
        // `CreateIoBinding` is declared `_Inout_ OrtSession*` /
        // `_Outptr_ OrtIoBinding**`, so it writes only through `ptr`; ownership
        // of the result transfers to the `IoBinding` built below, whose `Drop`
        // releases it exactly once.
        let status = unsafe { api.CreateIoBinding.unwrap()(session_ptr, &mut ptr) };
        // SAFETY: `status` is the value `CreateIoBinding` just returned, so it is
        // null or an `OrtStatus` this process owns and has not released, and it is
        // not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateIoBinding)?;

        let ptr = NonNull::new(ptr)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("IoBinding".to_owned()))?;

        Ok(IoBinding {
            ptr,
            session_ptr,
            allocator: allocator_ptr,
            model_inputs,
            model_outputs,
            default_options,
            retained: Vec::new(),
            _session: PhantomData,
        })
    }

    /// Binds a tensor to a named model input, **taking ownership of it**.
    ///
    /// The binding keeps `value` alive for as long as it is bound, which is not
    /// a convenience: ONNX Runtime retains the `OrtValue` without retaining the
    /// Rust allocation behind it, so nothing else would. See the module
    /// documentation.
    ///
    /// Binding the same name twice replaces the first binding
    /// (`IOBinding.cc:15-24`, "If called again for the same name will replace an
    /// existing value"); the tensor that was displaced is released here, unless
    /// it is also bound as an output.
    ///
    /// # Rewriting the buffer between runs
    ///
    /// [`input_mut`](Self::input_mut) hands the tensor back so a decode loop can
    /// rewrite it in place rather than rebinding per step. **That works because
    /// the CPU execution provider assigns the value across instead of copying
    /// it** (`utils.cc:212-217`). On an execution provider whose device differs
    /// from the tensor's, `BindInput` copies **once, at bind time**
    /// (`utils.cc:219-233`), and a later write to the caller's buffer changes
    /// nothing the model sees. This crate has measured CPU only.
    ///
    /// # Errors
    ///
    /// * [`OrtError::UnknownInputName`] -- the model declares no such input.
    /// * [`OrtError::CStringNulError`] -- `name` contains an interior NUL.
    /// * [`OrtError::BindInput`] -- the runtime rejected the binding. Every
    ///   input binding is cleared when that happens; see
    ///   [`clear_inputs`](Self::clear_inputs).
    pub fn bind_input(&mut self, name: &str, value: Value) -> Result<()> {
        self.check_input_name(name)?;
        let c_name = CString::new(name)?;

        let api = api()?;
        // SAFETY: `self.ptr` is the live `OrtIoBinding` this type owns; `c_name`
        // is a NUL-terminated buffer alive across the call; `value.as_ptr()` is
        // the live `OrtValue` `value` owns, and `value` is moved into
        // `self.retained` immediately below on the success path, so the tensor
        // the runtime just took a reference to outlives that reference. On the
        // failure path `value` is dropped here and the runtime kept no reference
        // to it -- `BindInput` returns before `add_or_replace` when
        // `CopyOneInputAcrossDevices` fails (`IOBinding.cc:33-34`).
        let status =
            unsafe { api.BindInput.unwrap()(self.ptr.as_ptr(), c_name.as_ptr(), value.as_ptr()) };
        // SAFETY: `status` is the value `BindInput` just returned, so it is null
        // or an `OrtStatus` this process owns and has not released, and it is not
        // used again after ownership transfers here.
        if let Err(source) = unsafe { status_to_result(status) } {
            self.clear_inputs();
            return Err(OrtError::BindInput {
                name: name.to_owned(),
                source,
            });
        }

        self.retain(Some(name.to_owned()), None, value);
        Ok(())
    }

    /// Binds a tensor to a named model output, **taking ownership of it**.
    ///
    /// The runtime writes the result into this tensor rather than allocating a
    /// fresh one, which makes it the `IoBinding` form of output reuse. The same
    /// exact-shape rule applies as for
    /// [`Session::run_into`](crate::session::Session::run_into): a correctly
    /// shaped buffer is written into in place and any other shape is rejected by
    /// the runtime mid-run, reported as [`OrtError::RunWithBinding`].
    ///
    /// # Only a buffer this crate allocated
    ///
    /// The buffer must belong to a [`Value`] built by
    /// [`from_vec`](Value::from_vec) or [`from_array`](Value::from_array); an
    /// earlier inference *output* is refused with
    /// [`OrtError::RuntimeOwnedOutputBuffer`], exactly as
    /// [`Session::run_into`](crate::session::Session::run_into) refuses it, and
    /// for exactly the same reason: nothing in the C API says two `OrtValue`s
    /// never share one buffer, an operator registered with an alias (ORT's
    /// `Identity` is) can make an output tensor *be* its input's buffer, and for
    /// an output produced from an initializer that would mean the next run
    /// writing into the session's own weights.
    ///
    /// Stated explicitly because it would have been easy to relax here by
    /// omission — nothing in `BindOutput` enforces it — and a rule that holds on
    /// one entry point and silently lapses on another is worse than not having
    /// it. `bind_input` carries no such restriction, because an input is only
    /// read. This is not a claim that a particular output does alias; it is
    /// conservative, and relaxing it later is a backwards-compatible change
    /// while adding it later would not be.
    ///
    /// Binding the same name twice replaces the first binding
    /// (`IOBinding.cc:90-104`).
    ///
    /// # Errors
    ///
    /// * [`OrtError::UndeclaredOutput`] -- the model declares no such output.
    /// * [`OrtError::CStringNulError`] -- `name` contains an interior NUL.
    /// * [`OrtError::RuntimeOwnedOutputBuffer`] -- the buffer belongs to an
    ///   earlier inference output rather than to this crate.
    /// * [`OrtError::BindOutput`] -- the runtime rejected the binding. Every
    ///   output binding is cleared when that happens.
    pub fn bind_output(&mut self, name: &str, value: Value) -> Result<()> {
        self.check_output_name(name)?;
        self.check_output_buffer(name, &value)?;
        let c_name = CString::new(name)?;

        // SAFETY: as in `bind_input`, for `BindOutput`, whose parameters have the
        // same shape and the same ownership rules (`bindings.rs:2515-2521`).
        // `value` is moved into `self.retained` on the success path and dropped
        // here on the failure one, where the runtime kept no reference to it --
        // `BindOutputImpl` cannot fail after it has stored the value
        // (`IOBinding.cc:90-104`).
        let status = unsafe {
            api()?.BindOutput.unwrap()(self.ptr.as_ptr(), c_name.as_ptr(), value.as_ptr())
        };
        // SAFETY: as in `bind_input`.
        if let Err(source) = unsafe { status_to_result(status) } {
            self.clear_outputs();
            return Err(OrtError::BindOutput {
                name: name.to_owned(),
                source,
            });
        }

        self.retain(None, Some(name.to_owned()), value);
        Ok(())
    }

    /// Binds **one** tensor as both a named input and a named output of the same
    /// run.
    ///
    /// This is the capability `ISS-006` recorded as missing:
    /// [`Session::run_into`](crate::session::Session::run_into) takes inputs as
    /// `&Value` and outputs as `&mut Value`, so the borrow checker forbids one
    /// `Value` being both, and ONNX Runtime accepts it. On a graph exported with
    /// `past_present_share_buffer=1` -- where `past` and `present` are declared
    /// at the *same* shape -- this is a true in-place KV cache: one buffer, one
    /// position row written per decode step, no copy.
    ///
    /// It is expressible here and not there because of *ownership*, not because
    /// the rule was relaxed. `run_into`'s refusal exists so that a live
    /// [`try_view`](Value::try_view) cannot coexist with the runtime writing
    /// through the same pointer. Here the binding owns the tensor: no other Rust
    /// reference to it exists, [`run`](Self::run) takes `&mut self`, and
    /// [`input_mut`](Self::input_mut) borrows the binding, so the borrow checker
    /// still refuses to let a view be alive across a run. The two APIs make the
    /// same guarantee by different means.
    ///
    /// # Three conditions, measured, that bound the in-place result
    ///
    /// 1. **The graph must declare the input and the output at the same shape.**
    ///    A plain growing cache does not qualify: `present` is one row longer
    ///    than `past`, and a pre-allocated output of the wrong shape is
    ///    rejected. Aliasing is not a way around that rule -- it is something
    ///    you can do *because* the shapes are equal.
    /// 2. **Measured on the CPU execution provider only.**
    /// 3. **The C API nowhere sanctions it.** ONNX Runtime 1.28.0 does it; that
    ///    is a measurement, not a documented guarantee.
    ///
    /// # Errors
    ///
    /// The union of [`bind_input`](Self::bind_input)'s and
    /// [`bind_output`](Self::bind_output)'s. If the input binding succeeds and
    /// the output binding then fails, the tensor stays retained and stays bound
    /// as an input -- which is the state the runtime is actually in.
    pub fn bind_input_output(
        &mut self,
        input_name: &str,
        output_name: &str,
        value: Value,
    ) -> Result<()> {
        self.check_input_name(input_name)?;
        self.check_output_name(output_name)?;
        self.check_output_buffer(output_name, &value)?;
        let c_input = CString::new(input_name)?;
        let c_output = CString::new(output_name)?;

        let api = api()?;
        // SAFETY: as in `bind_input`.
        let status =
            unsafe { api.BindInput.unwrap()(self.ptr.as_ptr(), c_input.as_ptr(), value.as_ptr()) };
        // SAFETY: as in `bind_input`.
        if let Err(source) = unsafe { status_to_result(status) } {
            self.clear_inputs();
            return Err(OrtError::BindInput {
                name: input_name.to_owned(),
                source,
            });
        }

        // Retained BEFORE the second call, and with the input role already
        // recorded. If `BindOutput` fails below, the runtime is still holding
        // this tensor as an input, so releasing it here would be exactly the
        // use-after-free this module exists to prevent.
        self.retain(Some(input_name.to_owned()), None, value);

        let bound = self.retained.last().expect("just retained").value.as_ptr();
        // SAFETY: as in `bind_output`. `bound` is the `OrtValue` owned by the
        // `Value` that `self.retained` now holds, so it is alive for this call
        // and for as long as it stays bound.
        let status =
            unsafe { api.BindOutput.unwrap()(self.ptr.as_ptr(), c_output.as_ptr(), bound) };
        // SAFETY: as in `bind_input`.
        if let Err(source) = unsafe { status_to_result(status) } {
            self.clear_outputs();
            return Err(OrtError::BindOutput {
                name: output_name.to_owned(),
                source,
            });
        }

        // Displace whatever else was bound to this output name, then record the
        // second role on the tensor that is already retained.
        self.release_role(output_name, Role::Output);
        if let Some(last) = self.retained.last_mut() {
            last.output = Some(output_name.to_owned());
        }
        Ok(())
    }

    /// Binds a named model output to CPU memory, letting the **runtime**
    /// allocate it.
    ///
    /// The counterpart of [`bind_output`](Self::bind_output) for an output whose
    /// shape the caller cannot predict. `BindOutputToDevice` names a *device*
    /// rather than a buffer -- "This is useful when one or more outputs have
    /// dynamic shapes and it is hard to pre-allocate and bind a chunk of memory
    /// within ::OrtValue ahead of time" (`bindings.rs:2522`) -- and the tensor
    /// comes back in [`BoundOutputs`], owned.
    ///
    /// CPU is the only device this crate can name, because a tensor built by
    /// [`Value::from_vec`] is CPU memory and no execution provider beyond the
    /// default one is reachable from this crate yet. Only the *device* is read
    /// out of the memory description (`OrtApis::BindOutputToDevice` passes
    /// `mem_info->device`), so nothing here outlives the call.
    ///
    /// # Errors
    ///
    /// * [`OrtError::UndeclaredOutput`] -- the model declares no such output.
    /// * [`OrtError::CStringNulError`] -- `name` contains an interior NUL.
    /// * [`OrtError::CreateCpuMemoryInfo`] -- the memory description could not
    ///   be built.
    /// * [`OrtError::BindOutput`] -- the runtime rejected the binding.
    pub fn bind_output_to_device(&mut self, name: &str) -> Result<()> {
        self.check_output_name(name)?;
        let c_name = CString::new(name)?;
        let memory_info = MemoryInfo::new(AllocatorType::Device, MemType::Default)?;

        // SAFETY: `self.ptr` is the live `OrtIoBinding` this type owns; `c_name`
        // is NUL-terminated and alive across the call; `memory_info.ptr` is a
        // live `OrtMemoryInfo` owned by `memory_info`, which is alive for this
        // whole frame. Only the device is copied out of it, so it does not need
        // to outlive the call.
        let status = unsafe {
            api()?.BindOutputToDevice.unwrap()(self.ptr.as_ptr(), c_name.as_ptr(), memory_info.ptr)
        };
        // SAFETY: `status` is the value `BindOutputToDevice` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        if let Err(source) = unsafe { status_to_result(status) } {
            self.clear_outputs();
            return Err(OrtError::BindOutput {
                name: name.to_owned(),
                source,
            });
        }

        // The runtime allocates this output, so there is nothing to retain --
        // but whatever tensor *was* bound to this name has just been displaced
        // (`IOBinding.cc:97-100`) and is no longer referred to.
        self.release_role(name, Role::Output);
        Ok(())
    }

    /// Unbinds every input, releasing the tensors that were bound only as
    /// inputs.
    ///
    /// A tensor also bound as an *output* stays alive and stays bound as one.
    pub fn clear_inputs(&mut self) {
        if let Ok(api) = api() {
            if let Some(clear) = api.ClearBoundInputs {
                // SAFETY: `self.ptr` is the live `OrtIoBinding` this type owns.
                // `ClearBoundInputs` returns no status and only clears the
                // binding's own feed vectors (`IOBinding.cc:44-48`), dropping the
                // runtime's references to the tensors *before* the loop below
                // drops ours.
                unsafe { clear(self.ptr.as_ptr()) };
            }
        }
        self.forget_role(Role::Input);
    }

    /// Unbinds every output, releasing the tensors that were bound only as
    /// outputs.
    ///
    /// A tensor also bound as an *input* stays alive and stays bound as one.
    ///
    /// Note that a binding with no bound output cannot run at all: ONNX Runtime
    /// rejects it with `ORT_INVALID_ARGUMENT` and "At least one output should be
    /// requested." (`inference_session.cc:3098-3099`).
    pub fn clear_outputs(&mut self) {
        if let Ok(api) = api() {
            if let Some(clear) = api.ClearBoundOutputs {
                // SAFETY: as in `clear_inputs`, for the output vectors
                // (`IOBinding.cc:106-111`).
                unsafe { clear(self.ptr.as_ptr()) };
            }
        }
        self.forget_role(Role::Output);
    }

    /// The tensor currently bound to the model input `name`.
    ///
    /// `None` for a name nothing is bound to.
    pub fn input(&self, name: &str) -> Option<&Value> {
        self.find(name, Role::Input)
            .map(|i| &self.retained[i].value)
    }

    /// The tensor currently bound to the model input `name`, mutably -- the
    /// decode loop's rewrite point.
    ///
    /// `&mut self` is what makes rewriting it sound: no view handed out by
    /// [`Value::try_view`] can be alive, and no [`run`](Self::run) can be in
    /// flight, while this borrow is.
    ///
    /// `None` for a name nothing is bound to.
    pub fn input_mut(&mut self, name: &str) -> Option<&mut Value> {
        self.find(name, Role::Input)
            .map(|i| &mut self.retained[i].value)
    }

    /// The tensor currently bound to the model output `name`.
    ///
    /// `None` for a name nothing is bound to, **including** an output bound with
    /// [`bind_output_to_device`](Self::bind_output_to_device) -- the runtime
    /// allocates that one, so the binding has no tensor of its own to hand back.
    /// It arrives in [`BoundOutputs`] after a run.
    pub fn output(&self, name: &str) -> Option<&Value> {
        self.find(name, Role::Output)
            .map(|i| &self.retained[i].value)
    }

    /// The tensor currently bound to the model output `name`, mutably.
    ///
    /// `None` under the same conditions as [`output`](Self::output).
    pub fn output_mut(&mut self, name: &str) -> Option<&mut Value> {
        self.find(name, Role::Output)
            .map(|i| &mut self.retained[i].value)
    }

    /// Runs the model over the bound inputs and outputs.
    ///
    /// # `&mut self`
    ///
    /// The C signature says `_In_ const OrtIoBinding*`, and that is a
    /// misdescription of what happens: the run assigns its results into the
    /// binding's `outputs_` through the non-const `IOBinding::GetOutputs()`
    /// overload (`IOBinding.h:79`). Taking `&self` would let a
    /// [`BoundOutputs`] from an earlier run stay alive across this one, reading
    /// a buffer while the runtime rewrites it.
    ///
    /// # At least one output must be bound
    ///
    /// A binding with no bound output fails with `ORT_INVALID_ARGUMENT` and
    /// "At least one output should be requested."
    /// (`inference_session.cc:3098-3099`). Plain
    /// [`Session::run`](crate::session::Session::run) cannot reach that error,
    /// because it always requests every output the model declares; here the set
    /// of outputs is whatever the caller bound, and the empty set is a legal
    /// thing to have built.
    ///
    /// This crate deliberately does **not** pre-empt it with a check of its own.
    /// The runtime's message is exact, and a Rust-side guard would have to
    /// re-derive a count the runtime already keeps -- including outputs bound
    /// with [`bind_output_to_device`](Self::bind_output_to_device), for which
    /// this type holds no tensor.
    ///
    /// # Errors
    ///
    /// * [`OrtError::RunWithBinding`] -- the runtime reported a failure. That
    ///   covers no bound output, a bound output of the wrong shape, and every
    ///   ordinary inference failure.
    /// * [`OrtError::GetBoundOutputNames`] / [`OrtError::GetBoundOutputValues`]
    ///   -- the run succeeded but its results could not be collected.
    pub fn run(&mut self) -> Result<BoundOutputs<'_>> {
        let options = self.default_options.as_ptr();
        // SAFETY: `options` is the live `OrtRunOptions` that `self.default_options`
        // owns. It is a field of `self`, which is borrowed mutably for the whole
        // of this call, so neither it nor the `Arc` behind it can be dropped
        // before `run_inner` returns -- exactly the validity window `run_inner`
        // requires.
        unsafe { self.run_inner(options) }
    }

    /// [`run`](Self::run) with per-run options -- a run that can be cancelled
    /// from another thread.
    ///
    /// Everything [`run`](Self::run) documents applies unchanged; the two share
    /// one body. A [`TerminateHandle`](crate::TerminateHandle) taken from
    /// `options` terminates this call exactly as it does
    /// [`Session::run_with_options`](crate::session::Session::run_with_options),
    /// surfacing here as [`OrtError::RunWithBinding`].
    ///
    /// # Errors
    ///
    /// The same set as [`run`](Self::run).
    pub fn run_with_options(&mut self, options: &RunOptions) -> Result<BoundOutputs<'_>> {
        // SAFETY: `options.as_ptr()` is the live `OrtRunOptions` that `options`
        // owns, and `options` is borrowed for the whole of this call, so neither
        // it nor the `Arc` behind it can be dropped before `run_inner` returns.
        // This is the same argument `Session::run_with_options` makes, for the
        // same pointer.
        unsafe { self.run_inner(options.as_ptr()) }
    }

    /// The body of [`run`](Self::run) and
    /// [`run_with_options`](Self::run_with_options).
    ///
    /// # Safety
    ///
    /// `run_options` must be a pointer to a live `OrtRunOptions` that stays
    /// valid for the whole of this call. Null is **not** accepted here, unlike
    /// in `Session::run_inner`: `RunWithBinding` is declared `_In_`, not
    /// `_In_opt_`. See [`IoBinding::default_options`].
    unsafe fn run_inner(
        &mut self,
        run_options: *const sys::OrtRunOptions,
    ) -> Result<BoundOutputs<'_>> {
        let api = api()?;

        // SAFETY: `self.session_ptr` is the live `OrtSession` this binding was
        // created from -- alive because `'s` borrows it, which is the whole
        // reason the lifetime is there. `run_options` is a live `OrtRunOptions`
        // valid for this call, per this function's own contract. `self.ptr` is
        // the live `OrtIoBinding` this type owns; it is passed as `*const`
        // because that is the declared parameter type, while `&mut self` is what
        // actually describes the mutation the call performs.
        let status = unsafe {
            api.RunWithBinding.unwrap()(
                self.session_ptr,
                run_options,
                self.ptr.as_ptr().cast_const(),
            )
        };
        // SAFETY: `status` is the value `RunWithBinding` just returned, so it is
        // null or an `OrtStatus` this process owns and has not released, and it is
        // not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::RunWithBinding)?;

        let names = self.bound_output_names()?;
        let values = self.bound_output_values()?;
        if names.len() != values.len() {
            return Err(OrtError::BoundOutputMismatch {
                names: names.len(),
                values: values.len(),
            });
        }

        Ok(BoundOutputs {
            names,
            values,
            _binding: PhantomData,
        })
    }

    /// Reads the names of the bound outputs, in bind order.
    ///
    /// `GetBoundOutputNames` hands back **one contiguous buffer of
    /// non-NUL-terminated UTF-8**, plus a parallel array of lengths
    /// (`bindings.rs:2530`, `onnxruntime_c_api.cc:1310-1332`). Reading it with
    /// `CStr::from_ptr` would run past the end of the first name and into the
    /// second -- or, for the last one, off the allocation.
    fn bound_output_names(&self) -> Result<Vec<String>> {
        let api = api()?;

        let mut buffer: *mut c_char = std::ptr::null_mut();
        let mut lengths: *mut usize = std::ptr::null_mut();
        let mut count: usize = 0;
        // SAFETY: `self.ptr` is the live `OrtIoBinding` this type owns and
        // `self.allocator` the live process-wide allocator the session handed
        // over. The three out-parameters are locals this frame owns and borrows
        // uniquely. Both buffers the call may allocate are taken over by the
        // guard below, which frees them with the same allocator.
        let status = unsafe {
            api.GetBoundOutputNames.unwrap()(
                self.ptr.as_ptr().cast_const(),
                self.allocator,
                &mut buffer,
                &mut lengths,
                &mut count,
            )
        };
        // SAFETY: `status` is the value `GetBoundOutputNames` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetBoundOutputNames)?;

        // "If `binding_ptr` has no bound outputs, zero is returned, no memory
        // allocation is performed and buffer and lengths are set to nullptr"
        // (`bindings.rs:2530`; `onnxruntime_c_api.cc:1294-1299`). Freeing a null
        // through `AllocatorFree` is not something the C API sanctions, so this
        // returns before the guard is built rather than after -- the same shape
        // the C++ wrapper uses (`onnxruntime_cxx_inline.h:427-429`).
        if count == 0 {
            return Ok(Vec::new());
        }
        if buffer.is_null() || lengths.is_null() {
            return Err(OrtError::PointerShouldNotBeNull(
                "bound output names".to_owned(),
            ));
        }

        // SAFETY: `buffer` and `lengths` are the two buffers
        // `GetBoundOutputNames` just allocated through `self.allocator`, both
        // non-null, and nothing has freed them. Ownership transfers to the guard,
        // which frees each exactly once with that same allocator -- including on
        // the `?` paths below.
        let guard = unsafe {
            AllocatedPair::new(
                buffer.cast::<c_void>(),
                lengths.cast::<c_void>(),
                self.allocator,
            )
        };

        let mut names = Vec::with_capacity(count);
        let mut offset = 0_usize;
        for i in 0..count {
            // SAFETY: `lengths` points at `count` `usize`s -- the runtime wrote
            // exactly one per bound output (`onnxruntime_c_api.cc:1310-1314`) --
            // and `i < count`.
            let len = unsafe { *lengths.add(i) };
            // SAFETY: the runtime concatenated the `count` names into `buffer`
            // and reported each one's length in `lengths`
            // (`onnxruntime_c_api.cc:1324-1328`), so the sum of the lengths is
            // exactly the buffer's size and `[offset, offset + len)` is inside
            // it. The slice is read, never written, and it does not outlive
            // `guard`.
            let bytes = unsafe { std::slice::from_raw_parts(buffer.add(offset).cast::<u8>(), len) };
            let name = std::str::from_utf8(bytes).map_err(|e| {
                OrtError::StringConversion(OrtApiError::Msg(format!(
                    "bound output name {i} is not valid UTF-8: {e}"
                )))
            })?;
            names.push(name.to_owned());
            offset += len;
        }
        drop(guard);

        Ok(names)
    }

    /// Reads the values of the bound outputs, in bind order.
    ///
    /// # The two-level free
    ///
    /// `GetBoundOutputValues` allocates an array *and* an `OrtValue` per entry:
    /// "The returned ::OrtValue%s must be released using OrtApi::ReleaseValue
    /// after they are no longer needed. The array is allocated using the
    /// specified instance of the allocator and must be freed using the same
    /// allocator **after** all the ::OrtValue%s contained therein are
    /// individually released" (`bindings.rs:2540`). Freeing the array without
    /// releasing the entries leaks one `OrtValue` per output per run; releasing
    /// an entry twice is a double free. [`AllocatedValueArray`] does both, once,
    /// in that order, on every path.
    ///
    /// Each entry is an independent `OrtValue` object holding a *copy* of the
    /// binding's own (`onnxruntime_c_api.cc:1354-1364`,
    /// `std::make_unique<OrtValue>(out_value)`), so releasing it does not
    /// disturb the binding's.
    fn bound_output_values(&self) -> Result<Vec<Value>> {
        let api = api()?;

        let mut array: *mut *mut sys::OrtValue = std::ptr::null_mut();
        let mut count: usize = 0;
        // SAFETY: `self.ptr` is the live `OrtIoBinding` this type owns and
        // `self.allocator` the live process-wide allocator. `array` and `count`
        // are locals this frame owns and borrows uniquely. What the call
        // allocates is taken over by the guard below.
        let status = unsafe {
            api.GetBoundOutputValues.unwrap()(
                self.ptr.as_ptr().cast_const(),
                self.allocator,
                &mut array,
                &mut count,
            )
        };
        // SAFETY: `status` is the value `GetBoundOutputValues` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetBoundOutputValues)?;

        // "Set to nullptr if there are 0 outputs" (`bindings.rs:2540`;
        // `onnxruntime_c_api.cc:1341-1345` allocates nothing on that path), so
        // there is nothing to free and `AllocatorFree(nullptr)` is not called.
        if count == 0 {
            return Ok(Vec::new());
        }
        if array.is_null() {
            return Err(OrtError::PointerShouldNotBeNull(
                "bound output values".to_owned(),
            ));
        }

        // SAFETY: `array` is the non-null array of `count` `OrtValue*`s that
        // `GetBoundOutputValues` just allocated through `self.allocator`, and
        // nothing has freed it or released its entries. Ownership of both levels
        // transfers to the guard.
        let mut guard = unsafe { AllocatedValueArray::new(array, count, self.allocator) };

        let mut values = Vec::with_capacity(count);
        for i in 0..count {
            // Taking the entry nulls it in the array, so ownership is in exactly
            // one place at every instant: either the guard or the `Value`.
            let ptr = NonNull::new(guard.take(i)).ok_or_else(|| {
                OrtError::PointerShouldNotBeNull(format!("bound output value {i}"))
            })?;
            // SAFETY: `ptr` is one of the individually allocated `OrtValue`s the
            // runtime just handed over, and `guard.take` removed it from the
            // array, so nothing else releases it. Ownership moves into the
            // `Value`, whose `Drop` releases it exactly once. If the `?` above
            // fires on a later entry, the `Value`s already built here are dropped
            // with `values` and the entries not yet taken are released by
            // `guard`.
            values.push(unsafe { Value::from_run_output(ptr) });
        }
        drop(guard);

        Ok(values)
    }

    /// Moves `value` into the retained set under the roles it now serves,
    /// releasing whatever it displaced.
    ///
    /// The displaced tensor is released **after** the C call that replaced the
    /// runtime's reference to it, never before -- which is why every caller
    /// performs the binding first and this second.
    fn retain(&mut self, input: Option<String>, output: Option<String>, value: Value) {
        if let Some(name) = input.clone() {
            self.release_role(&name, Role::Input);
        }
        if let Some(name) = output.clone() {
            self.release_role(&name, Role::Output);
        }
        self.retained.push(Retained {
            input,
            output,
            value,
        });
    }

    /// Forgets that anything is bound to `name` in `role`, releasing the tensor
    /// if it now serves neither role.
    fn release_role(&mut self, name: &str, role: Role) {
        // Names are unique per role -- ONNX Runtime replaces rather than appends
        // (`IOBinding.cc:15-24`, `:91-100`) and this set mirrors that -- so the
        // first hit is the only one.
        if let Some(i) = self.find(name, role) {
            self.retained[i].clear(role);
            if self.retained[i].is_unbound() {
                // Dropped here: the `Value` releases its `OrtValue` and frees the
                // Rust buffer behind it.
                self.retained.remove(i);
            }
        }
    }

    /// Forgets every binding of one role, releasing the tensors that served only
    /// that role.
    fn forget_role(&mut self, role: Role) {
        self.retained.retain_mut(|retained| {
            retained.clear(role);
            !retained.is_unbound()
        });
    }

    fn find(&self, name: &str, role: Role) -> Option<usize> {
        self.retained
            .iter()
            .position(|r| r.name(role) == Some(name))
    }

    fn check_input_name(&self, name: &str) -> Result<()> {
        if self.model_inputs.iter().any(|n| n == name) {
            Ok(())
        } else {
            Err(OrtError::UnknownInputName {
                name: name.to_owned(),
                available: self.model_inputs.clone(),
            })
        }
    }

    fn check_output_name(&self, name: &str) -> Result<()> {
        if self.model_outputs.iter().any(|n| n == name) {
            Ok(())
        } else {
            Err(OrtError::UndeclaredOutput {
                name: name.to_owned(),
                available: self.model_outputs.clone(),
            })
        }
    }

    /// The same rule `Session::run_into` applies to a pre-allocated output
    /// buffer, applied on this path too.
    ///
    /// Checked **after** the name, deliberately: a tensor supplied under a name
    /// the model does not declare is wrong for a more basic reason, and
    /// reporting "the runtime allocated this buffer" for it would name the less
    /// wrong thing. Same ordering as `validate_preallocated_outputs`.
    fn check_output_buffer(&self, name: &str, value: &Value) -> Result<()> {
        if value.owns_its_buffer() {
            Ok(())
        } else {
            Err(OrtError::RuntimeOwnedOutputBuffer {
                name: name.to_owned(),
            })
        }
    }
}

impl std::fmt::Debug for IoBinding<'_> {
    /// Hand-written because [`Retained`] holds a [`Value`], whose own `Debug`
    /// deliberately does not print the data.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IoBinding")
            .field("ptr", &self.ptr)
            .field(
                "bound_inputs",
                &self
                    .retained
                    .iter()
                    .filter_map(|r| r.input.as_deref())
                    .collect::<Vec<_>>(),
            )
            .field(
                "bound_outputs",
                &self
                    .retained
                    .iter()
                    .filter_map(|r| r.output.as_deref())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl Drop for IoBinding<'_> {
    fn drop(&mut self) {
        // `drop` cannot return an error; reaching here means a binding exists, so
        // the library already loaded. If the vtable is somehow unreachable there
        // is nothing to release through, and reporting beats panicking in a
        // destructor.
        match api() {
            Ok(api) => {
                if let Some(release) = api.ReleaseIoBinding {
                    // SAFETY: `self.ptr` is the `OrtIoBinding` this type took
                    // ownership of in `new`. `IoBinding` is not `Clone`, nothing
                    // else releases it, and `drop` runs exactly once -- so this
                    // releases it exactly once. Any `BoundOutputs` handed out by
                    // `run` borrowed `self` mutably, so none can still exist.
                    unsafe { release(self.ptr.as_ptr()) };
                }
            }
            Err(e) => error!(
                "Cannot reach the ONNX Runtime API to release the IO binding: {}",
                e
            ),
        }
        // `retained` is dropped after this function returns. That ordering is the
        // point: `ReleaseIoBinding` destroys the `IOBinding`, which drops the
        // runtime's references to these tensors, and only then are the Rust
        // buffers they point at freed.
    }
}

/// Owns two buffers one ONNX Runtime allocator produced, and frees both.
///
/// `GetBoundOutputNames` allocates a name blob *and* a lengths array
/// (`onnxruntime_c_api.cc:1301`, `:1316`) and hands both back; either could be
/// leaked by an early return between them. This frees both, once, on every path
/// including unwind.
struct AllocatedPair {
    first: *mut c_void,
    second: *mut c_void,
    allocator: *mut sys::OrtAllocator,
}

impl AllocatedPair {
    /// # Safety
    ///
    /// `first` and `second` must be non-null buffers that `allocator` produced
    /// and that nothing has freed, and `allocator` must outlive the guard.
    /// Ownership transfers: the caller must not free either pointer.
    unsafe fn new(
        first: *mut c_void,
        second: *mut c_void,
        allocator: *mut sys::OrtAllocator,
    ) -> Self {
        AllocatedPair {
            first,
            second,
            allocator,
        }
    }
}

impl Drop for AllocatedPair {
    fn drop(&mut self) {
        let Ok(api) = api() else {
            error!("Cannot reach the ONNX Runtime API to free the bound output names");
            return;
        };
        let Some(free) = api.AllocatorFree else {
            return;
        };
        for ptr in [self.first, self.second] {
            // SAFETY: `ptr` is one of the two buffers `self.allocator` produced,
            // as this guard's constructor contract promised. The guard is not
            // `Clone`, nothing else frees them, and `drop` runs exactly once --
            // so each is freed exactly once, and nothing reads them afterwards.
            let status = unsafe { free(self.allocator, ptr) };
            // SAFETY: `status` is the value `AllocatorFree` just returned, so it is
            // null or an `OrtStatus` this process owns and has not released, and it
            // is not used again after ownership transfers here.
            if let Err(e) = unsafe { status_to_result(status) } {
                error!("Failed to free a bound-output bookkeeping buffer: {}", e);
            }
        }
    }
}

/// Owns the array `GetBoundOutputValues` produced **and** every `OrtValue` still
/// in it.
///
/// The two-level free, in one place so the order cannot be got wrong: each entry
/// is released first, then the array is freed with the allocator that produced
/// it (`bindings.rs:2540`). An entry moved into a [`Value`] by [`take`](Self::take)
/// is nulled, so exactly one owner exists at every instant.
struct AllocatedValueArray {
    array: *mut *mut sys::OrtValue,
    count: usize,
    allocator: *mut sys::OrtAllocator,
}

impl AllocatedValueArray {
    /// # Safety
    ///
    /// `array` must be a non-null array of `count` `OrtValue*`s that `allocator`
    /// produced, whose entries this process owns and has not released, and
    /// `allocator` must outlive the guard. Ownership of both levels transfers.
    unsafe fn new(
        array: *mut *mut sys::OrtValue,
        count: usize,
        allocator: *mut sys::OrtAllocator,
    ) -> Self {
        AllocatedValueArray {
            array,
            count,
            allocator,
        }
    }

    /// Removes entry `index`, leaving null behind so [`Drop`] will not release
    /// it a second time.
    fn take(&mut self, index: usize) -> *mut sys::OrtValue {
        debug_assert!(index < self.count, "entry {index} is outside the array");
        // SAFETY: `self.array` points at `self.count` writable `OrtValue*`s, as
        // this type's constructor contract promised, and `index < self.count`.
        unsafe { std::mem::replace(&mut *self.array.add(index), std::ptr::null_mut()) }
    }
}

impl Drop for AllocatedValueArray {
    fn drop(&mut self) {
        let Ok(api) = api() else {
            error!("Cannot reach the ONNX Runtime API to release the bound output values");
            return;
        };

        // Level one: every `OrtValue` still in the array. Deliberately before the
        // array itself is freed -- the C API says "must be freed using the same
        // allocator AFTER all the ::OrtValue%s contained therein are individually
        // released" (`bindings.rs:2540`), and reading the array after freeing it
        // would be a use-after-free.
        if let Some(release) = api.ReleaseValue {
            for i in 0..self.count {
                // SAFETY: `self.array` points at `self.count` `OrtValue*`s and
                // `i < self.count`.
                let entry = unsafe { &mut *self.array.add(i) };
                if entry.is_null() {
                    continue;
                }
                // SAFETY: a non-null entry is one of the individually allocated
                // `OrtValue`s this guard owns and that `take` has not removed.
                // It is nulled immediately below, so nothing releases it twice.
                unsafe { release(*entry) };
                *entry = std::ptr::null_mut();
            }
        }

        // Level two: the array.
        if let Some(free) = api.AllocatorFree {
            // SAFETY: `self.array` is the array `self.allocator` produced, as
            // this guard's constructor contract promised; every entry has just
            // been released or taken, so freeing it now matches the documented
            // order. The guard is not `Clone` and `drop` runs once.
            let status = unsafe { free(self.allocator, self.array.cast::<c_void>()) };
            // SAFETY: `status` is the value `AllocatorFree` just returned; ownership
            // moves here and the pointer is not used again.
            if let Err(e) = unsafe { status_to_result(status) } {
                error!("Failed to free the bound output value array: {}", e);
            }
        }
    }
}

/// The values one [`IoBinding::run`] produced, **in bind order**.
///
/// Deliberately not [`Outputs`](crate::Outputs), which documents *model* order
/// and is filled with every output the model declares. These two orders are not
/// the same thing and cannot be made the same thing: `GetBoundOutputValues`
/// returns the outputs "in the same order as they were bound"
/// (`bindings.rs:2540`), a caller may bind a subset, and a caller may bind them
/// in any order. Reusing `Outputs` would have silently falsified its own
/// documented invariant, so the two are separate types.
///
/// # Lifetime
///
/// Borrowed from the binding that produced it. A bound output written into a
/// tensor the binding owns shares that tensor's buffer, so a `BoundOutputs`
/// outliving its binding -- or coexisting with a second
/// [`run`](IoBinding::run) -- would be reading memory that is being freed or
/// rewritten. `run` takes `&mut self` and this borrows it, so neither compiles.
///
/// # Example
///
/// ```no_run
/// # use std::error::Error;
/// # use onnxruntime::{environment::Environment, Value};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # let environment = Environment::builder().with_name("example").build()?;
/// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
/// # let mut binding = session.io_binding()?;
/// # binding.bind_input("input", Value::from_vec(vec![0.0_f32; 6], [1, 6])?)?;
/// # binding.bind_output_to_device("output")?;
/// let outputs = binding.run()?;
///
/// // By name -- the name it was bound under:
/// let by_name = outputs.get("output")?.try_view::<f32>()?;
/// // ...or by bind position:
/// let by_index = outputs[0].try_view::<f32>()?;
/// assert_eq!(by_name.shape(), by_index.shape());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct BoundOutputs<'b> {
    /// Parallel to `values`, and the same length -- checked, not assumed, before
    /// this type is built.
    names: Vec<String>,
    values: Vec<Value>,
    /// The borrow of the binding these values point into.
    _binding: PhantomData<&'b mut ()>,
}

impl BoundOutputs<'_> {
    /// How many outputs were bound.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether nothing was bound.
    ///
    /// Always `false` for a set that came out of [`IoBinding::run`], because a
    /// run with no bound output is refused by the runtime. It exists because
    /// `len` without `is_empty` is a lint, and because "always false" is a
    /// property of the *run*, not of this type.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The names the outputs were bound under, in bind order.
    pub fn names(&self) -> impl Iterator<Item = &str> + '_ {
        self.names.iter().map(String::as_str)
    }

    /// The value bound under `name`.
    ///
    /// # Errors
    ///
    /// [`OrtError::UnknownOutputName`] if no output was bound under that name.
    /// The error carries the names that *were* bound, because the likely cause
    /// is a typo or a binding that was never made.
    pub fn get(&self, name: &str) -> Result<&Value> {
        match self.names.iter().position(|n| n == name) {
            Some(i) => Ok(&self.values[i]),
            None => Err(OrtError::UnknownOutputName {
                name: name.to_owned(),
                available: self.names.clone(),
            }),
        }
    }

    /// Iterates over `(name, value)` pairs in bind order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> + '_ {
        self.names
            .iter()
            .map(String::as_str)
            .zip(self.values.iter())
    }
}

/// Positional access, **by bind position**.
///
/// Panics on an out-of-range index, like every other `Index` impl in Rust. Use
/// [`BoundOutputs::get`] when the output is identified by name.
impl Index<usize> for BoundOutputs<'_> {
    type Output = Value;

    fn index(&self, index: usize) -> &Value {
        &self.values[index]
    }
}

impl<'a> IntoIterator for &'a BoundOutputs<'_> {
    type Item = (&'a str, &'a Value);
    type IntoIter = std::iter::Zip<
        std::iter::Map<std::slice::Iter<'a, String>, fn(&'a String) -> &'a str>,
        std::slice::Iter<'a, Value>,
    >;

    fn into_iter(self) -> Self::IntoIter {
        let as_str: fn(&'a String) -> &'a str = String::as_str;
        self.names.iter().map(as_str).zip(self.values.iter())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        alloc::Layout,
        ffi::c_void,
        path::Path,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use test_log::test;

    use super::*;
    use crate::{LoggingLevel, environment::Environment, session::Session};

    // -----------------------------------------------------------------------
    // The instrument: an `OrtAllocator` that counts every block it hands out
    // and every block it takes back.
    //
    // Substituted for the session's default allocator on a live `IoBinding`, it
    // is the only way to see the two-level free from inside this crate: the
    // arrays `GetBoundOutputNames` and `GetBoundOutputValues` allocate never
    // reach Rust's allocator, so a `#[global_allocator]` counter cannot see
    // them. This is the same instrument `tests/contract_probes.rs` uses, for
    // the same reason.
    // -----------------------------------------------------------------------

    /// Bytes reserved ahead of every block so `Free` can rebuild the `Layout`.
    ///
    /// 64 rather than `size_of::<usize>()` so the pointer handed to ONNX Runtime
    /// keeps 64-byte alignment, which is what its own CPU allocator provides.
    const HEADER: usize = 64;

    /// # Safety
    ///
    /// The returned pointer must be freed only by [`header_free`].
    unsafe fn header_alloc(size: usize) -> *mut c_void {
        let Ok(layout) = Layout::from_size_align(size + HEADER, HEADER) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `layout` has a non-zero size, because `HEADER` is 64.
        let base = unsafe { std::alloc::alloc(layout) };
        if base.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: `base` points at `size + HEADER` writable bytes aligned to 64,
        // so the first `size_of::<usize>()` of them are a valid place for the
        // length and `base + HEADER` is in bounds.
        unsafe {
            base.cast::<usize>().write(size);
            base.add(HEADER).cast::<c_void>()
        }
    }

    /// # Safety
    ///
    /// `p` must be null, or a pointer [`header_alloc`] returned that has not
    /// been freed.
    unsafe fn header_free(p: *mut c_void) {
        if p.is_null() {
            return;
        }
        // SAFETY: by this function's contract `p` came from `header_alloc`, so
        // `p - HEADER` is the start of that allocation and the size it wrote is
        // still there.
        unsafe {
            let base = p.cast::<u8>().sub(HEADER);
            let size = base.cast::<usize>().read();
            let layout = Layout::from_size_align(size + HEADER, HEADER)
                .expect("the layout that allocated this block is representable");
            std::alloc::dealloc(base, layout);
        }
    }

    /// `#[repr(C)]` with `base` first is load-bearing: ONNX Runtime is handed
    /// `&mut base` and passes it back as `this_`, so casting `this_` to
    /// `*const CountingAllocator` is only valid because the two share an
    /// address.
    #[repr(C)]
    struct CountingAllocator {
        base: sys::OrtAllocator,
        allocs: AtomicUsize,
        frees: AtomicUsize,
        info: *const sys::OrtMemoryInfo,
    }

    unsafe extern "C" fn ca_alloc(this_: *mut sys::OrtAllocator, size: usize) -> *mut c_void {
        // SAFETY: ONNX Runtime only ever passes back the pointer it was given,
        // which is `&mut CountingAllocator::base`; `base` is the first field of
        // a `#[repr(C)]` struct, so that address is the struct's address. The
        // struct outlives every block allocated through it.
        let me = unsafe { &*this_.cast::<CountingAllocator>() };
        me.allocs.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the result is only ever released through `ca_free`, which
        // calls `header_free`.
        unsafe { header_alloc(size) }
    }

    unsafe extern "C" fn ca_free(this_: *mut sys::OrtAllocator, p: *mut c_void) {
        // SAFETY: as in `ca_alloc`.
        let me = unsafe { &*this_.cast::<CountingAllocator>() };
        me.frees.fetch_add(1, Ordering::SeqCst);
        // SAFETY: ONNX Runtime passes back a pointer this allocator returned
        // from `ca_alloc`, i.e. from `header_alloc`, and does so once per block.
        unsafe { header_free(p) };
    }

    unsafe extern "C" fn ca_info(this_: *const sys::OrtAllocator) -> *const sys::OrtMemoryInfo {
        // SAFETY: as in `ca_alloc`.
        let me = unsafe { &*this_.cast::<CountingAllocator>() };
        me.info
    }

    impl CountingAllocator {
        fn boxed(info: &MemoryInfo) -> Box<Self> {
            Box::new(CountingAllocator {
                base: sys::OrtAllocator {
                    version: sys::ORT_API_VERSION,
                    Alloc: Some(ca_alloc),
                    Free: Some(ca_free),
                    Info: Some(ca_info),
                    // Same signature as `Alloc`; ONNX Runtime falls back to
                    // `Alloc` when this is null, so pointing both at one
                    // function keeps the counters describing one pool.
                    Reserve: Some(ca_alloc),
                    GetStats: None,
                    AllocOnStream: None,
                    Shrink: None,
                },
                allocs: AtomicUsize::new(0),
                frees: AtomicUsize::new(0),
                info: info.ptr,
            })
        }

        fn as_ort(&mut self) -> *mut sys::OrtAllocator {
            &raw mut self.base
        }

        fn allocs(&self) -> usize {
            self.allocs.load(Ordering::SeqCst)
        }

        fn frees(&self) -> usize {
            self.frees.load(Ordering::SeqCst)
        }
    }

    fn model() -> &'static Path {
        Path::new("tests/data/test_voice_commands/model.onnx")
    }

    /// The one test in this module, and it is here rather than in
    /// `tests/io_binding.rs` for one reason: it substitutes the binding's
    /// private `allocator` field, which an integration test cannot reach.
    ///
    /// It takes the same lock every other test that builds an `Environment`
    /// takes, because `environment::tests::env_is_initialized` asserts the
    /// process-global environment is *not* initialised and would race a test
    /// holding one.
    ///
    /// # What it can show, and what it cannot
    ///
    /// It shows that every block ONNX Runtime allocates **through this
    /// allocator** is handed back: the array from `GetBoundOutputValues`, and
    /// the name blob and lengths array from `GetBoundOutputNames`. It says
    /// nothing about the `OrtValue`s inside that array, which are `new`ed by
    /// the runtime and released by `ReleaseValue`, not by an allocator -- so
    /// `allocs == frees` alone is not proof of "no leak", and the assertion
    /// below deliberately also pins the *count*: three blocks per run, which is
    /// what the C++ implementation allocates and no more.
    #[test]
    fn the_bookkeeping_arrays_are_freed_across_a_thousand_runs() {
        let _run_lock = crate::environment::test_lock();

        let environment = Environment::builder()
            .with_name("io_binding_leak")
            .with_log_level(LoggingLevel::Warning)
            .build()
            .unwrap();
        let session: Session<'_> = environment
            .new_session_builder()
            .unwrap()
            .with_model_from_file(model())
            .unwrap();

        let info = MemoryInfo::new(AllocatorType::Device, MemType::Default).unwrap();
        let mut counting = CountingAllocator::boxed(&info);

        let mut binding = session.io_binding().unwrap();
        binding.allocator = counting.as_ort();

        binding
            .bind_input(
                "input_1",
                Value::from_vec(vec![0.0_f32; 6], [1, 6]).unwrap(),
            )
            .unwrap();
        binding.bind_output_to_device("dense_1").unwrap();

        const RUNS: usize = 1000;
        for step in 0..RUNS {
            let outputs = binding.run().unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs.names().collect::<Vec<_>>(), ["dense_1"]);
            assert_eq!(outputs[0].try_view::<f32>().unwrap().len(), 26);
            drop(outputs);

            assert_eq!(
                counting.allocs(),
                counting.frees(),
                "step {step}: every block this allocator handed out must have come back"
            );
        }

        // Three blocks per run, freed three times per run: the `OrtValue*`
        // array, the name blob, and the lengths array. Pinned as an exact count
        // rather than only as a balance, so that a future implementation that
        // allocated and freed a fourth array per run -- or that stopped calling
        // `GetBoundOutputNames` at all -- would be visible rather than silently
        // "still balanced".
        assert_eq!(counting.allocs(), 3 * RUNS);
        assert_eq!(counting.frees(), 3 * RUNS);

        // The binding must outlive the loop; dropping it here is what the
        // ordering in `IoBinding::drop` is about.
        drop(binding);
    }
}
