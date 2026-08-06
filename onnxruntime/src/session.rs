//! Module containing session types

use std::{
    ffi::{CString, c_void},
    os::raw::c_char,
    path::Path,
    ptr::NonNull,
};

#[cfg(not(target_family = "windows"))]
use std::os::unix::ffi::OsStrExt;
#[cfg(target_family = "windows")]
use std::os::windows::ffi::OsStrExt;

#[cfg(feature = "model-fetching")]
use std::env;

use tracing::{debug, error};

use onnxruntime_sys as sys;

use crate::{
    AllocatorType, ElementType, GraphOptimizationLevel, MemType, Value, api, char_p_to_string,
    environment::Environment,
    error::{OrtApiError, OrtError, Result, assert_not_null_pointer, status_to_result},
    io_binding::{DeclaredOutput, IoBinding},
    outputs::Outputs,
    run_options::RunOptions,
};

#[cfg(feature = "model-fetching")]
use crate::{download::AvailableOnnxModel, error::OrtDownloadError};

/// Type used to create a session using the _builder pattern_
///
/// A `SessionBuilder` is created by calling the
/// [`Environment::new_session_builder()`](../env/struct.Environment.html#method.new_session_builder)
/// method on the environment.
///
/// Once created, use the different methods to configure the session.
///
/// Once configured, use the [`SessionBuilder::with_model_from_file()`](../session/struct.SessionBuilder.html#method.with_model_from_file)
/// method to "commit" the builder configuration into a [`Session`](../session/struct.Session.html).
///
/// # Example
///
/// ```no_run
/// # use std::error::Error;
/// # use onnxruntime::{environment::Environment, LoggingLevel, GraphOptimizationLevel};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// let environment = Environment::builder()
///     .with_name("test")
///     .with_log_level(LoggingLevel::Verbose)
///     .build()?;
/// let session = environment
///     .new_session_builder()?
///     .with_optimization_level(GraphOptimizationLevel::Basic)?
///     .with_number_threads(1)?
///     .with_model_from_file("squeezenet.onnx")?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct SessionBuilder<'a> {
    env: &'a Environment,
    session_options_ptr: *mut sys::OrtSessionOptions,

    allocator: AllocatorType,
    memory_type: MemType,
}

impl<'a> Drop for SessionBuilder<'a> {
    #[tracing::instrument]
    fn drop(&mut self) {
        if self.session_options_ptr.is_null() {
            error!("Session options pointer is null, not dropping");
        } else {
            debug!("Dropping the session options.");
            // `drop` cannot return an error. Reaching here means the options
            // were created, which means the library loaded, so `Err` is
            // unreachable in practice -- report it rather than panic.
            match api() {
                // SAFETY: `self.session_options_ptr` is the `OrtSessionOptions`
                // this builder owns -- `SessionBuilder::new` returned only after
                // establishing it non-null, and the branch above re-checks that.
                // The builder is consumed by value by `with_model_from_file` /
                // `with_model_from_memory`, so exactly one `SessionBuilder` and
                // therefore exactly one `Drop` exists per allocation, and
                // `CreateSession` copies the options rather than retaining them,
                // so releasing here does not affect a session already built.
                Ok(api) => unsafe { api.ReleaseSessionOptions.unwrap()(self.session_options_ptr) },
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to release the session options: {}",
                    e
                ),
            }
        }
    }
}

impl<'a> SessionBuilder<'a> {
    pub(crate) fn new(env: &'a Environment) -> Result<SessionBuilder<'a>> {
        let mut session_options_ptr: *mut sys::OrtSessionOptions = std::ptr::null_mut();
        // SAFETY: the sole argument is `session_options_ptr`, a local this frame
        // owns and borrows uniquely for the call; `CreateSessionOptions` only
        // writes to it. No other pointer crosses into the runtime here.
        let status = unsafe { api()?.CreateSessionOptions.unwrap()(&mut session_options_ptr) };

        // SAFETY: `status` is the value `CreateSessionOptions` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::SessionOptions)?;
        assert_not_null_pointer(session_options_ptr, "SessionOptions")?;

        Ok(SessionBuilder {
            env,
            session_options_ptr,
            allocator: AllocatorType::Arena,
            memory_type: MemType::Default,
        })
    }

    /// Configure the session to use a number of threads
    pub fn with_number_threads(self, num_threads: i16) -> Result<SessionBuilder<'a>> {
        // FIXME: Pre-built binaries use OpenMP, set env variable instead

        // We use a u16 in the builder to cover the 16-bits positive values of a i32.
        let num_threads = num_threads as i32;
        // SAFETY: `self.session_options_ptr` is the live `OrtSessionOptions`
        // this builder owns; only `Drop` releases it, and `self` is owned by
        // this call so no `Drop` can run concurrently. `num_threads` is passed
        // by value.
        let status =
            unsafe { api()?.SetIntraOpNumThreads.unwrap()(self.session_options_ptr, num_threads) };
        // SAFETY: `status` is the value `SetIntraOpNumThreads` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::SessionOptions)?;
        Ok(self)
    }

    /// Set the session's optimization level
    pub fn with_optimization_level(
        self,
        opt_level: GraphOptimizationLevel,
    ) -> Result<SessionBuilder<'a>> {
        // Sets graph optimization level
        let api = api()?;
        // SAFETY: `self.session_options_ptr` is the live `OrtSessionOptions`
        // this builder owns; only `Drop` releases it, and `self` is owned by
        // this call. The level is a C enumerator passed by value.
        let status = unsafe {
            api.SetSessionGraphOptimizationLevel.unwrap()(
                self.session_options_ptr,
                opt_level.into(),
            )
        };
        // `SetSessionGraphOptimizationLevel` is `ORT_API2_STATUS`
        // (onnxruntime_c_api.h:1581-1582), so it returns an `OrtStatusPtr` like
        // every other fallible entry point. This call site used to drop that
        // value on the floor: a failure leaked the status object *and* was
        // reported to the caller as `Ok`. Routed through the same funnel as
        // `with_number_threads` immediately above.
        //
        // SAFETY: `status` is the value `SetSessionGraphOptimizationLevel` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::SessionOptions)?;
        Ok(self)
    }

    /// Set the session's allocator
    ///
    /// Defaults to [`AllocatorType::Arena`](../enum.AllocatorType.html#variant.Arena)
    pub fn with_allocator(mut self, allocator: AllocatorType) -> Result<SessionBuilder<'a>> {
        self.allocator = allocator;
        Ok(self)
    }

    /// Set the session's memory type
    ///
    /// Defaults to [`MemType::Default`](../enum.MemType.html#variant.Default)
    pub fn with_memory_type(mut self, memory_type: MemType) -> Result<SessionBuilder<'a>> {
        self.memory_type = memory_type;
        Ok(self)
    }

    /// Download an ONNX pre-trained model from the [ONNX Model Zoo](https://github.com/onnx/models) and commit the session
    #[cfg(feature = "model-fetching")]
    pub fn with_model_downloaded<M>(self, model: M) -> Result<Session<'a>>
    where
        M: Into<AvailableOnnxModel>,
    {
        self.with_model_downloaded_monomorphized(model.into())
    }

    #[cfg(feature = "model-fetching")]
    fn with_model_downloaded_monomorphized(self, model: AvailableOnnxModel) -> Result<Session<'a>> {
        let download_dir = env::current_dir().map_err(OrtDownloadError::IoError)?;
        let downloaded_path = model.download_to(download_dir)?;
        self.with_model_from_file(downloaded_path)
    }

    // TODO: Add all functions changing the options.
    //       See all OrtApi methods taking a `options: *mut OrtSessionOptions`.

    /// Load an ONNX graph from a file and commit the session
    pub fn with_model_from_file<P>(self, model_filepath_ref: P) -> Result<Session<'a>>
    where
        P: AsRef<Path> + 'a,
    {
        let model_filepath = model_filepath_ref.as_ref();
        let mut session_ptr: *mut sys::OrtSession = std::ptr::null_mut();

        if !model_filepath.exists() {
            return Err(OrtError::FileDoesNotExists {
                filename: model_filepath.to_path_buf(),
            });
        }

        // Build an OsString than a vector of bytes to pass to C
        let model_path = std::ffi::OsString::from(model_filepath);
        #[cfg(target_family = "windows")]
        let model_path: Vec<u16> = model_path
            .encode_wide()
            .chain(std::iter::once(0)) // Make sure we have a null terminated string
            .collect();
        #[cfg(not(target_family = "windows"))]
        let model_path: Vec<std::os::raw::c_char> = model_path
            .as_bytes()
            .iter()
            .chain(std::iter::once(&b'\0')) // Make sure we have a null terminated string
            .map(|b| *b as std::os::raw::c_char)
            .collect();

        let env_ptr: *const sys::OrtEnv = self.env.env_ptr();

        let api = api()?;
        // SAFETY: `env_ptr` is the process-wide `OrtEnv`, kept alive by the
        // `&'a Environment` this builder holds -- so it cannot be released while
        // this call runs, nor while the returned `Session<'a>` lives.
        // `model_path` is a local `Vec` this frame owns, NUL-terminated by the
        // `chain(once(0))` above, and alive for the whole call.
        // `self.session_options_ptr` is the live options object this builder
        // owns. `session_ptr` is a local, borrowed uniquely and only written to.
        let status = unsafe {
            api.CreateSession.unwrap()(
                env_ptr,
                model_path.as_ptr(),
                self.session_options_ptr,
                &mut session_ptr,
            )
        };
        // SAFETY: `status` is the value `CreateSession` just returned, so it is null
        // or an `OrtStatus` this process owns and has not released, and it is not
        // used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::Session)?;
        assert_not_null_pointer(session_ptr, "Session")?;

        let mut allocator_ptr: *mut sys::OrtAllocator = std::ptr::null_mut();
        // SAFETY: the sole argument is `allocator_ptr`, a local this frame owns
        // and borrows uniquely; the call only writes to it. It yields the
        // process-wide default allocator, which the C API documents as the same
        // instance for every caller and as one that must not be freed -- which
        // is why nothing in this crate ever releases it.
        let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator_ptr) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::Allocator)?;
        assert_not_null_pointer(allocator_ptr, "Allocator")?;

        // Extract input and output properties
        let num_input_nodes = dangerous::extract_inputs_count(session_ptr)?;
        let num_output_nodes = dangerous::extract_outputs_count(session_ptr)?;
        let num_initializers = dangerous::extract_overridable_initializers_count(session_ptr)?;
        let inputs = (0..num_input_nodes)
            .map(|i| dangerous::extract_input(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Input>>>()?;
        let outputs = (0..num_output_nodes)
            .map(|i| dangerous::extract_output(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Output>>>()?;
        let overridable_initializers = (0..num_initializers)
            .map(|i| dangerous::extract_overridable_initializer(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<OverridableInitializer>>>()?;

        Ok(Session {
            env: self.env,
            session_ptr,
            allocator_ptr,
            inputs,
            outputs,
            overridable_initializers,
        })
    }

    /// Load an ONNX graph from memory and commit the session
    pub fn with_model_from_memory<B>(self, model_bytes: B) -> Result<Session<'a>>
    where
        B: AsRef<[u8]>,
    {
        self.with_model_from_memory_monomorphized(model_bytes.as_ref())
    }

    fn with_model_from_memory_monomorphized(self, model_bytes: &[u8]) -> Result<Session<'a>> {
        let mut session_ptr: *mut sys::OrtSession = std::ptr::null_mut();

        let env_ptr: *const sys::OrtEnv = self.env.env_ptr();

        let api = api()?;
        // SAFETY: `env_ptr` is the process-wide `OrtEnv`, kept alive by the
        // `&'a Environment` this builder holds. `model_data`/`model_data_length`
        // describe exactly the `model_bytes` slice the caller lent us, which is
        // borrowed for this whole call; `CreateSessionFromArray` parses the
        // graph out of it before returning and does not retain the pointer,
        // which is what makes it sound for the borrow to end here.
        // `self.session_options_ptr` is the live options object this builder
        // owns, and `session_ptr` is a local borrowed uniquely and only written.
        let status = unsafe {
            let model_data = model_bytes.as_ptr() as *const std::ffi::c_void;
            let model_data_length = model_bytes.len();
            api.CreateSessionFromArray.unwrap()(
                env_ptr,
                model_data,
                model_data_length,
                self.session_options_ptr,
                &mut session_ptr,
            )
        };
        // SAFETY: `status` is the value `CreateSessionFromArray` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::Session)?;
        assert_not_null_pointer(session_ptr, "Session")?;

        let mut allocator_ptr: *mut sys::OrtAllocator = std::ptr::null_mut();
        // SAFETY: as in `with_model_from_file` -- the sole argument is a local
        // this frame owns and borrows uniquely, and the returned allocator is
        // the process-wide default one, which must never be freed.
        let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator_ptr) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::Allocator)?;
        assert_not_null_pointer(allocator_ptr, "Allocator")?;

        // Extract input and output properties
        let num_input_nodes = dangerous::extract_inputs_count(session_ptr)?;
        let num_output_nodes = dangerous::extract_outputs_count(session_ptr)?;
        let num_initializers = dangerous::extract_overridable_initializers_count(session_ptr)?;
        let inputs = (0..num_input_nodes)
            .map(|i| dangerous::extract_input(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Input>>>()?;
        let outputs = (0..num_output_nodes)
            .map(|i| dangerous::extract_output(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Output>>>()?;
        let overridable_initializers = (0..num_initializers)
            .map(|i| dangerous::extract_overridable_initializer(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<OverridableInitializer>>>()?;

        Ok(Session {
            env: self.env,
            session_ptr,
            allocator_ptr,
            inputs,
            outputs,
            overridable_initializers,
        })
    }
}

/// Type storing the session information, built from an [`Environment`](environment/struct.Environment.html)
///
/// # Thread safety
///
/// `Session` is [`Send`] and deliberately **not** [`Sync`]. See the
/// [`unsafe impl Send`](#impl-Send-for-Session<'a>) below for the reasoning; the
/// short version is that moving a session between threads hands one thread
/// exclusive access at a time, while `Sync` would assert that two threads may be
/// inside `Run` on the same session simultaneously -- and nothing in the ONNX
/// Runtime C headers says so.
#[derive(Debug)]
pub struct Session<'a> {
    env: &'a Environment,
    session_ptr: *mut sys::OrtSession,
    allocator_ptr: *mut sys::OrtAllocator,
    // A `MemoryInfo` used to live here, built at session creation and handed to
    // `OrtTensor::from_array` for every input of every `run`. `Value` builds its
    // own (it has to: the memory description has to outlive the tensor that was
    // created from it, and the tensor now outlives the call), so the session's
    // copy became an `OrtMemoryInfo` created and released for nothing.
    /// Information about the ONNX's inputs as stored in loaded file
    ///
    /// The **required** inputs only. A tensor the exporter gave a default value
    /// to is not here; it is in
    /// [`overridable_initializers`](Self::overridable_initializers).
    pub inputs: Vec<Input>,
    /// Information about the ONNX's outputs as stored in loaded file
    pub outputs: Vec<Output>,
    /// The initializers this model lets a caller override at run time -- its
    /// genuinely **optional** inputs.
    ///
    /// ONNX Runtime splits a graph's feedable tensors in two and this is the half
    /// [`inputs`](Self::inputs) does not contain. A name that appears both in the
    /// graph's `input` list and in its `initializer` list already has a value, so
    /// `SessionGetInputCount` leaves it out entirely and reports it through
    /// `SessionGetOverridableInitializerCount` /
    /// `SessionGetOverridableInitializerName` /
    /// `SessionGetOverridableInitializerTypeInfo` instead
    /// (`onnxruntime_c_api.h:1709`, `:1739`, `:1772`).
    ///
    /// That split is why [`run`](Self::run) can demand a value for every entry in
    /// `inputs` and still be correct: the optional ones were never in that list.
    /// Feeding one is optional in both directions -- omit it and the model uses
    /// the value baked into the file, supply it and the supplied value wins for
    /// that run only.
    ///
    /// **Empty for most models**, which is not a failure: an exporter has to opt
    /// into the shape by listing an initializer among the graph inputs.
    pub overridable_initializers: Vec<OverridableInitializer>,
}

// SAFETY: this is an assertion that a `Session` may be *moved* to another
// thread, i.e. that one thread at a time may own it. Each field:
//
//  * `env: &Environment` -- `Environment` is `Arc<Mutex<..>>` over a `String` and
//    an `AtomicPtr`, so it is already `Send + Sync`; a shared reference to it is
//    therefore `Send` on its own merits and is not what blocks the auto trait.
//  * `session_ptr`, `allocator_ptr` -- raw pointers, and the only reason the auto
//    trait is unavailable. They are opaque ORT handles. `session_ptr` is the
//    `OrtSession` this type owns; `allocator_ptr` is the process-wide default
//    allocator (`GetAllocatorWithDefaultOptions`, documented as returning the
//    same instance to every caller and as one that must not be freed), so it is
//    not even per-session state. Neither is documented as bound to the thread
//    that produced it, and ORT's own usage model is to build a session once and
//    reuse it -- with the runtime, not the caller, deciding which of its threads
//    execute the graph ("Multiple threads might be used to run the model based on
//    the options in the ::OrtSession" -- onnxruntime_c_api.h:1408).
//  * `inputs`, `outputs` -- plain `Vec<String>`-shaped data.
//
// (A third pointer used to be listed here, `memory_info.ptr`. Task 6 deleted the
// field -- `Value` builds its own `MemoryInfo`, see the note on the struct above
// -- so the justification no longer reasons about it. The two pointers left are
// the whole set.)
//
// `Sync` is NOT implemented, and that omission is the load-bearing half. `Sync`
// would mean two threads may call `run(&self)` at the same time. The C API does
// not state that, anywhere: the sentence above is about ORT's *own* intra-op
// thread pool, not about two callers, and no other line in the header addresses
// concurrent `Run` on one `OrtSession`. An unproven `Sync` is not a small risk --
// it is a claim safe code would then be entitled to rely on. Adding `Sync` later
// is a backwards-compatible change; removing it is not, so it stays off until
// something in the headers justifies it.
unsafe impl<'a> Send for Session<'a> {}

/// Information about an ONNX's input as stored in loaded file
#[derive(Debug)]
pub struct Input {
    /// Name of the input layer
    pub name: String,
    /// Type of the input layer's elements
    pub input_type: ElementType,
    /// Shape of the input layer
    ///
    /// C API uses a i64 for the dimensions. We use an unsigned of the same range of the positive values.
    pub dimensions: Vec<Option<u32>>,
}

/// Information about an ONNX's output as stored in loaded file
#[derive(Debug)]
pub struct Output {
    /// Name of the output layer
    pub name: String,
    /// Type of the output layer's elements
    pub output_type: ElementType,
    /// Shape of the output layer
    ///
    /// C API uses a i64 for the dimensions. We use an unsigned of the same range of the positive values.
    pub dimensions: Vec<Option<u32>>,
}

/// Information about an initializer the model lets a caller override at run
/// time -- one of the graph's genuinely optional inputs.
///
/// Deliberately a **separate type** from [`Input`] rather than a flag on it, and
/// a separate field on [`Session`] rather than an addition to
/// [`Session::inputs`]: the two are not interchangeable. Every declared input
/// must be fed on every run; an overridable initializer must not be fed at all
/// unless the caller wants to change it. Merging the lists would have made
/// `run`'s "every declared input needs a value" rule either wrong or unstatable.
#[derive(Debug)]
pub struct OverridableInitializer {
    /// Name of the initializer, and the name to feed it under.
    pub name: String,
    /// Type of the initializer's elements.
    pub initializer_type: ElementType,
    /// Shape of the initializer.
    ///
    /// Same representation as [`Input::dimensions`]: `None` is a symbolic
    /// ("dynamic") dimension, which the model did not fix.
    pub dimensions: Vec<Option<u32>>,
}

impl OverridableInitializer {
    /// Return an iterator over the shape elements of the initializer.
    ///
    /// The counterpart of [`Input::dimensions`](Input::dimensions) and
    /// [`Output::dimensions`](Output::dimensions), converting the stored `u32` to
    /// `usize` for the same reason.
    pub fn dimensions(&self) -> impl Iterator<Item = Option<usize>> + '_ {
        self.dimensions.iter().map(|d| d.map(|d2| d2 as usize))
    }
}

impl Input {
    /// Return an iterator over the shape elements of the input layer
    ///
    /// Note: The member [`Input::dimensions`](struct.Input.html#structfield.dimensions)
    /// stores `u32` (since ONNX uses `i64` but which cannot be negative) so the
    /// iterator converts to `usize`.
    pub fn dimensions(&self) -> impl Iterator<Item = Option<usize>> + '_ {
        self.dimensions.iter().map(|d| d.map(|d2| d2 as usize))
    }
}

impl Output {
    /// Return an iterator over the shape elements of the output layer
    ///
    /// Note: The member [`Output::dimensions`](struct.Output.html#structfield.dimensions)
    /// stores `u32` (since ONNX uses `i64` but which cannot be negative) so the
    /// iterator converts to `usize`.
    pub fn dimensions(&self) -> impl Iterator<Item = Option<usize>> + '_ {
        self.dimensions.iter().map(|d| d.map(|d2| d2 as usize))
    }
}

impl<'a> Drop for Session<'a> {
    #[tracing::instrument]
    fn drop(&mut self) {
        debug!("Dropping the session.");
        if self.session_ptr.is_null() {
            error!("Session pointer is null, not dropping.");
        } else {
            // `drop` cannot return an error; see `SessionBuilder::drop`.
            match api() {
                // SAFETY: `self.session_ptr` is the `OrtSession` this `Session`
                // owns -- established non-null at construction and re-checked by
                // the branch above. `Session` is not `Clone`, so exactly one
                // owner exists and `drop` runs once. Every `Value` produced by
                // `run` owns its own `OrtValue` and does not borrow the session,
                // so no output outlives this release. The field is nulled just
                // below, so a second look would take the other branch.
                Ok(api) => unsafe { api.ReleaseSession.unwrap()(self.session_ptr) },
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to release the session: {}",
                    e
                ),
            }
        }
        // FIXME: There is no C function to release the allocator?

        self.session_ptr = std::ptr::null_mut();
        self.allocator_ptr = std::ptr::null_mut();
    }
}

impl<'a> Session<'a> {
    /// Runs the model, feeding each named input its [`Value`].
    ///
    /// # `&self`, not `&mut self`
    ///
    /// `Run` does not mutate the session from Rust's point of view: it reads a
    /// graph that was fixed at load time and writes only into the output array
    /// this call owns. The previous `&mut self` was not describing that -- it was
    /// forbidding things.
    ///
    /// What it forbade is *shared borrowing*, not multithreading. An earlier
    /// draft of this note said `&mut self` prevented "sharing one session behind
    /// an `Arc`"; that was wrong, and wrong in a way worth recording. `Session`
    /// is deliberately `!Sync` (see the `unsafe impl Send` above), and
    /// `Arc<T>` is `Send`/`Sync` only when `T: Send + Sync` -- so
    /// `Arc<Session>` is neither, and cannot cross a thread however this method
    /// is spelled. `&self` buys nothing there.
    ///
    /// What it does buy is second borrows of the session *within* one thread,
    /// which `&mut self` made inexpressible. The clearest case is the example
    /// below: `session.run([(session.inputs[0].name.as_str(), &input)])` borrows
    /// `session` twice in a single expression, and under `&mut self` that is a
    /// borrow-check error rather than the obvious way to name an input. The same
    /// applies to holding a `&Session` in a struct, a closure or an `Rc` and
    /// inferring through it.
    ///
    /// The cross-thread shape that `&self` makes *reachable later* is
    /// `thread::scope` with a `&Session` retained by the scope and shared with
    /// the spawned threads. That still needs `Sync`, which this type does not
    /// claim, so it does not work today -- but it is now a question of adding an
    /// auto trait (backwards compatible) rather than of changing this
    /// signature (not).
    ///
    /// # Heterogeneous by construction
    ///
    /// The previous signature was `run<TIn, TOut>(Vec<Array<TIn, D>>) ->
    /// Vec<OrtOwnedTensor<TOut, _>>`: one element type for **every** input and
    /// one for every output. A text encoder -- `i64` token ids in, `f32`
    /// embeddings out -- was not merely awkward to express, it was
    /// *inexpressible*. Each [`Value`] carries its own element type, so a model
    /// mixing `i64` ids, `u8` masks and `f32` images is just three values.
    ///
    /// # Names
    ///
    /// Supplied names are matched against the ones the model declares, so a typo
    /// is [`OrtError::UnknownFeedName`] with the real names attached rather than
    /// a runtime complaint about a missing feed. Output names are **not** taken
    /// from the caller at all: they come from the session, which is the only
    /// authority on what the graph produces.
    ///
    /// # Overriding an initializer
    ///
    /// A name may come from either of the two families the model exposes:
    /// [`inputs`](Self::inputs), every one of which must be fed, and
    /// [`overridable_initializers`](Self::overridable_initializers), none of
    /// which has to be. Feeding one of the latter replaces the value the exporter
    /// baked into the file, for this run only; omitting it uses that value. Both
    /// go into the same `input_names` array in the C call -- ONNX Runtime accepts
    /// them together, and it is the model that decides which is which.
    ///
    /// ```no_run
    /// # use std::error::Error;
    /// # use onnxruntime::{environment::Environment, Value};
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// # let environment = Environment::builder().with_name("example").build()?;
    /// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
    /// let required = Value::from_vec(vec![1.0_f32], [1])?;
    ///
    /// // The model's own default for every overridable initializer:
    /// let plain = session.run([("required_input", &required)])?;
    ///
    /// // ...and the same run with one of them overridden:
    /// let tuned = Value::from_vec(vec![100.0_f32], [1])?;
    /// let overridden = session.run([
    ///     ("required_input", &required),
    ///     ("optional_input", &tuned),
    /// ])?;
    /// # let _ = (plain, overridden);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// * [`OrtError::UnknownFeedName`] -- a supplied name is neither an input nor
    ///   an overridable initializer of this model.
    /// * [`OrtError::DuplicateInput`] -- one input was supplied twice.
    /// * [`OrtError::DuplicateInitializerOverride`] -- one overridable
    ///   initializer was supplied twice.
    /// * [`OrtError::MissingInput`] -- a declared input was not supplied. The C
    ///   API requires one value per declared input
    ///   (`onnxruntime_c_api.h:1676`). An overridable initializer left unfed is
    ///   **not** this error: it is the ordinary case.
    /// * [`OrtError::InputShapeMismatch`] -- a value's shape disagrees with a
    ///   concrete (non-symbolic) dimension the model declares for that input.
    /// * [`OrtError::InitializerShapeMismatch`] -- the same, for an overridable
    ///   initializer.
    /// * [`OrtError::Run`] -- the runtime rejected or failed the inference.
    ///
    /// # See also
    ///
    /// * [`run_with_options`](Self::run_with_options) -- the same run, with a
    ///   [`RunOptions`] that another thread can use to cancel it.
    /// * [`run_into`](Self::run_into) -- the same run, writing into output
    ///   buffers the caller already owns instead of allocating one per call.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use std::error::Error;
    /// # use onnxruntime::{environment::Environment, ndarray::Array, Value};
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// # let environment = Environment::builder().with_name("example").build()?;
    /// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
    /// let array = Array::linspace(0.0_f32, 1.0, 100);
    /// let input = Value::from_array(array.view().into_dyn())?;
    ///
    /// let outputs = session.run([(session.inputs[0].name.as_str(), &input)])?;
    /// let first = outputs[0].try_view::<f32>()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn run<'i>(
        &'i self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
    ) -> Result<Outputs> {
        // SAFETY: null is what `run_inner` accepts as "no options", and the C
        // API documents it as "will use a default ::OrtRunOptions"
        // (`onnxruntime_c_api.h:1412`) -- which is precisely what this signature
        // means. There is no object to keep alive on this path.
        unsafe { self.run_inner(inputs, std::ptr::null(), no_preallocated_outputs()) }
    }

    /// Runs the model with explicit [`RunOptions`] -- the form that can be
    /// cancelled.
    ///
    /// Identical to [`run`](Self::run) in every other respect: same inputs, same
    /// validation, same outputs, same errors. `run` passes a null
    /// `run_options`, which the C API defines as "will use a default
    /// ::OrtRunOptions" (`onnxruntime_c_api.h:1412`); this passes a real one.
    ///
    /// # Cancelling
    ///
    /// `options` is borrowed, not moved, so the caller keeps it -- and keeps the
    /// [`TerminateHandle`](crate::TerminateHandle)s taken from it. A handle sent
    /// to another thread can terminate this call while it is running
    /// (`onnxruntime_c_api.h:1854`), which surfaces here as
    /// [`OrtError::Run`] carrying `Exiting due to terminate flag being set to
    /// true.`
    ///
    /// A terminated run leaves the options with the flag still set, so the
    /// *next* call would fail at once; [`RunOptions::unset_terminate`] is what
    /// clears it, and the C API documents that this is exactly what it is for
    /// (`onnxruntime_c_api.h:1864`).
    ///
    /// Note what this does **not** change: [`Session`] is still `Send` and not
    /// `Sync`. What crosses the thread boundary is the terminate capability, not
    /// the session and not the options.
    ///
    /// # Errors
    ///
    /// The same set as [`run`](Self::run). A cancelled inference is an
    /// [`OrtError::Run`] like any other runtime-reported failure; this crate
    /// does not give it a distinct variant, because distinguishing it would mean
    /// matching on ONNX Runtime's message text.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use std::error::Error;
    /// # use onnxruntime::{environment::Environment, ndarray::Array, RunOptions, Value};
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// # let environment = Environment::builder().with_name("example").build()?;
    /// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
    /// let array = Array::linspace(0.0_f32, 1.0, 100);
    /// let input = Value::from_array(array.view().into_dyn())?;
    ///
    /// let options = RunOptions::new()?;
    /// let outputs = session.run_with_options(
    ///     [(session.inputs[0].name.as_str(), &input)],
    ///     &options,
    /// )?;
    /// # let _ = outputs;
    /// # Ok(())
    /// # }
    /// ```
    pub fn run_with_options<'i>(
        &'i self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
        options: &RunOptions,
    ) -> Result<Outputs> {
        // SAFETY: `options.as_ptr()` is the live `OrtRunOptions` that
        // `RunOptions` owns. `options` is borrowed for the whole of this call,
        // so neither it nor the `Arc` behind it can be dropped before
        // `run_inner` returns, which is exactly the validity window `run_inner`
        // requires. A `TerminateHandle` may write the terminate flag through the
        // same object concurrently; that is the documented use of these options
        // (`onnxruntime_c_api.h:1854`) and is why `Run` takes them as `const*`
        // (`:1424`).
        unsafe { self.run_inner(inputs, options.as_ptr(), no_preallocated_outputs()) }
    }

    /// Runs the model **into buffers the caller already owns**, instead of
    /// letting ONNX Runtime allocate a fresh output tensor per run.
    ///
    /// This is the plain-`Run` form of output reuse. It needs no `IoBinding`:
    /// `Run`'s output array already accepts "an array of nullptr values, in this
    /// case ::OrtValue objects will be allocated and pointers to them will be
    /// set into the `outputs` array" (`onnxruntime_c_api.h:1418-1420`) -- and by
    /// the same token, an entry that is *not* null is a tensor the runtime
    /// writes into rather than one it allocates.
    ///
    /// Every model output the caller does **not** supply a buffer for is still
    /// allocated by the runtime and comes back in the returned [`Outputs`]. So
    /// the return value holds exactly the outputs this call allocated, in model
    /// order; the pre-allocated ones are already in the caller's own [`Value`]s,
    /// which is the entire point, and putting them in the result too would mean
    /// two owners for one `OrtValue`.
    ///
    /// # Exact shape, and where that is enforced
    ///
    /// **Output reuse is exact-shape.** A correctly shaped buffer is written
    /// into in place -- same allocation, no copy, no reallocation. Any other
    /// shape is *rejected*, never resized and never truncated; a shape with the
    /// same element count but a different layout (`[2, 13]` for a `[1, 26]`
    /// output) is rejected too, so the comparison is on the shape and not on the
    /// byte count.
    ///
    /// This cannot be a compile-time constraint, and it is worth saying why
    /// rather than leaving it as an omission: a model's output shape is data
    /// read out of the graph file at load time, not a type, and a *dynamic*
    /// dimension does not have an extent at all until the inputs of a particular
    /// run fix it. So the check is a runtime one, and it happens in two places:
    ///
    /// * **Here, before the run.** Rank, every concrete dimension, and the
    ///   element type are compared against what the model declares, and a
    ///   mismatch is [`OrtError::OutputShapeMismatch`] or
    ///   [`OrtError::OutputTypeMismatch`] naming the output and both shapes.
    ///   Nothing has executed at that point.
    /// * **Inside the runtime, during the run**, for a dimension the model
    ///   declares as dynamic. Only the run can know the extent it takes, so this
    ///   surfaces as [`OrtError::Run`] carrying ONNX Runtime's own message,
    ///   which names the node and both shapes ("... has shape {1,4,99} but the
    ///   computed output shape for this run is {1,5,99}").
    ///
    /// A failed run leaves the caller's buffers alone -- not released, not
    /// replaced, not nulled -- so a `Value` handed in here is still usable after
    /// an `Err`, holding whatever it held before.
    ///
    /// # Why `&mut Value`
    ///
    /// The runtime writes into the tensor's buffer. A `&Value` would let a view
    /// handed out by [`try_view`](Value::try_view) stay alive across the call,
    /// which is a read of memory being written; `&mut` is what makes the borrow
    /// checker refuse that. It is also what stops the same `Value` being fed as
    /// an input and supplied as an output of one call -- ONNX Runtime does
    /// accept that aliasing, but this crate does not expose it, and a
    /// conservative refusal is the right default for something the C API
    /// nowhere sanctions.
    ///
    /// # Only a buffer this crate allocated
    ///
    /// The buffer must belong to a [`Value`] built by
    /// [`from_vec`](Value::from_vec) or [`from_array`](Value::from_array); an
    /// earlier inference *output* is refused with
    /// [`OrtError::RuntimeOwnedOutputBuffer`].
    ///
    /// This is [`try_view_mut`](Value::try_view_mut)'s restriction, applied to
    /// the same question from the other side, and it is deliberately not relaxed
    /// here. Nothing in the C API says two `OrtValue`s never share one buffer --
    /// an operator registered with an alias (ORT's `Identity` is) can make an
    /// output tensor *be* its input's buffer -- so a runtime-allocated output
    /// handed back in as an output slot could have the next run write into an
    /// initializer, i.e. into the session's own weights. `try_view_mut` refuses
    /// to let *Rust* write there; this refuses to ask the *runtime* to. Neither
    /// is a claim that a particular output does alias.
    ///
    /// Nothing is lost by it: a buffer from `from_vec` serves the reuse case
    /// exactly, and relaxing the rule later would be a backwards-compatible
    /// change while adding it later would not.
    ///
    /// # Errors
    ///
    /// The same set as [`run`](Self::run), plus:
    ///
    /// * [`OrtError::UndeclaredOutput`] -- a buffer was supplied under a name
    ///   the model does not declare as an output.
    /// * [`OrtError::DuplicateOutput`] -- one output was given two buffers.
    /// * [`OrtError::OutputTypeMismatch`] -- a buffer's element type is not the
    ///   one the model declares for that output.
    /// * [`OrtError::OutputShapeMismatch`] -- a buffer's rank, or one of its
    ///   concrete dimensions, disagrees with the model.
    /// * [`OrtError::RuntimeOwnedOutputBuffer`] -- the buffer belongs to an
    ///   earlier inference output rather than to this crate.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use std::error::Error;
    /// # use onnxruntime::{environment::Environment, ndarray::Array, Value};
    /// # fn main() -> Result<(), Box<dyn Error>> {
    /// # let environment = Environment::builder().with_name("example").build()?;
    /// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
    /// let array = Array::linspace(0.0_f32, 1.0, 100);
    /// let input = Value::from_array(array.view().into_dyn())?;
    ///
    /// // Allocated once, outside the loop -- this is the buffer every step reuses.
    /// let mut scores = Value::from_vec(vec![0.0_f32; 26], [1, 26])?;
    ///
    /// let rest = session.run_into(
    ///     [(session.inputs[0].name.as_str(), &input)],
    ///     [(session.outputs[0].name.as_str(), &mut scores)],
    /// )?;
    /// // Every output was pre-allocated, so the runtime allocated nothing:
    /// assert!(rest.is_empty());
    ///
    /// // The result was written into `scores` itself.
    /// let view = scores.try_view::<f32>()?;
    /// # let _ = view;
    /// # Ok(())
    /// # }
    /// ```
    pub fn run_into<'i, 'o>(
        &self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
        outputs: impl IntoIterator<Item = (&'o str, &'o mut Value)>,
    ) -> Result<Outputs> {
        // SAFETY: null is what `run_inner` accepts as "no options", and the C
        // API documents it as "will use a default ::OrtRunOptions"
        // (`onnxruntime_c_api.h:1412`). There is no object to keep alive on this
        // path.
        unsafe { self.run_inner(inputs, std::ptr::null(), outputs) }
    }

    /// [`run_into`](Self::run_into) and
    /// [`run_with_options`](Self::run_with_options) at once: reusable output
    /// buffers **and** a run that can be cancelled.
    ///
    /// The decoding loop this crate exists to serve wants both -- a KV cache
    /// that is not reallocated per step, and a way to stop a generation that has
    /// run long enough -- and needing to pick one would make the combination
    /// inexpressible rather than merely unspelled. Everything both methods
    /// document applies unchanged; the three of them share one body.
    ///
    /// # Errors
    ///
    /// The union of [`run_into`](Self::run_into)'s and
    /// [`run_with_options`](Self::run_with_options)'.
    pub fn run_into_with_options<'i, 'o>(
        &self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
        outputs: impl IntoIterator<Item = (&'o str, &'o mut Value)>,
        options: &RunOptions,
    ) -> Result<Outputs> {
        // SAFETY: `options.as_ptr()` is the live `OrtRunOptions` that
        // `RunOptions` owns, and `options` is borrowed for the whole of this
        // call, so neither it nor the `Arc` behind it can be dropped before
        // `run_inner` returns -- exactly the validity window `run_inner`
        // requires. This is the same argument `run_with_options` makes, for the
        // same pointer.
        unsafe { self.run_inner(inputs, options.as_ptr(), outputs) }
    }

    /// Creates an [`IoBinding`] over this session: tensors bound once and reused
    /// across runs.
    ///
    /// [`run`](Self::run) and [`run_into`](Self::run_into) already cover the
    /// ordinary cases, output buffer reuse included, and an `IoBinding` is not a
    /// faster spelling of either. It exists for bindings that *persist* across
    /// runs, and for the one thing `run_into` structurally cannot express: a
    /// single tensor serving as both an input and an output of the same run --
    /// see [`IoBinding::bind_input_output`].
    ///
    /// # The borrow is not optional
    ///
    /// The returned binding borrows the session for its whole life, and that is
    /// what makes it sound: ONNX Runtime's `IOBinding` holds
    /// `const SessionState& session_state_` (`IOBinding.h:101`) -- a raw C++
    /// reference with no refcount and no ownership -- so a binding that outlived
    /// its session would be holding a dangling reference, and nothing in the C
    /// API prevents it. Here the borrow checker does.
    ///
    /// # Errors
    ///
    /// * [`OrtError::CreateRunOptions`] -- the default per-run options the
    ///   binding holds could not be created.
    /// * [`OrtError::CreateIoBinding`] -- the runtime rejected the binding.
    /// * [`OrtError::PointerShouldNotBeNull`] -- it reported success and handed
    ///   back null.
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
    /// binding.bind_input("input", Value::from_vec(vec![0.0_f32; 6], [1, 6])?)?;
    /// binding.bind_output_to_device("output")?;
    ///
    /// let outputs = binding.run()?;
    /// let scores = outputs.get("output")?.try_view::<f32>()?;
    /// # let _ = scores;
    /// # Ok(())
    /// # }
    /// ```
    pub fn io_binding(&self) -> Result<IoBinding<'_>> {
        // SAFETY: `self.session_ptr` is the live `OrtSession` this `Session`
        // owns; only `Drop` releases it, and the `&self` this method takes is
        // exactly the borrow the returned `IoBinding<'_>` carries -- so the
        // session cannot be dropped while the binding exists, which is
        // `IoBinding::new`'s stated precondition. `self.allocator_ptr` is the
        // process-wide default allocator (`GetAllocatorWithDefaultOptions`),
        // which outlives everything in this process and must not be freed.
        unsafe {
            IoBinding::new(
                self.session_ptr,
                self.allocator_ptr,
                self.inputs.iter().map(|i| i.name.clone()).collect(),
                // Not just the names: the binding checks a caller-supplied
                // output buffer against the model's declaration exactly as
                // `run_into` does, so it needs the element type and the
                // dimensions too.
                self.outputs
                    .iter()
                    .map(|o| DeclaredOutput {
                        name: o.name.clone(),
                        element_type: o.output_type,
                        dimensions: o.dimensions.clone(),
                    })
                    .collect(),
            )
        }
    }

    /// The body of [`run`](Self::run),
    /// [`run_with_options`](Self::run_with_options),
    /// [`run_into`](Self::run_into) and
    /// [`run_into_with_options`](Self::run_into_with_options).
    ///
    /// The four differ in two arguments and nothing else, so they share one
    /// implementation rather than each being a copy of the others that can
    /// drift.
    ///
    /// # Safety
    ///
    /// `run_options_ptr` must be either null -- the C API's "use a default
    /// ::OrtRunOptions" (`onnxruntime_c_api.h:1412`) -- or a pointer to a live
    /// `OrtRunOptions` that stays valid for the whole of this call.
    ///
    /// This is an `unsafe fn` rather than a private safe one for the same reason
    /// [`crate::char_p_to_string`] is: a safe function that hands a raw pointer
    /// to the C API states its precondition nowhere and enforces it with
    /// nothing. Marking it makes each of the four call sites say, individually,
    /// why the pointer it passes satisfies the contract.
    ///
    /// `outputs` needs no such clause. It is a safe argument: the pointers taken
    /// out of it are the caller's `&mut Value`s, whose validity the borrow
    /// checker establishes, and the slots they go into are tagged
    /// [`SlotOwner::Caller`] so nothing here releases them.
    unsafe fn run_inner<'i, 'o>(
        &self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
        run_options_ptr: *const sys::OrtRunOptions,
        outputs: impl IntoIterator<Item = (&'o str, &'o mut Value)>,
    ) -> Result<Outputs> {
        // Resolved before anything else in this frame, so that a load failure
        // cannot become an early return sitting in the middle of the C calls
        // below.
        let api = api()?;

        let supplied: Vec<(&str, &Value)> = inputs.into_iter().collect();
        self.validate_inputs(&supplied)?;

        // Held for the whole of this call, on purpose. Each `&mut Value` in here
        // is what makes the exclusive borrow of a pre-allocated output *real*:
        // ONNX Runtime writes into that tensor's buffer during `Run`, and this
        // `Vec` is what stops any other Rust path -- a live `try_view`, a
        // `try_view_mut`, a second `run_into` -- from being alive at the same
        // time. `drop(preallocated)` after the output loop below keeps the
        // borrow alive past the `Run` call, rather than letting NLL end it at
        // its last syntactic use.
        let preallocated: Vec<(&str, &mut Value)> = outputs.into_iter().collect();
        let lent = self.validate_preallocated_outputs(&preallocated)?;

        // OWNED, not `into_raw`d. `CString::as_ptr` borrows, so the pointers
        // handed to `Run` stay valid exactly as long as this `Vec` -- and this
        // `Vec` is reclaimed on EVERY path out of this function, the `?` on the
        // failed inference below included. The previous implementation called
        // `into_raw()` here and reclaimed the pointers with `CString::from_raw`
        // only after a successful `Run`, so every failed inference leaked one
        // allocation per input name.
        let input_names: Vec<CString> = supplied
            .iter()
            .map(|(name, _)| CString::new(*name).map_err(OrtError::from))
            .collect::<Result<Vec<CString>>>()?;
        let input_name_ptrs: Vec<*const c_char> = input_names.iter().map(|n| n.as_ptr()).collect();
        let input_values: Vec<*const sys::OrtValue> = supplied
            .iter()
            .map(|(_, value)| value.as_ptr() as *const sys::OrtValue)
            .collect();

        // The model's own output names, in the model's own order.
        let output_names: Vec<CString> = self
            .outputs
            .iter()
            .map(|output| CString::new(output.name.as_str()).map_err(OrtError::from))
            .collect::<Result<Vec<CString>>>()?;
        let output_name_ptrs: Vec<*const c_char> =
            output_names.iter().map(|n| n.as_ptr()).collect();

        let mut slots = OutputSlots::new(self.outputs.len());
        for (index, value_ptr) in lent {
            slots.lend(index, value_ptr);
        }

        // SAFETY: `self.session_ptr` is the live `OrtSession` this `Session`
        // owns; only `Drop` releases it and `self` is borrowed for this call.
        // `run_options_ptr` is null or a live `OrtRunOptions` valid for this
        // whole call, which is this function's own contract; `Run` declares it
        // `_In_opt_ const OrtRunOptions*` (onnxruntime_c_api.h:1424) and
        // documents null as "will use a default ::OrtRunOptions" (:1412), so
        // both forms are the documented ones. The two name arrays and the value
        // array are alive for the whole call -- they are locals of this frame
        // that no `?` between here and the return can drop early -- and each
        // `len` is exactly the array it describes.
        // `slots.as_mut_ptr()` points at `self.outputs.len()` writable slots,
        // matching `output_name_ptrs.len()`. A slot the caller did not
        // pre-allocate is null, which the C API documents as the "allocate them
        // for me" form (onnxruntime_c_api.h:1418-1420); a pre-allocated one
        // holds an `OrtValue` owned by a `Value` that `preallocated` borrows
        // mutably for this whole call, so it cannot be released or moved while
        // the runtime is writing into it.
        let status = unsafe {
            api.Run.unwrap()(
                self.session_ptr,
                run_options_ptr,
                input_name_ptrs.as_ptr(),
                input_values.as_ptr(),
                input_values.len(),
                output_name_ptrs.as_ptr(),
                output_name_ptrs.len(),
                slots.as_mut_ptr(),
            )
        };
        // SAFETY: `status` is the value `Run` just returned, so it is null or an
        // `OrtStatus` this process owns and has not released, and it is not used
        // again after ownership transfers here.
        //
        // The `?` here is the failed-inference path. `slots` releases whatever
        // the runtime managed to allocate into a slot **it** owns before
        // failing, and leaves every slot the caller lent alone -- which is what
        // makes this path safe with pre-allocated outputs rather than a double
        // free. `input_names` / `output_names` are reclaimed by their own `Drop`,
        // and `preallocated` keeps the caller's buffers borrowed until the end of
        // this frame on the error path as much as on the success one.
        unsafe { status_to_result(status) }.map_err(OrtError::Run)?;

        let mut names: Vec<String> = Vec::with_capacity(self.outputs.len());
        let mut values: Vec<Value> = Vec::with_capacity(self.outputs.len());
        for i in 0..self.outputs.len() {
            // A slot the caller pre-allocated is skipped, and skipped for the
            // same reason `OutputSlots::drop` does not release it: the caller's
            // `Value` already owns that `OrtValue`, and building a second
            // `Value` over it here would be the same double free by a different
            // route. The result the caller wants is in their own buffer.
            if let SlotOwner::Caller(_) = slots.owner(i) {
                continue;
            }
            // Taking the slot leaves null behind, so ownership is in exactly one
            // place at every instant: either the slot (released by
            // `OutputSlots::drop`) or the `Value` (released by `Value::drop`).
            let ptr = NonNull::new(slots.take(i)).ok_or_else(|| {
                OrtError::PointerShouldNotBeNull(format!("Run output {}", self.outputs[i].name))
            })?;
            // SAFETY: `ptr` is a non-null `OrtValue` that `Run` reported success
            // for and allocated into slot `i` -- allocated, not lent, because
            // the branch above already excluded every borrowed slot.
            // `slots.take` removed it from the slot, so nothing else releases
            // it; ownership moves into the `Value`, whose `Drop` releases it
            // exactly once. If the `?` above fires on a later slot, the `Value`s
            // already built here are dropped with `values`, and the slots not
            // yet taken are dropped with `slots`.
            values.push(unsafe { Value::from_run_output(ptr) });
            names.push(self.outputs[i].name.clone());
        }

        // The caller's output buffers stay exclusively borrowed until here --
        // past the `Run` that wrote into them and past every slot read above --
        // rather than until whichever earlier line NLL would otherwise pick.
        drop(preallocated);

        Ok(Outputs::new(names, values))
    }

    /// Checks the supplied inputs against the model's declared inputs.
    ///
    /// This is the by-name successor to the old positional `validate_input_shapes`,
    /// and it keeps all three of that function's checks -- every declared input
    /// is fed, ranks agree, and concrete dimensions agree -- while gaining the
    /// one the positional version could not make: that a value is fed to the
    /// input the caller *meant*, not to whichever one happened to sit at the
    /// same index.
    ///
    /// A `None` dimension is symbolic ("dynamic") and matches any extent; only
    /// the model can decide whether a particular extent works, and it does,
    /// inside `Run`.
    ///
    /// # Two families of feedable name, and only one of them is required
    ///
    /// A supplied name is looked up in the declared inputs first and in
    /// [`overridable_initializers`](Session::overridable_initializers) second.
    /// Both are legal in `Run`'s `input_names` array -- the restriction to the
    /// first family was this crate's alone (`docs/BACKLOG.md` BL-018) -- but they
    /// are not symmetrical, and this function is where the asymmetry lives:
    ///
    /// * every declared **input** must be fed, and the sweep at the end of this
    ///   function is what enforces it;
    /// * an **overridable initializer** may be fed or not. The model already
    ///   holds a value for it, so there is no equivalent sweep and its absence is
    ///   deliberate rather than an oversight.
    ///
    /// Everything else is applied identically to both: a name may be supplied at
    /// most once, and a supplied shape must agree with every concrete dimension
    /// the model declares. The errors differ only in *naming which list* the name
    /// came from, which is the whole reason
    /// [`OrtError::InitializerShapeMismatch`] exists next to
    /// [`OrtError::InputShapeMismatch`].
    fn validate_inputs(&self, supplied: &[(&str, &Value)]) -> Result<()> {
        let mut fed = vec![false; self.inputs.len()];
        let mut overridden = vec![false; self.overridable_initializers.len()];

        for (name, value) in supplied {
            // A declared input. Checked first because it is the required family:
            // a name in both lists cannot happen (ONNX Runtime partitions them),
            // but if a future runtime allowed it, treating it as the input -- the
            // one `Run` demands a value for -- is the safe reading.
            if let Some(index) = self.inputs.iter().position(|input| input.name == *name) {
                if fed[index] {
                    return Err(OrtError::DuplicateInput {
                        name: (*name).to_owned(),
                    });
                }
                fed[index] = true;

                let declared = &self.inputs[index].dimensions;
                let actual = value.shape()?;
                if !shape_matches_declaration(&actual, declared) {
                    error!(
                        "Input {:?}: shape {:?} does not match the model's {:?}",
                        name, actual, declared
                    );
                    return Err(OrtError::InputShapeMismatch {
                        name: (*name).to_owned(),
                        actual,
                        expected: declared.clone(),
                    });
                }
                continue;
            }

            // An overridable initializer -- an optional input the exporter baked
            // a default into.
            let index = self
                .overridable_initializers
                .iter()
                .position(|initializer| initializer.name == *name)
                .ok_or_else(|| OrtError::UnknownFeedName {
                    name: (*name).to_owned(),
                    inputs: self.inputs.iter().map(|i| i.name.clone()).collect(),
                    overridable_initializers: self
                        .overridable_initializers
                        .iter()
                        .map(|i| i.name.clone())
                        .collect(),
                })?;

            if overridden[index] {
                return Err(OrtError::DuplicateInitializerOverride {
                    name: (*name).to_owned(),
                });
            }
            overridden[index] = true;

            let declared = &self.overridable_initializers[index].dimensions;
            let actual = value.shape()?;
            if !shape_matches_declaration(&actual, declared) {
                error!(
                    "Overridable initializer {:?}: shape {:?} does not match the model's {:?}",
                    name, actual, declared
                );
                return Err(OrtError::InitializerShapeMismatch {
                    name: (*name).to_owned(),
                    actual,
                    expected: declared.clone(),
                });
            }
        }

        // No matching sweep over `overridden`: an overridable initializer that
        // went unfed is the model using its own baked-in value, which is the
        // entire point of the family.
        match fed.iter().position(|f| !f) {
            Some(missing) => Err(OrtError::MissingInput {
                name: self.inputs[missing].name.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Checks the caller's pre-allocated output buffers against the model's
    /// declared outputs, and resolves each to the slot index it belongs in.
    ///
    /// The mirror of [`validate_inputs`](Self::validate_inputs), with one
    /// structural difference: an *input* must be supplied for every declaration,
    /// while an output buffer is optional per output -- so there is no
    /// "missing output" check, only "not one of ours", "supplied twice", and
    /// "does not fit".
    ///
    /// The checks are worth doing here rather than leaving to the runtime for
    /// the reason every early check in this file is: the runtime's rejection is
    /// correct but arrives with a message about a node, and for an output whose
    /// declared dimensions are all concrete it arrives *before execution* with a
    /// different message than for a dynamic one. Naming the buffer, the shape it
    /// has and the shape the model declares is a better answer than either.
    ///
    /// What it cannot check is a **dynamic** dimension. The model declares
    /// `None` there and the extent is decided by the inputs of the run that has
    /// not started; those are left to the runtime, which reports them as
    /// [`OrtError::Run`].
    ///
    /// The per-buffer half -- element type, rank, concrete dimensions, buffer
    /// ownership -- lives in [`check_preallocated_output`], which
    /// [`IoBinding::bind_output`](crate::io_binding::IoBinding::bind_output)
    /// also calls. What stays here is what only a *run* has: resolving the name
    /// to a slot index, and refusing the same output twice.
    ///
    /// Returns `(slot index, OrtValue)` pairs. The pointers are borrowed, not
    /// transferred: each belongs to a [`Value`] the caller holds and `supplied`
    /// keeps mutably borrowed for the whole run.
    fn validate_preallocated_outputs(
        &self,
        supplied: &[(&str, &mut Value)],
    ) -> Result<Vec<(usize, *mut sys::OrtValue)>> {
        let mut lent: Vec<(usize, *mut sys::OrtValue)> = Vec::with_capacity(supplied.len());
        let mut given = vec![false; self.outputs.len()];

        for (name, value) in supplied {
            let index = self
                .outputs
                .iter()
                .position(|output| output.name == *name)
                .ok_or_else(|| OrtError::UndeclaredOutput {
                    name: (*name).to_owned(),
                    available: self.outputs.iter().map(|o| o.name.clone()).collect(),
                })?;

            if given[index] {
                return Err(OrtError::DuplicateOutput {
                    name: (*name).to_owned(),
                });
            }
            given[index] = true;

            let declared = &self.outputs[index];
            check_preallocated_output(name, declared.output_type, &declared.dimensions, value)?;

            lent.push((index, value.as_ptr()));
        }

        Ok(lent)
    }
}

/// Every rule a caller-supplied output buffer must satisfy, in one place.
///
/// **Two entry points accept such a buffer** -- [`Session::run_into`] and
/// [`IoBinding::bind_output`](crate::io_binding::IoBinding::bind_output) (with
/// [`bind_input_output`](crate::io_binding::IoBinding::bind_input_output)) --
/// and they used to disagree about how much they checked: `run_into` validated
/// element type, rank and every concrete dimension up front, while the binding
/// path ran only the ownership check and let the runtime reject the shape
/// mid-run. The same user error therefore got two different diagnoses depending
/// on which door it came through. One function, called from both, is what stops
/// that recurring.
///
/// # Why bind time is as good a moment as run time
///
/// Everything checked here is read out of the model's *declaration*, which is
/// fixed when the graph file is loaded and cannot move afterwards -- so
/// performing the check when a tensor is bound is not weaker than performing it
/// when a run starts. What is **not** checked, on either path, is a dynamic
/// dimension: the model declares `None` there and the extent is decided by the
/// inputs of a run that has not happened. Those stay the runtime's to reject,
/// as [`OrtError::Run`] from `run_into` and as
/// [`OrtError::RunWithBinding`] from a binding.
///
/// # Order
///
/// Type, then shape, then ownership -- and the order is deliberate at both ends.
/// Type first because a buffer of the wrong type is wrong whatever its shape.
/// Ownership last for the same reason `try_view_mut` puts the identical rule
/// last: it is the one check about *who owns the bytes* rather than about
/// whether the buffer fits, so putting it first would report "the runtime
/// allocated this" for a buffer whose shape or type was the wronger thing.
pub(crate) fn check_preallocated_output(
    name: &str,
    declared_type: ElementType,
    declared_dimensions: &[Option<u32>],
    value: &Value,
) -> Result<()> {
    let actual_type = value.element_type()?;
    if actual_type != declared_type {
        error!(
            "Output {:?}: buffer holds {:?}, the model declares {:?}",
            name, actual_type, declared_type
        );
        return Err(OrtError::OutputTypeMismatch {
            name: name.to_owned(),
            actual: actual_type,
            expected: declared_type,
        });
    }

    let actual = value.shape()?;
    let compatible = actual.len() == declared_dimensions.len()
        && actual
            .iter()
            .zip(declared_dimensions.iter())
            .all(|(actual, declared)| match declared {
                None => true,
                Some(expected) => *actual >= 0 && *actual as u64 == u64::from(*expected),
            });
    if !compatible {
        error!(
            "Output {:?}: buffer shape {:?} does not match the model's {:?}",
            name, actual, declared_dimensions
        );
        return Err(OrtError::OutputShapeMismatch {
            name: name.to_owned(),
            actual,
            expected: declared_dimensions.to_vec(),
        });
    }

    if !value.owns_its_buffer() {
        return Err(OrtError::RuntimeOwnedOutputBuffer {
            name: name.to_owned(),
        });
    }

    Ok(())
}

/// Whether a tensor's actual shape satisfies a declaration the model made.
///
/// Ranks must be equal, every **concrete** declared dimension must equal the
/// actual extent, and a `None` -- a symbolic ("dynamic") dimension -- matches
/// anything, because only the model can decide whether a particular extent works
/// and it does that inside `Run`.
///
/// Extracted from `validate_inputs` when overridable initializers gained the
/// same check: it was one expression applied to declared inputs, and the second
/// caller would otherwise have been a transcription of it. Two copies of a
/// comparison that has to treat `None` and a negative extent exactly alike is
/// two places for them to drift.
///
/// The `*actual >= 0` guard is not redundant with the cast below it: `actual`
/// comes from the C API as `i64` and a symbolic dimension is reported negative,
/// so without it a `-1` would become a very large `u64` and could not be
/// compared meaningfully against a declared extent.
fn shape_matches_declaration(actual: &[i64], declared: &[Option<u32>]) -> bool {
    actual.len() == declared.len()
        && actual
            .iter()
            .zip(declared.iter())
            .all(|(actual, declared)| match declared {
                None => true,
                Some(expected) => *actual >= 0 && *actual as u64 == u64::from(*expected),
            })
}

/// The "no pre-allocated outputs" argument for `Session::run_inner`.
///
/// Written once, here, rather than spelled at each call site: an empty array
/// literal cannot tell inference what its item type is, and the two callers that
/// need one would otherwise each carry a turbofish that could drift from the
/// other.
fn no_preallocated_outputs<'o>() -> impl Iterator<Item = (&'o str, &'o mut Value)> {
    std::iter::empty()
}

/// Who owns the `OrtValue` a slot holds, and therefore who releases it.
///
/// `Run` accepts both forms in the same array -- "an array of nullptr values, in
/// this case ::OrtValue objects will be allocated and pointers to them will be
/// set into the `outputs` array" (`onnxruntime_c_api.h:1418-1420`) -- so the
/// array cannot say, by itself, which of the two a non-null entry is. This
/// records it per slot, because the answer decides whether releasing the entry
/// is correct or a double free.
#[derive(Clone, Copy, Debug)]
enum SlotOwner {
    /// The slot was handed to `Run` as null, so whatever is there afterwards was
    /// allocated by the runtime *for this guard*. [`OutputSlots`] releases it,
    /// unless [`OutputSlots::take`] has moved it into a [`Value`] first.
    Run,
    /// The slot was pre-filled with an `OrtValue` that a caller-held [`Value`]
    /// owns. This guard only *lends* it to `Run` for the duration of one call
    /// and must never release it: the caller's `Value::drop` is the single
    /// release, and a second one here would be a double free.
    ///
    /// Carries the pointer that was lent, so [`Drop`] can tell a slot that is
    /// still the caller's from one the runtime replaced.
    Caller(*mut sys::OrtValue),
}

/// The `OrtValue` slots `Run` writes its outputs into.
///
/// Nothing in the C API says a *failing* `Run` leaves that array untouched, and
/// the parameter is annotated `_Inout_updates_all_` (`:1428`) -- so whatever the
/// runtime allocated has to be released even when the call reports failure.
///
/// [`Drop`] releases every slot **this guard owns** and still holds a pointer
/// for, which covers the `?` on `Run`'s own status, the `?` on a null slot, and
/// unwinding. A slot handed to a [`Value`] is nulled first, so exactly one owner
/// exists at every instant.
///
/// # Why the ownership tag exists
///
/// Before it did, `Drop` released *every* non-null slot. That was correct only
/// because every slot was always null on entry, which the constructor
/// hard-coded. A caller-owned pre-allocated output makes the same loop release
/// an `OrtValue` this crate does not own, on top of the release the caller's own
/// [`Value`] performs -- a double free, and one caused by this crate rather than
/// by the runtime: ONNX Runtime 1.28.0 leaves a caller-supplied slot completely
/// alone across four measured failure classes (pre-execution rejection,
/// mid-execution kernel error, output-shape rejection, and termination), with
/// zero `Free` calls through a caller-supplied `OrtAllocator`.
struct OutputSlots {
    /// The array `Run` is handed. Exactly `owners.len()` entries.
    slots: Vec<*mut sys::OrtValue>,
    /// Parallel to `slots`: who owns entry `i`.
    owners: Vec<SlotOwner>,
}

impl OutputSlots {
    /// `count` slots, all null, all owned by this guard -- the plain
    /// "allocate them for me" form.
    fn new(count: usize) -> Self {
        OutputSlots {
            slots: vec![std::ptr::null_mut(); count],
            owners: vec![SlotOwner::Run; count],
        }
    }

    /// Pre-fills slot `index` with an `OrtValue` the **caller** owns.
    ///
    /// Safe, and completely so: this only stores a pointer, and the tag it
    /// stores alongside is precisely what stops [`Drop`] from ever dereferencing
    /// or releasing it. What the caller must guarantee is not a safety
    /// precondition of this function but of the `Run` call that follows -- that
    /// `value` stays alive for it -- and that is discharged by `run_inner`
    /// holding the `&mut Value` it came from for the whole call.
    fn lend(&mut self, index: usize, value: *mut sys::OrtValue) {
        self.slots[index] = value;
        self.owners[index] = SlotOwner::Caller(value);
    }

    fn as_mut_ptr(&mut self) -> *mut *mut sys::OrtValue {
        self.slots.as_mut_ptr()
    }

    /// Whether slot `index` belongs to this guard or to the caller.
    fn owner(&self, index: usize) -> SlotOwner {
        self.owners[index]
    }

    /// Removes slot `index`, leaving null behind so [`Drop`] will not release it
    /// a second time.
    ///
    /// Only meaningful for a [`SlotOwner::Run`] slot: a borrowed one is not this
    /// guard's to hand on, and taking it would move a second owner into a
    /// [`Value`]. Callers filter on [`owner`](Self::owner) first; the
    /// `debug_assert` is there so a future one that forgets says so loudly in
    /// the test suite rather than double-freeing in release.
    fn take(&mut self, index: usize) -> *mut sys::OrtValue {
        debug_assert!(
            matches!(self.owners[index], SlotOwner::Run),
            "output slot {index} is the caller's; taking it would create a second owner"
        );
        std::mem::replace(&mut self.slots[index], std::ptr::null_mut())
    }
}

impl Drop for OutputSlots {
    fn drop(&mut self) {
        // `drop` cannot return an error. Reaching here means a `Session` exists,
        // so the library already loaded; if the vtable is somehow unreachable
        // there is nothing to release through, and reporting beats panicking in
        // a destructor.
        //
        // Resolved before the loop rather than wrapping it, so that a borrowed
        // slot's invariant is still checked when there is nothing to release
        // through.
        let release = match api() {
            Ok(api) => api.ReleaseValue,
            Err(e) => {
                error!(
                    "Cannot reach the ONNX Runtime API to release the run outputs: {}",
                    e
                );
                None
            }
        };

        for (slot, owner) in self.slots.iter_mut().zip(self.owners.iter()) {
            match *owner {
                SlotOwner::Caller(lent) => {
                    // Not released, on purpose: the caller's `Value` owns this
                    // `OrtValue` and releases it exactly once.
                    //
                    // The comparison is not decoration. If ONNX Runtime ever
                    // *replaced* a caller's slot, the replacement would be an
                    // `OrtValue` nobody releases -- a leak. Leaking is the
                    // deliberate choice over the alternative, because releasing
                    // it would mean guessing whether the runtime had already
                    // released the caller's original, and guessing wrong there
                    // is the double free this type exists to prevent. It is
                    // reported rather than swallowed.
                    if *slot != lent {
                        error!(
                            "ONNX Runtime replaced a borrowed output slot ({:?} -> {:?}); \
                             the replacement is leaked rather than released, because releasing \
                             it could double-free the caller's value",
                            lent, *slot
                        );
                    }
                    *slot = std::ptr::null_mut();
                }
                SlotOwner::Run => {
                    // Written as nested `if`s rather than a let-chain: let-chains
                    // need Rust 1.88 and this workspace's declared MSRV is 1.85
                    // (`Cargo.toml:20`).
                    if let Some(release) = release {
                        if slot.is_null() {
                            continue;
                        }
                        // SAFETY: this slot was handed to `Run` as null, so a
                        // non-null value in it is an `OrtValue` the runtime
                        // allocated for this guard and nothing else owns -- a
                        // slot taken by `take` was nulled, and this loop nulls
                        // each slot as it releases it, so no pointer is released
                        // twice. A slot the caller lent takes the other arm and
                        // is never reached here.
                        unsafe { release(*slot) };
                        *slot = std::ptr::null_mut();
                    }
                }
            }
        }
    }
}

/// Reads a tensor's shape out of an `OrtTensorTypeAndShapeInfo`.
///
/// A rank-0 tensor (a scalar) yields an empty `Vec`, which is the correct answer
/// and not an error -- see the comment on the `num_dims == 0` branch below.
///
/// # Safety
///
/// `tensor_info_ptr` must be a live `OrtTensorTypeAndShapeInfo` that this
/// process owns and has not released, and it must stay alive for the duration
/// of this call. It is only read from.
unsafe fn get_tensor_dimensions(
    tensor_info_ptr: *const sys::OrtTensorTypeAndShapeInfo,
) -> Result<Vec<i64>> {
    let api = api()?;
    let mut num_dims = 0;
    // SAFETY: `tensor_info_ptr` is a live `OrtTensorTypeAndShapeInfo`, as this
    // function's own contract requires of its caller, and `GetDimensionsCount`
    // only reads it. `num_dims` is a local this frame owns, so the out-pointer
    // is valid and uniquely borrowed for the call.
    let status = unsafe { api.GetDimensionsCount.unwrap()(tensor_info_ptr, &mut num_dims) };
    // SAFETY: `status` is the value `GetDimensionsCount` just returned, so it is
    // null or an `OrtStatus` this process owns and has not released, and it is not
    // used again after ownership transfers here.
    unsafe { status_to_result(status) }.map_err(OrtError::GetDimensionsCount)?;

    // A rank-0 tensor (a scalar) is legal ONNX and has no dimensions at all.
    //
    // This used to be `(num_dims != 0).then(|| ()).ok_or(InvalidDimensions)?`,
    // which failed **the whole session** at `with_model_from_file` for any model
    // declaring a scalar input or output -- while `TensorTypeAndShape::dimensions`
    // (value.rs) had always handled `num_dims == 0` deliberately and has a
    // passing test for it. The two halves of the crate disagreed about the same
    // ONNX concept; this is the half that was wrong, so it was corrected rather
    // than documented.
    //
    // `GetDimensions` is simply not called for rank 0, so the empty `Vec`'s
    // dangling pointer never reaches C -- the same shape as value.rs's version.
    let mut node_dims: Vec<i64> = vec![0; num_dims];
    if num_dims != 0 {
        // SAFETY: `tensor_info_ptr` is live, per this function's contract.
        // `GetDimensions` writes `dim_values_length` `i64`s into `dim_values`
        // (onnxruntime_c_api.h, `GetDimensions(info, dim_values, dim_values_length)`),
        // and the two arguments here describe one and the same allocation: the
        // `vec![0; num_dims]` immediately above has exactly `num_dims` elements, and
        // `num_dims` is the length passed. That is what the removed `FIXME: UB?` was
        // asking about -- the write is in bounds because the count handed to C is
        // the count that was allocated, not an independently derived number.
        let status = unsafe {
            api.GetDimensions.unwrap()(tensor_info_ptr, node_dims.as_mut_ptr(), num_dims)
        };
        // SAFETY: `status` is the value `GetDimensions` just returned, so it is null or
        // an `OrtStatus` this process owns and has not released, and it is not used
        // again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetDimensions)?;
    }
    Ok(node_dims)
}

/// This module contains dangerous functions working on raw pointers.
/// Those functions are only to be used from inside the
/// `SessionBuilder::with_model_from_file()` method.
mod dangerous {
    use super::*;

    /// A NUL-terminated string produced by an ONNX Runtime allocator.
    ///
    /// `SessionGetInputName`'s out-parameter is documented as
    ///
    /// > Set to a null terminated UTF-8 encoded string allocated using
    /// > `allocator`. **Must be freed using `allocator`.**
    /// >
    /// > -- `onnxruntime_c_api.h:1746` (`SessionGetOutputName` repeats it at
    /// > `:1758`)
    ///
    /// The crate had **zero** `AllocatorFree` call sites. Every input and output
    /// name of every session it opened was copied into a Rust `String` and the
    /// allocator's buffer then dropped on the floor -- once per input and once
    /// per output, on every successful session creation.
    ///
    /// This guard owns the buffer from the instant the C call returns, so the
    /// `?` on the string conversion frees it too.
    struct AllocatedName {
        ptr: NonNull<c_char>,
        /// The allocator that produced `ptr`. The same one must free it -- the
        /// contract names `allocator`, not "an allocator".
        allocator: *mut sys::OrtAllocator,
    }

    impl AllocatedName {
        /// Takes ownership of a name an ORT allocator produced.
        ///
        /// `None` for a null pointer, which is a contract violation by the
        /// runtime rather than something to free.
        ///
        /// # Safety
        ///
        /// `ptr` must be null, or a NUL-terminated string that `allocator` just
        /// produced and that nothing has freed. Ownership transfers to the
        /// returned guard: the caller must not free `ptr`, must not pass it here
        /// twice, and must not use it after the guard drops.
        unsafe fn from_raw(ptr: *mut c_char, allocator: *mut sys::OrtAllocator) -> Option<Self> {
            NonNull::new(ptr).map(|ptr| AllocatedName { ptr, allocator })
        }

        /// Copies the name into an owned Rust `String`.
        ///
        /// The copy is the point: the allocator's buffer is freed when this
        /// guard drops, so nothing may keep pointing at it.
        fn to_rust_string(&self) -> Result<String> {
            // SAFETY: `self.ptr` is the NUL-terminated name the ORT allocator
            // produced, as `AllocatedName::from_raw`'s contract promised, and it
            // is `NonNull`. This guard owns it, so it is unfreed for as long as
            // `&self` is borrowed -- only `Drop` frees it, and that cannot run
            // during this borrow.
            unsafe { char_p_to_string(self.ptr.as_ptr() as *const i8) }
        }
    }

    impl Drop for AllocatedName {
        fn drop(&mut self) {
            // `drop` cannot return an error. A name can only exist if a session
            // does, so the library already loaded; if the vtable is somehow
            // unreachable there is nothing to free through, and reporting beats
            // panicking in a destructor.
            match api() {
                Ok(api) => {
                    if let Some(free) = api.AllocatorFree {
                        // SAFETY: `self.ptr` is the buffer `self.allocator`
                        // produced, as `from_raw`'s contract promised. This type
                        // is not `Clone`, nothing else frees it, and `drop` runs
                        // exactly once -- so this frees it exactly once, and
                        // nothing reads it afterwards (`to_rust_string` copies).
                        let status =
                            unsafe { free(self.allocator, self.ptr.as_ptr() as *mut c_void) };
                        // SAFETY: `status` is the value `AllocatorFree` just
                        // returned, so it is null or an `OrtStatus` this process
                        // owns and has not released, and it is not used again
                        // after ownership transfers here.
                        if let Err(e) = unsafe { status_to_result(status) } {
                            error!("Failed to free an allocator-allocated name: {}", e);
                        }
                    }
                }
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to free an allocated name: {}",
                    e
                ),
            }
        }
    }

    /// An owned, non-null `OrtTypeInfo`.
    ///
    /// `SessionGetInputTypeInfo`'s out-parameter "Must be freed with
    /// OrtApi::ReleaseTypeInfo" (`onnxruntime_c_api.h:1715`). Reading the element
    /// type and the dimensions out of it takes several more fallible calls, and
    /// the release used to sit *after* all of them -- so seven `?` in
    /// [`extract_io`] each skipped it. [`Drop`] releases it on all of those
    /// paths, unwinding included.
    struct TypeInfo(NonNull<sys::OrtTypeInfo>);

    impl TypeInfo {
        /// # Safety
        ///
        /// `ptr` must be null, or an `OrtTypeInfo` this process owns and has not
        /// released. Ownership transfers to the returned guard.
        unsafe fn from_raw(ptr: *mut sys::OrtTypeInfo) -> Option<Self> {
            NonNull::new(ptr).map(TypeInfo)
        }

        fn as_ptr(&self) -> *mut sys::OrtTypeInfo {
            self.0.as_ptr()
        }
    }

    impl Drop for TypeInfo {
        fn drop(&mut self) {
            match api() {
                Ok(api) => {
                    if let Some(release) = api.ReleaseTypeInfo {
                        // SAFETY: `self.0` is the `OrtTypeInfo` this guard took
                        // ownership of. It is not `Clone`, nothing else releases
                        // it, and `drop` runs exactly once.
                        unsafe { release(self.0.as_ptr()) };
                    }
                }
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to release the type info: {}",
                    e
                ),
            }
        }
    }

    pub(super) fn extract_inputs_count(session_ptr: *mut sys::OrtSession) -> Result<usize> {
        let f = api()?.SessionGetInputCount.unwrap();
        extract_io_count(f, session_ptr)
    }

    pub(super) fn extract_outputs_count(session_ptr: *mut sys::OrtSession) -> Result<usize> {
        let f = api()?.SessionGetOutputCount.unwrap();
        extract_io_count(f, session_ptr)
    }

    /// How many initializers this model lets a caller override at run time.
    ///
    /// Deliberately **not** routed through [`extract_io_count`], and the reason
    /// is the one line that function has which this one must not: it rejects a
    /// count of zero as `"No nodes in model"`. That is a defensible reading for
    /// inputs and outputs -- a graph with neither is not a model -- and it is
    /// simply wrong here. Most models expose no overridable initializer at all,
    /// so zero is the ordinary answer, and sharing the helper would have made
    /// every such model fail to load.
    pub(super) fn extract_overridable_initializers_count(
        session_ptr: *mut sys::OrtSession,
    ) -> Result<usize> {
        let f = api()?.SessionGetOverridableInitializerCount.unwrap();

        let mut count: usize = 0;
        // SAFETY: `f` is the `SessionGetOverridableInitializerCount` slot read out
        // of the loaded runtime's vtable, so its signature is the one this call
        // site spells (`onnxruntime_c_api.h:1709`). `session_ptr` is the live
        // `OrtSession` being constructed -- `with_model_from_*` established it
        // non-null and nothing has released it, because the owning `Session` does
        // not exist yet. `count` is a local borrowed uniquely and only written to.
        let status = unsafe { f(session_ptr, &mut count) };
        // SAFETY: `status` is the value `SessionGetOverridableInitializerCount`
        // just returned, so it is null or an `OrtStatus` this process owns and has
        // not released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::InOutCount)?;
        Ok(count)
    }

    /// One overridable initializer's name, element type and declared shape.
    ///
    /// Both C calls it makes have signatures identical to their input and output
    /// counterparts, so this reuses [`extract_io_name`] and [`extract_io`]
    /// verbatim rather than paralleling them: the guards those two carry --
    /// `AllocatedName` freeing the allocator's buffer, `TypeInfo` releasing the
    /// `OrtTypeInfo` on every `?` -- are exactly as load-bearing here as they are
    /// there, and a second copy of them would be a second place for the release
    /// to be got wrong.
    pub(super) fn extract_overridable_initializer(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<OverridableInitializer> {
        let name = {
            let f = api()?.SessionGetOverridableInitializerName.unwrap();
            extract_io_name(f, session_ptr, allocator_ptr, i)?
        };
        let f = api()?.SessionGetOverridableInitializerTypeInfo.unwrap();
        let (initializer_type, dimensions) = extract_io(f, session_ptr, i)?;
        Ok(OverridableInitializer {
            name,
            initializer_type,
            dimensions,
        })
    }

    fn extract_io_count(
        f: extern_system_fn! { unsafe fn(*const sys::OrtSession, *mut usize) -> *mut sys::OrtStatus },
        session_ptr: *mut sys::OrtSession,
    ) -> Result<usize> {
        let mut num_nodes: usize = 0;
        // SAFETY: `f` is a `SessionGet{Input,Output}Count` slot read out of the
        // loaded runtime's vtable by the two callers, so its signature is the
        // one this call site spells. `session_ptr` is the live `OrtSession`
        // being constructed -- `with_model_from_*` established it non-null and
        // nothing has released it, because the owning `Session` does not exist
        // yet. `num_nodes` is a local borrowed uniquely and only written to.
        let status = unsafe { f(session_ptr, &mut num_nodes) };
        // SAFETY: `status` is the value `f` (a `SessionGet{Input,Output}Count`
        // vtable member) just returned, so it is null or an `OrtStatus` this process
        // owns and has not released, and it is not used again after ownership
        // transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::InOutCount)?;
        (num_nodes != 0).then(|| ()).ok_or_else(|| {
            OrtError::InOutCount(OrtApiError::Msg("No nodes in model".to_owned()))
        })?;
        Ok(num_nodes)
    }

    fn extract_input_name(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<String> {
        let f = api()?.SessionGetInputName.unwrap();
        extract_io_name(f, session_ptr, allocator_ptr, i)
    }

    fn extract_output_name(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<String> {
        let f = api()?.SessionGetOutputName.unwrap();
        extract_io_name(f, session_ptr, allocator_ptr, i)
    }

    fn extract_io_name(
        f: extern_system_fn! { unsafe fn(
            *const sys::OrtSession,
            usize,
            *mut sys::OrtAllocator,
            *mut *mut c_char,
        ) -> *mut sys::OrtStatus },
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<String> {
        let mut name_bytes: *mut c_char = std::ptr::null_mut();

        // SAFETY: `f` is a `SessionGet{Input,Output}Name` slot from the loaded
        // runtime's vtable. `session_ptr` is the live `OrtSession` being
        // constructed and `allocator_ptr` is the process-wide default allocator,
        // which the C API documents as never invalid. `i` is bounded by the
        // count `extract_io_count` just read from this same session, so it is in
        // range. `name_bytes` is a local borrowed uniquely and only written to;
        // ownership of whatever is written into it moves into `AllocatedName`
        // immediately below, before any fallible step.
        let status = unsafe { f(session_ptr, i, allocator_ptr, &mut name_bytes) };
        // SAFETY: `status` is the value `f` (a `SessionGet{Input,Output}Name` vtable
        // member) just returned, so it is null or an `OrtStatus` this process owns
        // and has not released, and it is not used again after ownership transfers
        // here.
        unsafe { status_to_result(status) }.map_err(OrtError::InputName)?;

        // Ownership of the allocator's buffer moves into the guard immediately,
        // before the fallible conversion below -- which is the whole point: the
        // previous code copied the name into a `String` and then simply lost the
        // pointer, with no `AllocatorFree` anywhere in the crate.
        //
        // SAFETY: `name_bytes` is whatever `f` wrote, i.e. null or a string
        // `allocator_ptr` just allocated and nothing has freed. Ownership
        // transfers here and only `AllocatedName::drop` frees it.
        let name = unsafe { AllocatedName::from_raw(name_bytes, allocator_ptr) }
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("InputName".to_owned()))?;

        name.to_rust_string()
        // `name` drops here: `AllocatorFree`.
    }

    pub(super) fn extract_input(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<Input> {
        let input_name = extract_input_name(session_ptr, allocator_ptr, i)?;
        let f = api()?.SessionGetInputTypeInfo.unwrap();
        let (input_type, dimensions) = extract_io(f, session_ptr, i)?;
        Ok(Input {
            name: input_name,
            input_type,
            dimensions,
        })
    }

    pub(super) fn extract_output(
        session_ptr: *mut sys::OrtSession,
        allocator_ptr: *mut sys::OrtAllocator,
        i: usize,
    ) -> Result<Output> {
        let output_name = extract_output_name(session_ptr, allocator_ptr, i)?;
        let f = api()?.SessionGetOutputTypeInfo.unwrap();
        let (output_type, dimensions) = extract_io(f, session_ptr, i)?;
        Ok(Output {
            name: output_name,
            output_type,
            dimensions,
        })
    }

    fn extract_io(
        f: extern_system_fn! { unsafe fn(
            *const sys::OrtSession,
            usize,
            *mut *mut sys::OrtTypeInfo,
        ) -> *mut sys::OrtStatus },
        session_ptr: *mut sys::OrtSession,
        i: usize,
    ) -> Result<(ElementType, Vec<Option<u32>>)> {
        // Resolved before `typeinfo` exists, so an `Err` here cannot become one
        // more early return between the allocation and its guard.
        let api = api()?;

        let mut typeinfo_ptr: *mut sys::OrtTypeInfo = std::ptr::null_mut();

        // SAFETY: `f` is a `SessionGet{Input,Output}TypeInfo` slot from the
        // loaded runtime's vtable. `session_ptr` is the live `OrtSession` being
        // constructed, `i` is bounded by the count read from that same session,
        // and `typeinfo_ptr` is a local borrowed uniquely and only written to --
        // with ownership of the result moving into the `TypeInfo` guard below,
        // above every remaining `?`.
        let status = unsafe { f(session_ptr, i, &mut typeinfo_ptr) };
        // SAFETY: `status` is the value `f` (a `SessionGet{Input,Output}TypeInfo`
        // vtable member) just returned, so it is null or an `OrtStatus` this process
        // owns and has not released, and it is not used again after ownership
        // transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetTypeInfo)?;

        // Ownership moves into the guard here, above every remaining `?`. The
        // release used to be a single statement at the bottom of this function,
        // which the seven `?` between here and there all skipped.
        //
        // SAFETY: `typeinfo_ptr` is whatever `f` wrote -- null, or an
        // `OrtTypeInfo` this process owns and has not released. Ownership
        // transfers here and only `TypeInfo::drop` releases it.
        let typeinfo = unsafe { TypeInfo::from_raw(typeinfo_ptr) }
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("TypeInfo".to_owned()))?;

        let mut tensor_info_ptr: *const sys::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
        // SAFETY: `typeinfo` owns a live, unreleased `OrtTypeInfo` -- only its
        // `Drop` releases it, and it is still in scope. `tensor_info_ptr` is a
        // local borrowed uniquely and only written to. The view it receives is
        // owned by the `OrtTypeInfo` rather than by this frame, which is why
        // `typeinfo` is kept alive until after the shape has been read.
        let status = unsafe {
            api.CastTypeInfoToTensorInfo.unwrap()(typeinfo.as_ptr(), &mut tensor_info_ptr)
        };
        // SAFETY: `status` is the value `CastTypeInfoToTensorInfo` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CastTypeInfoToTensorInfo)?;
        assert_not_null_pointer(tensor_info_ptr, "TensorInfo")?;

        let mut type_sys = sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        // SAFETY: `tensor_info_ptr` is the non-null view that
        // `CastTypeInfoToTensorInfo` just produced (checked immediately above),
        // and it stays valid while `typeinfo` -- which owns it -- is alive, as
        // it is here. `type_sys` is a local borrowed uniquely and only written.
        let status = unsafe { api.GetTensorElementType.unwrap()(tensor_info_ptr, &mut type_sys) };
        // SAFETY: `status` is the value `GetTensorElementType` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::TensorElementType)?;
        (type_sys != sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED)
            .then(|| ())
            .ok_or(OrtError::UndefinedTensorElementType)?;
        // No `transmute`. The runtime reports a raw C enumerator, and ORT gains
        // element types over time, so there is no build of this crate that can
        // enumerate every value a future runtime might return. `ElementType`'s
        // conversion is total: anything this build does not recognise becomes
        // `ElementType::Unknown`, which is data rather than an invalid enum
        // discriminant.
        let io_type = ElementType::from(type_sys);

        // info!("{} : type={}", i, type_);

        // SAFETY: `get_tensor_dimensions` requires a live
        // `OrtTensorTypeAndShapeInfo`. `tensor_info_ptr` is the view
        // `CastTypeInfoToTensorInfo` produced, checked non-null, and `typeinfo`
        // -- which owns it -- is still alive here; it is dropped only on the
        // next line.
        let node_dims = unsafe { get_tensor_dimensions(tensor_info_ptr)? };

        // for j in 0..num_dims {
        //     info!("{} : dim {}={}", i, j, node_dims[j as usize]);
        // }

        // No `ReleaseTypeInfo` here: `typeinfo` releases it on the way out, on
        // this path and on every `?` above.
        drop(typeinfo);

        Ok((
            io_type,
            node_dims
                .into_iter()
                // `None` means "dynamic", i.e. the model did not fix this
                // dimension. This was `if d == -1 { None } else { Some(d as u32) }`,
                // which pinned the *sentinel* rather than the property: the C
                // type is `int64_t`, the header does not promise `-1` is the only
                // negative value ORT will ever report for a symbolic dimension,
                // and a `-2` came back out of that expression as
                // `Some(4_294_967_294)` -- a concrete dimension nobody declared,
                // which `validate_inputs` would then enforce against every input.
                //
                // `u32::try_from` is the whole rule in one call: every negative
                // becomes `None`, and so does anything too large for the `u32`
                // this type stores, which the old cast would have truncated into
                // a different concrete number. Reporting an out-of-range
                // dimension as unconstrained is permissive; reporting it as a
                // wrong constraint is not.
                .map(|d| u32::try_from(d).ok())
                .collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    //! Who releases an output slot -- measured, not assumed.
    //!
    //! These tests exist because the property they check is invisible from
    //! outside the crate. `OutputSlots` is private, its `Drop` calls a C function
    //! that returns nothing, and the difference between "released the caller's
    //! value" and "did not" is not observable through the public API at all: a
    //! released `OrtValue` still compares equal to itself, and reading one back
    //! after a double free is undefined rather than reportable.
    //!
    //! # The instrument
    //!
    //! A caller-supplied `OrtAllocator` whose `Free` callback counts, shared with
    //! `io_binding::tests` as `crate::counting_allocator`. The tensor is built
    //! with `CreateTensorAsOrtValue` through it, so `ReleaseValue` on that tensor
    //! fires the counter exactly once -- which turns "was it released?" into an
    //! integer this frame can read. It is the same instrument T2-00 and T2-02
    //! used to measure what ONNX Runtime does to a caller's slot on a failing
    //! `Run`, pointed here at what *this crate* does to one.
    //!
    //! # Why no test here double-frees
    //!
    //! Each test reads the counter **before** it releases anything itself. At
    //! that instant the guard has dropped and nothing else has run, so a count of
    //! 1 means the guard released a value it does not own -- a complete
    //! observation of the defect, taken one step before the second release that
    //! would make it undefined behaviour. If the assertion fires, the test panics
    //! and the explicit `ReleaseValue` below it never runs: the value leaks, and
    //! a leak in a failing test is the correct trade against corrupting the heap
    //! of the process that has to report it.
    //!
    //! [`the_counter_fires_when_a_value_really_is_released`] is the control. Its
    //! job is to make `frees == 0` mean something: without it, a dead counter
    //! and a correct `Drop` would be indistinguishable.

    use std::ptr;

    use super::*;
    use crate::{counting_allocator::CountingAllocator, memory::MemoryInfo};

    /// A `[2, 3]` `f32` tensor whose storage came from `alloc`.
    ///
    /// Returned as a raw pointer, with no RAII wrapper, deliberately: a guard
    /// would release it on the panic path, and the whole point is that a failing
    /// assertion must leak rather than release a second time.
    fn tensor_through(alloc: &mut CountingAllocator) -> *mut sys::OrtValue {
        let shape: [i64; 2] = [2, 3];
        let element_type: sys::ONNXTensorElementDataType = ElementType::Float.into();
        let alloc_ptr = alloc.as_ort();
        let mut value: *mut sys::OrtValue = ptr::null_mut();
        // SAFETY: `alloc_ptr` is the `OrtAllocator` view of a `CountingAllocator`
        // that outlives every value allocated through it -- it is a `Box` held by
        // the calling test frame, which drops after the value is released.
        // `shape` outlives the call and has exactly `shape.len()` entries, and
        // `value` is a live out-parameter this frame owns.
        let status = unsafe {
            api().unwrap().CreateTensorAsOrtValue.unwrap()(
                alloc_ptr,
                shape.as_ptr(),
                shape.len(),
                element_type,
                &mut value,
            )
        };
        // SAFETY: `status` is what `CreateTensorAsOrtValue` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.expect("CreateTensorAsOrtValue");
        assert!(!value.is_null());
        value
    }

    /// # Safety
    ///
    /// `value` must be a live `OrtValue` this process owns and has not released.
    unsafe fn release(value: *mut sys::OrtValue) {
        // SAFETY: `value` is live and unreleased, which is this function's own
        // contract, and ownership ends here.
        unsafe { api().unwrap().ReleaseValue.unwrap()(value) };
    }

    /// **The control.** Proves the counter can report a release at all.
    ///
    /// Without it, every `frees == 0` below would be satisfied just as well by an
    /// allocator whose `Free` is never wired up -- an instrument that cannot
    /// report the inconvenient answer is not evidence.
    #[test]
    fn the_counter_fires_when_a_value_really_is_released() {
        let memory_info = MemoryInfo::new(AllocatorType::Device, MemType::Default).unwrap();
        let mut alloc = CountingAllocator::boxed(&memory_info);

        let value = tensor_through(&mut alloc);
        assert_eq!(alloc.allocs(), 1, "the tensor's storage came from us");
        assert_eq!(alloc.frees(), 0);

        // SAFETY: `value` is the live tensor `tensor_through` just built and
        // nothing has released it.
        unsafe { release(value) };
        assert_eq!(
            alloc.frees(),
            1,
            "ReleaseValue must reach this allocator's Free, or nothing else in \
             this module is measuring anything"
        );
    }

    /// **The falsification.** A slot the caller lent must outlive the guard.
    ///
    /// Under the pre-T2-04 `Drop` -- which released *every* non-null slot -- the
    /// assertion below reads 1 instead of 0. That is the double free, caught one
    /// step before it becomes one: at that point the caller's value has been
    /// released once, wrongly, and this test has not yet released it itself.
    #[test]
    fn a_borrowed_output_slot_is_not_released_by_the_guard() {
        let memory_info = MemoryInfo::new(AllocatorType::Device, MemType::Default).unwrap();
        let mut alloc = CountingAllocator::boxed(&memory_info);

        let value = tensor_through(&mut alloc);
        assert_eq!(alloc.frees(), 0);

        // Two slots, one lent and one left for the runtime, so the guard has to
        // distinguish them rather than take a blanket decision.
        let mut slots = OutputSlots::new(2);
        slots.lend(0, value);
        assert!(matches!(slots.owner(0), SlotOwner::Caller(p) if p == value));
        assert!(matches!(slots.owner(1), SlotOwner::Run));
        drop(slots);

        assert_eq!(
            alloc.frees(),
            0,
            "the guard released an OrtValue it only borrowed -- that is the \
             double free T2-04 exists to remove, and the caller's Value would \
             have released it a second time"
        );

        // Only now, and only because the assertion above held.
        //
        // SAFETY: the guard has dropped without releasing this value (just
        // asserted), so it is still live and this process still owns it.
        unsafe { release(value) };
        assert_eq!(
            alloc.frees(),
            1,
            "the caller's own release is the single release of a lent value"
        );
    }

    /// The other half: what the guard *does* own, it still releases.
    ///
    /// A fix that made `Drop` release nothing would satisfy the falsification
    /// above and leak every output of every failed run. This is what stops that
    /// from being a passing answer.
    #[test]
    fn a_runtime_owned_slot_is_still_released_by_the_guard() {
        let memory_info = MemoryInfo::new(AllocatorType::Device, MemType::Default).unwrap();
        let mut alloc = CountingAllocator::boxed(&memory_info);

        let value = tensor_through(&mut alloc);

        // Written straight into the array, without `lend`, which is exactly the
        // shape of what `Run` does to a null slot it allocated into.
        let mut slots = OutputSlots::new(1);
        slots.slots[0] = value;
        assert!(matches!(slots.owner(0), SlotOwner::Run));
        drop(slots);

        assert_eq!(
            alloc.frees(),
            1,
            "a slot the runtime allocated into is the guard's to release, and a \
             failed Run has nowhere else to release it from"
        );
    }

    /// `take` moves ownership out, and the guard must then release nothing.
    ///
    /// This is the successful-run path: every `Run`-owned slot becomes a `Value`,
    /// and the `Value`'s own `Drop` is the single release.
    #[test]
    fn a_taken_slot_is_released_once_by_whoever_took_it() {
        let memory_info = MemoryInfo::new(AllocatorType::Device, MemType::Default).unwrap();
        let mut alloc = CountingAllocator::boxed(&memory_info);

        let value = tensor_through(&mut alloc);

        let mut slots = OutputSlots::new(1);
        slots.slots[0] = value;
        let taken = slots.take(0);
        assert_eq!(taken, value);
        drop(slots);

        assert_eq!(
            alloc.frees(),
            0,
            "a taken slot was nulled, so the guard has nothing left to release"
        );

        // SAFETY: `take` nulled the slot and the guard has dropped without
        // releasing anything, so this value is live and unreleased.
        unsafe { release(taken) };
        assert_eq!(alloc.frees(), 1);
    }
}
