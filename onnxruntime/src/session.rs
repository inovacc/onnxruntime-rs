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
        let inputs = (0..num_input_nodes)
            .map(|i| dangerous::extract_input(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Input>>>()?;
        let outputs = (0..num_output_nodes)
            .map(|i| dangerous::extract_output(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Output>>>()?;

        Ok(Session {
            env: self.env,
            session_ptr,
            allocator_ptr,
            inputs,
            outputs,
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
        let inputs = (0..num_input_nodes)
            .map(|i| dangerous::extract_input(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Input>>>()?;
        let outputs = (0..num_output_nodes)
            .map(|i| dangerous::extract_output(session_ptr, allocator_ptr, i))
            .collect::<Result<Vec<Output>>>()?;

        Ok(Session {
            env: self.env,
            session_ptr,
            allocator_ptr,
            inputs,
            outputs,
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
    pub inputs: Vec<Input>,
    /// Information about the ONNX's outputs as stored in loaded file
    pub outputs: Vec<Output>,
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
    /// Input names are matched against the ones the model declares, so a typo is
    /// [`OrtError::UnknownInputName`] with the real names attached rather than a
    /// runtime complaint about a missing feed. Output names are **not** taken
    /// from the caller at all: they come from the session, which is the only
    /// authority on what the graph produces.
    ///
    /// # Errors
    ///
    /// * [`OrtError::UnknownInputName`] -- a supplied name is not an input of
    ///   this model.
    /// * [`OrtError::DuplicateInput`] -- one input was supplied twice.
    /// * [`OrtError::MissingInput`] -- a declared input was not supplied. The C
    ///   API requires one value per declared input
    ///   (`onnxruntime_c_api.h:1676`).
    /// * [`OrtError::InputShapeMismatch`] -- a value's shape disagrees with a
    ///   concrete (non-symbolic) dimension the model declares.
    /// * [`OrtError::Run`] -- the runtime rejected or failed the inference.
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
        unsafe { self.run_inner(inputs, std::ptr::null()) }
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
        unsafe { self.run_inner(inputs, options.as_ptr()) }
    }

    /// The body of [`run`](Self::run) and
    /// [`run_with_options`](Self::run_with_options).
    ///
    /// The two differ in one argument and nothing else, so they share one
    /// implementation rather than one being a copy of the other that can drift.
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
    /// nothing. Marking it makes each of the two call sites say, individually,
    /// why the pointer it passes satisfies the contract.
    unsafe fn run_inner<'i>(
        &'i self,
        inputs: impl IntoIterator<Item = (&'i str, &'i Value)>,
        run_options_ptr: *const sys::OrtRunOptions,
    ) -> Result<Outputs> {
        // Resolved before anything else in this frame, so that a load failure
        // cannot become an early return sitting in the middle of the C calls
        // below.
        let api = api()?;

        let supplied: Vec<(&str, &Value)> = inputs.into_iter().collect();
        self.validate_inputs(&supplied)?;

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
        // matching `output_name_ptrs.len()`, and starts as all-null, which the C
        // API documents as the "allocate them for me" form
        // (onnxruntime_c_api.h:1418-1420).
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
        // the runtime managed to write before failing, and `input_names` /
        // `output_names` are reclaimed by their own `Drop`.
        unsafe { status_to_result(status) }.map_err(OrtError::Run)?;

        let mut values: Vec<Value> = Vec::with_capacity(self.outputs.len());
        for i in 0..self.outputs.len() {
            // Taking the slot leaves null behind, so ownership is in exactly one
            // place at every instant: either the slot (released by
            // `OutputSlots::drop`) or the `Value` (released by `Value::drop`).
            let ptr = NonNull::new(slots.take(i)).ok_or_else(|| {
                OrtError::PointerShouldNotBeNull(format!("Run output {}", self.outputs[i].name))
            })?;
            // SAFETY: `ptr` is a non-null `OrtValue` that `Run` reported success
            // for and allocated into slot `i`. `slots.take` removed it from the
            // slot, so nothing else releases it; ownership moves into the
            // `Value`, whose `Drop` releases it exactly once. If the `?` above
            // fires on a later slot, the `Value`s already built here are dropped
            // with `values`, and the slots not yet taken are dropped with
            // `slots`.
            values.push(unsafe { Value::from_run_output(ptr) });
        }

        Ok(Outputs::new(
            self.outputs.iter().map(|o| o.name.clone()).collect(),
            values,
        ))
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
    fn validate_inputs(&self, supplied: &[(&str, &Value)]) -> Result<()> {
        let mut fed = vec![false; self.inputs.len()];

        for (name, value) in supplied {
            let index = self
                .inputs
                .iter()
                .position(|input| input.name == *name)
                .ok_or_else(|| OrtError::UnknownInputName {
                    name: (*name).to_owned(),
                    available: self.inputs.iter().map(|i| i.name.clone()).collect(),
                })?;

            if fed[index] {
                return Err(OrtError::DuplicateInput {
                    name: (*name).to_owned(),
                });
            }
            fed[index] = true;

            let declared = &self.inputs[index].dimensions;
            let actual = value.shape()?;
            let compatible = actual.len() == declared.len()
                && actual
                    .iter()
                    .zip(declared.iter())
                    .all(|(actual, declared)| match declared {
                        None => true,
                        Some(expected) => *actual >= 0 && *actual as u64 == u64::from(*expected),
                    });
            if !compatible {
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
        }

        match fed.iter().position(|f| !f) {
            Some(missing) => Err(OrtError::MissingInput {
                name: self.inputs[missing].name.clone(),
            }),
            None => Ok(()),
        }
    }
}

/// The `OrtValue` slots `Run` writes its outputs into.
///
/// `Run` takes "an array of nullptr values, in this case ::OrtValue objects will
/// be allocated and pointers to them will be set into the `outputs` array"
/// (`onnxruntime_c_api.h:1418-1420`). Nothing in the C API says a *failing* `Run`
/// leaves that array untouched, and the parameter is annotated
/// `_Inout_updates_all_` (`:1428`) -- so whatever the runtime wrote has to be
/// released even when the call reports failure.
///
/// [`Drop`] releases every slot still holding a pointer, which covers the `?` on
/// `Run`'s own status, the `?` on a null slot, and unwinding. A slot handed to a
/// [`Value`] is nulled first, so exactly one owner exists at every instant.
struct OutputSlots(Vec<*mut sys::OrtValue>);

impl OutputSlots {
    fn new(count: usize) -> Self {
        OutputSlots(vec![std::ptr::null_mut(); count])
    }

    fn as_mut_ptr(&mut self) -> *mut *mut sys::OrtValue {
        self.0.as_mut_ptr()
    }

    /// Removes slot `index`, leaving null behind so [`Drop`] will not release it
    /// a second time.
    fn take(&mut self, index: usize) -> *mut sys::OrtValue {
        std::mem::replace(&mut self.0[index], std::ptr::null_mut())
    }
}

impl Drop for OutputSlots {
    fn drop(&mut self) {
        // `drop` cannot return an error. Reaching here means a `Session` exists,
        // so the library already loaded; if the vtable is somehow unreachable
        // there is nothing to release through, and reporting beats panicking in
        // a destructor.
        match api() {
            Ok(api) => {
                if let Some(release) = api.ReleaseValue {
                    for slot in self.0.iter_mut() {
                        if !slot.is_null() {
                            // SAFETY: a non-null slot holds an `OrtValue` that
                            // `Run` allocated and nothing else owns -- a slot
                            // taken by `take` was nulled, and this loop nulls
                            // each slot as it releases it, so no pointer is
                            // released twice.
                            unsafe { release(*slot) };
                            *slot = std::ptr::null_mut();
                        }
                    }
                }
            }
            Err(e) => error!(
                "Cannot reach the ONNX Runtime API to release the run outputs: {}",
                e
            ),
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
