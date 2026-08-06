//! Per-run options -- the second argument of every `Run` -- and the one ONNX
//! Runtime capability whose C API documentation sanctions calling it from
//! another thread.
//!
//! # Why this type needs interior mutability
//!
//! It is not a style choice. The two C signatures disagree on constness:
//!
//! ```text
//! ORT_API2_STATUS(Run, _Inout_ OrtSession* session,
//!                 _In_opt_ const OrtRunOptions* run_options, ...)   // :1424
//! ORT_API2_STATUS(RunOptionsSetTerminate, _Inout_ OrtRunOptions* options)  // :1860
//! ```
//!
//! `Run` only *reads* the options, so a run can hold them through a shared
//! reference -- which is what [`crate::session::Session::run_with_options`]
//! does. `SetTerminate` *writes* them. If terminating required `&mut`, it could
//! never be called while a run was in flight, because the run already holds the
//! shared borrow -- and terminating a run that is *not* in flight is not what
//! the feature is for.
//!
//! # What crosses a thread boundary, and what does not
//!
//! Exactly one thing crosses: [`TerminateHandle`], and the only operation it
//! carries is `RunOptionsSetTerminate`. That is defensible because the C API
//! says so in as many words:
//!
//! > If a currently executing session needs to be force terminated, this can be
//! > called from another thread to force it to fail with an error.
//! > -- `onnxruntime_c_api.h:1854`
//!
//! That sentence is about *terminating a run*. It is **not** a statement about
//! calling `Run` concurrently on one session, and nothing here should be read as
//! one: [`Session`](crate::session::Session) is still `Send` and deliberately
//! **not** `Sync` (`session.rs:409-417`), and this module does not change that.
//! Neither is [`RunOptions`] itself `Send` or `Sync` -- it holds a raw pointer
//! and claims no auto trait, so the options object stays on the thread that
//! created it, and the *capability*, not the object, is what travels.
//!
//! # What this does not fix
//!
//! ONNX Runtime's terminate flag is a plain `bool`
//! (`onnxruntime/include/onnxruntime/core/framework/run_options.h:32`), written
//! by `RunOptionsSetTerminate` (`core/framework/run_options.cc:51-53`) and read
//! by the executor once per step (`core/framework/stream_execution_context.cc:232`).
//! Two threads touching it is therefore a data race by the letter of the C++
//! memory model, and no Rust wrapper can make it not be one. What this module
//! relies on is the *documented contract* quoted above -- the C API states that
//! this is how the flag is meant to be used. That is the runtime's guarantee to
//! make, not this crate's; it is recorded here so a reader knows the claim rests
//! on `:1854` and not on the implementation happening to work.

use std::{ffi::CString, os::raw::c_char, ptr::NonNull, sync::Arc};

use tracing::{debug, error};

use onnxruntime_sys as sys;

use crate::{
    api,
    error::{OrtError, Result, status_to_result},
};

/// The `OrtRunOptions` allocation, and the single `ReleaseRunOptions` that ends
/// it.
///
/// Shared through an [`Arc`] between the owning [`RunOptions`] and every
/// [`TerminateHandle`] taken from it, so that a handle outliving its
/// `RunOptions` is a live object rather than a dangling pointer. The release
/// happens when the *last* holder goes away, whichever one that is.
///
/// The field is a raw pointer, so this type is neither `Send` nor `Sync`. That
/// is load-bearing twice over: it is what keeps `RunOptions` (which holds an
/// `Arc<Shared>` directly) off other threads, and it is why `TerminateHandle`
/// has to spell its own `unsafe impl` -- which is exactly where that claim
/// should be argued.
#[derive(Debug)]
struct Shared {
    ptr: NonNull<sys::OrtRunOptions>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        debug!("Dropping the run options.");
        // `drop` cannot return an error; reaching here means a `RunOptions` was
        // successfully created, so the library already loaded. If the vtable is
        // somehow unreachable there is nothing to release *through*, and
        // reporting beats panicking in a destructor.
        match api() {
            // SAFETY: `self.ptr` is the `OrtRunOptions` that `RunOptions::new`
            // created and that this `Shared` solely owns -- established non-null
            // there and never written again. `Shared` is never cloned and lives
            // only inside an `Arc`, so this runs exactly once, when the strong
            // count reaches zero: at that instant no `RunOptions` and no
            // `TerminateHandle` exists, so nothing can still be reading the
            // pointer, and `Arc`'s own release/acquire ordering makes every
            // earlier use on every thread happen-before this release. A `Run`
            // cannot be in flight either, because `run_with_options` borrows the
            // `RunOptions` for the whole call.
            Ok(api) => unsafe { api.ReleaseRunOptions.unwrap()(self.ptr.as_ptr()) },
            Err(e) => error!(
                "Cannot reach the ONNX Runtime API to release the run options: {}",
                e
            ),
        }
    }
}

/// Options for one call to [`Session::run_with_options`].
///
/// Created empty -- which is exactly what `Session::run` uses implicitly, since
/// a null `run_options` "will use a default ::OrtRunOptions"
/// (`onnxruntime_c_api.h:1412`) -- and configured with the setters below.
///
/// # Threading
///
/// `RunOptions` is neither `Send` nor `Sync`: it stays on the thread that
/// created it and that runs with it. To cancel a run from elsewhere, take a
/// [`TerminateHandle`] and send *that*. See the module documentation for why
/// the split is where it is.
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
/// let mut options = RunOptions::new()?;
/// options.set_tag("first-run")?;
///
/// // A watchdog that can cancel the inference from another thread.
/// let handle = options.terminate_handle();
/// std::thread::spawn(move || {
///     std::thread::sleep(std::time::Duration::from_secs(5));
///     let _ = handle.terminate();
/// });
///
/// let outputs = session.run_with_options(
///     [(session.inputs[0].name.as_str(), &input)],
///     &options,
/// )?;
/// # let _ = outputs;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct RunOptions {
    shared: Arc<Shared>,
}

impl RunOptions {
    /// Creates an empty set of run options.
    ///
    /// # Errors
    ///
    /// * [`OrtError::Load`] -- the runtime library could not be resolved.
    /// * [`OrtError::CreateRunOptions`] -- `CreateRunOptions` failed.
    /// * [`OrtError::PointerShouldNotBeNull`] -- it reported success and handed
    ///   back null anyway.
    pub fn new() -> Result<Self> {
        debug!("Creating new run options.");
        let api = api()?;

        let mut ptr: *mut sys::OrtRunOptions = std::ptr::null_mut();
        // SAFETY: `ptr` is a local this frame owns, borrowed uniquely for the
        // call, and it is the only pointer the runtime can follow into this
        // process. `CreateRunOptions` is declared `_Outptr_ OrtRunOptions** out`
        // (`onnxruntime_c_api.h:1785`), so it only writes through it.
        let status = unsafe { api.CreateRunOptions.unwrap()(&mut ptr) };
        // SAFETY: `status` is the value `CreateRunOptions` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateRunOptions)?;

        // A success status plus a null out-parameter would be a runtime bug, but
        // `Shared` would then release null on drop. Refuse instead.
        let ptr = NonNull::new(ptr)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("RunOptions".to_owned()))?;

        // `clippy::arc_with_non_send_sync` fires here and its premise is false.
        // The lint says "if the `Arc` will not be used across threads replace it
        // with an `Rc`" -- but it will: `terminate_handle` clones this exact
        // `Arc` into a `TerminateHandle`, which is `Send` and is meant to be
        // moved to another thread (`onnxruntime_c_api.h:1854`). `Rc` would make
        // that a data race on a non-atomic refcount, so the atomic one is
        // load-bearing. `Shared` stays `!Send + !Sync` on purpose: that is what
        // keeps `RunOptions` itself off other threads, and the cross-thread
        // claim is argued exactly once, on `TerminateHandle`'s `unsafe impl`,
        // rather than being granted wholesale here.
        #[allow(clippy::arc_with_non_send_sync)]
        let shared = Arc::new(Shared { ptr });

        Ok(Self { shared })
    }

    /// Sets the per-run tag, which the runtime uses as a log identifier.
    ///
    /// # Why `&mut self` here and `&self` on [`terminate`](Self::terminate)
    ///
    /// The tag is a `std::string` field the runtime copies into
    /// (`core/framework/run_options.cc:30-34`) and reads back out by pointer
    /// (`onnxruntime_c_api.h:1846-1848`). Nothing in the C API sanctions writing
    /// it while a run is in flight, and `RunOptionsGetRunTag` documents that the
    /// pointer it returns is invalidated by exactly this call. `&mut self` makes
    /// the borrow checker, not a comment, the thing that prevents both: a run
    /// holds `&RunOptions` for its whole duration, so a `set_tag` cannot overlap
    /// it.
    ///
    /// A [`TerminateHandle`] cannot reach this method, and the flag it *can*
    /// reach is a different field (`run_options.h:32`) that neither this nor any
    /// other method touches.
    ///
    /// # Errors
    ///
    /// * [`OrtError::CStringNulError`] -- `tag` contains an interior NUL.
    /// * [`OrtError::RunOptions`] -- the runtime rejected the call.
    pub fn set_tag(&mut self, tag: &str) -> Result<()> {
        let api = api()?;
        let tag = CString::new(tag)?;

        // SAFETY: `self.shared.ptr` is the live `OrtRunOptions` this object
        // owns; the `Arc` holds it alive for at least this call. `tag` is a
        // NUL-terminated buffer owned by this frame and alive across the call,
        // which is what `_In_ const char*` (`onnxruntime_c_api.h:1816`)
        // requires; the runtime copies it into its own `std::string` rather than
        // retaining the pointer (`run_options.cc:30-34`), so the `CString` may
        // be dropped when this function returns. `&mut self` is what makes this
        // write exclusive, as argued above; the one thing that *can* run
        // concurrently -- a `TerminateHandle` on another thread -- writes the
        // `terminate` bool (`run_options.cc:51-53`) and never `run_tag`, so the
        // two do not overlap.
        let status =
            unsafe { api.RunOptionsSetRunTag.unwrap()(self.shared.ptr.as_ptr(), tag.as_ptr()) };
        // SAFETY: `status` is the value the call just returned; ownership moves
        // here and the pointer is not used again.
        unsafe { status_to_result(status) }.map_err(OrtError::RunOptions)
    }

    /// Reads the per-run tag back.
    ///
    /// This exists so [`set_tag`](Self::set_tag) can be falsified: without it,
    /// "the setter returned `Ok`" would be the only available evidence that it
    /// did anything.
    ///
    /// # Errors
    ///
    /// * [`OrtError::RunOptions`] -- the runtime rejected the call.
    /// * [`OrtError::PointerShouldNotBeNull`] -- it reported success and handed
    ///   back null.
    /// * [`OrtError::StringConversion`] -- the tag is not valid UTF-8.
    pub fn tag(&self) -> Result<String> {
        let api = api()?;

        let mut raw: *const c_char = std::ptr::null();
        // SAFETY: `self.shared.ptr` is the live `OrtRunOptions` this object
        // owns. `raw` is a local this frame owns, borrowed uniquely, and
        // `RunOptionsGetRunTag` is declared `_In_ const OrtRunOptions*` with
        // `_Out_ const char**` (`onnxruntime_c_api.h:1850`), so it reads the
        // options and writes only through `raw`.
        let status =
            unsafe { api.RunOptionsGetRunTag.unwrap()(self.shared.ptr.as_ptr(), &mut raw) };
        // SAFETY: as in `set_tag`.
        unsafe { status_to_result(status) }.map_err(OrtError::RunOptions)?;

        if raw.is_null() {
            return Err(OrtError::PointerShouldNotBeNull("run tag".to_owned()));
        }

        // SAFETY: `raw` is what `RunOptionsGetRunTag` just wrote: a
        // NUL-terminated buffer "owned by `options`", valid until the tag
        // changes or the options are freed (`onnxruntime_c_api.h:1846-1848`).
        // Neither can happen before this call copies the bytes out --
        // `set_tag` needs `&mut self` and the release needs the last `Arc` to
        // drop, and `&self` is borrowed for this whole expression. `RunOptions`
        // is not `Send`, so no other thread holds one to call `set_tag`; the
        // only thing another thread can hold is a `TerminateHandle`, which
        // writes the `terminate` bool (`run_options.cc:51-53`) and cannot reach
        // `run_tag`, and which cannot trigger the release either while this
        // `RunOptions` still holds its own `Arc`.
        unsafe { crate::char_p_to_string(raw) }
    }

    /// Sets the terminate flag, so that a run using these options fails.
    ///
    /// A run already under way fails at its next executor step with
    /// `Exiting due to terminate flag being set to true.`
    /// (`core/framework/stream_execution_context.cc:232-237`), reported as
    /// [`OrtError::Run`]. A run *started* while the flag is set fails the same
    /// way, at its first step -- which is precisely what
    /// [`unset_terminate`](Self::unset_terminate) exists to undo.
    ///
    /// # `&self`, not `&mut self`
    ///
    /// See the module documentation. The short version is that `Run` holds these
    /// options through a shared reference for its whole duration, so a `&mut`
    /// here would make cancelling an in-flight run inexpressible.
    ///
    /// # Errors
    ///
    /// * [`OrtError::RunOptions`] -- the runtime rejected the call.
    pub fn terminate(&self) -> Result<()> {
        // SAFETY: as in `TerminateHandle::terminate`, which is the same call on
        // the same pointer; the only difference is which holder of the `Arc` is
        // making it.
        unsafe { set_terminate(&self.shared) }
    }

    /// Clears the terminate flag, so that these *same* options can be reused.
    ///
    /// The C API documents exactly this: "Used so the OrtRunOptions instance can
    /// be used in a new OrtApi::Run call without it instantly terminating"
    /// (`onnxruntime_c_api.h:1864`). Without it a `RunOptions` would be
    /// permanently poisoned by its first cancellation.
    ///
    /// # Errors
    ///
    /// * [`OrtError::RunOptions`] -- the runtime rejected the call.
    pub fn unset_terminate(&self) -> Result<()> {
        let api = api()?;

        // SAFETY: `self.shared.ptr` is the live `OrtRunOptions` this object
        // owns; the `Arc` holds it alive for at least this call.
        // `RunOptionsUnsetTerminate` writes exactly one field, `terminate`
        // (`core/framework/run_options.cc:56-59`), which is the same field
        // `terminate` writes and no other method of this type reads. `&self`
        // rather than `&mut self` because a `&mut` would be a false claim of
        // exclusivity: a `TerminateHandle` on another thread can set the flag
        // regardless of what borrow is held here. Whichever write lands last
        // wins, and this crate neither orders them nor pretends to.
        let status = unsafe { api.RunOptionsUnsetTerminate.unwrap()(self.shared.ptr.as_ptr()) };
        // SAFETY: as in `set_tag`.
        unsafe { status_to_result(status) }.map_err(OrtError::RunOptions)
    }

    /// Takes a handle that can cancel a run using these options **from another
    /// thread**.
    ///
    /// The handle keeps the underlying `OrtRunOptions` alive on its own, so it
    /// may outlive the `RunOptions` it came from; terminating through a stale
    /// handle then sets a flag nobody will read, which is a no-op rather than a
    /// dangling write.
    pub fn terminate_handle(&self) -> TerminateHandle {
        TerminateHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    /// The pointer to hand to `Run`.
    ///
    /// `*const`, matching `_In_opt_ const OrtRunOptions*`
    /// (`onnxruntime_c_api.h:1424`) -- the whole reason cancellation needs
    /// interior mutability.
    pub(crate) fn as_ptr(&self) -> *const sys::OrtRunOptions {
        self.shared.ptr.as_ptr().cast_const()
    }
}

/// The one operation both [`RunOptions::terminate`] and
/// [`TerminateHandle::terminate`] perform, written once so the safety argument
/// is written once.
///
/// # Safety
///
/// `shared` must hold a live `OrtRunOptions`, which is `Shared`'s own invariant
/// -- it is established by `RunOptions::new` and ends only in `Shared::drop`,
/// which cannot run while a caller holds a reference to it.
unsafe fn set_terminate(shared: &Shared) -> Result<()> {
    let api = api()?;

    // SAFETY: `shared.ptr` is the live `OrtRunOptions` this function's contract
    // promises, and the caller's `&Shared` keeps the `Arc` -- and therefore the
    // object -- alive across the call.
    //
    // The `_Inout_` in `RunOptionsSetTerminate`'s declaration
    // (`onnxruntime_c_api.h:1860`) is not evidence that this needs exclusive
    // access. The same header states six lines earlier, at `:1854`, that this
    // call is how a *currently executing* session is force-terminated and that
    // it "can be called from another thread" -- i.e. concurrently with a `Run`
    // that is holding the very same options as `const*`. The implementation
    // writes exactly one field, `terminate` (`core/framework/run_options.cc:51-53`),
    // which no other method of `RunOptions` reads or writes, so this cannot
    // interleave with `set_tag`'s `std::string` or with anything else here.
    //
    // This is a claim about terminating a run. It is NOT a claim that two
    // threads may call `Run` on one `Session`; `Session` remains `!Sync`
    // (`session.rs:409-417`).
    let status = unsafe { api.RunOptionsSetTerminate.unwrap()(shared.ptr.as_ptr()) };
    // SAFETY: `status` is the value the call just returned; ownership moves here
    // and the pointer is not used again.
    unsafe { status_to_result(status) }.map_err(OrtError::RunOptions)
}

/// A `Send` capability to cancel a run, and nothing else.
///
/// Obtained from [`RunOptions::terminate_handle`]. This is the only type in the
/// crate that crosses a thread boundary while an inference is running, and it
/// carries exactly one operation, because exactly one operation is documented as
/// safe to make from another thread (`onnxruntime_c_api.h:1854`).
///
/// It cannot reach the tag, cannot clear the flag it sets, cannot start a run,
/// and does not hold the [`Session`](crate::session::Session) -- which is still
/// `!Sync`. What travels is the capability, not the session and not the options.
#[derive(Debug, Clone)]
pub struct TerminateHandle {
    shared: Arc<Shared>,
}

// SAFETY: this asserts that a `TerminateHandle` may be moved to another thread
// and shared between threads. The type has one private field and exposes no way
// to reach the pointer, so the complete set of operations any holder can perform
// is:
//
//  * `terminate` -- `RunOptionsSetTerminate`, which `onnxruntime_c_api.h:1854`
//    states in as many words may be called "from another thread" to force a
//    currently executing session to fail. That is the whole justification, and
//    it is a citation, not an inference. The implementation writes one
//    non-atomic `bool` (`core/framework/run_options.cc:51-53`,
//    `run_options.h:32`); see the module docs for why that residual race is the
//    runtime's contract to make and not something this wrapper can remove.
//  * `Clone` and `Drop` -- `Arc` refcount operations, which are atomic.
//  * the last `Drop` -- `Shared::drop`, i.e. `ReleaseRunOptions`, possibly on a
//    thread other than the creating one. That is safe because `Arc` only runs it
//    once the strong count reaches zero, so no `RunOptions`, no other handle and
//    no in-flight `Run` can still hold the pointer, and `Arc`'s release/acquire
//    ordering places every earlier use before it. Nothing in the C API binds an
//    `OrtRunOptions` to the thread that created it.
//
// What this does NOT assert: that `RunOptions` may cross threads (it holds
// `Arc<Shared>` directly and `Shared` is `!Send`, so it cannot), or anything
// whatsoever about `Session`.
unsafe impl Send for TerminateHandle {}
// SAFETY: as above. `&TerminateHandle` grants only `terminate`, and two threads
// setting the same flag to `true` is the documented usage of `:1854` rather than
// an extension of it.
unsafe impl Sync for TerminateHandle {}

impl TerminateHandle {
    /// Sets the terminate flag on the options this handle came from.
    ///
    /// Safe to call from any thread, including while the owning thread is inside
    /// [`Session::run_with_options`](crate::session::Session::run_with_options).
    /// That is the entire point of the type.
    ///
    /// A run already under way fails at its next executor step; a run not yet
    /// started fails at its first. Either way the caller of `run_with_options`
    /// sees [`OrtError::Run`], and
    /// [`RunOptions::unset_terminate`] is what makes the options usable again.
    ///
    /// # Errors
    ///
    /// * [`OrtError::RunOptions`] -- the runtime rejected the call.
    pub fn terminate(&self) -> Result<()> {
        // SAFETY: `self.shared` is a live `Shared` -- this handle holds an `Arc`
        // to it, so the `OrtRunOptions` behind it cannot have been released.
        unsafe { set_terminate(&self.shared) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_log::test;

    /// Create and release. Nothing here needs an `Environment`, which is why
    /// these can be unit tests: `environment::tests::env_is_initialized` asserts
    /// the process-global environment is *not* yet initialised, and a test that
    /// built one would race it.
    #[test]
    fn run_options_constructor_destructor() {
        let options = RunOptions::new().unwrap();
        std::mem::drop(options);
    }

    /// `set_tag` has to be observable, or "it returned `Ok`" is all the evidence
    /// there is.
    #[test]
    fn the_tag_reads_back_as_it_was_set() {
        let mut options = RunOptions::new().unwrap();
        assert_eq!(options.tag().unwrap(), "", "a fresh tag is empty");

        options.set_tag("t2-02").unwrap();
        assert_eq!(options.tag().unwrap(), "t2-02");

        options.set_tag("replaced").unwrap();
        assert_eq!(options.tag().unwrap(), "replaced");
    }

    /// An interior NUL is reported, not truncated into a shorter tag.
    #[test]
    fn a_tag_with_an_interior_nul_is_rejected() {
        let mut options = RunOptions::new().unwrap();
        assert!(matches!(
            options.set_tag("bad\0tag"),
            Err(OrtError::CStringNulError(_))
        ));
        assert_eq!(options.tag().unwrap(), "", "the failed set changed nothing");
    }

    /// Setting and clearing the flag are both accepted, repeatedly and in either
    /// order. That the flag has the *effect* the C API documents is not
    /// something this level can show -- it needs a real `Run`, which is what
    /// `tests/run_options.rs` is for.
    #[test]
    fn terminate_and_unset_terminate_are_both_accepted() {
        let options = RunOptions::new().unwrap();
        options.unset_terminate().unwrap();
        options.terminate().unwrap();
        options.terminate().unwrap();
        options.unset_terminate().unwrap();
        options.unset_terminate().unwrap();
    }

    /// The handle keeps the `OrtRunOptions` alive by itself, so using one after
    /// the `RunOptions` is gone sets a flag nobody reads rather than writing
    /// through a dangling pointer.
    #[test]
    fn a_handle_outlives_the_options_it_came_from() {
        let handle = {
            let options = RunOptions::new().unwrap();
            options.terminate_handle()
        };
        handle.terminate().unwrap();
        handle.clone().terminate().unwrap();
    }

    /// `TerminateHandle` must be `Send + Sync`, checked by the compiler rather
    /// than by running anything.
    ///
    /// The other half of the split -- that `RunOptions` is *neither* -- cannot
    /// be asserted from inside a running test, because there is nothing to run
    /// once the construction is rejected. `tests/ui/run_options_not_send.rs` is
    /// the compile-fail fixture that pins it.
    #[test]
    fn the_handle_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TerminateHandle>();
    }

    /// The handle is what crosses a thread boundary -- the point of the type.
    #[test]
    fn a_handle_can_be_used_from_another_thread() {
        let options = RunOptions::new().unwrap();
        let handle = options.terminate_handle();

        std::thread::spawn(move || handle.terminate())
            .join()
            .expect("the terminating thread must not panic")
            .expect("terminate must succeed from another thread");

        // ...and the options are still usable afterwards, on this thread.
        options.unset_terminate().unwrap();
    }
}
