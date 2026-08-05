//! Proof of life: create an environment and a session against a real ONNX
//! Runtime 1.28 and introspect a real model, entirely through the raw C API.
//!
//! This is the exact path that previously *appeared* to work while actually
//! running against whatever `onnxruntime.dll` happened to be on `PATH`: the
//! crate linked ONNX Runtime 1.8.1, the process executed the system's 1.17, and
//! model introspection printed correct-looking numbers the whole time. Nobody
//! noticed, because nothing ever said which library had answered.
//!
//! So the payload here is not only "a session was created". It is the library
//! path and version that ANSWERED, printed to stderr and *asserted* here rather
//! than delegated to `loader.rs`, together with an assertion that the path is
//! the one the operating system reported
//! ([`PathSource::Os`](onnxruntime_sys::PathSource::Os)) rather than an echo of
//! what was requested. Without that last check the report could be a repeat of
//! the request and a substituted runtime would look identical.
//!
//! Requires `ORT_DYLIB_PATH`. The repo's `.cargo/config.toml` already points it
//! at the copy fetched by `.scripts/00-B_fetch_ort_runtime.ps1`, so
//! `cargo test -p onnxruntime-sys` needs no per-shell setup. Setting the
//! variable in the shell overrides that (`force = false`), and an explicit path
//! that will not load is fatal -- the loader does not fall through to the OS
//! search path -- so pointing it at a nonexistent file makes this test fail and
//! name that file. It cannot pass without a runtime.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use onnxruntime_sys as sys;

/// Panics with the runtime's own message if `status` is non-null, and always
/// releases it.
///
/// # Safety
///
/// `status` must be null, or an `OrtStatus` produced by `api` that the caller
/// owns and has not yet released. `api` must belong to a runtime that is still
/// loaded.
unsafe fn check(api: &sys::OrtApi, status: *mut sys::OrtStatus, what: &str) {
    if status.is_null() {
        return;
    }
    // The inner `unsafe` blocks are deliberate. This crate is edition 2018, so
    // an `unsafe fn` body is still implicitly unsafe and they are not strictly
    // required -- but they keep one SAFETY justification attached to each
    // unsafe operation instead of one blanket claim over the whole function,
    // and they are what `unsafe_op_in_unsafe_fn` (warn-by-default from edition
    // 2024) will require. rustc does not flag them as `unused_unsafe`.
    //
    // SAFETY: `status` was checked non-null just above and came from `api`, so
    // `GetErrorMessage` may read it. The pointer it returns is a NUL-terminated
    // string owned by the status object, which is still alive here, and it is
    // copied into an owned `String` before the status is released below.
    let text = unsafe {
        let msg = (api.GetErrorMessage.expect("OrtApi::GetErrorMessage"))(status);
        if msg.is_null() {
            String::from("<no message>")
        } else {
            CStr::from_ptr(msg).to_string_lossy().into_owned()
        }
    };
    // SAFETY: `status` is non-null and owned by us -- the C API transfers
    // ownership of a returned `OrtStatus` to the caller -- and nothing reads it
    // after this call.
    unsafe { (api.ReleaseStatus.expect("OrtApi::ReleaseStatus"))(status) };
    panic!("{} failed: {}", what, text);
}

#[test]
fn creates_a_session_and_introspects_upsample_onnx() {
    // `unwrap_or_else` + Display rather than `expect` + Debug: `LoadError`'s
    // whole job is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = sys::runtime().unwrap_or_else(|e| panic!("ONNX Runtime should load: {}", e));
    let api = rt.api();

    // The report this test exists for. Visible with `-- --nocapture`.
    eprintln!("ort library : {}", rt.path().display());
    eprintln!("ort version : {}", rt.version());
    eprintln!("path source : {:?}", rt.path_source());
    assert_eq!(
        rt.path_source(),
        sys::PathSource::Os,
        "the path printed above must be the file the OS says it mapped, not a \
         repeat of what was requested -- a fallback to the request would make \
         the report meaningless and hide exactly the substitution this test \
         exists to expose"
    );
    assert!(
        rt.version().starts_with("1.28"),
        "this runtime reports {}, not 1.28.x -- the proof-of-life gate must be \
         SELF-CONTAINED and must not delegate its identity check to the API \
         version floor in loader.rs. libtest hides the eprintln above unless a \
         test fails, so a printed-but-unasserted version is evidence nobody \
         reads: relax that constant in the other module and this test would go \
         on passing green against an older runtime, which is structurally the \
         original bug",
        rt.version()
    );

    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnxruntime/tests/data/upsample.onnx"
    );
    assert!(
        std::path::Path::new(model).exists(),
        "test model missing at {}",
        model
    );

    // --- environment ---
    let name = CString::new("session_smoke").expect("a literal with no interior NUL");
    let mut env: *mut sys::OrtEnv = ptr::null_mut();
    // SAFETY: `CreateEnv` is a member of a vtable belonging to `rt`, which is
    // a `&'static Runtime` and therefore keeps its library mapped for the rest
    // of the process. `name` is a NUL-terminated string that outlives the call,
    // and `&mut env` is a valid, exclusively-borrowed out-parameter slot of
    // exactly the declared type. `check` consumes the status and panics on it.
    unsafe {
        let status = (api.CreateEnv.expect("OrtApi::CreateEnv"))(
            sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
            name.as_ptr(),
            &mut env,
        );
        check(api, status, "CreateEnv");
    }
    assert!(
        !env.is_null(),
        "CreateEnv reported success but returned null"
    );

    // --- session options ---
    let mut opts: *mut sys::OrtSessionOptions = ptr::null_mut();
    // SAFETY: as above; `&mut opts` is a valid out-parameter slot of the
    // declared type and is not aliased.
    unsafe {
        let status = (api
            .CreateSessionOptions
            .expect("OrtApi::CreateSessionOptions"))(&mut opts);
        check(api, status, "CreateSessionOptions");
    }
    assert!(
        !opts.is_null(),
        "CreateSessionOptions reported success but returned null"
    );

    // --- session ---
    // `CreateSession` takes `ORTCHAR_T*`, which on Windows is `wchar_t` --
    // `c_ushort`, i.e. UTF-16 -- so the path is widened, not passed as UTF-8.
    // `CARGO_MANIFEST_DIR` is a backslash path and the literal appended to it
    // uses forward slashes, so the separators are normalised before widening.
    let model_wide: Vec<u16> = model
        .replace('/', "\\")
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut session: *mut sys::OrtSession = ptr::null_mut();
    // SAFETY: `env` and `opts` are non-null handles this test created through
    // the same vtable and has not released. `model_wide` is NUL-terminated and
    // outlives the call, and its element type `u16` is what `wchar_t` is on
    // this target. `&mut session` is a valid out-parameter slot.
    unsafe {
        let status = (api.CreateSession.expect("OrtApi::CreateSession"))(
            env,
            model_wide.as_ptr(),
            opts,
            &mut session,
        );
        check(api, status, "CreateSession");
    }
    assert!(
        !session.is_null(),
        "CreateSession reported success but returned null"
    );

    // --- introspect ---
    let mut n_in: usize = 0;
    let mut n_out: usize = 0;
    // SAFETY: `session` is a live session from this vtable; both out-parameters
    // are valid, exclusively-borrowed `usize` slots.
    unsafe {
        let status = (api
            .SessionGetInputCount
            .expect("OrtApi::SessionGetInputCount"))(session, &mut n_in);
        check(api, status, "SessionGetInputCount");
        let status = (api
            .SessionGetOutputCount
            .expect("OrtApi::SessionGetOutputCount"))(session, &mut n_out);
        check(api, status, "SessionGetOutputCount");
    }

    eprintln!("inputs={} outputs={}", n_in, n_out);
    assert_eq!(n_in, 1, "upsample.onnx has exactly one input");
    assert_eq!(n_out, 1, "upsample.onnx has exactly one output");

    // --- input name, via ORT's allocator ---
    let mut alloc: *mut sys::OrtAllocator = ptr::null_mut();
    let mut in_name: *mut c_char = ptr::null_mut();
    // SAFETY: `GetAllocatorWithDefaultOptions` hands back ORT's process-wide
    // default allocator, which ORT owns and which therefore must NOT be
    // released here. `&mut alloc` is a valid out-parameter slot.
    unsafe {
        let status = (api
            .GetAllocatorWithDefaultOptions
            .expect("OrtApi::GetAllocatorWithDefaultOptions"))(&mut alloc);
        check(api, status, "GetAllocatorWithDefaultOptions");
    }
    // Checked BEFORE the allocator is handed to ORT, not after: this block is
    // separate from the one below precisely so a null allocator is reported
    // here rather than dereferenced inside `SessionGetInputName` first, which
    // would turn the intended message into a segfault.
    assert!(!alloc.is_null(), "the default allocator must not be null");

    // SAFETY: `alloc` was just asserted non-null and is ORT's own allocator, so
    // `SessionGetInputName` may allocate through it. The index is strictly less
    // than the count asserted above. The call writes a NUL-terminated UTF-8
    // string, allocated by `alloc` and owned by us, into `in_name`.
    unsafe {
        let status =
            (api.SessionGetInputName
                .expect("OrtApi::SessionGetInputName"))(session, 0, alloc, &mut in_name);
        check(api, status, "SessionGetInputName");
    }
    assert!(
        !in_name.is_null(),
        "SessionGetInputName reported success but returned null"
    );

    // SAFETY: `in_name` is the non-null, NUL-terminated buffer just produced by
    // `alloc`; it is copied into an owned `String` before being handed back to
    // the very allocator that produced it, and is not read afterwards. `alloc`
    // is non-null and still valid (ORT owns it for the life of the process).
    let in_name_str = unsafe {
        let owned = CStr::from_ptr(in_name).to_string_lossy().into_owned();
        ((*alloc).Free.expect("OrtAllocator::Free"))(alloc, in_name.cast());
        owned
    };

    eprintln!("input[0] name = {}", in_name_str);
    // Measured from this model file, so it is a property of the model, not of
    // the runtime version. If a future ORT reports something else, that is a
    // finding about the runtime -- not a reason to relax this.
    assert_eq!(in_name_str, "up_sampling2d_input:0");

    // --- teardown, in reverse order of creation ---
    //
    // Deliberate: an assertion that fires above this point leaks `env`, `opts`
    // and `session`. That is an accepted trade in a proof-of-life test whose
    // process is about to exit -- RAII guards would add machinery whose own
    // correctness would then need proving -- and it is NOT a pattern to copy
    // into library code, where a failed operation must not strand a handle.
    //
    // SAFETY: each handle is non-null, was created through this vtable, is
    // released exactly once, and is not used again afterwards. The default
    // allocator is deliberately absent: it belongs to ORT, not to us.
    unsafe {
        (api.ReleaseSession.expect("OrtApi::ReleaseSession"))(session);
        (api.ReleaseSessionOptions
            .expect("OrtApi::ReleaseSessionOptions"))(opts);
        (api.ReleaseEnv.expect("OrtApi::ReleaseEnv"))(env);
    }
}
