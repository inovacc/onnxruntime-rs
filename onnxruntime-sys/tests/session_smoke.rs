//! Proof of life: create an environment and a session against a real ONNX
//! Runtime 1.28, introspect a real model, and then actually RUN it -- entirely
//! through the raw C API.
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
//! It is also not only "metadata was answered". `CreateEnv`,
//! `CreateSessionOptions`, `CreateSession` and `SessionGetInput/OutputCount` sit
//! at low, stable `OrtApi` vtable offsets that did not move between 1.8 and
//! 1.17 -- which is precisely why the broken configuration produced
//! correct-looking introspection. What actually refuses a downlevel runtime is
//! the loader's own API-version floor, inside `sys::runtime()`, and it does so
//! before either test body below ever runs -- so neither test can claim credit
//! for that refusal.
//!
//! What the second test below adds is coverage, not discrimination: it reaches
//! `OrtMemoryInfo`, `OrtValue`, `CreateTensorWithDataAsOrtValue`, the tensor
//! element-type mapping, shape arrays and `Run`, which live far down a vtable
//! that is now 424 entries deep and that metadata-only calls never touch. With
//! the loader's floor in place, no downlevel runtime can reach these calls at
//! all, so this test cannot demonstrate that its deep-vtable surface is what
//! would have caught a runtime like 1.17 specifically -- that discrimination is
//! not falsifiable in this repo.
//!
//! Requires `ORT_DYLIB_PATH`. The repo's `.cargo/config.toml` already points it
//! at the copy fetched by `scripts/fetch-ort-runtime.ps1`, so
//! `cargo test -p onnxruntime-sys` needs no per-shell setup. Setting the
//! variable in the shell overrides that (`force = false`), and an explicit path
//! that will not load is fatal -- the loader does not fall through to the OS
//! search path -- so pointing it at a nonexistent file makes these tests fail
//! and name that file. They cannot pass without a runtime.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;

use onnxruntime_sys as sys;

/// The tensor fed to `upsample.onnx` by [`runs_upsample_onnx_and_replicates_each_input_element_2x2`].
///
/// NHWC `[1, 2, 2, 3]` -- the model's input is `[None, None, None, 3]`, so N, H
/// and W are ours to choose and C must be 3. Twelve *distinct* values, so every
/// element of the output traces back to exactly one input element and a
/// transposed or mis-strided result cannot coincidentally match:
///
/// ```text
///   h=0:  (w=0) 1 2 3   (w=1)  4  5  6
///   h=1:  (w=0) 7 8 9   (w=1) 10 11 12
/// ```
const INPUT: [f32; 12] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
];

/// What the model's operator is *defined* to produce for [`INPUT`] -- derived
/// below from nearest-neighbour 2x upsampling, not recorded from this crate's
/// own output. Each of the 48 values is re-derivable by hand from
/// `out[h][w][c] = in[h / 2][w / 2][c]`, which is what makes this an oracle
/// rather than a transcript: a self-comparison against whatever the runtime
/// happened to print would prove nothing about intent. (The run that agreed with
/// it is recorded in `.scripts/110-B_run_session_smoke.out.txt`; agreement is
/// the observation, the derivation below is the reason.)
///
/// `upsample.onnx` is a Keras `UpSampling2D(size=2)` exported by tf2onnx (the
/// generating script is quoted in `onnxruntime/tests/integration_tests.rs`),
/// i.e. a *nearest-neighbour* 2x upsample over H and W in NHWC layout. So each
/// input pixel `(h, w)` -- a 3-vector across C -- appears verbatim at the four
/// output positions `(2h+dh, 2w+dw)` for `dh, dw` in `{0, 1}`, and `[1, 2, 2, 3]`
/// becomes `[1, 4, 4, 3]`.
///
/// Every value is a *copy* of an input value; no arithmetic is performed on it.
/// That is why exact `f32` equality is the right comparison here and not a
/// tolerance -- a tolerance would hide a real change in what the operator does.
#[rustfmt::skip]
const EXPECTED_OUTPUT: [f32; 48] = [
    // h=0 -- input row h=0, each pixel doubled along w
    1.0,  2.0,  3.0,   1.0,  2.0,  3.0,   4.0,  5.0,  6.0,   4.0,  5.0,  6.0,
    // h=1 -- the same row again: the doubling along h
    1.0,  2.0,  3.0,   1.0,  2.0,  3.0,   4.0,  5.0,  6.0,   4.0,  5.0,  6.0,
    // h=2 -- input row h=1, each pixel doubled along w
    7.0,  8.0,  9.0,   7.0,  8.0,  9.0,  10.0, 11.0, 12.0,  10.0, 11.0, 12.0,
    // h=3 -- and again
    7.0,  8.0,  9.0,   7.0,  8.0,  9.0,  10.0, 11.0, 12.0,  10.0, 11.0, 12.0,
];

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
    // The inner `unsafe` blocks are deliberate. They keep one SAFETY
    // justification attached to each unsafe operation instead of one blanket
    // claim over the whole function, and they are what `unsafe_op_in_unsafe_fn`
    // requires. This crate is edition 2024 (Cargo.toml:15), which already makes
    // that lint warn by default, and the workspace escalates it to `deny`
    // (Cargo.toml:42) -- so omitting them is a build failure here, not a style
    // preference. rustc does not flag them as `unused_unsafe`.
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

/// The claim the crate actually exists to make: the runtime does not merely
/// answer metadata queries, it *computes*.
///
/// A second `#[test]` rather than more of the first, on purpose. The two make
/// different claims -- "a session opens and describes itself" and "a tensor
/// goes in and the right numbers come out" -- and libtest reports them
/// separately, so a break in one is not hidden behind the other and the first
/// failing line names which capability regressed. The setup is repeated rather
/// than shared for the same reason the teardown is not RAII: each test then
/// reads as one linear sequence of C API calls, with nothing between it and the
/// runtime whose own correctness would need proving first.
#[test]
fn runs_upsample_onnx_and_replicates_each_input_element_2x2() {
    let rt = sys::runtime().unwrap_or_else(|e| panic!("ONNX Runtime should load: {}", e));
    let api = rt.api();

    eprintln!("ort library : {}", rt.path().display());
    eprintln!("ort version : {}", rt.version());
    eprintln!("path source : {:?}", rt.path_source());
    assert_eq!(
        rt.path_source(),
        sys::PathSource::Os,
        "the path printed above must be the file the OS says it mapped, not a \
         repeat of what was requested"
    );
    assert!(
        rt.version().starts_with("1.28"),
        "this runtime reports {}, not 1.28.x -- this gate is SELF-CONTAINED by \
         design and does not delegate its identity check to the API version \
         floor in loader.rs, because numbers that are only printed are evidence \
         nobody reads",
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
    let name = CString::new("session_run").expect("a literal with no interior NUL");
    let mut env: *mut sys::OrtEnv = ptr::null_mut();
    // SAFETY: `CreateEnv` belongs to `rt`'s vtable and `rt` is a
    // `&'static Runtime`, so the library stays mapped for the rest of the
    // process. `name` is NUL-terminated and outlives the call, and `&mut env`
    // is a valid, unaliased out-parameter slot of the declared type.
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
    // SAFETY: as above; `&mut opts` is a valid, unaliased out-parameter slot.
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
    // UTF-16, because `ORTCHAR_T` is `wchar_t` on Windows; separators are
    // normalised first (see the sibling test).
    let model_wide: Vec<u16> = model
        .replace('/', "\\")
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut session: *mut sys::OrtSession = ptr::null_mut();
    // SAFETY: `env` and `opts` are non-null handles created through this same
    // vtable and not yet released. `model_wide` is NUL-terminated, outlives the
    // call, and its `u16` elements are what `wchar_t` is on this target.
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

    // --- the real input and output names, via ORT's allocator ---
    let mut alloc: *mut sys::OrtAllocator = ptr::null_mut();
    // SAFETY: `GetAllocatorWithDefaultOptions` hands back ORT's process-wide
    // default allocator, which ORT owns and which must NOT be released here.
    // `&mut alloc` is a valid out-parameter slot.
    unsafe {
        let status = (api
            .GetAllocatorWithDefaultOptions
            .expect("OrtApi::GetAllocatorWithDefaultOptions"))(&mut alloc);
        check(api, status, "GetAllocatorWithDefaultOptions");
    }
    // Asserted before the pointer is handed to ORT, for the same reason as in
    // the sibling test: a null allocator must produce this message, not a
    // segfault inside ORT.
    assert!(!alloc.is_null(), "the default allocator must not be null");

    let mut in_name: *mut c_char = ptr::null_mut();
    let mut out_name: *mut c_char = ptr::null_mut();
    // SAFETY: `alloc` was just asserted non-null and belongs to ORT, so both
    // calls may allocate through it. Index 0 does not need to be proven in
    // range here: `SessionGetInputName` / `SessionGetOutputName` bounds-check
    // the index themselves and, on an out-of-range value, return a non-null
    // `OrtStatus` that `check` turns into a panic before any out-parameter is
    // touched -- so a wrong index is a defined, checked failure in this test,
    // not a soundness hole, and this justification does not rest on what a
    // different `#[test]` measured. Each call writes a NUL-terminated UTF-8
    // string, allocated by `alloc` and owned by us, into its out-parameter.
    unsafe {
        let status =
            (api.SessionGetInputName
                .expect("OrtApi::SessionGetInputName"))(session, 0, alloc, &mut in_name);
        check(api, status, "SessionGetInputName");
        let status = (api
            .SessionGetOutputName
            .expect("OrtApi::SessionGetOutputName"))(
            session, 0, alloc, &mut out_name
        );
        check(api, status, "SessionGetOutputName");
    }
    assert!(
        !in_name.is_null(),
        "SessionGetInputName reported success but returned null"
    );
    assert!(
        !out_name.is_null(),
        "SessionGetOutputName reported success but returned null"
    );

    // SAFETY: both pointers are non-null, NUL-terminated buffers just produced
    // by `alloc`. Each is copied into an owned `String` before being handed
    // back to the very allocator that produced it, and neither is read
    // afterwards. `alloc` is non-null and valid for the life of the process.
    let (in_name_str, out_name_str) = unsafe {
        let i = CStr::from_ptr(in_name).to_string_lossy().into_owned();
        let o = CStr::from_ptr(out_name).to_string_lossy().into_owned();
        let free = (*alloc).Free.expect("OrtAllocator::Free");
        free(alloc, in_name.cast());
        free(alloc, out_name.cast());
        (i, o)
    };
    eprintln!(
        "input[0] = {:?}  output[0] = {:?}",
        in_name_str, out_name_str
    );
    assert_eq!(in_name_str, "up_sampling2d_input:0");
    // Measured, not guessed: tf2onnx names the graph output after the terminal
    // `Identity` node it inserts, not after the Keras layer. So it is
    // `Identity:0`, NOT `up_sampling2d:0`. Both names are properties of this
    // model file, so a future ORT reporting something else is a finding about
    // the runtime -- not a reason to relax this.
    assert_eq!(out_name_str, "Identity:0");

    let in_name_c = CString::new(in_name_str).expect("an ONNX name has no interior NUL");
    let out_name_c = CString::new(out_name_str).expect("an ONNX name has no interior NUL");

    // --- the input tensor ---
    // `CreateTensorWithDataAsOrtValue` does NOT copy: `input` is the tensor's
    // backing store and must outlive `in_val`. It is declared here, released
    // last, and never moved or reallocated in between.
    let mut input = INPUT;
    let in_shape: [i64; 4] = [1, 2, 2, 3];

    let mut mem: *mut sys::OrtMemoryInfo = ptr::null_mut();
    // SAFETY: `CreateCpuMemoryInfo` takes only by-value enum newtypes and one
    // valid, unaliased out-parameter slot; it borrows nothing from us.
    unsafe {
        let status = (api
            .CreateCpuMemoryInfo
            .expect("OrtApi::CreateCpuMemoryInfo"))(
            sys::OrtAllocatorType::OrtArenaAllocator,
            sys::OrtMemType::OrtMemTypeDefault,
            &mut mem,
        );
        check(api, status, "CreateCpuMemoryInfo");
    }
    assert!(
        !mem.is_null(),
        "CreateCpuMemoryInfo reported success but returned null"
    );

    let mut in_val: *mut sys::OrtValue = ptr::null_mut();
    // SAFETY: `mem` is a live `OrtMemoryInfo` describing CPU memory, which is
    // where `input` lives. The declared byte length is computed from `input`'s
    // own length and element size, so it cannot exceed the buffer. `in_shape`
    // is a live array of exactly `in_shape.len()` `i64`s whose product (12)
    // equals the element count of `input`, and the element type named is `f32`,
    // which is `input`'s element type. `input` is not moved, resized or
    // borrowed elsewhere until `in_val` is released at the end of this test.
    unsafe {
        let status = (api
            .CreateTensorWithDataAsOrtValue
            .expect("OrtApi::CreateTensorWithDataAsOrtValue"))(
            mem,
            input.as_mut_ptr().cast::<c_void>(),
            std::mem::size_of_val(&input),
            in_shape.as_ptr(),
            in_shape.len(),
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut in_val,
        );
        check(api, status, "CreateTensorWithDataAsOrtValue");
    }
    assert!(
        !in_val.is_null(),
        "CreateTensorWithDataAsOrtValue reported success but returned null"
    );

    // --- run ---
    let input_names: [*const c_char; 1] = [in_name_c.as_ptr()];
    let inputs: [*const sys::OrtValue; 1] = [in_val];
    let output_names: [*const c_char; 1] = [out_name_c.as_ptr()];
    let mut outputs: [*mut sys::OrtValue; 1] = [ptr::null_mut()];
    // SAFETY: `session` is live. A null `OrtRunOptions` is documented as "use
    // the defaults". The two name arrays hold pointers into `in_name_c` /
    // `out_name_c`, which are alive for the whole call, and the lengths passed
    // are the arrays' own lengths. `inputs` holds the live `in_val`, and
    // `outputs` is a writable array of exactly `output_names.len()` slots that
    // ORT fills with values we then own and release below.
    unsafe {
        let status = (api.Run.expect("OrtApi::Run"))(
            session,
            ptr::null::<sys::OrtRunOptions>(),
            input_names.as_ptr(),
            inputs.as_ptr(),
            inputs.len(),
            output_names.as_ptr(),
            output_names.len(),
            outputs.as_mut_ptr(),
        );
        check(api, status, "Run");
    }
    let out_val = outputs[0];
    assert!(
        !out_val.is_null(),
        "Run reported success but produced no output value"
    );

    // --- the output's type and shape ---
    let mut info: *mut sys::OrtTensorTypeAndShapeInfo = ptr::null_mut();
    // SAFETY: `out_val` is the live tensor ORT just produced; `&mut info` is a
    // valid out-parameter slot for the newly created info object, which we own
    // and release below.
    unsafe {
        let status = (api
            .GetTensorTypeAndShape
            .expect("OrtApi::GetTensorTypeAndShape"))(out_val, &mut info);
        check(api, status, "GetTensorTypeAndShape");
    }
    assert!(
        !info.is_null(),
        "GetTensorTypeAndShape reported success but returned null"
    );

    let mut elem = sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    let mut n_dims: usize = 0;
    let mut n_elems: usize = 0;
    // SAFETY: `info` is live and owned by us; all three out-parameters are
    // valid, unaliased slots of exactly the declared types.
    unsafe {
        let status = (api
            .GetTensorElementType
            .expect("OrtApi::GetTensorElementType"))(info, &mut elem);
        check(api, status, "GetTensorElementType");
        let status =
            (api.GetDimensionsCount.expect("OrtApi::GetDimensionsCount"))(info, &mut n_dims);
        check(api, status, "GetDimensionsCount");
        let status = (api
            .GetTensorShapeElementCount
            .expect("OrtApi::GetTensorShapeElementCount"))(info, &mut n_elems);
        check(api, status, "GetTensorShapeElementCount");
    }
    assert_eq!(n_dims, 4, "an NHWC output has four dimensions");
    assert_eq!(
        elem,
        sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        "the output element type must be FLOAT; anything else means the element \
         type mapping in the bindings disagrees with the runtime"
    );
    assert_eq!(n_elems, EXPECTED_OUTPUT.len());

    let mut dims = vec![0i64; n_dims];
    // SAFETY: `info` is live; `dims` has exactly `n_dims` elements, which is
    // the length passed, so ORT writes only within it.
    unsafe {
        let status = (api.GetDimensions.expect("OrtApi::GetDimensions"))(
            info,
            dims.as_mut_ptr(),
            dims.len(),
        );
        check(api, status, "GetDimensions");
    }
    assert_eq!(
        dims,
        [1i64, 4, 4, 3],
        "a nearest-neighbour 2x upsample of NHWC [1, 2, 2, 3] is [1, 4, 4, 3]"
    );

    // --- the output's contents ---
    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: `out_val` is a live tensor; `&mut raw` is a valid out-parameter
    // slot. The pointer written back aliases storage ORT owns and keeps alive
    // until `out_val` is released.
    unsafe {
        let status = (api
            .GetTensorMutableData
            .expect("OrtApi::GetTensorMutableData"))(out_val, &mut raw);
        check(api, status, "GetTensorMutableData");
    }
    assert!(
        !raw.is_null(),
        "GetTensorMutableData reported success but returned null"
    );

    // SAFETY: `raw` points at `n_elems` contiguous elements of type `f32`.
    // `elem` was asserted above, before this call, to equal
    // `ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT`, and `n_elems` was asserted above,
    // also before this call, to equal `EXPECTED_OUTPUT.len()` -- both
    // preconditions this slice assumes are already established, not checked
    // afterwards. The storage belongs to `out_val`, which is still alive here,
    // and is copied into an owned `Vec` before anything is released.
    let out_data: Vec<f32> =
        unsafe { std::slice::from_raw_parts(raw.cast::<f32>(), n_elems).to_vec() };

    eprintln!("input  {:?} shape {:?}", input, in_shape);
    eprintln!("output {:?} shape {:?}", out_data, dims);

    assert_eq!(
        out_data, EXPECTED_OUTPUT,
        "every input pixel must reappear verbatim in a 2x2 block of the output; \
         this is the assertion that the low, stable vtable offsets exercised by \
         the sibling test cannot make"
    );

    // --- teardown, in reverse order of creation ---
    // The leak-on-failed-assertion trade is the same one documented at the
    // sibling test's teardown, and is likewise not a pattern for library code.
    //
    // SAFETY: every handle is non-null, was created through this vtable, is
    // released exactly once, and is not used again. `out_data` was copied out
    // before `out_val` is released, so nothing points into freed storage.
    // `input` outlives `in_val`, whose backing store it is. The default
    // allocator is deliberately absent: ORT owns it.
    unsafe {
        (api.ReleaseTensorTypeAndShapeInfo
            .expect("OrtApi::ReleaseTensorTypeAndShapeInfo"))(info);
        (api.ReleaseValue.expect("OrtApi::ReleaseValue"))(out_val);
        (api.ReleaseValue.expect("OrtApi::ReleaseValue"))(in_val);
        (api.ReleaseMemoryInfo.expect("OrtApi::ReleaseMemoryInfo"))(mem);
        (api.ReleaseSession.expect("OrtApi::ReleaseSession"))(session);
        (api.ReleaseSessionOptions
            .expect("OrtApi::ReleaseSessionOptions"))(opts);
        (api.ReleaseEnv.expect("OrtApi::ReleaseEnv"))(env);
    }
}
