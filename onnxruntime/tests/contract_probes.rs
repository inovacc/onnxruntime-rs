//! **T2-00 contract probes — measurements against the shipped DLL.**
//!
//! Four questions about ONNX Runtime's behaviour gate the Tier 2 design, and
//! none of them can be answered from `third_party/onnxruntime` at `da9b5e3`:
//! this crate does not link that source, it dynamically loads
//! `third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll`, and the
//! two have never been diffed. A behaviour read out of the vendored `.cc` is a
//! hypothesis about the binary, not evidence about it. Everything here executes
//! against the binary.
//!
//! # Why every test is `#[ignore]`d
//!
//! These are *probes*, not regression tests, and the distinction is load-bearing:
//!
//! * A regression test says "this must keep being true". None of these say that.
//!   They record what ONNX Runtime 1.28.0 does today so that six downstream tasks
//!   stop guessing. A future runtime that behaves differently would be a *finding*,
//!   not a defect in this crate — but a live test would report it as a defect in
//!   this crate.
//! * Three of them read `gpt2_past.onnx` out of the `third_party/onnxruntime`
//!   submodule, which `tests/data/README.md` establishes the default `cargo test`
//!   must never depend on. `#[ignore]` keeps a fresh clone that never ran
//!   `git submodule update --init` green.
//! * [`q3_alias_one_value_as_both_input_and_output`] deliberately does something the
//!   C API nowhere sanctions. If the runtime were to fault, an un-ignored test
//!   would take the whole `cargo test --workspace` run down with it rather than
//!   just itself.
//!
//! Run them deliberately:
//!
//! ```text
//! cargo test -p onnxruntime --test contract_probes -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # Instruments, and why each one can fail
//!
//! Two questions need to observe something the C API does not report.
//!
//! * **Q1** needs to know whether ONNX Runtime wrote into *the caller's* buffer.
//!   The output value is built with `CreateTensorWithDataAsOrtValue`, which
//!   **borrows** the caller's memory ("`ReleaseValue` won't release `p_data`",
//!   `onnxruntime_c_api.h:1894`), so the buffer address is known exactly. If
//!   `GetTensorMutableData` on the slot afterwards returns that same address and
//!   the sentinel bytes are gone, the runtime reused the caller's storage. There
//!   is no way for that to be true by accident.
//! * **Q2** needs to know whether a *failing* `Run` destroyed the caller's
//!   `OrtValue`. Pointer identity cannot answer it — a released pointer still
//!   compares equal to itself. So the output value is built with
//!   `CreateTensorAsOrtValue` through a **caller-supplied `OrtAllocator`**
//!   (`bindings.rs:769-806`), whose `Free` callback fires exactly when the runtime
//!   destroys the tensor. [`counting_allocator_sees_a_release`] is the control
//!   that proves the callback fires at all: without it, "`frees == 0`" would be
//!   indistinguishable from a dead instrument.

#![cfg(windows)]

use std::{
    alloc::Layout,
    ffi::{CStr, CString},
    fmt,
    os::raw::c_void,
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use onnxruntime::{
    LoggingLevel, Value,
    environment::Environment,
    ndarray::{Array2, ArrayD, IxDyn},
};
use onnxruntime_sys as sys;

// ===========================================================================
// Raw-FFI scaffolding
//
// The safe layer cannot express Q1, Q2 or Q3: `Session::run` hardcodes null
// output slots (`session.rs:753`) and never exposes the `OrtSession`. Dropping
// to `onnxruntime_sys` is the point of the exercise, not a shortcut around it.
// ===========================================================================

/// The loaded runtime's vtable.
///
/// `runtime()` is the same loader `onnxruntime::Session` goes through, so these
/// probes and the crate under test measure the *same* DLL — which is the whole
/// claim being made.
fn api() -> &'static sys::OrtApi {
    sys::runtime()
        .expect("the ONNX Runtime dynamic library must load; see .cargo/config.toml ORT_DYLIB_PATH")
        .api()
}

/// An `OrtStatus` turned into something printable, with the status released.
#[derive(Debug, Clone)]
struct OrtFailure {
    code: i32,
    message: String,
}

impl fmt::Display for OrtFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "code {} — {}", self.code, self.message)
    }
}

/// Consumes an `OrtStatusPtr`, releasing it.
fn check(status: sys::OrtStatusPtr) -> Result<(), OrtFailure> {
    if status.is_null() {
        return Ok(());
    }
    let api = api();
    // SAFETY: `status` is non-null here, so it is an `OrtStatus` the runtime just
    // handed this frame and that nothing has released yet. `GetErrorCode` and
    // `GetErrorMessage` only read it, and the message they return points into the
    // status' own storage, so it is copied out *before* `ReleaseStatus` runs.
    // Ownership ends at the `ReleaseStatus` below and the pointer is not used
    // again.
    unsafe {
        let code = api.GetErrorCode.unwrap()(status).0;
        let message = CStr::from_ptr(api.GetErrorMessage.unwrap()(status))
            .to_string_lossy()
            .into_owned();
        api.ReleaseStatus.unwrap()(status);
        Err(OrtFailure { code, message })
    }
}

fn expect(status: sys::OrtStatusPtr, what: &str) {
    if let Err(e) = check(status) {
        panic!("{what} failed: {e}");
    }
}

/// A NUL-terminated UTF-16 path, which is what `CreateSession` takes on Windows
/// (`bindings.rs:1687`, `model_path: *const wchar_t`, and `wchar_t` is
/// `c_ushort` at `:184`).
fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

/// A CPU `OrtMemoryInfo`, released on drop.
struct MemInfo(*mut sys::OrtMemoryInfo);

impl MemInfo {
    fn cpu(allocator: sys::OrtAllocatorType) -> Self {
        let mut out: *mut sys::OrtMemoryInfo = ptr::null_mut();
        // SAFETY: `out` is a live out-parameter owned by this frame. The two
        // enum arguments are `OrtAllocatorType`/`OrtMemType` values the bindings
        // declare (`bindings.rs:876-898`). Ownership of the returned
        // `OrtMemoryInfo` transfers to the `MemInfo` built below, whose `Drop`
        // releases it exactly once.
        expect(
            unsafe {
                api().CreateCpuMemoryInfo.unwrap()(
                    allocator,
                    sys::OrtMemType::OrtMemTypeDefault,
                    &mut out,
                )
            },
            "CreateCpuMemoryInfo",
        );
        assert!(!out.is_null(), "CreateCpuMemoryInfo returned null");
        MemInfo(out)
    }
}

impl Drop for MemInfo {
    fn drop(&mut self) {
        // SAFETY: `self.0` is the `OrtMemoryInfo` this type owns, non-null since
        // construction asserted it, and released exactly here — `MemInfo` is not
        // `Copy` or `Clone`, so no second owner exists.
        unsafe { api().ReleaseMemoryInfo.unwrap()(self.0) };
    }
}

/// A raw `OrtEnv` + `OrtSessionOptions` + `OrtSession`, released on drop.
///
/// Deliberately *not* built on `onnxruntime::Environment`: the safe type never
/// exposes its `OrtSession`, and these probes need it. Creating a second `OrtEnv`
/// alongside the crate's process-global one is sound because `OrtApis::CreateEnv`
/// hands back the one refcounted instance rather than a second environment, so
/// releasing either does not invalidate the other.
struct RawSession {
    session: *mut sys::OrtSession,
    options: *mut sys::OrtSessionOptions,
    env: *mut sys::OrtEnv,
}

impl RawSession {
    fn open(model: &Path, log_id: &str) -> Self {
        assert!(
            model.exists(),
            "fixture is missing: {}\n\
             (probes that read the submodule need `git submodule update --init`)",
            model.display()
        );
        let api = api();
        let log_id = CString::new(log_id).expect("log id has no interior NUL");
        let path = wide(model);

        let mut env: *mut sys::OrtEnv = ptr::null_mut();
        // SAFETY: `log_id` outlives the call and is NUL-terminated; `env` is a
        // live out-parameter this frame owns. Ownership of the returned `OrtEnv`
        // transfers to the `RawSession`, released once in `Drop`.
        expect(
            unsafe {
                api.CreateEnv.unwrap()(
                    sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
                    log_id.as_ptr(),
                    &mut env,
                )
            },
            "CreateEnv",
        );

        let mut options: *mut sys::OrtSessionOptions = ptr::null_mut();
        // SAFETY: `options` is a live out-parameter this frame owns; ownership of
        // the result transfers to the `RawSession` and is released once in `Drop`.
        expect(
            unsafe { api.CreateSessionOptions.unwrap()(&mut options) },
            "CreateSessionOptions",
        );

        let mut session: *mut sys::OrtSession = ptr::null_mut();
        // SAFETY: `env` and `options` are the live objects created just above.
        // `path` is a NUL-terminated UTF-16 buffer alive for the whole call, which
        // is what `*const wchar_t` means on Windows. `session` is a live
        // out-parameter this frame owns; ownership transfers to the `RawSession`.
        expect(
            unsafe { api.CreateSession.unwrap()(env, path.as_ptr(), options, &mut session) },
            "CreateSession",
        );

        RawSession {
            session,
            options,
            env,
        }
    }
}

impl Drop for RawSession {
    fn drop(&mut self) {
        let api = api();
        // SAFETY: each pointer is the object this type created and solely owns,
        // released exactly once here, in the reverse of creation order so the
        // session is gone before the environment it was created against.
        unsafe {
            api.ReleaseSession.unwrap()(self.session);
            api.ReleaseSessionOptions.unwrap()(self.options);
            api.ReleaseEnv.unwrap()(self.env);
        }
    }
}

/// The element types these probes feed.
trait Elem: Copy {
    const ONNX: sys::ONNXTensorElementDataType;
}

impl Elem for f32 {
    const ONNX: sys::ONNXTensorElementDataType =
        sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

impl Elem for i64 {
    const ONNX: sys::ONNXTensorElementDataType =
        sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
}

impl Elem for i32 {
    const ONNX: sys::ONNXTensorElementDataType =
        sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
}

/// A tensor over a **caller-owned** buffer.
///
/// The buffer is a `Box<[T]>` rather than a `Vec<T>`: moving the box moves only
/// the fat pointer, never the heap allocation, so the address handed to
/// `CreateTensorWithDataAsOrtValue` stays valid without depending on `Vec`'s move
/// semantics. That address is the instrument for Q1.
struct Borrowed<T: Elem> {
    value: *mut sys::OrtValue,
    /// Cleared when ownership of `value` has passed elsewhere (or been taken by
    /// the runtime), so `Drop` does not release it twice.
    owns_value: bool,
    data: Box<[T]>,
}

impl<T: Elem> Borrowed<T> {
    fn new(mem: &MemInfo, data: Vec<T>, shape: &[i64]) -> Self {
        let mut data = data.into_boxed_slice();
        let byte_len = size_of_val(&*data);
        let data_ptr = data.as_mut_ptr().cast::<c_void>();
        let mut value: *mut sys::OrtValue = ptr::null_mut();
        // SAFETY: `mem.0` is a live `OrtMemoryInfo` borrowed for this call and
        // beyond. `data_ptr`/`byte_len` describe `data`'s allocation exactly, and
        // `data` is moved into the returned struct, which is dropped only after
        // `ReleaseValue` — necessary because the runtime borrows this buffer and
        // never frees it. `shape` outlives the call and has exactly `shape.len()`
        // entries. `value` is a live out-parameter this frame owns.
        expect(
            unsafe {
                api().CreateTensorWithDataAsOrtValue.unwrap()(
                    mem.0,
                    data_ptr,
                    byte_len,
                    shape.as_ptr(),
                    shape.len(),
                    T::ONNX,
                    &mut value,
                )
            },
            "CreateTensorWithDataAsOrtValue",
        );
        assert!(!value.is_null());
        Borrowed {
            value,
            owns_value: true,
            data,
        }
    }

    fn buffer_addr(&self) -> usize {
        self.data.as_ptr() as usize
    }
}

impl<T: Elem> Drop for Borrowed<T> {
    fn drop(&mut self) {
        if self.owns_value {
            // SAFETY: `owns_value` is true exactly while this type is the sole
            // owner of `value`, which construction asserted is non-null. It is
            // released once here; the buffer behind it is dropped afterwards, by
            // field-drop order, which is the order the C API requires.
            unsafe { api().ReleaseValue.unwrap()(self.value) };
        }
    }
}

// ---------------------------------------------------------------------------
// The Q2 instrument: an `OrtAllocator` that counts frees.
//
// This is the THIRD copy of this instrument, and the only one that stays a copy.
// The two in-crate copies -- `src/session.rs`'s tests and `src/io_binding.rs`'s
// tests -- were collapsed into `crate::counting_allocator` in the Plan 3 final
// review. This file cannot use that module: it is an integration test, so it
// links against `onnxruntime` the way any external consumer does and can reach
// only `pub` items, while `counting_allocator` is `#[cfg(test)] pub(crate)`.
// Making it reachable from here would mean publishing a test instrument as
// public API, which is a worse trade than one duplicate.
//
// So: if `src/counting_allocator.rs` changes in a way that matters -- the
// header size, the `Reserve` wiring, the `#[repr(C)]` layout argument -- this
// copy has to be updated by hand. Nothing enforces that.
// ---------------------------------------------------------------------------

/// Bytes reserved ahead of every block so `Free` can rebuild the `Layout`.
///
/// 64 rather than 8 so the pointer handed to ONNX Runtime keeps 64-byte
/// alignment, which is what its own CPU allocator provides.
const HEADER: usize = 64;

/// A caller-supplied `OrtAllocator` that counts what the runtime does with it.
///
/// `#[repr(C)]` with `base` first is load-bearing: ONNX Runtime is handed
/// `&mut base` and passes it back as `this_`, so casting `this_` to
/// `*const CountingAllocator` is only valid because the two share an address.
#[repr(C)]
struct CountingAllocator {
    base: sys::OrtAllocator,
    allocs: AtomicUsize,
    frees: AtomicUsize,
    info: *const sys::OrtMemoryInfo,
}

/// Allocates through Rust's allocator with the size in a header.
///
/// # Safety
///
/// The returned pointer must be freed only by [`header_free`].
unsafe fn header_alloc(size: usize) -> *mut c_void {
    let Ok(layout) = Layout::from_size_align(size + HEADER, HEADER) else {
        return ptr::null_mut();
    };
    // SAFETY: `layout` has a non-zero size, since `HEADER` is 64.
    let base = unsafe { std::alloc::alloc(layout) };
    if base.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `base` points at `size + HEADER` writable bytes aligned to 64, so
    // the first `size_of::<usize>()` of them are a valid place for the length,
    // and `base + HEADER` is in bounds.
    unsafe {
        base.cast::<usize>().write(size);
        base.add(HEADER).cast::<c_void>()
    }
}

/// # Safety
///
/// `p` must be null or a pointer [`header_alloc`] returned and that has not been
/// freed.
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

unsafe extern "C" fn ca_alloc(this_: *mut sys::OrtAllocator, size: usize) -> *mut c_void {
    // SAFETY: ONNX Runtime only ever passes back the pointer it was given, which
    // is `&mut CountingAllocator::base`; `base` is the first field of a
    // `#[repr(C)]` struct, so that address is the struct's address. The struct
    // outlives every value allocated through it, which is what the C API requires
    // of a caller-supplied allocator (`bindings.rs:766`).
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.allocs.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the result is only ever released through `ca_free`, which calls
    // `header_free`.
    unsafe { header_alloc(size) }
}

unsafe extern "C" fn ca_free(this_: *mut sys::OrtAllocator, p: *mut c_void) {
    // SAFETY: as in `ca_alloc`.
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.frees.fetch_add(1, Ordering::SeqCst);
    // SAFETY: ONNX Runtime passes back a pointer this allocator returned from
    // `ca_alloc`, i.e. from `header_alloc`, and does so once per block.
    unsafe { header_free(p) };
}

unsafe extern "C" fn ca_info(this_: *const sys::OrtAllocator) -> *const sys::OrtMemoryInfo {
    // SAFETY: as in `ca_alloc`.
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.info
}

impl CountingAllocator {
    fn boxed(mem: &MemInfo) -> Box<Self> {
        Box::new(CountingAllocator {
            base: sys::OrtAllocator {
                version: sys::ORT_API_VERSION,
                Alloc: Some(ca_alloc),
                Free: Some(ca_free),
                Info: Some(ca_info),
                // Same signature as `Alloc`; ONNX Runtime falls back to `Alloc`
                // when this is null, so pointing both at one function keeps the
                // counters describing one pool.
                Reserve: Some(ca_alloc),
                GetStats: None,
                AllocOnStream: None,
                Shrink: None,
            },
            allocs: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
            info: mem.0,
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

/// A tensor whose storage the *runtime* allocated, through `alloc`.
fn alloc_tensor(
    alloc: &mut CountingAllocator,
    shape: &[i64],
    ty: sys::ONNXTensorElementDataType,
) -> *mut sys::OrtValue {
    let mut value: *mut sys::OrtValue = ptr::null_mut();
    let alloc_ptr = alloc.as_ort();
    // SAFETY: `alloc_ptr` is the `OrtAllocator` view of a `CountingAllocator` that
    // outlives every value allocated through it (it is a `Box` held by the calling
    // test frame). `shape` outlives the call and has `shape.len()` entries.
    // `value` is a live out-parameter this frame owns; the caller releases the
    // result exactly once.
    expect(
        unsafe {
            api().CreateTensorAsOrtValue.unwrap()(
                alloc_ptr,
                shape.as_ptr(),
                shape.len(),
                ty,
                &mut value,
            )
        },
        "CreateTensorAsOrtValue",
    );
    assert!(!value.is_null());
    value
}

// ---------------------------------------------------------------------------
// Reading an OrtValue back
// ---------------------------------------------------------------------------

/// `(element type as int, dimensions)`.
fn describe(value: *const sys::OrtValue) -> (i32, Vec<i64>) {
    let api = api();
    let mut info: *mut sys::OrtTensorTypeAndShapeInfo = ptr::null_mut();
    // SAFETY: `value` is a live `OrtValue` the caller still owns, and `info` is a
    // live out-parameter this frame owns. Every read below is on `info` while it
    // is alive, and it is released once at the end of this function.
    unsafe {
        expect(
            api.GetTensorTypeAndShape.unwrap()(value, &mut info),
            "GetTensorTypeAndShape",
        );
        let mut ty = sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        expect(
            api.GetTensorElementType.unwrap()(info, &mut ty),
            "GetTensorElementType",
        );
        let mut rank = 0usize;
        expect(
            api.GetDimensionsCount.unwrap()(info, &mut rank),
            "GetDimensionsCount",
        );
        let mut dims = vec![0i64; rank];
        if rank > 0 {
            expect(
                api.GetDimensions.unwrap()(info, dims.as_mut_ptr(), rank),
                "GetDimensions",
            );
        }
        api.ReleaseTensorTypeAndShapeInfo.unwrap()(info);
        (ty.0, dims)
    }
}

/// The address of a tensor's data. This is the Q1 instrument.
fn data_addr(value: *mut sys::OrtValue) -> usize {
    let mut p: *mut c_void = ptr::null_mut();
    // SAFETY: `value` is a live `OrtValue` of tensor type that the caller owns,
    // and `p` is a live out-parameter this frame owns. Only the *address* is
    // taken; nothing is read through it here.
    expect(
        unsafe { api().GetTensorMutableData.unwrap()(value, &mut p) },
        "GetTensorMutableData",
    );
    p as usize
}

/// Writes `v` into every one of a tensor's `n` `f32` elements.
///
/// Used to sentinel a buffer the *runtime* allocated (through the counting
/// allocator), where there is no caller-owned `Box<[f32]>` to inspect.
fn fill_f32(value: *mut sys::OrtValue, n: usize, v: f32) {
    let mut p: *mut c_void = ptr::null_mut();
    // SAFETY: `value` is a live `FLOAT` tensor owned by the caller, so
    // `GetTensorMutableData` yields a run of `element_count` writable, aligned
    // `f32`s; `n` is taken from that tensor's own shape at every call site, so
    // the slice is in bounds.
    unsafe {
        expect(
            api().GetTensorMutableData.unwrap()(value, &mut p),
            "GetTensorMutableData",
        );
        std::slice::from_raw_parts_mut(p.cast::<f32>(), n).fill(v);
    }
}

/// How many of a tensor's `n` `f32` elements still equal `v`.
fn count_f32_equal(value: *mut sys::OrtValue, n: usize, v: f32) -> usize {
    let mut p: *mut c_void = ptr::null_mut();
    // SAFETY: as in `fill_f32`, and read-only.
    unsafe {
        expect(
            api().GetTensorMutableData.unwrap()(value, &mut p),
            "GetTensorMutableData",
        );
        std::slice::from_raw_parts(p.cast::<f32>(), n)
            .iter()
            .filter(|x| **x == v)
            .count()
    }
}

/// One `Run`, with caller-controlled output slots and the default run options.
fn raw_run(
    session: *mut sys::OrtSession,
    inputs: &[(&CStr, *const sys::OrtValue)],
    output_names: &[&CStr],
    slots: &mut [*mut sys::OrtValue],
) -> Result<(), OrtFailure> {
    // SAFETY: null is what this function's own contract passes on, and the C API
    // documents it as "will use a default ::OrtRunOptions"
    // (`onnxruntime_c_api.h:1412`). There is no object to keep alive.
    unsafe { raw_run_with_options(session, ptr::null(), inputs, output_names, slots) }
}

/// One `Run`, with caller-controlled output slots **and** caller-controlled run
/// options.
///
/// # Safety
///
/// `run_options` must be either null -- the C API's "use a default
/// ::OrtRunOptions" (`onnxruntime_c_api.h:1412`) -- or a live `OrtRunOptions`
/// that stays valid for the whole of this call. Another thread setting its
/// terminate flag concurrently is *not* a violation of that: it is the
/// documented use of these options (`:1854`), which is why `Run` takes them as
/// `const*` (`:1424`).
unsafe fn raw_run_with_options(
    session: *mut sys::OrtSession,
    run_options: *const sys::OrtRunOptions,
    inputs: &[(&CStr, *const sys::OrtValue)],
    output_names: &[&CStr],
    slots: &mut [*mut sys::OrtValue],
) -> Result<(), OrtFailure> {
    assert_eq!(output_names.len(), slots.len());
    let in_names: Vec<*const i8> = inputs.iter().map(|(n, _)| n.as_ptr()).collect();
    let in_values: Vec<*const sys::OrtValue> = inputs.iter().map(|(_, v)| *v).collect();
    let out_names: Vec<*const i8> = output_names.iter().map(|n| n.as_ptr()).collect();
    // SAFETY: `session` is a live `OrtSession` the caller owns for the duration of
    // this call, and `run_options` is null or live for it, which is this
    // function's own contract. The three pointer arrays and the slot array are
    // locals of this frame, alive across the call, and each length argument is
    // exactly the array it describes. The `CStr`s the name pointers borrow are
    // owned by the caller and outlive the call.
    check(unsafe {
        api().Run.unwrap()(
            session,
            run_options,
            in_names.as_ptr(),
            in_values.as_ptr(),
            in_values.len(),
            out_names.as_ptr(),
            out_names.len(),
            slots.as_mut_ptr(),
        )
    })
}

// ---------------------------------------------------------------------------
// Run options, raw — the T2-02 half of Q2
// ---------------------------------------------------------------------------

/// A raw `OrtRunOptions`, released on drop.
///
/// Deliberately not `onnxruntime::RunOptions`: the safe type never exposes its
/// pointer, and these probes hand it straight to `Run` alongside slots the safe
/// layer will not let them control.
struct RawRunOptions(*mut sys::OrtRunOptions);

impl RawRunOptions {
    fn new() -> Self {
        let mut out: *mut sys::OrtRunOptions = ptr::null_mut();
        // SAFETY: `out` is a live out-parameter this frame owns, and
        // `CreateRunOptions` is declared `_Outptr_ OrtRunOptions** out`
        // (`onnxruntime_c_api.h:1785`), so it only writes through it. Ownership
        // transfers to the `RawRunOptions`, released once in `Drop`.
        expect(
            unsafe { api().CreateRunOptions.unwrap()(&mut out) },
            "CreateRunOptions",
        );
        assert!(!out.is_null(), "CreateRunOptions returned null");
        RawRunOptions(out)
    }

    fn terminate(&self) -> RawTerminate {
        RawTerminate(self.0)
    }

    fn unset_terminate(&self) {
        // SAFETY: `self.0` is the live `OrtRunOptions` this type owns; the call
        // writes exactly one field (`core/framework/run_options.cc:56-59`).
        expect(
            unsafe { api().RunOptionsUnsetTerminate.unwrap()(self.0) },
            "RunOptionsUnsetTerminate",
        );
    }
}

impl Drop for RawRunOptions {
    fn drop(&mut self) {
        // SAFETY: `self.0` is the `OrtRunOptions` this type owns, non-null since
        // construction asserted it, released exactly once here. Every
        // `RawTerminate` taken from it is a `Copy` handle held only by threads
        // this frame joins before returning, so none outlives this.
        unsafe { api().ReleaseRunOptions.unwrap()(self.0) };
    }
}

/// The terminate capability of a [`RawRunOptions`], as a `Send` value.
///
/// The mirror of `onnxruntime::TerminateHandle`, minus the `Arc` — the probes
/// that use one always join the thread holding it before the `RawRunOptions`
/// drops, so lifetime is established by `join` rather than by refcount.
#[derive(Clone, Copy)]
struct RawTerminate(*mut sys::OrtRunOptions);

// SAFETY: this asserts only that the terminate capability may be moved to
// another thread. `onnxruntime_c_api.h:1854` states exactly that: "If a
// currently executing session needs to be force terminated, this can be called
// from another thread to force it to fail with an error." The type exposes one
// method, which makes that one call and nothing else, and the object it points
// at is kept alive by the `RawRunOptions` in the frame that joins the thread.
unsafe impl Send for RawTerminate {}

impl RawTerminate {
    fn fire(self) {
        // SAFETY: `self.0` is the live `OrtRunOptions` of the `RawRunOptions`
        // this handle came from, which the spawning frame keeps alive until it
        // has joined this thread. `RunOptionsSetTerminate` writes one field
        // (`core/framework/run_options.cc:51-53`), concurrently with a `Run`
        // reading the same options — which is the documented use above.
        expect(
            unsafe { api().RunOptionsSetTerminate.unwrap()(self.0) },
            "RunOptionsSetTerminate",
        );
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A model inside the pinned `third_party/onnxruntime` submodule.
///
/// Only reachable from `#[ignore]`d probes: `tests/data/README.md` establishes
/// that the default `cargo test` must not need the submodule.
///
/// # Why this canonicalizes, and why that is not cosmetic
///
/// The path is handed to `CreateSession` as a plain UTF-16 string
/// (`session.rs:222-253`, and [`RawSession::open`] below), and ONNX Runtime opens
/// it with the Win32 API's ordinary rules — where a path of 260 characters or
/// more is refused outright. Rust's own `std::fs` does **not** share that limit:
/// it rewrites long paths into the `\\?\` verbatim form before every syscall, so
/// `Path::exists` answers `true` for a file `CreateSession` then reports as
/// "File doesn't exist" (`docs/BUGS.md` BUG-005).
///
/// Building the path as `CARGO_MANIFEST_DIR` + `..` + `third_party/onnxruntime`
/// made that gap 15 characters wider than it needed to be: the `\onnxruntime\..`
/// round-trip is carried in the string all the way to the C API, because nothing
/// ever resolves it. So the base is taken from the manifest directory's *parent*
/// rather than by appending `..`, and the whole path is then canonicalized —
/// which on Windows also returns the `\\?\` form, removing the 260-character
/// ceiling rather than merely moving the fixtures under it.
///
/// `canonicalize` fails when the file is not there, which is exactly the case
/// every caller already reports by hand ("run `git submodule update --init`").
/// The un-canonicalized path is returned in that case so those messages keep
/// naming a path a human can act on.
fn submodule_model(relative: &str) -> PathBuf {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("CARGO_MANIFEST_DIR is a crate directory, so it has a parent");
    let raw = workspace_root
        .join("third_party/onnxruntime")
        .join(relative);
    match std::fs::canonicalize(&raw) {
        Ok(canonical) => canonical,
        Err(_) => raw,
    }
}

/// The model's declared input and output names, read through the safe API rather
/// than hardcoded, so a fixture swap is reported instead of silently mis-fed.
fn model_io(model: &Path) -> (Vec<String>, Vec<String>) {
    let environment = Environment::builder()
        .with_name("contract_probe_io")
        .with_log_level(LoggingLevel::Warning)
        .build()
        .expect("environment");
    let session = environment
        .new_session_builder()
        .expect("session builder")
        .with_model_from_file(model)
        .unwrap_or_else(|e| panic!("loading {}: {e}", model.display()));
    (
        session.inputs.iter().map(|i| i.name.clone()).collect(),
        session.outputs.iter().map(|o| o.name.clone()).collect(),
    )
}

const SENTINEL: f32 = -987.654;

fn sentinels_left(data: &[f32]) -> usize {
    data.iter().filter(|v| **v == SENTINEL).count()
}

// ===========================================================================
// Instrument controls
// ===========================================================================

/// **The Q2 instrument must be able to report a release.**
///
/// `frees == 0` after a failing `Run` means nothing unless `Free` demonstrably
/// fires when the runtime *does* destroy a tensor. This is that demonstration,
/// and it is deliberately the plainest possible one: allocate through the
/// counting allocator, release, count.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored"]
fn counting_allocator_sees_a_release() {
    let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);
    let mut alloc = CountingAllocator::boxed(&mem);

    let value = alloc_tensor(
        &mut alloc,
        &[1, 26],
        sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    );
    let after_create = (alloc.allocs(), alloc.frees());
    // SAFETY: `value` is the `OrtValue` `alloc_tensor` just produced, owned by
    // this frame and released exactly here.
    unsafe { api().ReleaseValue.unwrap()(value) };
    let after_release = (alloc.allocs(), alloc.frees());

    println!("after CreateTensorAsOrtValue: allocs={after_create:?} (allocs, frees)");
    println!("after ReleaseValue:           allocs={after_release:?} (allocs, frees)");

    assert_eq!(
        after_create.0, 1,
        "CreateTensorAsOrtValue must allocate through the caller's allocator"
    );
    assert_eq!(after_create.1, 0, "nothing is freed by creation alone");
    assert_eq!(
        after_release.1, 1,
        "ReleaseValue must reach the caller's Free — without this the Q2 \
         instrument cannot report a release and its result is void"
    );
}

// ===========================================================================
// Q1 — does exact-shape output reuse actually hold?
// ===========================================================================

/// **Q1.** Hand `Run` a pre-allocated output slot and record what happens for an
/// exact shape, an oversized one, a same-element-count-different-shape one and an
/// undersized one.
///
/// The fixture is `test_voice_commands/model.onnx` because both its shapes are
/// fully static — `input_1 FLOAT [1, 6]` → `dense_1 FLOAT [1, 26]`
/// (`tests/data/README.md`) — so "the shape the kernel computed" is not itself in
/// question.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored"]
fn q1_preallocated_output_shapes() {
    let model = data_dir().join("test_voice_commands/model.onnx");
    let (inputs, outputs) = model_io(&model);
    println!("model inputs={inputs:?} outputs={outputs:?}");
    assert_eq!(inputs.len(), 1);
    assert_eq!(outputs.len(), 1);
    let in_name = CString::new(inputs[0].as_str()).unwrap();
    let out_name = CString::new(outputs[0].as_str()).unwrap();

    let session = RawSession::open(&model, "q1");

    // Both allocator types, because `OrtMemoryInfo` equality includes the
    // allocator type in some ONNX Runtime versions and the crate's own `Value`
    // uses `OrtArenaAllocator` (`value.rs:331`). If the answer differs between
    // them, that is itself the finding.
    for (alloc_label, alloc_ty) in [
        (
            "OrtArenaAllocator",
            sys::OrtAllocatorType::OrtArenaAllocator,
        ),
        (
            "OrtDeviceAllocator",
            sys::OrtAllocatorType::OrtDeviceAllocator,
        ),
    ] {
        let mem = MemInfo::cpu(alloc_ty);
        for (label, shape, len) in [
            ("exact          [1, 26]", vec![1i64, 26], 26usize),
            ("oversized      [1, 64]", vec![1, 64], 64),
            ("same count     [2, 13]", vec![2, 13], 26),
            ("undersized     [1, 10]", vec![1, 10], 10),
        ] {
            let input = Borrowed::new(&mem, vec![0.25f32; 6], &[1, 6]);
            let mut pre = Borrowed::new(&mem, vec![SENTINEL; len], &shape);
            let pre_value = pre.value;
            let pre_buffer = pre.buffer_addr();
            let mut slots = [pre_value];

            let result = raw_run(
                session.session,
                &[(in_name.as_c_str(), input.value.cast_const())],
                &[out_name.as_c_str()],
                &mut slots,
            );
            let slot_after = slots[0];

            print!("[{alloc_label}] {label}: ");
            match &result {
                Ok(()) => print!("Run OK   "),
                Err(_) => print!("Run ERR  "),
            }
            print!(
                "slot {}",
                if slot_after == pre_value {
                    "unchanged".to_owned()
                } else if slot_after.is_null() {
                    "NULLED".to_owned()
                } else {
                    format!("REPLACED ({pre_value:p} -> {slot_after:p})")
                }
            );
            if let Err(e) = &result {
                println!();
                println!("      error: {e}");
            } else {
                let same_buffer = data_addr(slot_after) == pre_buffer;
                let left = sentinels_left(&pre.data);
                println!(
                    ", data addr {} caller buffer, {left}/{len} sentinels left, shape {:?}",
                    if same_buffer { "==" } else { "!=" },
                    describe(slot_after.cast_const()).1
                );
                if same_buffer && left == 0 {
                    println!("      first 4 outputs: {:?}", &pre.data[..4.min(len)]);
                }
            }

            // Ownership bookkeeping. If the runtime replaced the slot it is not
            // documented whether the value it displaced was released, so the
            // probe deliberately leaks the caller's `OrtValue` rather than risk a
            // double free: a leaked 40-byte object in an `#[ignore]`d probe costs
            // nothing, a double free costs the truth of every other line here.
            if slot_after != pre_value {
                pre.owns_value = false;
                if !slot_after.is_null() {
                    // SAFETY: a non-null slot the runtime wrote is an `OrtValue`
                    // it allocated and handed to this frame, which nothing else
                    // owns; it is released exactly once here.
                    unsafe { api().ReleaseValue.unwrap()(slot_after) };
                }
            }
        }
    }
}

/// **Q1, continued — the case that actually matters.**
///
/// [`q1_preallocated_output_shapes`] uses a model whose output shape is fully
/// static, so every rejection there comes from *pre-run* validation and the
/// `execution_frame` path is never reached. A KV cache is the opposite: every
/// interesting dimension is symbolic, pre-run validation cannot judge it, and the
/// only thing standing between a reused buffer and a wrong answer is the
/// shape comparison inside the frame.
///
/// `bert_toy_optimized.onnx` declares `prediction_scores FLOAT [batch,
/// max_seq_len_in_batch, 99]` (`tests/data/README.md`), so feeding a different
/// sequence length against the same pre-allocated output is exactly that case.
/// The counting allocator is used for the output so the same run also answers
/// "does the rejection release the caller's value?".
#[test]
#[ignore = "T2-00 contract probe; run with --ignored"]
fn q1b_preallocated_output_with_dynamic_shape() {
    let model = data_dir().join("bert_toy_optimized.onnx");
    let (inputs, outputs) = model_io(&model);
    let in_names: Vec<CString> = inputs
        .iter()
        .map(|n| CString::new(n.as_str()).unwrap())
        .collect();
    let out_names: Vec<CString> = outputs
        .iter()
        .map(|n| CString::new(n.as_str()).unwrap())
        .collect();
    let session = RawSession::open(&model, "q1b");
    let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);

    const PRE_SEQ: i64 = 4;
    const VOCAB_SAFE_TOKEN: i64 = 1;

    for (label, feed_seq) in [
        ("shape matches the pre-allocated one   seq 4", 4i64),
        ("computed shape GROWS past it          seq 5", 5),
        ("computed shape SHRINKS below it       seq 3", 3),
    ] {
        let n = usize::try_from(feed_seq).unwrap();
        let ids = Borrowed::new(&mem, vec![VOCAB_SAFE_TOKEN; n], &[1, feed_seq]);
        let types = Borrowed::new(&mem, vec![0i64; n], &[1, feed_seq]);
        let mask = Borrowed::new(&mem, vec![1i64; n], &[1, feed_seq]);

        let mut alloc = CountingAllocator::boxed(&mem);
        let elements = usize::try_from(PRE_SEQ).unwrap() * 99;
        let pre = alloc_tensor(
            &mut alloc,
            &[1, PRE_SEQ, 99],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        fill_f32(pre, elements, SENTINEL);
        let pre_data = data_addr(pre);
        let frees_before = alloc.frees();
        let mut slots = [pre, ptr::null_mut()];

        let result = raw_run(
            session.session,
            &[
                (in_names[0].as_c_str(), ids.value.cast_const()),
                (in_names[1].as_c_str(), types.value.cast_const()),
                (in_names[2].as_c_str(), mask.value.cast_const()),
            ],
            &out_names.iter().map(|n| n.as_c_str()).collect::<Vec<_>>(),
            &mut slots,
        );
        let freed = alloc.frees() - frees_before;

        println!("Q1b pre-allocated [1, {PRE_SEQ}, 99], {label}:");
        match &result {
            Ok(()) => println!("  Run OK"),
            Err(e) => println!("  Run failed: {e}"),
        }
        println!(
            "  slot: {}, Free calls on the caller's allocator during Run: {freed}",
            if slots[0] == pre {
                "unchanged".to_owned()
            } else if slots[0].is_null() {
                "NULLED".to_owned()
            } else {
                format!("REPLACED ({pre:p} -> {:p})", slots[0])
            }
        );
        if freed == 0 && slots[0] == pre {
            let left = count_f32_equal(pre, elements, SENTINEL);
            println!(
                "  caller's buffer: still at {:#x} ({}), {left}/{elements} sentinels left",
                data_addr(pre),
                if data_addr(pre) == pre_data {
                    "same address"
                } else {
                    "MOVED"
                }
            );
        }
        if !slots[1].is_null() {
            // SAFETY: a non-null second slot holds an `OrtValue` the runtime
            // allocated into a slot this frame owns; released exactly once here.
            unsafe { api().ReleaseValue.unwrap()(slots[1]) };
        }
        release_unless_taken(pre, slots[0], freed);
    }
}

// ===========================================================================
// Q2 — a non-null output slot plus a FAILING Run
// ===========================================================================

/// **Q2.** Does a failing `Run` leave, replace or release the caller's
/// `OrtValue`? This gates T2-04.
///
/// Two failures are probed because they are not the same event:
///
/// * a **pre-execution** failure — a wrong input shape, rejected by
///   `ValidateInputs` before any execution frame exists;
/// * a **mid-execution** failure — a token id outside the embedding table, which
///   only a running `Gather` kernel can detect, i.e. after the frame has been
///   built from the caller's fetches.
///
/// If the two disagree, only the second one bounds what T2-04 may assume.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored"]
fn q2_failing_run_with_non_null_output_slot() {
    // ---- pre-execution failure -------------------------------------------
    {
        let model = data_dir().join("test_voice_commands/model.onnx");
        let (inputs, outputs) = model_io(&model);
        let in_name = CString::new(inputs[0].as_str()).unwrap();
        let out_name = CString::new(outputs[0].as_str()).unwrap();
        let session = RawSession::open(&model, "q2_early");

        let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);
        let mut alloc = CountingAllocator::boxed(&mem);
        // [1, 7] where the model declares [1, 6].
        let bad = Borrowed::new(&mem, vec![0.25f32; 7], &[1, 7]);
        let pre = alloc_tensor(
            &mut alloc,
            &[1, 26],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        let frees_before = alloc.frees();
        let mut slots = [pre];

        let result = raw_run(
            session.session,
            &[(in_name.as_c_str(), bad.value.cast_const())],
            &[out_name.as_c_str()],
            &mut slots,
        );
        report_failure_case("pre-execution (wrong input shape)", &result, pre, slots[0]);
        let freed = alloc.frees() - frees_before;
        println!("  caller allocator Free calls during the failing Run: {freed}");
        readback_if_intact(pre, slots[0], freed);
        assert!(
            result.is_err(),
            "the wrong-shape feed must fail, or this probe measures nothing"
        );
        release_unless_taken(pre, slots[0], freed);
    }

    // ---- mid-execution failure -------------------------------------------
    {
        let model = data_dir().join("bert_toy_optimized.onnx");
        let (inputs, outputs) = model_io(&model);
        println!("bert_toy inputs={inputs:?} outputs={outputs:?}");
        let session = RawSession::open(&model, "q2_mid");

        let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);
        let mut alloc = CountingAllocator::boxed(&mem);

        // Token ids must be in 0..99 (`word_embeddings.weight` is [99, 32],
        // tests/data/README.md). 5_000 is not, so `Gather` fails — after the
        // execution frame has been built from the caller's fetches.
        const SEQ: usize = 4;
        let ids = Borrowed::new(&mem, vec![5_000i64; SEQ], &[1, SEQ as i64]);
        let zeros_a = Borrowed::new(&mem, vec![0i64; SEQ], &[1, SEQ as i64]);
        let zeros_b = Borrowed::new(&mem, vec![1i64; SEQ], &[1, SEQ as i64]);
        let names: Vec<CString> = inputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let out_names: Vec<CString> = outputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();

        // Output 0 is `prediction_scores FLOAT [batch, seq, 99]`; pre-allocate it
        // at the shape this feed implies. Output 1 is left null, so the same run
        // carries both an owned and an unowned slot.
        let pre = alloc_tensor(
            &mut alloc,
            &[1, SEQ as i64, 99],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        let frees_before = alloc.frees();
        let mut slots = [pre, ptr::null_mut()];

        let result = raw_run(
            session.session,
            &[
                (names[0].as_c_str(), ids.value.cast_const()),
                (names[1].as_c_str(), zeros_a.value.cast_const()),
                (names[2].as_c_str(), zeros_b.value.cast_const()),
            ],
            &out_names.iter().map(|n| n.as_c_str()).collect::<Vec<_>>(),
            &mut slots,
        );
        report_failure_case(
            "mid-execution (Gather out of bounds)",
            &result,
            pre,
            slots[0],
        );
        let freed = alloc.frees() - frees_before;
        println!("  caller allocator Free calls during the failing Run: {freed}");
        readback_if_intact(pre, slots[0], freed);
        println!(
            "  the second, NULL slot after the failing Run: {}",
            if slots[1].is_null() {
                "still null".to_owned()
            } else {
                format!(
                    "written ({:p}) — the runtime allocated into it anyway",
                    slots[1]
                )
            }
        );
        if result.is_ok() {
            println!(
                "  NOTE: this feed did NOT fail. The mid-execution half of Q2 is therefore \
                 UNMEASURED, not answered."
            );
        }
        // The unowned slot has to be released whatever the outcome.
        if !slots[1].is_null() {
            // SAFETY: a non-null slot the runtime wrote is an `OrtValue` it
            // allocated into a slot this frame owns; nothing else owns it and it
            // is released exactly once here.
            unsafe { api().ReleaseValue.unwrap()(slots[1]) };
        }
        release_unless_taken(pre, slots[0], freed);
    }
}

fn report_failure_case(
    label: &str,
    result: &Result<(), OrtFailure>,
    pre: *mut sys::OrtValue,
    slot_after: *mut sys::OrtValue,
) {
    println!("Q2 {label}:");
    match result {
        Ok(()) => println!("  Run SUCCEEDED (no failure was produced)"),
        Err(e) => println!("  Run failed: {e}"),
    }
    println!(
        "  caller's output slot: {}",
        if slot_after == pre {
            "UNCHANGED (still the caller's pointer)".to_owned()
        } else if slot_after.is_null() {
            "NULLED".to_owned()
        } else {
            format!("REPLACED ({pre:p} -> {slot_after:p})")
        }
    );
}

/// Corroborates "not released" by reading the value back.
///
/// Only ever called when the counting allocator reported no free and the slot
/// still holds the caller's pointer, so the read is on a live object rather than
/// a use-after-free dressed up as evidence.
fn readback_if_intact(pre: *mut sys::OrtValue, slot_after: *mut sys::OrtValue, freed: usize) {
    if freed != 0 || slot_after != pre {
        return;
    }
    let (ty, dims) = describe(pre.cast_const());
    println!(
        "  caller's OrtValue reads back intact: element type {ty}, shape {dims:?}, \
         data at {:#x}",
        data_addr(pre)
    );
}

/// Releases the caller's pre-allocated value unless the runtime already freed it.
fn release_unless_taken(pre: *mut sys::OrtValue, slot_after: *mut sys::OrtValue, freed: usize) {
    if freed > 0 {
        println!(
            "  NOT releasing the caller's OrtValue: the runtime already freed its storage \
             through the caller's allocator"
        );
        return;
    }
    if slot_after != pre && !slot_after.is_null() {
        // SAFETY: the runtime replaced the slot, so `slot_after` is an `OrtValue`
        // it allocated and this frame owns; released once here. `pre` is
        // deliberately leaked rather than double-freed, exactly as in Q1.
        unsafe { api().ReleaseValue.unwrap()(slot_after) };
        println!("  leaking the caller's OrtValue (the runtime replaced the slot)");
        return;
    }
    // SAFETY: the slot still holds the caller's own `OrtValue`, the counting
    // allocator reported no free, so this frame is still its sole owner and
    // releases it exactly once here.
    unsafe { api().ReleaseValue.unwrap()(pre) };
}

// ---------------------------------------------------------------------------
// Q2d — the terminate path, which T2-00 recorded as NOT measured
// ---------------------------------------------------------------------------

/// bert_toy ids must be in `0..99` and sequences at most 512 long
/// (`tests/data/README.md`). This feed is sized so one inference lasts long
/// enough to be caught part-way; nothing else about it is load-bearing.
const TERM_BATCH: i64 = 16;
const TERM_SEQ: i64 = 512;
const TERM_VOCAB: i64 = 99;

/// **Q2d.** What does a **terminated** `Run` do to the caller's output slots?
///
/// T2-00 measured three failure classes — pre-execution, mid-execution kernel
/// error, and mid-execution output-shape rejection — and found ONNX Runtime
/// leaves the caller's `OrtValue` completely alone in all three, with zero
/// `Free` calls through a caller-supplied allocator. Termination was **not** one
/// of those three, and that report says so explicitly: "re-measure the terminate
/// path in T2-02". This is that measurement, on the same instruments.
///
/// Three sub-cases, because they are not the same event:
///
/// 1. **flag pre-set, one caller-owned slot** — the run fails at its very first
///    executor step (`core/framework/stream_execution_context.cc:232-237`), so
///    no kernel has run.
/// 2. **flag pre-set, all slots null** — does the runtime allocate into them
///    before deciding to fail?
/// 3. **flag set mid-run from another thread** — the only one of the three with
///    real intermediate state to abandon, and the one the feature actually
///    creates. A caller-owned slot and a null slot in the same run.
///
/// Sub-case 3 depends on wall-clock timing, which is one more reason this whole
/// binary is `#[ignore]`d: it is a measurement, not a regression test.
#[test]
#[ignore = "T2-02 contract probe (closes the T2-00 terminate gap); run with --ignored"]
fn q2d_terminate_path_output_slots() {
    // ---- 1: flag pre-set, caller-owned slot ------------------------------
    {
        let model = data_dir().join("test_voice_commands/model.onnx");
        let (inputs, outputs) = model_io(&model);
        let in_name = CString::new(inputs[0].as_str()).unwrap();
        let out_name = CString::new(outputs[0].as_str()).unwrap();
        let session = RawSession::open(&model, "q2d_preset");

        let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);
        let mut alloc = CountingAllocator::boxed(&mem);
        let good = Borrowed::new(&mem, vec![0.25f32; 6], &[1, 6]);
        let pre = alloc_tensor(
            &mut alloc,
            &[1, 26],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        fill_f32(pre, 26, SENTINEL);
        let frees_before = alloc.frees();

        let options = RawRunOptions::new();
        options.terminate().fire();

        let mut slots = [pre];
        // SAFETY: `options.0` is the live `OrtRunOptions` `options` owns, and
        // `options` outlives this statement.
        let result = unsafe {
            raw_run_with_options(
                session.session,
                options.0,
                &[(in_name.as_c_str(), good.value.cast_const())],
                &[out_name.as_c_str()],
                &mut slots,
            )
        };
        report_failure_case(
            "d1 terminate flag pre-set, caller-owned slot",
            &result,
            pre,
            slots[0],
        );
        let freed = alloc.frees() - frees_before;
        println!("  caller allocator Free calls during the terminated Run: {freed}");
        println!(
            "  caller's buffer: {}/26 sentinels left",
            count_f32_equal(pre, 26, SENTINEL)
        );
        readback_if_intact(pre, slots[0], freed);
        assert!(
            result.is_err(),
            "a pre-set terminate flag must fail the run, or this probe measures nothing"
        );
        release_unless_taken(pre, slots[0], freed);

        // And the same options, unset, run the same feed to completion — the
        // reuse `onnxruntime_c_api.h:1864` documents, measured at the raw level.
        options.unset_terminate();
        let pre2 = alloc_tensor(
            &mut alloc,
            &[1, 26],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        fill_f32(pre2, 26, SENTINEL);
        let mut slots = [pre2];
        // SAFETY: as above.
        let reused = unsafe {
            raw_run_with_options(
                session.session,
                options.0,
                &[(in_name.as_c_str(), good.value.cast_const())],
                &[out_name.as_c_str()],
                &mut slots,
            )
        };
        println!(
            "  after RunOptionsUnsetTerminate, the SAME options: {} ({}/26 sentinels left)",
            match &reused {
                Ok(()) => "Run OK".to_owned(),
                Err(e) => format!("Run FAILED: {e}"),
            },
            count_f32_equal(pre2, 26, SENTINEL)
        );
        // SAFETY: the slot still holds this frame's own `OrtValue` (asserted by
        // the print above showing the run wrote into it rather than replacing
        // it), released exactly once here.
        unsafe { api().ReleaseValue.unwrap()(pre2) };
    }

    // ---- 2: flag pre-set, all slots null ---------------------------------
    {
        let model = data_dir().join("bert_toy_optimized.onnx");
        let (inputs, outputs) = model_io(&model);
        let session = RawSession::open(&model, "q2d_null_slots");
        let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);

        const SEQ: usize = 4;
        let ids = Borrowed::new(&mem, vec![7i64; SEQ], &[1, SEQ as i64]);
        let types = Borrowed::new(&mem, vec![0i64; SEQ], &[1, SEQ as i64]);
        let mask = Borrowed::new(&mem, vec![1i64; SEQ], &[1, SEQ as i64]);
        let in_names: Vec<CString> = inputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let out_names: Vec<CString> = outputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();

        let options = RawRunOptions::new();
        options.terminate().fire();

        let mut slots = [ptr::null_mut(), ptr::null_mut()];
        // SAFETY: as in sub-case 1.
        let result = unsafe {
            raw_run_with_options(
                session.session,
                options.0,
                &[
                    (in_names[0].as_c_str(), ids.value.cast_const()),
                    (in_names[1].as_c_str(), types.value.cast_const()),
                    (in_names[2].as_c_str(), mask.value.cast_const()),
                ],
                &out_names.iter().map(|n| n.as_c_str()).collect::<Vec<_>>(),
                &mut slots,
            )
        };
        println!("Q2 d2 terminate flag pre-set, ALL slots null:");
        match &result {
            Ok(()) => println!("  Run SUCCEEDED (no failure was produced)"),
            Err(e) => println!("  Run failed: {e}"),
        }
        for (i, slot) in slots.iter().enumerate() {
            println!(
                "  slot {i}: {}",
                if slot.is_null() {
                    "still null".to_owned()
                } else {
                    format!("written ({slot:p}) — the runtime allocated into it")
                }
            );
        }
        assert!(
            result.is_err(),
            "a pre-set terminate flag must fail the run"
        );
        for slot in slots {
            if !slot.is_null() {
                // SAFETY: a non-null slot holds an `OrtValue` the runtime
                // allocated into an array this frame owns; nothing else owns it
                // and it is released exactly once here.
                unsafe { api().ReleaseValue.unwrap()(slot) };
            }
        }
    }

    // ---- 3: flag set MID-RUN from another thread --------------------------
    {
        let model = data_dir().join("bert_toy_optimized.onnx");
        let (inputs, outputs) = model_io(&model);
        let session = RawSession::open(&model, "q2d_midrun");
        let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);
        let mut alloc = CountingAllocator::boxed(&mem);

        let cells = (TERM_BATCH * TERM_SEQ) as usize;
        let ids = Borrowed::new(
            &mem,
            (0..cells).map(|i| (i as i64) % TERM_VOCAB).collect(),
            &[TERM_BATCH, TERM_SEQ],
        );
        let types = Borrowed::new(&mem, vec![0i64; cells], &[TERM_BATCH, TERM_SEQ]);
        let mask = Borrowed::new(&mem, vec![1i64; cells], &[TERM_BATCH, TERM_SEQ]);
        let in_names: Vec<CString> = inputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let out_names: Vec<CString> = outputs
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let feed = [
            (in_names[0].as_c_str(), ids.value.cast_const()),
            (in_names[1].as_c_str(), types.value.cast_const()),
            (in_names[2].as_c_str(), mask.value.cast_const()),
        ];
        let out_refs: Vec<&CStr> = out_names.iter().map(|n| n.as_c_str()).collect();

        // Baseline: how long an uninterrupted run of this feed takes, so the
        // watchdog can be aimed at the middle of it.
        let mut warm = [ptr::null_mut(), ptr::null_mut()];
        let began = Instant::now();
        let baseline_result = raw_run(session.session, &feed, &out_refs, &mut warm);
        let baseline = began.elapsed();
        for slot in warm {
            if !slot.is_null() {
                // SAFETY: as in sub-case 2.
                unsafe { api().ReleaseValue.unwrap()(slot) };
            }
        }
        println!(
            "Q2 d3 uninterrupted [{TERM_BATCH}, {TERM_SEQ}] baseline: {baseline:?} ({})",
            match &baseline_result {
                Ok(()) => "Run OK".to_owned(),
                Err(e) => format!("Run FAILED: {e}"),
            }
        );
        assert!(
            baseline_result.is_ok(),
            "the baseline feed must succeed, or the mid-run case measures nothing"
        );

        // Slot 0 pre-allocated at the shape this feed implies, sentinel-filled;
        // slot 1 left null, so one terminated run carries both slot kinds.
        let elements = (TERM_BATCH * TERM_SEQ * TERM_VOCAB) as usize;
        let pre = alloc_tensor(
            &mut alloc,
            &[TERM_BATCH, TERM_SEQ, TERM_VOCAB],
            sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        );
        fill_f32(pre, elements, SENTINEL);
        let frees_before = alloc.frees();
        let pre_addr = data_addr(pre);

        let options = RawRunOptions::new();
        let fire_after = baseline / 2;
        let trigger = options.terminate();
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(fire_after);
            trigger.fire();
        });

        let mut slots = [pre, ptr::null_mut()];
        let began = Instant::now();
        // SAFETY: `options.0` is the live `OrtRunOptions` `options` owns, and
        // `options` outlives both this call and the `join` below. The watchdog
        // thread writing its terminate flag concurrently is the documented use
        // (`onnxruntime_c_api.h:1854`).
        let result = unsafe {
            raw_run_with_options(session.session, options.0, &feed, &out_refs, &mut slots)
        };
        let interrupted = began.elapsed();
        watchdog.join().expect("the watchdog must not panic");

        report_failure_case(
            "d3 terminated MID-RUN from another thread, caller-owned slot 0",
            &result,
            pre,
            slots[0],
        );
        let freed = alloc.frees() - frees_before;
        println!("  caller allocator Free calls during the terminated Run: {freed}");
        println!(
            "  slot 1 (started null): {}",
            if slots[1].is_null() {
                "still null".to_owned()
            } else {
                format!("written ({:p})", slots[1])
            }
        );
        println!(
            "  timing: baseline {baseline:?}, watchdog at {fire_after:?}, run returned after \
             {interrupted:?} — mid-execution interruption {}",
            if result.is_err() && interrupted < baseline {
                "SUPPORTED"
            } else {
                "NOT shown"
            }
        );
        if freed == 0 && slots[0] == pre {
            println!(
                "  caller's buffer: still at {pre_addr:#x}, {}/{elements} sentinels left",
                count_f32_equal(pre, elements, SENTINEL)
            );
        }
        readback_if_intact(pre, slots[0], freed);
        if result.is_ok() {
            println!(
                "  NOTE: this run was NOT interrupted (the watchdog fired too late). The \
                 mid-run half of Q2d is therefore UNMEASURED on this machine, not answered."
            );
        }
        if !slots[1].is_null() {
            // SAFETY: as in sub-case 2.
            unsafe { api().ReleaseValue.unwrap()(slots[1]) };
        }
        release_unless_taken(pre, slots[0], freed);
    }
}

// ===========================================================================
// Q3 — can one OrtValue be bound as both an input and an output?
// ===========================================================================

/// **Q3.** Feed one `OrtValue` as an input *and* hand the same pointer in as the
/// output slot, through plain `Run` and through `IoBinding`.
///
/// `abs_0d_input.onnx` is chosen because its input and output have **identical**
/// shapes (both rank 0, `tests/data/README.md`), which is the only case that
/// could work at all if Q1 says reuse is exact-shape. A growing KV cache does not
/// have that property, and this probe does not claim anything about one.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored — deliberately does something the C API does not sanction"]
fn q3_alias_one_value_as_both_input_and_output() {
    let model = data_dir().join("abs_0d_input.onnx");
    let (inputs, outputs) = model_io(&model);
    println!("abs_0d inputs={inputs:?} outputs={outputs:?}");
    let in_name = CString::new(inputs[0].as_str()).unwrap();
    let out_name = CString::new(outputs[0].as_str()).unwrap();
    let session = RawSession::open(&model, "q3");
    let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtDeviceAllocator);

    // ---- through plain Run ------------------------------------------------
    {
        let mut aliased = Borrowed::new(&mem, vec![-3.0f32], &[]);
        let value = aliased.value;
        let mut slots = [value];
        let result = raw_run(
            session.session,
            &[(in_name.as_c_str(), value.cast_const())],
            &[out_name.as_c_str()],
            &mut slots,
        );
        println!("Q3a plain Run, same OrtValue as input 0 and output slot 0:");
        match &result {
            Ok(()) => println!("  Run OK"),
            Err(e) => println!("  Run failed: {e}"),
        }
        println!(
            "  slot: {}",
            if slots[0] == value {
                "unchanged".to_owned()
            } else if slots[0].is_null() {
                "NULLED".to_owned()
            } else {
                format!("REPLACED ({value:p} -> {:p})", slots[0])
            }
        );
        println!(
            "  caller buffer now: {:?} (fed -3.0; |-3.0| is 3.0)",
            aliased.data
        );
        if slots[0] != value {
            aliased.owns_value = false;
            if !slots[0].is_null() {
                // SAFETY: the runtime allocated this value into a slot this frame
                // owns; released exactly once here.
                unsafe { api().ReleaseValue.unwrap()(slots[0]) };
            }
        }
    }

    // ---- through IoBinding ------------------------------------------------
    {
        let api = api();
        let aliased = Borrowed::new(&mem, vec![-5.0f32], &[]);
        let mut binding: *mut sys::OrtIoBinding = ptr::null_mut();
        // SAFETY: `session.session` is a live `OrtSession` this frame owns for the
        // whole block, and `binding` is a live out-parameter it owns. Ownership of
        // the result is released once at the end of this block.
        expect(
            unsafe { api.CreateIoBinding.unwrap()(session.session, &mut binding) },
            "CreateIoBinding",
        );

        // SAFETY: `binding` is the live `OrtIoBinding` created above; the two
        // `CStr`s outlive the calls; `aliased.value` is a live `OrtValue` this
        // frame owns and keeps alive past `RunWithBinding`, which is what binding
        // an input requires (`utils.cc:212-217` retains the `OrtValue`, not the
        // buffer behind it).
        let bind_in = unsafe {
            api.BindInput.unwrap()(binding, in_name.as_ptr(), aliased.value.cast_const())
        };
        // SAFETY: as above; this is the deliberate aliasing the probe exists to
        // measure — the same `OrtValue` bound a second time, as an output.
        let bind_out = unsafe {
            api.BindOutput.unwrap()(binding, out_name.as_ptr(), aliased.value.cast_const())
        };
        println!("Q3b IoBinding, same OrtValue bound as input and as output:");
        println!("  BindInput:  {:?}", check(bind_in));
        println!("  BindOutput: {:?}", check(bind_out));

        // SAFETY: `session.session` and `binding` are both live and owned by this
        // frame; a null `run_options` is the documented default.
        let run = unsafe {
            api.RunWithBinding.unwrap()(session.session, ptr::null(), binding.cast_const())
        };
        match check(run) {
            Ok(()) => println!("  RunWithBinding OK"),
            Err(e) => println!("  RunWithBinding failed: {e}"),
        }
        println!(
            "  caller buffer now: {:?} (fed -5.0; |-5.0| is 5.0)",
            aliased.data
        );

        // SAFETY: `binding` is the `OrtIoBinding` this block created and solely
        // owns; released exactly once here, before the values it referenced.
        unsafe { api.ReleaseIoBinding.unwrap()(binding) };
    }

    println!(
        "  NOTE: `past_present_share_buffer` is exercised separately, by \
         q3c_past_present_share_buffer_in_place."
    );
}

/// **Q3, continued — the real in-place KV cache.**
///
/// [`q3_alias_one_value_as_both_input_and_output`] only shows that aliasing is
/// *accepted* on a one-node graph whose input and output happen to have the same
/// shape. A KV cache does not: `present` is one row longer than `past` every
/// step, and Q1b shows the runtime rejects a pre-allocated output whose shape
/// differs from the computed one. The only way both can hold is a graph that
/// declares `past` and `present` at the **same** shape — which is what
/// `past_present_share_buffer` means.
///
/// `dmmha_self_attn.onnx` is the fixture: its single node is
/// `DecoderMaskedMultiHeadAttention` with `num_heads = 2` and
/// `past_present_share_buffer = 1`, and it declares `past_k`/`present_k` both as
/// `FLOAT [batch_size, 2, max_sequence_length, 32]` (measured from the model
/// file, `.scripts/14-D_inspect_dmmha_graph.out.txt`). The op has a CPU kernel
/// registered for `float` (`cpu_contrib_kernels.cc:79,378`).
///
/// The probe drives three decode steps through **plain `Run`** — not `IoBinding`
/// — because plain `Run` is the mechanism T2-04 is about.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored — needs the third_party/onnxruntime submodule"]
fn q3c_past_present_share_buffer_in_place() {
    const MAX_SEQ: i64 = 4;
    const HEADS: i64 = 2;
    const HEAD_SIZE: i64 = 32;
    const HIDDEN: i64 = 64;
    let cache_elements = usize::try_from(HEADS * MAX_SEQ * HEAD_SIZE).unwrap();

    let model = submodule_model("onnxruntime/test/testdata/dmmha_self_attn.onnx");
    assert!(
        model.exists(),
        "dmmha_self_attn.onnx is missing: {}\nrun `git submodule update --init` first",
        model.display()
    );
    let (inputs, outputs) = model_io(&model);
    println!("dmmha_self_attn inputs={inputs:?} outputs={outputs:?}");
    let in_names: Vec<CString> = inputs
        .iter()
        .map(|n| CString::new(n.as_str()).unwrap())
        .collect();
    let out_names: Vec<CString> = outputs
        .iter()
        .map(|n| CString::new(n.as_str()).unwrap())
        .collect();
    let session = RawSession::open(&model, "q3c");
    let mem = MemInfo::cpu(sys::OrtAllocatorType::OrtArenaAllocator);

    let hidden = usize::try_from(HIDDEN).unwrap();
    let q = Borrowed::new(&mem, vec![0.10f32; hidden], &[1, 1, HIDDEN]);
    let k = Borrowed::new(&mem, vec![0.20f32; hidden], &[1, 1, HIDDEN]);
    let v = Borrowed::new(&mem, vec![0.30f32; hidden], &[1, 1, HIDDEN]);
    let bias = Borrowed::new(&mem, vec![0.0f32; hidden * 3], &[HIDDEN * 3]);
    let mut past_len = Borrowed::new(&mem, vec![0i32], &[1]);
    let beam_width = Borrowed::new(&mem, vec![1i32], &[1]);
    let cache_indir = Borrowed::new(
        &mem,
        vec![0i32; usize::try_from(MAX_SEQ).unwrap()],
        &[1, 1, MAX_SEQ],
    );

    // The cache. ONE `OrtValue` per tensor, fed as `past_*` and handed in as the
    // `present_*` output slot in the same call.
    let mut cache_k = Borrowed::new(
        &mem,
        vec![SENTINEL; cache_elements],
        &[1, HEADS, MAX_SEQ, HEAD_SIZE],
    );
    let mut cache_v = Borrowed::new(
        &mem,
        vec![SENTINEL; cache_elements],
        &[1, HEADS, MAX_SEQ, HEAD_SIZE],
    );
    let k_addr = cache_k.buffer_addr();
    let v_addr = cache_v.buffer_addr();
    println!(
        "cache_k OrtValue {:p} over buffer {k_addr:#x}; cache_v OrtValue {:p} over buffer {v_addr:#x}",
        cache_k.value, cache_v.value
    );

    let mut aliasing_held = true;
    for step in 0..3i32 {
        past_len.data[0] = step;
        let mut slots = [ptr::null_mut(), cache_k.value, cache_v.value];

        let result = raw_run(
            session.session,
            &[
                (in_names[0].as_c_str(), q.value.cast_const()),
                (in_names[1].as_c_str(), k.value.cast_const()),
                (in_names[2].as_c_str(), v.value.cast_const()),
                (in_names[3].as_c_str(), bias.value.cast_const()),
                (in_names[4].as_c_str(), cache_k.value.cast_const()),
                (in_names[5].as_c_str(), cache_v.value.cast_const()),
                (in_names[6].as_c_str(), past_len.value.cast_const()),
                (in_names[7].as_c_str(), beam_width.value.cast_const()),
                (in_names[8].as_c_str(), cache_indir.value.cast_const()),
            ],
            &out_names.iter().map(|n| n.as_c_str()).collect::<Vec<_>>(),
            &mut slots,
        );

        println!("Q3c step {step} (past_seq_len = {step}):");
        match &result {
            Ok(()) => println!("  Run OK"),
            Err(e) => {
                println!("  Run failed: {e}");
                aliasing_held = false;
            }
        }
        println!(
            "  present_k slot: {}   present_v slot: {}",
            slot_state(cache_k.value, slots[1]),
            slot_state(cache_v.value, slots[2])
        );
        if slots[1] == cache_k.value {
            println!(
                "  present_k data address {:#x} ({} the past_k buffer)",
                data_addr(slots[1]),
                if data_addr(slots[1]) == k_addr {
                    "IS"
                } else {
                    "is NOT"
                }
            );
        } else {
            aliasing_held = false;
        }
        println!(
            "  caller's k cache: {}/{cache_elements} cells still sentinel; \
             v cache: {}/{cache_elements}",
            sentinels_left(&cache_k.data),
            sentinels_left(&cache_v.data)
        );

        // `o` was left null, so the runtime allocated it; release it.
        if !slots[0].is_null() {
            // SAFETY: the runtime allocated this `OrtValue` into a slot this
            // frame owns; nothing else owns it and it is released once here.
            unsafe { api().ReleaseValue.unwrap()(slots[0]) };
        }
        // If a slot was replaced, the caller's value is no longer the one the
        // runtime used; stop rather than keep reporting on a stale buffer.
        if slots[1] != cache_k.value || slots[2] != cache_v.value {
            for (slot, owned) in [(slots[1], cache_k.value), (slots[2], cache_v.value)] {
                if slot != owned && !slot.is_null() {
                    // SAFETY: a replaced slot holds an `OrtValue` the runtime
                    // allocated into a slot this frame owns; released once here.
                    unsafe { api().ReleaseValue.unwrap()(slot) };
                }
            }
            cache_k.owns_value = false;
            cache_v.owns_value = false;
            println!("  a slot was replaced; stopping the loop");
            break;
        }
    }

    println!(
        "Q3c verdict: one OrtValue served as both `past_k` input and `present_k` output slot \
         across the loop: {aliasing_held}"
    );
}

fn slot_state(owned: *mut sys::OrtValue, after: *mut sys::OrtValue) -> String {
    if after == owned {
        "unchanged".to_owned()
    } else if after.is_null() {
        "NULLED".to_owned()
    } else {
        format!("REPLACED ({owned:p} -> {after:p})")
    }
}

// ===========================================================================
// Q4 — gpt2_past.onnx's real step ceiling
// ===========================================================================

/// **Q4.** Loop `gpt2_past.onnx` until something *actually* fails.
///
/// The previous probe of this model stopped at seven steps because its loop said
/// `1..=7`. That is a property of the loop, not of the model. This one runs until
/// the runtime refuses, a wall-clock budget expires, or [`MAX_STEPS`] is reached,
/// and reports which of the three happened.
///
/// # The measured answer, because T2-07 is bounded by it
///
/// **Eight steps succeed**, taking `past_seq_len` from 0 to 8. The ninth call
/// fails, and the loop stops because the *model* refused rather than because of
/// any bound of its own — `MAX_STEPS` is 4096:
///
/// ```text
/// step 8 FAILED after 8 successful steps
///   Non-zero status code returned while running Gather node. Name:'Gather_31'
///   Status Message: indices element out of data bounds, idx=8 must be within
///   the inclusive range [-8,7]
/// ```
///
/// The bound of 8 is measured twice, independently. From the runtime: the range
/// `[-8,7]` in the error above. From the model file, parsed directly
/// (`.scripts/12-D_inspect_gpt2_past_graph.py`): `Gather_31`'s data input is the
/// initializer `wpe.weight_resize`, `FLOAT [8, 4]` — the only initializer in the
/// graph with a leading dimension of 8 — and all twelve layers additionally carry
/// `h.N.attn.bias_resize FLOAT [1, 1, 8, 8]`.
///
/// What that 8-row initializer *represents* is deliberately not asserted here.
/// The load-bearing fact is the bound, and the bound is what was measured.
///
/// **Consequence for T2-07:** a decode integration test on this fixture must stay
/// at or below eight steps, or assert the failure at step 8 on purpose. The limit
/// belongs to the fixture, not to this crate.
#[test]
#[ignore = "T2-00 contract probe; run with --ignored — needs the third_party/onnxruntime submodule"]
fn q4_gpt2_past_step_ceiling() {
    /// High enough that hitting it is itself a reportable result rather than an
    /// artefact of the number.
    const MAX_STEPS: usize = 4096;
    const BUDGET: Duration = Duration::from_secs(600);
    const LAYERS: usize = 12;

    let model =
        submodule_model("onnxruntime/test/python/transformers/test_data/models/gpt2_past.onnx");
    assert!(
        model.exists(),
        "gpt2_past.onnx is missing: {}\nrun `git submodule update --init` first",
        model.display()
    );

    let environment = Environment::builder()
        .with_name("q4_gpt2_past")
        .with_log_level(LoggingLevel::Warning)
        .build()
        .expect("environment");
    let session = environment
        .new_session_builder()
        .expect("session builder")
        .with_model_from_file(&model)
        .expect("gpt2_past.onnx loads");

    let past_names: Vec<String> = (0..LAYERS).map(|l| format!("past_{l}")).collect();
    let present_names: Vec<String> = (0..LAYERS).map(|l| format!("present_{l}")).collect();
    println!(
        "inputs={:?}",
        session.inputs.iter().map(|i| &i.name).collect::<Vec<_>>()
    );
    println!(
        "outputs={:?}",
        session.outputs.iter().map(|o| &o.name).collect::<Vec<_>>()
    );

    // An empty past: [2, batch, heads, past_seq_len = 0, head_size].
    let empty: Vec<Value> = (0..LAYERS)
        .map(|_| {
            let a: ArrayD<f32> = ArrayD::zeros(IxDyn(&[2, 1, 2, 0, 2]));
            Value::from_array(a.view()).expect("empty past tensor")
        })
        .collect();

    let ids_array = Array2::<i64>::zeros((1, 1)).into_dyn();

    let started = Instant::now();
    let mut past: Option<onnxruntime::Outputs> = None;
    let mut completed = 0usize;
    let mut last_seq = 0i64;
    let mut stop: Option<String> = None;

    for step in 0..MAX_STEPS {
        if started.elapsed() > BUDGET {
            stop = Some(format!(
                "wall-clock budget of {BUDGET:?} expired before any failure"
            ));
            break;
        }
        let ids = Value::from_array(ids_array.view()).expect("input_ids tensor");
        let mut feeds: Vec<(&str, &Value)> = Vec::with_capacity(LAYERS + 1);
        feeds.push(("input_ids", &ids));
        match &past {
            None => {
                for (name, value) in past_names.iter().zip(empty.iter()) {
                    feeds.push((name.as_str(), value));
                }
            }
            Some(prev) => {
                for (name, present) in past_names.iter().zip(present_names.iter()) {
                    feeds.push((
                        name.as_str(),
                        prev.get(present).expect("present_N is an output"),
                    ));
                }
            }
        }

        match session.run(feeds) {
            Ok(outputs) => {
                let shape = outputs
                    .get("present_0")
                    .expect("present_0")
                    .shape()
                    .expect("present_0 shape");
                last_seq = shape[3];
                completed = step + 1;
                if step < 8 || completed % 128 == 0 {
                    println!("  step {step:>5} OK   present_0 = {shape:?}");
                }
                past = Some(outputs);
            }
            Err(e) => {
                println!("  step {step:>5} FAILED after {completed} successful steps");
                println!("    Display: {e}");
                println!("    Debug:   {e:?}");
                stop = Some(format!("step {step} returned an error"));
                break;
            }
        }
    }

    println!(
        "Q4 result: {} successful steps, past_seq_len reached {last_seq}, in {:?}",
        completed,
        started.elapsed()
    );
    match stop {
        Some(reason) => println!("Q4 stopped because: {reason}"),
        None => println!(
            "Q4 stopped because: the loop bound MAX_STEPS = {MAX_STEPS} was reached with no \
             failure. The model's real ceiling, if any, is ABOVE {MAX_STEPS} and is NOT \
             established by this run."
        ),
    }

    assert!(
        completed >= 1,
        "step 0 must succeed, or this probe measures nothing"
    );
}
