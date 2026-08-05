//! Raw FFI bindings to the ONNX Runtime C API, generated from the pinned
//! v1.28.0 headers, plus the dynamic [`loader`] that resolves a runtime at run
//! time.
//!
//! This crate has **no link-time dependency on ONNX Runtime**. `OrtGetApiBase`
//! is the only symbol ever resolved by name, and [`loader`] resolves it
//! dynamically through `libloading`; every other entry point arrives as a
//! function-pointer field on the [`OrtApi`] vtable it returns. Because there is
//! no linked version, the linked version and the loaded version cannot disagree
//! -- the failure this design removes.
//!
//! That is *not* the same as the built-against version and the executed version
//! agreeing, and this crate does not claim it. These bindings are generated from
//! the v28 headers; the runtime that answers may serve v28 or anything newer,
//! and a newer `OrtApi` is a superset, so that direction is fine. What rules out
//! the unsafe direction is [`loader`]'s hard **API-version floor**: a runtime
//! serving below [`ORT_API_VERSION`] is refused by name and version rather than
//! called through a vtable it is too short to fill.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
// `u128` is not FFI-safe on every target and appears in types bindgen pulls in
// transitively but this crate never calls across the boundary (see #1).
#![allow(improper_ctypes)]
// Generated-code noise: an ONNX Runtime vtable member such as `OrtApi::CreateOp`
// is a 12-argument function pointer, and there is nothing to factor out of a
// signature that C dictates. This is the ONLY clippy lint the generated bindings
// trip (measured: .scripts/57-B_clippy_onnxruntime_sys.ps1). It is allowed
// narrowly rather than reinstating a blanket `#![allow(clippy::all)]`, which
// would also silence clippy over the hand-written loader -- including
// `clippy::undocumented_unsafe_blocks`, the lint this crate most wants on.
#![allow(clippy::type_complexity)]

// `include!`, deliberately, not `mod generated; pub use generated::*;` (or a
// `#[path]` module). rustfmt formats source it reaches by following `mod`
// declarations; it does not follow `include!`. That is the only reason
// `cargo fmt --all` leaves the ~784 KB of generated bindings untouched instead
// of reformatting machine output on every run. Converting this to a `mod`
// would silently remove that guardrail -- do not "clean this up" without
// deciding to accept rustfmt rewriting src/generated/bindings.rs.
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/generated/bindings.rs"
));

pub mod loader;

pub use loader::{LoadError, ORT_DYLIB_PATH_ENV, PathSource, Runtime, runtime};
