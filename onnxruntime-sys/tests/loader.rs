//! The loader must report exactly which library it loaded and refuse anything
//! below the compiled API floor.
//!
//! Most of these are INTEGRATION tests against a real ONNX Runtime 1.28 shared
//! library, so they require `ORT_DYLIB_PATH` to name one. That requirement is a
//! loud panic rather than a silent skip on purpose: a test that quietly passes
//! when it could not run proves nothing, and "nothing was actually exercised"
//! is precisely the failure mode this crate exists to make impossible.
//!
//! Fetch a runtime with `.scripts/00-B_fetch_ort_runtime.ps1`, then:
//!
//! ```powershell
//! $env:ORT_DYLIB_PATH = (Resolve-Path 'third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll').Path
//! cargo test -p onnxruntime-sys
//! ```

use onnxruntime_sys::loader::{self, LoadError};

/// The library the loader is expected to resolve, or a loud failure explaining
/// how to provide one.
fn require_env() -> String {
    match std::env::var(loader::ORT_DYLIB_PATH_ENV) {
        Ok(p) if !p.is_empty() => p,
        _ => panic!(
            "{} is not set, so there is no real ONNX Runtime to test the loader \
             against. Run .scripts/00-B_fetch_ort_runtime.ps1 and set the variable \
             to the onnxruntime.dll it unpacks. This test fails rather than skips \
             on purpose -- a skipped test would report success without having \
             loaded anything.",
            loader::ORT_DYLIB_PATH_ENV
        ),
    }
}

#[test]
fn loads_the_library_named_by_ort_dylib_path() {
    let expected = require_env();
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    assert_eq!(
        rt.path().to_string_lossy().to_lowercase(),
        expected.to_lowercase(),
        "loaded a different library than ORT_DYLIB_PATH named"
    );
}

#[test]
fn reports_a_1_28_version_string() {
    require_env();
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    assert!(
        rt.version().starts_with("1.28"),
        "expected a 1.28 runtime, got {:?}",
        rt.version()
    );
}

#[test]
fn api_table_is_non_null_and_usable() {
    require_env();
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    // GetVersionString round-trips through the vtable, proving the table is real.
    assert!(!rt.version().is_empty());
    // And a vtable member is actually populated: an all-zero table would satisfy
    // the size assertions in bindings_shape.rs but be useless.
    assert!(
        rt.api().CreateEnv.is_some(),
        "OrtApi::CreateEnv is null; the vtable is not a real ONNX Runtime table"
    );
}

#[test]
fn missing_library_reports_every_path_it_tried() {
    let err = loader::Runtime::load_from(std::path::Path::new(
        "Z:/definitely/not/here/onnxruntime.dll",
    ))
    .expect_err("loading a nonexistent library must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("definitely/not/here") || msg.contains("definitely\\not\\here"),
        // Positional, not an inline `{msg}` capture: in edition 2018 a lone
        // literal passed to `assert!` is NOT a format string, so an inline
        // capture would print the braces and swallow the value.
        "error must name the path it tried, got: {}",
        msg
    );
}

/// A library that loads fine but is not ONNX Runtime must be refused, not
/// accepted with a garbage vtable. `kernel32.dll` is always present and always
/// loadable on Windows, and exports no `OrtGetApiBase`, which makes it the
/// cheapest possible stand-in for "the wrong DLL was on the search path".
#[test]
#[cfg(windows)]
fn a_library_that_is_not_onnx_runtime_is_refused() {
    let err = loader::Runtime::load_from(std::path::Path::new("kernel32.dll"))
        .expect_err("kernel32.dll is not ONNX Runtime and must not load as one");
    assert!(
        matches!(err, LoadError::MissingSymbol { .. }),
        "expected MissingSymbol, got: {:?}",
        err
    );
    let msg = err.to_string();
    assert!(
        msg.contains("OrtGetApiBase") && msg.contains("kernel32.dll"),
        "error must name both the symbol and the library, got: {}",
        msg
    );
}
