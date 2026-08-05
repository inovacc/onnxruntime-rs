//! The loader must report exactly which library it loaded and refuse anything
//! below the compiled API floor.
//!
//! Most of these are INTEGRATION tests against a real ONNX Runtime 1.28 shared
//! library, so they require `ORT_DYLIB_PATH` to name one. That requirement is a
//! loud panic rather than a silent skip on purpose: a test that quietly passes
//! when it could not run proves nothing, and "nothing was actually exercised"
//! is precisely the failure mode this crate exists to make impossible.
//!
//! Fetch a runtime with `.scripts/00-B_fetch_ort_runtime.ps1` and then just run
//! `cargo test -p onnxruntime-sys`: the repo's `.cargo/config.toml` points
//! `ORT_DYLIB_PATH` at the fetched copy, so no per-shell setup is needed. Cargo
//! does not override a variable that is already set, so
//!
//! ```powershell
//! $env:ORT_DYLIB_PATH = 'D:\somewhere\else\onnxruntime.dll'
//! cargo test -p onnxruntime-sys
//! ```
//!
//! still points the suite wherever you say -- including at a path with nothing
//! behind it, which is the cheapest way to confirm the failure is still loud.

use std::path::{Path, PathBuf};

use onnxruntime_sys::loader::{self, LoadError, PathSource};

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

/// Do two paths name the same file on disk?
///
/// Used instead of string equality because `path()` is now the OS's answer,
/// while `ORT_DYLIB_PATH` may be any other spelling of the same file -- Cargo's
/// `[env]` `relative = true` hands over `D:\repo\third_party/runtime/...` with
/// mixed separators, for instance. The assertion is unchanged in meaning ("the
/// loader opened the very file the variable named"); only the comparison is now
/// file identity rather than byte equality, which is what it always meant.
fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[test]
fn loads_the_library_named_by_ort_dylib_path() {
    let expected = PathBuf::from(require_env());
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    assert!(
        same_file(rt.path(), &expected),
        "loaded a different library than ORT_DYLIB_PATH named: loaded {}, named {}",
        rt.path().display(),
        expected.display()
    );
    assert_eq!(
        rt.path_source(),
        PathSource::Os,
        "path() must be the file the OS reports, not a repeat of the request"
    );
}

#[test]
fn reports_a_1_28_version_string() {
    let expected = PathBuf::from(require_env());
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    // Assert WHICH file answered before believing what it says about itself.
    // `ORT_DYLIB_PATH` points into gitignored `third_party/`, so on a clone
    // where the fetch step never ran this test would otherwise report a foreign
    // runtime's version string as a pass -- the vendored copy never fetched, the
    // suite green, and nothing to show for it.
    assert_eq!(
        rt.path_source(),
        PathSource::Os,
        "path() must be the file the OS reports, not a repeat of the request -- \
         otherwise the same_file check below is comparing the requested path to \
         itself and would pass no matter what actually loaded"
    );
    assert!(
        same_file(rt.path(), &expected),
        "the version below would describe a DIFFERENT library: loaded {}, named {}",
        rt.path().display(),
        expected.display()
    );
    assert!(
        rt.version().starts_with("1.28"),
        "expected a 1.28 runtime, got {:?}",
        rt.version()
    );
}

#[test]
fn api_table_is_non_null_and_usable() {
    let expected = PathBuf::from(require_env());
    // `unwrap_or_else` + Display, not `expect` + Debug: the whole point of
    // LoadError is an actionable message naming the file, and `expect` would
    // print the struct instead.
    let rt = loader::runtime().unwrap_or_else(|e| panic!("runtime should load: {}", e));
    // Same reason as above: a usable vtable proves nothing about the crate's
    // invariant unless it is the vtable of the library that was named.
    assert_eq!(
        rt.path_source(),
        PathSource::Os,
        "path() must be the file the OS reports, not a repeat of the request -- \
         otherwise the same_file check below is comparing the requested path to \
         itself and would pass no matter what actually loaded"
    );
    assert!(
        same_file(rt.path(), &expected),
        "the vtable below belongs to a DIFFERENT library: loaded {}, named {}",
        rt.path().display(),
        expected.display()
    );
    // GetVersionString round-trips through the vtable, proving the table is real.
    assert!(!rt.version().is_empty());
    // And a vtable member is actually populated: an all-zero table would satisfy
    // the size assertions in bindings_shape.rs but be useless.
    assert!(
        rt.api().CreateEnv.is_some(),
        "OrtApi::CreateEnv is null; the vtable is not a real ONNX Runtime table"
    );
}

/// Named for what it actually does. This goes through [`loader::Runtime::load_from`],
/// which tries exactly one file and can only ever produce `LoadError::Dlopen`;
/// it never builds a candidate list and never reaches `LoadError::NotFound`.
/// The multi-candidate report is covered by the unit test
/// `loader::tests::a_candidate_list_where_nothing_opens_reports_every_path_it_tried`,
/// which supplies a candidate list rather than depending on this machine's
/// search path.
#[test]
fn a_nonexistent_library_reports_the_path_it_tried() {
    let err = loader::Runtime::load_from(std::path::Path::new(
        "Z:/definitely/not/here/onnxruntime.dll",
    ))
    .expect_err("loading a nonexistent library must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("definitely/not/here") || msg.contains("definitely\\not\\here"),
        // Positional rather than an inline `{msg}` capture. Inline captures
        // work from edition 2021 on, so this is style, not necessity -- every
        // other assertion message in this file is positional too.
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
    // BUG-001 changed what "naming the library" means: the error now carries the
    // file the OS RESOLVED (`C:\WINDOWS\System32\KERNEL32.DLL`), not the bare
    // name it was handed. So the identity of the file is asserted structurally
    // here, and the message check below is case-insensitive because the resolved
    // path carries Windows' own casing rather than ours.
    match &err {
        LoadError::MissingSymbol { path, symbol } => {
            assert_eq!(*symbol, "OrtGetApiBase");
            assert!(
                path.is_absolute(),
                "the error must name the resolved file, got: {}",
                path.display()
            );
            assert_eq!(
                path.file_name()
                    .expect("a resolved path has a file name")
                    .to_string_lossy()
                    .to_lowercase(),
                "kernel32.dll",
                "the error names the wrong file: {}",
                path.display()
            );
        }
        other => panic!("expected MissingSymbol, got: {:?}", other),
    }
    let msg = err.to_string();
    assert!(
        msg.contains("OrtGetApiBase") && msg.to_lowercase().contains("kernel32.dll"),
        "error must name both the symbol and the library, got: {}",
        msg
    );
}

/// BUG-001: when a BARE library name is what gets loaded, `path()` must name the
/// file the OS chose -- an absolute path to something that exists -- and not
/// echo the bare name back.
///
/// Making bare-name resolution *deterministic* takes one step. Windows searches
/// the directory of the running executable before `System32`, so staging a copy
/// of the vendored runtime next to the test binary guarantees which file the
/// search finds. That matters here: this machine has an ONNX Runtime 1.17 in
/// `System32` — the exact DLL whose silent substitution this crate exists to
/// prevent — and without staging, the test's outcome would depend on whatever a
/// given machine happens to have installed.
///
/// The staged copy gets a name of its own rather than `onnxruntime.dll`. Windows
/// resolves a path-less name against already-loaded modules by base name, so
/// reusing `onnxruntime.dll` would let a sibling test's already-mapped runtime
/// answer this one, and the OS search — the thing under test — would never run.
#[test]
#[cfg(windows)]
fn a_bare_library_name_reports_the_file_the_os_resolved() {
    let vendored = PathBuf::from(require_env());
    let exe = std::env::current_exe().expect("a test binary knows its own path");
    let dir = exe.parent().expect("a test binary lives in a directory");
    // Bare name -> no separators -> the OS, not us, decides which file this is.
    let bare = Path::new("ort_bare_name_probe.dll");
    let staged = dir.join(bare);

    std::fs::copy(&vendored, &staged).unwrap_or_else(|e| {
        panic!(
            "could not stage a runtime for bare-name resolution at {}: {}",
            staged.display(),
            e
        )
    });

    let rt = loader::Runtime::load_from(bare)
        .unwrap_or_else(|e| panic!("the OS should resolve the staged runtime: {}", e));

    // Visible under `cargo test -- --nocapture`, so a human can read what the
    // loader claims instead of taking the assertions' word for it.
    println!("ORT_DYLIB_PATH  = {}", vendored.display());
    println!("requested       = {}", bare.display());
    println!("path() reports  = {}", rt.path().display());
    println!("path_source()   = {:?}", rt.path_source());

    assert_ne!(
        rt.path(),
        bare,
        "path() echoed the bare name back instead of naming the resolved file"
    );
    assert!(
        rt.path().is_absolute(),
        "path() must be absolute, got: {}",
        rt.path().display()
    );
    assert!(
        rt.path().exists(),
        "path() must name a file that exists, got: {}",
        rt.path().display()
    );
    assert!(
        same_file(rt.path(), &staged),
        "path() must name the file the OS actually mapped: reported {}, staged {}",
        rt.path().display(),
        staged.display()
    );
    assert_eq!(
        rt.path_source(),
        PathSource::Os,
        "the path must come from the OS, not from the request"
    );
    // And it really is a runtime, not just a file with the right name: proof
    // that bare-name resolution found the staged 1.28 rather than something else.
    assert!(
        rt.version().starts_with("1.28"),
        "expected the staged 1.28 runtime, got {:?}",
        rt.version()
    );
}
