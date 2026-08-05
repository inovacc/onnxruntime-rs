//! Build script for onnxruntime-sys.
//!
//! This script does exactly one thing: optionally regenerate bindings from the
//! headers vendored in third_party/onnxruntime (pinned at tag v1.28.0).
//!
//! It deliberately does NOT download, extract, or link anything. The runtime
//! library is resolved and loaded at run time by src/loader.rs, which is what
//! makes it impossible for the linked version and the loaded version to differ.

use std::path::{Path, PathBuf};

/// Root of the vendored ONNX Runtime submodule, relative to this crate.
const ORT_SUBMODULE: &str = "../third_party/onnxruntime";

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=build.rs");

    let include_dir = PathBuf::from(ORT_SUBMODULE).join("include");
    generate_bindings(&include_dir);
}

// The default build (no `generate-bindings`) includes the bindings already
// committed under src/generated/ and never reads a header, so there is nothing
// to check or disable here -- see the `generate-bindings` feature comment in
// Cargo.toml.
#[cfg(not(feature = "generate-bindings"))]
fn generate_bindings(_include_dir: &Path) {
    println!("using committed bindings; enable 'generate-bindings' to regenerate");
}

#[cfg(feature = "generate-bindings")]
fn generate_bindings(include_dir: &Path) {
    if !include_dir
        .join("onnxruntime/core/session/onnxruntime_c_api.h")
        .exists()
    {
        panic!(
            "ONNX Runtime headers not found under {}.\n\
             The submodule is not checked out. Run:\n\
             \n    git submodule update --init third_party/onnxruntime\n",
            include_dir.display()
        );
    }

    let session_dir = include_dir.join("onnxruntime").join("core").join("session");

    let clang_args = [
        format!("-I{}", include_dir.display()),
        format!("-I{}", session_dir.display()),
    ];

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_args(&clang_args)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        // NEWTYPE, not Rust enums. A Rust enum makes any value the runtime returns
        // outside the known set an invalid discriminant, which is undefined behaviour.
        // ONNXTensorElementDataType grew 17 -> 27 variants and OrtErrorCode 12 -> 16
        // between the versions this crate has targeted, so this is not hypothetical.
        .default_enum_style(bindgen::EnumVariation::NewType {
            is_bitfield: false,
            is_global: false,
        })
        // This crate has NO link-time dependency on ONNX Runtime, full stop. Every
        // real ORT entry point is a function-POINTER field on the OrtApi vtable
        // (Option<unsafe extern "C" fn(...)>, e.g. SessionOptionsAppendExecutionProvider_V2)
        // which blocklist_function does not touch, and OrtApi itself is obtained at
        // run time by src/loader.rs via a single by-name libloading lookup of
        // "OrtGetApiBase" -- never a linked extern. So no free function belongs in
        // these bindings at all: not OrtGetApiBase, not the legacy
        // OrtSessionOptionsAppendExecutionProvider_{CUDA,ROCM,MIGraphX,Dnnl,Tensorrt}
        // appenders (onnxruntime_c_api.h ~8637-8675), and not the ~379 Windows CRT
        // symbols (malloc, atoi, ...) that bindgen otherwise pulls in transitively
        // while parsing system headers and that this crate never calls. Any of these
        // showing up as a linkable extern would reintroduce the exact link-vs-load
        // split this design exists to remove. Enforced by
        // onnxruntime-sys/tests/bindings_shape.rs::bindings_declare_no_linkable_functions_or_statics.
        //
        // ABI note: bindgen emits the target-correct calling convention for the C
        // header's __stdcall vtable members -- on x86_64-windows __stdcall is a
        // no-op so it emits `extern "C"` (as above); on i686 it would emit
        // `extern "stdcall"`. Hand-written FFI (e.g. the loader arriving in Task 3)
        // should declare these signatures `extern "system"`, which Rust lowers to
        // the C ABI on Win64 and to stdcall on i686 -- so it stays compatible with
        // these generated bindings on every Windows target.
        .blocklist_function(".*")
        .layout_tests(true)
        .formatter(bindgen::Formatter::Rustfmt)
        .generate()
        .expect("unable to generate bindings");

    let out = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src")
        .join("generated")
        .join(std::env::var("CARGO_CFG_TARGET_OS").unwrap())
        .join(std::env::var("CARGO_CFG_TARGET_ARCH").unwrap())
        .join("bindings.rs");

    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    bindings
        .write_to_file(&out)
        .expect("couldn't write bindings");
    println!("cargo:warning=regenerated {}", out.display());
}
