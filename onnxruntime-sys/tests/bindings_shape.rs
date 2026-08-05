//! The generated bindings must match the pinned v1.28.0 header exactly.
//! These are the numbers measured from
//! third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_c_api.h

use std::mem::size_of;

#[test]
fn api_version_is_28() {
    assert_eq!(
        onnxruntime_sys::ORT_API_VERSION,
        28,
        "bindings were generated from the wrong header"
    );
}

#[test]
fn ort_api_vtable_has_424_entries() {
    // 424 function pointers x 8 bytes on x86_64.
    assert_eq!(
        size_of::<onnxruntime_sys::OrtApi>(),
        424 * 8,
        "OrtApi vtable size does not match the pinned header"
    );
}

#[test]
fn ort_api_base_has_two_entries() {
    assert_eq!(size_of::<onnxruntime_sys::OrtApiBase>(), 2 * 8);
}

#[test]
fn tensor_element_type_is_a_newtype_not_an_enum() {
    // A newtype accepts ANY value the runtime may return. This is the property that
    // makes an out-of-range discriminant unrepresentable, and therefore not UB.
    let future_value = onnxruntime_sys::ONNXTensorElementDataType(9_999);
    assert_eq!(future_value.0, 9_999);
}

#[test]
fn tensor_element_type_covers_the_variants_new_since_ort_1_8() {
    // ORT 1.8 stopped at BFLOAT16 = 16 (17 variants, 0..=16).
    // v1.28 documents 27 variants, 0..=26 (onnxruntime_c_api.h:193-226).
    // Asserting the NEW range is what proves we generated from the 1.28 header;
    // asserting BFLOAT16 alone would pass against the old bindings too.
    use onnxruntime_sys::ONNXTensorElementDataType as T;

    // Last variant ORT 1.8 knew about.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16.0, 16);

    // float8 family, added in ONNX 1.14.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN.0, 17);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ.0, 18);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2.0, 19);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ.0, 20);
    // int4, added in ONNX 1.16.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4.0, 21);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4.0, 22);
    // float4, added in ONNX 1.18.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1.0, 23);
    // int2, added in ONNX 1.20.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2.0, 24);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2.0, 25);
    // float8e8m0, added in ONNX 1.21 - the highest variant in v1.28.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0.0, 26);
}

/// Find every generated bindings file under src/generated/**, excluding the
/// compile_error!-dispatcher src/generated/bindings.rs itself. Recurses so a
/// future second target arm (e.g. src/generated/linux/x86_64/bindings.rs) is
/// picked up automatically rather than needing this test to be told about it.
fn discover_binding_files() -> Vec<std::path::PathBuf> {
    let generated_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/generated");
    let dispatcher = generated_dir.join("bindings.rs");

    let mut found = Vec::new();
    let mut stack = vec![generated_dir];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("could not read dir {}: {e}", dir.display()));
        for entry in entries {
            let entry = entry.unwrap_or_else(|e| {
                panic!("could not read a dir entry under {}: {e}", dir.display())
            });
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|n| n.to_str()) == Some("bindings.rs")
                && path != dispatcher
            {
                found.push(path);
            }
        }
    }
    found
}

#[test]
fn bindings_declare_no_linkable_functions_or_statics() {
    // Core design invariant: onnxruntime-sys has NO link-time dependency on ONNX
    // Runtime, or on anything else but the MSVC C runtime itself (see the
    // `__security_cookie` allowlist note below). The only ORT entry point ever
    // resolved by symbol is "OrtGetApiBase", and it is resolved dynamically at run
    // time by src/loader.rs via a by-name libloading lookup -- never a linked
    // extern. Every other ORT entry point arrives through a function-POINTER field
    // on the OrtApi vtable it returns (e.g. SessionOptionsAppendExecutionProvider_V2),
    // which bindgen emits as a struct field (`Option<unsafe extern "C" fn(...)>` on
    // this target -- see the ABI note in build.rs), not as a declaration inside an
    // `extern` block, and must not trip this check. So the generated bindings must
    // declare zero linkable free functions AND zero linkable statics: no
    // `extern "ABI" { ... }` / `unsafe extern "ABI" { ... }` block (for any ABI
    // spelling bindgen may emit -- "C", "system", "stdcall", ...) containing a
    // `pub fn` or `pub static` item. Before this test and its build.rs fix, bindgen
    // silently emitted 5 real ORT free functions this way
    // (OrtSessionOptionsAppendExecutionProvider_{CUDA,ROCM,MIGraphX,Dnnl,Tensorrt})
    // plus ~379 transitively-pulled Windows CRT functions (malloc, atoi, ...) that
    // this crate never calls -- both are the exact link-vs-load split that let the
    // pre-1.28 crate link ORT 1.8.1 while silently executing the system's ORT 1.17
    // DLL at run time.
    //
    // One exception is allowlisted by name: `__security_cookie`, a
    // `pub static mut` that the MSVC toolchain itself injects into every binary for
    // /GS stack-protector support -- it is not provided by ONNX Runtime and is
    // outside this crate's control, so it is allowlisted here rather than
    // blocklisted in build.rs. Any *other* static is a real finding.
    const ALLOWED_STATICS: &[&str] = &["__security_cookie"];

    let paths = discover_binding_files();
    assert!(
        !paths.is_empty(),
        "found zero src/generated/**/bindings.rs files to scan (excluding the \
         dispatcher) -- the discovery walk is broken and this must fail loudly \
         rather than silently pass"
    );

    let is_extern_block_opener = |line: &str| {
        let line = line.strip_prefix("unsafe ").unwrap_or(line).trim();
        if !line.ends_with('{') {
            return false;
        }
        // Explicit-ABI openers: `extern "C" {`, `extern "stdcall" {`, ...
        // Bare-ABI opener: `extern {` (equivalent to `extern "C" {`), which
        // bindgen 0.72 never emits but a hand-edit or a future bindgen
        // version could -- still valid Rust, and still must be scanned.
        line == "extern {"
            || line
                .strip_prefix("extern \"")
                .is_some_and(|rest| rest.contains('"'))
    };

    for path in paths {
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("could not read {}: {e}", path.display()));

        let mut linkable_items = Vec::new();
        let mut in_extern_block = false;
        for line in src.lines() {
            let trimmed = line.trim();
            if !in_extern_block && is_extern_block_opener(trimmed) {
                in_extern_block = true;
            } else if in_extern_block {
                if trimmed == "}" {
                    in_extern_block = false;
                } else if let Some(rest) = trimmed.strip_prefix("pub fn ") {
                    let name = rest.split(['(', '<']).next().unwrap_or(rest);
                    linkable_items.push(format!("fn {name}"));
                } else if let Some(rest) = trimmed
                    .strip_prefix("pub static mut ")
                    .or_else(|| trimmed.strip_prefix("pub static "))
                {
                    let name = rest.split(':').next().unwrap_or(rest).trim();
                    if !ALLOWED_STATICS.contains(&name) {
                        linkable_items.push(format!("static {name}"));
                    }
                }
            }
        }

        let sample_len = linkable_items.len().min(10);
        assert!(
            linkable_items.is_empty(),
            "{}: generated bindings declare {} linkable extern item(s), e.g. {:?}: \
             this crate must have ZERO link-time dependency on anything (besides the \
             allowlisted MSVC `__security_cookie`) -- only \"OrtGetApiBase\" is ever \
             resolved, and only dynamically by name via libloading (src/loader.rs); \
             every other ORT entry point is a function-pointer FIELD on the OrtApi \
             vtable, not a linked symbol. A linkable extern function or static here \
             -- whether ORT-specific or, like the Windows CRT noise this test was \
             written against, unrelated to ORT -- reintroduces the exact link-vs-load \
             split this design exists to remove (the pre-1.28 crate linked ORT 1.8.1 \
             while silently executing the system's ORT 1.17 DLL). Fix in build.rs by \
             widening .blocklist_function(...) / .blocklist_item(...) (both accept a \
             regex) to cover it, then regenerate.",
            path.display(),
            linkable_items.len(),
            &linkable_items[..sample_len],
        );
    }
}
