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

#[test]
fn bindings_declare_no_linkable_functions() {
    // Core design invariant: onnxruntime-sys has NO link-time dependency on ONNX
    // Runtime, or on anything else. The only ORT entry point ever resolved by
    // symbol is "OrtGetApiBase", and it is resolved dynamically at run time by
    // src/loader.rs via a by-name libloading lookup -- never a linked extern. Every
    // other ORT entry point arrives through a function-POINTER field on the OrtApi
    // vtable it returns (e.g. SessionOptionsAppendExecutionProvider_V2), which is
    // not a linkable symbol (`Option<unsafe extern "system" fn(...)>`, a struct
    // field, not an `extern` block) and must not trip this check. So the generated
    // bindings must declare zero linkable free functions: no
    // `extern "C" { ... }` / `unsafe extern "C" { ... }` / `extern "system" { ... }`
    // block containing a function declaration, of any kind. Before this test and its
    // build.rs fix, bindgen silently emitted 5 real ORT free functions this way
    // (OrtSessionOptionsAppendExecutionProvider_{CUDA,ROCM,MIGraphX,Dnnl,Tensorrt})
    // plus ~379 transitively-pulled Windows CRT functions (malloc, atoi, ...) that
    // this crate never calls -- both are the exact link-vs-load split that let the
    // pre-1.28 crate link ORT 1.8.1 while silently executing the system's ORT 1.17
    // DLL at run time.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/generated/windows/x86_64/bindings.rs");
    let src = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("could not read {}: {e}", path.display()));

    let is_extern_block_opener = |line: &str| {
        let line = line.strip_prefix("unsafe ").unwrap_or(line);
        (line.starts_with("extern \"C\"") || line.starts_with("extern \"system\""))
            && line.ends_with('{')
    };

    let mut linkable_functions = Vec::new();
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
                linkable_functions.push(name.to_string());
            }
        }
    }

    let sample_len = linkable_functions.len().min(10);
    assert!(
        linkable_functions.is_empty(),
        "generated bindings declare {} linkable extern function(s), e.g. {:?}: this \
         crate must have ZERO link-time dependency on anything -- only \
         \"OrtGetApiBase\" is ever resolved, and only dynamically by name via \
         libloading (src/loader.rs); every other ORT entry point is a function-pointer \
         FIELD on the OrtApi vtable, not a linked symbol. A linkable extern function \
         here -- whether ORT-specific or, like the Windows CRT noise this test was \
         written against, unrelated to ORT -- reintroduces the exact link-vs-load \
         split this design exists to remove (the pre-1.28 crate linked ORT 1.8.1 while \
         silently executing the system's ORT 1.17 DLL). Fix in build.rs by widening \
         .blocklist_function(...) (it accepts a regex) to cover it, then regenerate.",
        linkable_functions.len(),
        &linkable_functions[..sample_len],
    );
}
