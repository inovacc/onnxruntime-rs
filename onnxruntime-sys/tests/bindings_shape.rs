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
