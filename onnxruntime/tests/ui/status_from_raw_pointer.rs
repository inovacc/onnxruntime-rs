//! Safe code must not be able to hand ONNX Runtime an arbitrary pointer.
//!
//! Before the fix this COMPILED. `OrtStatusWrapper`'s tuple field was already
//! private, but the type and its `From<*const OrtStatus>` impl were public, so
//! safe code could cast any integer to an `*const OrtStatus`, wrap it, and then
//! `.into()` it -- at which point the second `From` impl passed that integer to
//! `GetErrorMessage`, which dereferences it.
//!
//! This file must FAIL to compile. `Status`, its replacement, is `pub(crate)`
//! and its only constructor is an `unsafe fn`, so neither line below can be
//! written from outside the crate.
//!
//! `onnxruntime_sys::OrtStatus` is named directly because `sys` is a private
//! alias inside the safe crate and is not nameable from here.
fn main() {
    let bogus = 0xdead_beef_usize as *const onnxruntime_sys::OrtStatus;
    let wrapper = onnxruntime::error::OrtStatusWrapper::from(bogus);
    let _: std::result::Result<(), onnxruntime::error::OrtApiError> = wrapper.into();
}
