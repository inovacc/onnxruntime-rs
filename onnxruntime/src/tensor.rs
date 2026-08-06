//! Module containing tensor types.
//!
//! **Inference no longer goes through this module.** [`Value`](crate::Value) is
//! what [`Session::run`](crate::session::Session::run) takes and returns: it owns
//! the buffer the runtime borrows, and hands out data only through
//! `try_view::<T>(&self)`, which checks the element type *and* ties the view's
//! lifetime to the borrow. `OrtOwnedTensor` -- which did neither, and which
//! `Session::run` used to return -- is gone.
//!
//! What remains:
//!
//! * [`ndarray_tensor::NdArrayTensor`] -- the `softmax` extension trait, which
//!   works on any [`ndarray::ArrayBase`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html)
//!   and therefore on the `ArrayView` a `Value` hands back.
//! * [`OrtTensor`] -- transitional. It is the only path in the crate that can
//!   build a **string** tensor (`CreateTensorAsOrtValue` + `FillStringTensor`),
//!   which `Value` does not cover yet; it is not otherwise used.

pub mod ndarray_tensor;
pub mod ort_tensor;

pub use ort_tensor::OrtTensor;
