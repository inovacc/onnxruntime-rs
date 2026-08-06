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
//!
//! `OrtTensor` -- the *input* half of the old pair -- is gone as well. It
//! outlived `OrtOwnedTensor` by one release for a single reason: it was the only
//! path in the crate that could build a **string** tensor
//! (`CreateTensorAsOrtValue` + `FillStringTensor`), which `Value` could not.
//! [`Value::from_strings`](crate::Value::from_strings) and
//! [`Value::try_strings`](crate::Value::try_strings) close that gap, so nothing
//! was left for it to do.

pub mod ndarray_tensor;
