//! Module containing tensor with memory owned by the ONNX Runtime

use std::fmt::Debug;

use ndarray::{Array, ArrayView};
use tracing::{debug, error};

use onnxruntime_sys as sys;

use crate::{
    api, error::status_to_result, memory::MemoryInfo, tensor::ndarray_tensor::NdArrayTensor,
    ElementType, OrtError, Result, TypeToTensorElementDataType,
};

/// Tensor containing data owned by the ONNX Runtime C library, used to return values from inference.
///
/// This tensor type is returned by the [`Session::run()`](../session/struct.Session.html#method.run) method.
/// It is not meant to be created directly.
///
/// The tensor hosts an [`ndarray::ArrayView`](https://docs.rs/ndarray/latest/ndarray/type.ArrayView.html)
/// of the data on the C side. This allows manipulation on the Rust side using `ndarray` without copying the data.
///
/// Reach that data through [`view()`](OrtOwnedTensor::view), which borrows
/// `&self`. There is deliberately **no `Deref`**: see that method for why.
#[derive(Debug)]
pub struct OrtOwnedTensor<'t, 'm, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
    'm: 't, // 'm outlives 't
{
    pub(crate) tensor_ptr: *mut sys::OrtValue,
    array_view: ArrayView<'t, T, D>,
    memory_info: &'m MemoryInfo,
}

impl<'t, 'm, T, D> OrtOwnedTensor<'t, 'm, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    /// Borrow the tensor's data.
    ///
    /// # Why this replaced `Deref`
    ///
    /// `OrtOwnedTensor` used to implement `Deref<Target = ArrayView<'t, T, D>>`,
    /// where `'t` is one of the struct's own parameters and is **not** tied to
    /// the `&self` of the deref. So safe code could clone the view out of the
    /// tensor, drop the tensor -- running `ReleaseValue` in [`Drop`] -- and read
    /// freed memory:
    ///
    /// ```ignore
    /// let escaped = (*outputs[0]).clone();   // 't is not a borrow of outputs[0]
    /// drop(outputs);                         // ReleaseValue
    /// let _ = escaped[[0, 0, 0, 0]];         // use-after-free, from safe code
    /// ```
    ///
    /// The returned view here borrows `&self`, so the same program is rejected
    /// by the borrow checker. Note that `Clone`, not `Copy`, is what made the
    /// escape expressible: `ArrayView<_, IxDyn>` is not `Copy`, because
    /// `IxDynImpl` is not.
    ///
    /// # This type is transitional
    ///
    /// [`Value`](crate::Value) is the replacement, and it is the one that gates
    /// data access on the element type as well as on the lifetime. This method
    /// exists so that `Session::run`'s existing callers keep working until
    /// `run` itself is rewritten; the element type of an `OrtOwnedTensor` is
    /// checked once, in `OrtOwnedTensorExtractor::extract`.
    pub fn view(&self) -> ArrayView<'_, T, D> {
        self.array_view.view()
    }

    /// Apply a softmax on the specified axis
    pub fn softmax(&self, axis: ndarray::Axis) -> Array<T, D>
    where
        D: ndarray::RemoveAxis,
        T: ndarray::NdFloat + std::ops::SubAssign + std::ops::DivAssign,
    {
        self.array_view.softmax(axis)
    }
}

#[derive(Debug)]
pub(crate) struct OrtOwnedTensorExtractor<'m, D>
where
    D: ndarray::Dimension,
{
    pub(crate) tensor_ptr: *mut sys::OrtValue,
    memory_info: &'m MemoryInfo,
    shape: D,
}

impl<'m, D> OrtOwnedTensorExtractor<'m, D>
where
    D: ndarray::Dimension,
{
    pub(crate) fn new(memory_info: &'m MemoryInfo, shape: D) -> OrtOwnedTensorExtractor<'m, D> {
        OrtOwnedTensorExtractor {
            tensor_ptr: std::ptr::null_mut(),
            memory_info,
            shape,
        }
    }

    pub(crate) fn extract<'t, T>(self) -> Result<OrtOwnedTensor<'t, 'm, T, D>>
    where
        T: TypeToTensorElementDataType + Debug + Clone,
    {
        // Note: Both tensor and array will point to the same data, nothing is copied.
        // As such, there is no need too free the pointer used to create the ArrayView.

        assert_ne!(self.tensor_ptr, std::ptr::null_mut());

        let api = api()?;

        let mut is_tensor = 0;
        let status = unsafe { api.IsTensor.unwrap()(self.tensor_ptr, &mut is_tensor) };
        // SAFETY: `status` is the value `IsTensor` just returned, so it is null or
        // an `OrtStatus` this process owns and has not released, and it is not used
        // again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::IsTensor)?;
        (is_tensor == 1)
            .then(|| ())
            .ok_or(OrtError::IsTensorCheck)?;

        // The element type the caller asked for must be the one the tensor
        // actually holds. `IsTensor` was previously the *only* check here, so
        // `T` was simply believed: `extract::<f64>()` on a FLOAT output built a
        // view spanning twice the bytes the runtime allocated.
        //
        // SAFETY: `self.tensor_ptr` is the `OrtValue` `Run` just wrote and the
        // `assert_ne!` above confirmed non-null; it is owned by this extractor
        // and has not been released -- only `OrtOwnedTensor::drop` does that,
        // and no `OrtOwnedTensor` exists yet.
        let actual = unsafe { crate::value::element_type_of(self.tensor_ptr) }?;
        // A string tensor's buffer is `std::string[]`, not `T[]`.
        // `GetTensorMutableData` documents string tensors as unsupported but
        // does not reject them, so the rejection has to happen here.
        if actual == ElementType::String {
            return Err(OrtError::UnsupportedElementType(ElementType::String));
        }
        let requested = T::tensor_element_data_type();
        if actual != requested {
            return Err(OrtError::TypeMismatch { requested, actual });
        }

        // Get pointer to output tensor float values
        let mut output_array_ptr: *mut T = std::ptr::null_mut();
        let output_array_ptr_ptr: *mut *mut T = &mut output_array_ptr;
        let output_array_ptr_ptr_void: *mut *mut std::ffi::c_void =
            output_array_ptr_ptr as *mut *mut std::ffi::c_void;
        let status = unsafe {
            api.GetTensorMutableData.unwrap()(self.tensor_ptr, output_array_ptr_ptr_void)
        };
        // SAFETY: `status` is the value `GetTensorMutableData` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::IsTensor)?;
        assert_ne!(output_array_ptr, std::ptr::null_mut());

        let array_view = unsafe { ArrayView::from_shape_ptr(self.shape, output_array_ptr) };

        Ok(OrtOwnedTensor {
            tensor_ptr: self.tensor_ptr,
            array_view,
            memory_info: self.memory_info,
        })
    }
}

impl<'t, 'm, T, D> Drop for OrtOwnedTensor<'t, 'm, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
    'm: 't, // 'm outlives 't
{
    #[tracing::instrument]
    fn drop(&mut self) {
        debug!("Dropping OrtOwnedTensor.");
        // `drop` cannot return an error; reaching here means the value was
        // produced by the runtime, so the library already loaded.
        match api() {
            Ok(api) => unsafe { api.ReleaseValue.unwrap()(self.tensor_ptr) },
            Err(e) => error!(
                "Cannot reach the ONNX Runtime API to release the tensor: {}",
                e
            ),
        }

        self.tensor_ptr = std::ptr::null_mut();
    }
}
