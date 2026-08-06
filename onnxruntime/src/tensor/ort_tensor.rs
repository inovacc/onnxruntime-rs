//! Module containing tensor with memory owned by Rust

use std::{ffi, fmt::Debug, ops::Deref};

use ndarray::Array;
use tracing::{debug, error};

use onnxruntime_sys as sys;

use crate::{
    ElementType, OrtError, Result, TypeToTensorElementDataType, api,
    error::{assert_not_null_pointer, status_to_result},
    memory::MemoryInfo,
    tensor::ndarray_tensor::NdArrayTensor,
};

/// Owned tensor, backed by an [`ndarray::Array`](https://docs.rs/ndarray/latest/ndarray/type.Array.html)
///
/// This tensor bounds the ONNX Runtime to `ndarray`; it is used to copy an
/// [`ndarray::Array`](https://docs.rs/ndarray/latest/ndarray/type.Array.html) to the runtime's memory.
///
/// **NOTE**: The type is not meant to be used directly, use an [`ndarray::Array`](https://docs.rs/ndarray/latest/ndarray/type.Array.html)
/// instead.
#[derive(Debug)]
pub struct OrtTensor<'t, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    pub(crate) c_ptr: *mut sys::OrtValue,
    array: Array<T, D>,
    memory_info: &'t MemoryInfo,
}

impl<'t, T, D> OrtTensor<'t, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    // Not called outside this module's own tests any more: `Session::run` builds
    // `Value`s now, and `Value::from_array` is the replacement. The one thing
    // `Value` cannot do yet is build a **string** tensor -- that needs
    // `CreateTensorAsOrtValue` plus `FillStringTensor`, which is the `String`
    // arm below -- so this function and its tests stay until `Value` grows that
    // path, rather than deleting the crate's only coverage of it.
    #[allow(dead_code)]
    pub(crate) fn from_array<'m>(
        memory_info: &'m MemoryInfo,
        allocator_ptr: *mut sys::OrtAllocator,
        mut array: Array<T, D>,
    ) -> Result<OrtTensor<'t, T, D>>
    where
        'm: 't, // 'm outlives 't
    {
        // where onnxruntime will write the tensor data to
        let mut tensor_ptr: *mut sys::OrtValue = std::ptr::null_mut();
        let tensor_ptr_ptr: *mut *mut sys::OrtValue = &mut tensor_ptr;

        let shape: Vec<i64> = array.shape().iter().map(|d: &usize| *d as i64).collect();
        let shape_ptr: *const i64 = shape.as_ptr();
        let shape_len = array.shape().len();

        let api = api()?;

        match T::tensor_element_data_type() {
            // Exactly the twelve types `TensorElement` is implemented for -- the
            // ten Rust primitives plus the two 16-bit float storage newtypes
            // `F16`/`Bf16`; see its documentation for why `bool` is not among
            // them. Kept deliberately in step with the parallel match in
            // `Value::from_array` (src/value.rs): they are two independent
            // capability gates over the same set, and a set that drifts between
            // them is a set nobody can reason about.
            ElementType::Float
            | ElementType::Uint8
            | ElementType::Int8
            | ElementType::Uint16
            | ElementType::Int16
            | ElementType::Int32
            | ElementType::Int64
            | ElementType::Double
            | ElementType::Uint32
            | ElementType::Uint64
            | ElementType::Float16
            | ElementType::Bfloat16 => {
                // primitive data is already suitably laid out in memory; provide it to
                // onnxruntime as is
                let tensor_values_ptr: *mut std::ffi::c_void =
                    array.as_mut_ptr() as *mut std::ffi::c_void;
                assert_not_null_pointer(tensor_values_ptr, "TensorValues")?;

                // SAFETY: `memory_info.ptr` is a live `OrtMemoryInfo` -- the
                // `&'m MemoryInfo` borrow outlives `'t`, which is the returned
                // tensor's lifetime, so it cannot be released while the tensor
                // exists. `tensor_values_ptr` and the byte length describe
                // `array`'s own allocation exactly (`array.len()` elements of
                // `T`), and `array` is *moved into* the returned `OrtTensor`, so
                // the buffer the runtime borrows stays put and outlives the
                // `OrtValue`. `shape_ptr`/`shape_len` describe the local `shape`
                // vector, alive for the whole call, and its length is the rank
                // `array` reported. The element-type tag is `T`'s own, and this
                // arm has already narrowed `T` to the twelve types whose Rust
                // layout is the runtime's layout. `tensor_ptr_ptr` points at a
                // local this frame owns.
                let status = unsafe {
                    api.CreateTensorWithDataAsOrtValue.unwrap()(
                        memory_info.ptr,
                        tensor_values_ptr,
                        array.len() * std::mem::size_of::<T>(),
                        shape_ptr,
                        shape_len,
                        T::tensor_element_data_type().into(),
                        tensor_ptr_ptr,
                    )
                };
                // SAFETY: `status` is the value `CreateTensorWithDataAsOrtValue`
                // just returned, so it is null or an `OrtStatus` this process owns
                // and has not released, and it is not used again after ownership
                // transfers here.
                unsafe { status_to_result(status) }.map_err(OrtError::CreateTensorWithData)?;
                assert_not_null_pointer(tensor_ptr, "Tensor")?;

                let mut is_tensor = 0;
                // SAFETY: `tensor_ptr` is the `OrtValue` the call above created,
                // checked non-null immediately above and not yet released --
                // nothing between here and there can release it. `is_tensor` is
                // a local borrowed uniquely and only written to.
                let status = unsafe { api.IsTensor.unwrap()(tensor_ptr, &mut is_tensor) };
                // SAFETY: `status` is the value `IsTensor` just returned, so it is
                // null or an `OrtStatus` this process owns and has not released, and
                // it is not used again after ownership transfers here.
                unsafe { status_to_result(status) }.map_err(OrtError::IsTensor)?;
            }
            ElementType::String => {
                // create tensor without data -- data is filled in later
                // SAFETY: `allocator_ptr` is the process-wide default allocator
                // the caller obtained from `GetAllocatorWithDefaultOptions`,
                // which the C API documents as always valid and never freed.
                // `shape_ptr`/`shape_len` describe the local `shape` vector,
                // alive for the whole call, whose length is `array`'s rank.
                // Unlike the primitive arm this asks the runtime to *own* the
                // storage, so no Rust buffer is lent out here. `tensor_ptr_ptr`
                // points at a local this frame owns.
                let status = unsafe {
                    api.CreateTensorAsOrtValue.unwrap()(
                        allocator_ptr,
                        shape_ptr,
                        shape_len,
                        T::tensor_element_data_type().into(),
                        tensor_ptr_ptr,
                    )
                };
                // SAFETY: `status` is the value `CreateTensorAsOrtValue` just
                // returned, so it is null or an `OrtStatus` this process owns and
                // has not released, and it is not used again after ownership
                // transfers here.
                unsafe { status_to_result(status) }.map_err(OrtError::CreateTensor)?;

                // create null-terminated copies of each string, as per `FillStringTensor` docs
                let null_terminated_copies: Vec<ffi::CString> = array
                    .iter()
                    .map(|elt| {
                        let slice = elt
                            .try_utf8_bytes()
                            .expect("String data type must provide utf8 bytes");
                        ffi::CString::new(slice)
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(OrtError::CStringNulError)?;

                let string_pointers = null_terminated_copies
                    .iter()
                    .map(|cstring| cstring.as_ptr())
                    .collect::<Vec<_>>();

                // SAFETY: `tensor_ptr` is the string `OrtValue`
                // `CreateTensorAsOrtValue` just produced and nothing has
                // released. `string_pointers` is a local slice of pointers, each
                // borrowed from a `CString` in `null_terminated_copies` -- which
                // is still in scope, so every pointer is non-null,
                // NUL-terminated and valid for this call. `FillStringTensor`
                // copies the strings into the tensor's own storage, which is
                // what lets both locals be dropped at the end of this arm.
                let status = unsafe {
                    api.FillStringTensor.unwrap()(
                        tensor_ptr,
                        string_pointers.as_ptr(),
                        string_pointers.len(),
                    )
                };
                // SAFETY: `status` is the value `FillStringTensor` just returned, so
                // it is null or an `OrtStatus` this process owns and has not
                // released, and it is not used again after ownership transfers here.
                unsafe { status_to_result(status) }.map_err(OrtError::FillStringTensor)?;
            }
            // `ElementType` is total over everything the runtime can report, so
            // this arm is reachable in the type system even though no `T` that
            // implements `TypeToTensorElementDataType` currently lands here.
            // Reporting it beats a panic or a wrong-typed buffer handed to C.
            other => return Err(OrtError::UnsupportedElementType(other)),
        }

        assert_not_null_pointer(tensor_ptr, "Tensor")?;

        Ok(OrtTensor {
            c_ptr: tensor_ptr,
            array,
            memory_info,
        })
    }
}

impl<'t, T, D> Deref for OrtTensor<'t, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    type Target = Array<T, D>;

    fn deref(&self) -> &Self::Target {
        &self.array
    }
}

impl<'t, T, D> Drop for OrtTensor<'t, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    #[tracing::instrument]
    fn drop(&mut self) {
        // We need to let the C part free
        debug!("Dropping Tensor.");
        if self.c_ptr.is_null() {
            error!("Null pointer, not calling free.");
        } else {
            // `drop` cannot return an error; reaching here means the value was
            // created, so the library already loaded.
            match api() {
                // SAFETY: `self.c_ptr` is the `OrtValue` this `OrtTensor` owns
                // -- `from_array` returned only after establishing it non-null,
                // and the branch above re-checks that. `OrtTensor` is not
                // `Clone`, so exactly one owner exists and `drop` runs once. The
                // borrowed data buffer (`self.array`) is dropped *after* this,
                // in declaration order, so the runtime never holds a pointer
                // into freed memory. The field is nulled just below.
                Ok(api) => unsafe { api.ReleaseValue.unwrap()(self.c_ptr) },
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to release the tensor: {}",
                    e
                ),
            }
        }

        self.c_ptr = std::ptr::null_mut();
    }
}

impl<'t, T, D> OrtTensor<'t, T, D>
where
    T: TypeToTensorElementDataType + Debug + Clone,
    D: ndarray::Dimension,
{
    /// Apply a softmax on the specified axis
    pub fn softmax(&self, axis: ndarray::Axis) -> Array<T, D>
    where
        D: ndarray::RemoveAxis,
        T: ndarray::NdFloat + std::ops::SubAssign + std::ops::DivAssign,
    {
        self.array.softmax(axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AllocatorType, MemType};
    use ndarray::{arr0, arr1, arr2, arr3};
    use std::ptr;
    use test_log::test;

    #[test]
    fn orttensor_from_array_0d_i32() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr0::<i32>(123);
        let tensor = OrtTensor::from_array(&memory_info, ptr::null_mut(), array).unwrap();
        let expected_shape: &[usize] = &[];
        assert_eq!(tensor.shape(), expected_shape);
    }

    #[test]
    fn orttensor_from_array_1d_i32() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr1(&[1_i32, 2, 3, 4, 5, 6]);
        let tensor = OrtTensor::from_array(&memory_info, ptr::null_mut(), array).unwrap();
        let expected_shape: &[usize] = &[6];
        assert_eq!(tensor.shape(), expected_shape);
    }

    #[test]
    fn orttensor_from_array_2d_i32() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr2(&[[1_i32, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]);
        let tensor = OrtTensor::from_array(&memory_info, ptr::null_mut(), array).unwrap();
        assert_eq!(tensor.shape(), &[2, 6]);
    }

    #[test]
    fn orttensor_from_array_3d_i32() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr3(&[
            [[1_i32, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
            [[13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24]],
            [[25, 26, 27, 28, 29, 30], [31, 32, 33, 34, 35, 36]],
        ]);
        let tensor = OrtTensor::from_array(&memory_info, ptr::null_mut(), array).unwrap();
        assert_eq!(tensor.shape(), &[3, 2, 6]);
    }

    #[test]
    fn orttensor_from_array_1d_string() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr1(&[
            String::from("foo"),
            String::from("bar"),
            String::from("baz"),
        ]);
        let tensor = OrtTensor::from_array(&memory_info, ort_default_allocator(), array).unwrap();
        assert_eq!(tensor.shape(), &[3]);
    }

    #[test]
    fn orttensor_from_array_3d_str() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        let array = arr3(&[
            [["1", "2", "3"], ["4", "5", "6"]],
            [["7", "8", "9"], ["10", "11", "12"]],
        ]);
        let tensor = OrtTensor::from_array(&memory_info, ort_default_allocator(), array).unwrap();
        assert_eq!(tensor.shape(), &[2, 2, 3]);
    }

    fn ort_default_allocator() -> *mut sys::OrtAllocator {
        let mut allocator_ptr: *mut sys::OrtAllocator = std::ptr::null_mut();
        // this default non-arena allocator doesn't need to be deallocated
        // SAFETY: the sole argument is `allocator_ptr`, a local this frame owns
        // and borrows uniquely; the call only writes to it. The allocator it
        // yields is the process-wide default one, which the C API documents as
        // the same instance for every caller and as one that must not be freed
        // -- which is why this helper hands out a bare pointer and no guard.
        let status =
            unsafe { api().unwrap().GetAllocatorWithDefaultOptions.unwrap()(&mut allocator_ptr) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();
        allocator_ptr
    }
}
