//! A tensor [`OrtValue`](https://onnxruntime.ai/docs/api/c/struct_ort_api.html)
//! that owns everything the runtime borrows from it.
//!
//! This module exists to close two undefined-behaviour paths that the previous
//! `OrtOwnedTensor`/`OrtTensor` pair left open, and it closes both
//! *structurally* rather than by convention:
//!
//! * **A view could outlive the tensor it borrowed from.** `OrtOwnedTensor`
//!   dereferenced to an `ArrayView<'t, T, D>` whose `'t` was not constrained by
//!   any argument, so safe code could clone the view out of the tensor, drop the
//!   tensor -- running `ReleaseValue` -- and read freed memory.
//!   [`Value::try_view`] returns `ArrayView<'_, T, IxDyn>`, borrowed from
//!   `&self`, so the borrow checker rejects that program.
//! * **The element type was never checked.** The caller picked the output type
//!   freely and the crate handed back a view over the runtime's buffer
//!   reinterpreted as that type; asking for `f64` on an `f32` tensor read twice
//!   as many bytes as the buffer holds. [`Value::try_view`] compares
//!   [`TensorElement::ELEMENT_TYPE`] against the type the runtime reports for
//!   the live tensor and returns [`OrtError::TypeMismatch`] instead.
//!
//! # Why `Value` owns its buffer
//!
//! `CreateTensorWithDataAsOrtValue` **borrows**. The C header is explicit:
//!
//! > `p_data` is owned by caller. `ReleaseValue` won't release `p_data`.
//! >
//! > -- `onnxruntime_c_api.h:1894`
//!
//! A `Value` that merely pointed at somebody else's `Vec` would therefore be a
//! use-after-free waiting for that `Vec` to be dropped -- and nothing in the
//! type system would connect the two. So [`Value::from_array`] copies the
//! caller's data into a buffer the `Value` itself holds, type-erased behind
//! `Box<dyn Any + Send>`, and [`Drop`] releases the `OrtValue` *before* that
//! buffer is dropped.

use std::{
    any::Any,
    convert::TryFrom,
    ffi::c_void,
    fmt,
    mem::{align_of, size_of},
    ptr::NonNull,
};

use ndarray::{ArrayView, Dimension, IxDyn};
use tracing::error;

use onnxruntime_sys as sys;

use crate::{
    AllocatorType, ElementType, MemType, TensorElement, api,
    error::{OrtError, Result, status_to_result},
    memory::MemoryInfo,
};

/// An owned, non-null `OrtTensorTypeAndShapeInfo`.
///
/// `GetTensorTypeAndShape` hands back a *newly created* info object that "must
/// be freed with `OrtApi::ReleaseTensorTypeAndShapeInfo`"
/// (`onnxruntime_c_api.h:2078`). Reading the element type and the dimensions
/// takes two more fallible calls, so releasing it by hand would mean an early
/// return between every pair of them. [`Drop`] releases it on all of those
/// paths, including unwind.
struct TensorTypeAndShape(NonNull<sys::OrtTensorTypeAndShapeInfo>);

impl TensorTypeAndShape {
    /// Reads the type-and-shape information of a tensor `OrtValue`.
    ///
    /// # Safety
    ///
    /// `value` must be a live `OrtValue` this process owns and has not
    /// released. It is only read.
    unsafe fn of(value: *const sys::OrtValue) -> Result<Self> {
        let api = api()?;
        let mut ptr: *mut sys::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
        // SAFETY: `value` is the live `OrtValue` this function's own contract
        // promised, and `ptr` is a valid out-parameter this frame owns. The
        // call documents failure for a non-tensor `OrtValue`, which is reported
        // rather than assumed away.
        let status = unsafe { api.GetTensorTypeAndShape.unwrap()(value, &mut ptr) };
        // SAFETY: `status` is the value `GetTensorTypeAndShape` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetTensorTypeAndShape)?;
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("TensorTypeAndShapeInfo".to_owned()))
    }

    /// The element type the runtime reports for the tensor.
    fn element_type(&self) -> Result<ElementType> {
        let api = api()?;
        let mut raw = sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        // SAFETY: `self.0` is the live info object this type owns; only `Drop`
        // releases it and `self` is alive here. `raw` is a valid out-parameter.
        let status = unsafe { api.GetTensorElementType.unwrap()(self.0.as_ptr(), &mut raw) };
        // SAFETY: `status` is the value `GetTensorElementType` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::TensorElementType)?;
        // Total conversion: a value this build has never heard of becomes
        // `ElementType::Unknown`, which then fails the type gate in `try_view`
        // like any other mismatch rather than becoming an invalid discriminant.
        Ok(ElementType::from(raw))
    }

    /// The tensor's dimensions, exactly as the runtime reports them.
    ///
    /// Returned as `i64` rather than `usize` on purpose: the C API's dimension
    /// type is signed and a symbolic ("dynamic") dimension is reported as a
    /// negative number. Converting here would hide the very values
    /// [`Value::try_view`] has to reject.
    fn dimensions(&self) -> Result<Vec<i64>> {
        let api = api()?;
        let mut num_dims: usize = 0;
        // SAFETY: `self.0` is the live info object this type owns; `num_dims` is
        // a valid out-parameter this frame owns.
        let status = unsafe { api.GetDimensionsCount.unwrap()(self.0.as_ptr(), &mut num_dims) };
        // SAFETY: `status` is the value `GetDimensionsCount` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetDimensionsCount)?;

        // A rank-0 tensor (a scalar) is legal and has no dimensions at all;
        // `GetDimensions` is simply not called for it, so the empty `Vec`'s
        // dangling pointer never reaches C.
        let mut dims = vec![0_i64; num_dims];
        if num_dims != 0 {
            // SAFETY: `dims` was just allocated with exactly `num_dims`
            // elements -- the count this same info object reported one call
            // ago -- so the runtime writes within the allocation.
            let status =
                unsafe { api.GetDimensions.unwrap()(self.0.as_ptr(), dims.as_mut_ptr(), num_dims) };
            // SAFETY: `status` is the value `GetDimensions` just returned, so it is
            // null or an `OrtStatus` this process owns and has not released, and it
            // is not used again after ownership transfers here.
            unsafe { status_to_result(status) }.map_err(OrtError::GetDimensions)?;
        }
        Ok(dims)
    }

    /// The runtime's own element count for the tensor.
    ///
    /// **Only meaningful once every dimension is known to be non-negative.**
    /// `GetTensorShapeElementCount` multiplies the dimensions as `size_t`, so a
    /// single negative dimension makes it return `usize::MAX`. Building a slice
    /// length out of that would be catastrophic, which is why [`Value::try_view`]
    /// validates the dimensions first and only then uses this as a cross-check.
    fn element_count(&self) -> Result<usize> {
        let api = api()?;
        let mut count: usize = 0;
        // SAFETY: `self.0` is the live info object this type owns; `count` is a
        // valid out-parameter this frame owns.
        let status =
            unsafe { api.GetTensorShapeElementCount.unwrap()(self.0.as_ptr(), &mut count) };
        // SAFETY: `status` is the value `GetTensorShapeElementCount` just returned,
        // so it is null or an `OrtStatus` this process owns and has not released,
        // and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetTensorTypeAndShape)?;
        Ok(count)
    }
}

impl Drop for TensorTypeAndShape {
    fn drop(&mut self) {
        // An info object can only exist if the library already loaded, so
        // `api()` succeeding is the normal case. If it somehow does not there is
        // no vtable to reach the release function through, and leaking one
        // object beats panicking in a destructor.
        if let Ok(api) = api() {
            if let Some(release) = api.ReleaseTensorTypeAndShapeInfo {
                // SAFETY: `self.0` is the info object `TensorTypeAndShape::of`
                // took ownership of. This type is not `Clone`, nothing else
                // releases it, and `drop` runs exactly once -- so this releases
                // it exactly once, and nothing reads it afterwards.
                unsafe { release(self.0.as_ptr()) };
            }
        }
    }
}

/// Reads the element type of a tensor `OrtValue` without borrowing a [`Value`].
///
/// It was `pub(crate)` and shared with `OrtOwnedTensorExtractor`, which received
/// a raw `OrtValue` from `Run` rather than a [`Value`] but needed the *same*
/// element-type gate. Task 6 deleted that type when `Session::run` started
/// returning `Value`s, so the only caller left is [`Value::element_type`] in
/// this module and the visibility is narrowed to match.
///
/// Kept as a function rather than folded into that one caller because its
/// contract is about a raw `OrtValue`, not about a `Value`: stating it once here
/// is what lets `element_type`'s own SAFETY comment discharge it in a line.
///
/// # Safety
///
/// `value` must be a live `OrtValue` this process owns and has not released.
unsafe fn element_type_of(value: *const sys::OrtValue) -> Result<ElementType> {
    // SAFETY: forwarded verbatim from this function's own contract.
    let info = unsafe { TensorTypeAndShape::of(value) }?;
    info.element_type()
}

/// A tensor owned by this process.
///
/// `Value` owns the buffer ONNX Runtime reads from. That is not incidental:
/// `CreateTensorWithDataAsOrtValue` **borrows** the caller's memory -- the C
/// header states "`ReleaseValue` won't release `p_data`"
/// (`onnxruntime_c_api.h:1894`) -- so a `Value` that did not own its buffer
/// would be a use-after-free waiting for the caller to drop a `Vec`.
///
/// Data comes out through [`try_view`](Value::try_view) and nowhere else, which
/// is what makes the element-type check unavoidable rather than advisory.
///
/// # Thread safety
///
/// `Value` is neither `Send` nor `Sync`, because it holds a `NonNull`. That is
/// the conservative default and it is deliberate: nothing in the C API headers
/// documents which operations on an `OrtValue` are safe to perform from another
/// thread, and adding an auto trait later is a backwards-compatible change
/// whereas removing one is not.
pub struct Value {
    /// The `OrtValue` this type owns. Released exactly once, by [`Drop`].
    ptr: NonNull<sys::OrtValue>,
    /// The buffer ONNX Runtime borrows, kept alive for exactly as long as the
    /// `OrtValue` that borrows it.
    ///
    /// `None` for a tensor the runtime allocated itself (an inference output),
    /// where there is no caller-owned buffer to keep alive. `Some` for one built
    /// by [`Value::from_array`].
    ///
    /// Declared *after* `ptr` so that field-drop order runs it after the [`Drop`]
    /// impl's `ReleaseValue`.
    _buffer: Option<Box<dyn Any + Send>>,
    /// The memory description handed to `CreateTensorWithDataAsOrtValue`.
    ///
    /// ONNX Runtime copies the `OrtMemoryInfo` into the tensor it creates, so
    /// outliving the call would be enough; keeping it for the whole life of the
    /// `Value` costs one pointer and removes the need to rely on that.
    _memory_info: Option<MemoryInfo>,
}

impl fmt::Debug for Value {
    /// Hand-written because `dyn Any` is not `Debug`.
    ///
    /// Deliberately does **not** print the data: formatting it would mean
    /// reading the tensor, which needs the element type, which can fail -- and a
    /// `Debug` impl has nowhere to report that.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Value")
            .field("ptr", &self.ptr)
            .field("owns_buffer", &self._buffer.is_some())
            .finish()
    }
}

impl Value {
    /// Builds a tensor from an `ndarray` view, **copying** the data.
    ///
    /// The copy is not a missed optimisation. Two independent reasons force it:
    ///
    /// * the runtime only *borrows* the buffer it is given, so the buffer has to
    ///   belong to something whose lifetime is tied to the `OrtValue` -- and
    ///   that something is the returned `Value`;
    /// * an `ArrayView` need not be contiguous. A sliced or transposed view has
    ///   no single run of memory to hand to C at all.
    ///
    /// `T: Send` is required only because the owned buffer is stored as
    /// `Box<dyn Any + Send>`. Nothing here moves it across a thread; the bound
    /// exists so that the buffer is never the reason `Value` cannot become
    /// `Send` later. All ten types [`TensorElement`] is implemented for satisfy
    /// it.
    ///
    /// # Errors
    ///
    /// Returns [`OrtError::UnsupportedElementType`] if `T`'s element type is not
    /// one this crate can hand to the runtime as raw bytes, and
    /// [`OrtError::CreateTensorWithData`] if the runtime rejects the tensor.
    pub fn from_array<T, D>(array: ArrayView<'_, T, D>) -> Result<Self>
    where
        T: TensorElement + Send,
        D: Dimension,
    {
        // This match reads `T::ELEMENT_TYPE` -- the *ONNX* type -- and refuses
        // every value outside the ten this crate can hand to C as raw bytes. It
        // is a capability check, not a layout check: it says nothing about `T`'s
        // Rust representation, and a `T` claiming `Float` passes it whatever its
        // size happens to be.
        //
        // What makes `T::ELEMENT_TYPE` describe `T`'s bytes is a different
        // mechanism: `TensorElement` is an `unsafe trait`, and its `# Safety`
        // section requires same size, same alignment and every-bit-pattern-valid
        // for the type it names -- an obligation an out-of-crate implementor has
        // to write `unsafe impl` to take on.
        //
        // Both are needed and they do different jobs: the trait's contract rules
        // out a `T` whose bytes are not the runtime's, and this match rules out
        // an element type this crate has no code path for. `String` is the one
        // that could not be fixed by any `T`: its data is `std::string[]`, never
        // `T[]`.
        match T::ELEMENT_TYPE {
            ElementType::Float
            | ElementType::Double
            | ElementType::Int8
            | ElementType::Int16
            | ElementType::Int32
            | ElementType::Int64
            | ElementType::Uint8
            | ElementType::Uint16
            | ElementType::Uint32
            | ElementType::Uint64 => {}
            other => return Err(OrtError::UnsupportedElementType(other)),
        }

        let shape: Vec<i64> = array
            .shape()
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| OrtError::InvalidDimensions))
            .collect::<Result<Vec<i64>>>()?;

        // Boxed before the pointer is taken, so the pointer is derived from a
        // location that never moves again. (Moving a `Vec` would be fine too --
        // it moves three words of header, not the heap allocation -- but this
        // way the argument does not depend on that.)
        let mut buffer: Box<Vec<T>> = Box::new(array.iter().copied().collect());
        let byte_len = buffer
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(OrtError::InvalidDimensions)?;
        let data_ptr = buffer.as_mut_ptr() as *mut c_void;

        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default)?;
        let api = api()?;
        let mut out: *mut sys::OrtValue = std::ptr::null_mut();
        // SAFETY: `memory_info.ptr` is a live `OrtMemoryInfo`, owned by the
        // `MemoryInfo` that is moved into the returned `Value` below.
        // `data_ptr`/`byte_len` describe `buffer`'s heap allocation exactly, and
        // that allocation is kept alive by the same `Value` and dropped only
        // *after* `ReleaseValue` -- which is the whole point, because the
        // runtime borrows this buffer and never frees it. `shape` outlives the
        // call and has exactly `shape.len()` elements. `out` is a valid
        // out-parameter this frame owns.
        let status = unsafe {
            api.CreateTensorWithDataAsOrtValue.unwrap()(
                memory_info.ptr,
                data_ptr,
                byte_len,
                shape.as_ptr(),
                shape.len(),
                T::ELEMENT_TYPE.into(),
                &mut out,
            )
        };
        // SAFETY: `status` is the value `CreateTensorWithDataAsOrtValue` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateTensorWithData)?;

        let ptr = NonNull::new(out)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("Tensor".to_owned()))?;

        Ok(Value {
            ptr,
            _buffer: Some(buffer),
            _memory_info: Some(memory_info),
        })
    }

    /// Takes ownership of an `OrtValue` the runtime allocated for an inference
    /// output.
    ///
    /// `_buffer` is `None`: `Run` allocates the output tensor's storage itself,
    /// so there is no caller-owned buffer to keep alive -- only the `OrtValue`
    /// to release.
    ///
    /// # Safety
    ///
    /// `ptr` must be a live `OrtValue` that this process owns and has not
    /// released. Ownership transfers to the returned `Value`, which releases it
    /// exactly once in [`Drop`]: the caller must not release it, must not pass
    /// the same pointer twice, and must not use it afterwards.
    pub(crate) unsafe fn from_run_output(ptr: NonNull<sys::OrtValue>) -> Self {
        Value {
            ptr,
            _buffer: None,
            _memory_info: None,
        }
    }

    /// The `OrtValue` this `Value` owns, for handing to the C API as an *input*.
    ///
    /// Borrowed, never transferred: the returned pointer is only valid while
    /// `self` is alive, and only [`Drop`] may release it.
    pub(crate) fn as_ptr(&self) -> *mut sys::OrtValue {
        self.ptr.as_ptr()
    }

    /// The element type the runtime reports for this tensor.
    ///
    /// Read from the live `OrtValue` on every call rather than remembered from
    /// construction: a `Value` produced by inference was never constructed here,
    /// and the runtime is the only authority on what it holds.
    pub fn element_type(&self) -> Result<ElementType> {
        // SAFETY: `self.ptr` is the `OrtValue` this `Value` owns. It is released
        // only by `Drop`, and `self` is alive for this borrow.
        unsafe { element_type_of(self.ptr.as_ptr()) }
    }

    /// The tensor's shape, exactly as the runtime reports it.
    ///
    /// `i64`, not `usize`: the C API's dimension type is signed, and hiding that
    /// would hide the negative ("symbolic") dimensions that
    /// [`try_view`](Value::try_view) has to reject.
    pub fn shape(&self) -> Result<Vec<i64>> {
        // SAFETY: `self.ptr` is the `OrtValue` this `Value` owns. It is released
        // only by `Drop`, and `self` is alive for this borrow.
        let info = unsafe { TensorTypeAndShape::of(self.ptr.as_ptr()) }?;
        info.dimensions()
    }

    /// Borrows the tensor's data as `T`.
    ///
    /// Two soundness properties, both structural rather than documented:
    ///
    /// * the returned view borrows `&self`, so it **cannot outlive this
    ///   `Value`** -- the program that clones the view out and reads it after
    ///   the tensor is dropped no longer compiles;
    /// * `T` is checked against the element type the runtime reports for the
    ///   live tensor, so a mismatched request is an `Err` rather than a
    ///   wrong-width read off the end of the buffer.
    ///
    /// # Errors
    ///
    /// * [`OrtError::IsTensorCheck`] if the `OrtValue` is not a tensor.
    /// * [`OrtError::UnsupportedElementType`] for a string tensor.
    ///   `GetTensorMutableData` documents string tensors as unsupported but does
    ///   **not** reject them -- the guard is commented out in the runtime -- and
    ///   it would hand back a `std::string[]`, so the rejection has to happen
    ///   here.
    /// * [`OrtError::TypeMismatch`] if the tensor does not hold `T`.
    /// * [`OrtError::NegativeDimension`] if any dimension is negative.
    /// * [`OrtError::MisalignedTensorData`] if the runtime's buffer is not
    ///   aligned for `T`.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> onnxruntime::Result<()> {
    /// use onnxruntime::{ndarray::ArrayView1, OrtError, Value};
    ///
    /// let value = Value::from_array(ArrayView1::from(&[1.0_f32, 2.0, 3.0]).into_dyn())?;
    ///
    /// // The type the tensor really holds:
    /// assert_eq!(value.try_view::<f32>()?.iter().copied().collect::<Vec<_>>(), [1.0, 2.0, 3.0]);
    ///
    /// // Any other type is refused, not reinterpreted:
    /// assert!(matches!(value.try_view::<f64>(), Err(OrtError::TypeMismatch { .. })));
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_view<T: TensorElement>(&self) -> Result<ArrayView<'_, T, IxDyn>> {
        let api = api()?;

        // (0) `GetTensorMutableData`'s contract is stated for tensors. Check
        //     that first, so the rest of this function is operating on one.
        let mut is_tensor = 0;
        // SAFETY: `self.ptr` is the `OrtValue` this `Value` owns and has not
        // released; `is_tensor` is a valid out-parameter this frame owns.
        let status = unsafe { api.IsTensor.unwrap()(self.ptr.as_ptr(), &mut is_tensor) };
        // SAFETY: `status` is the value `IsTensor` just returned, so it is null or
        // an `OrtStatus` this process owns and has not released, and it is not used
        // again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::IsTensor)?;
        if is_tensor != 1 {
            return Err(OrtError::IsTensorCheck);
        }

        // SAFETY: `self.ptr` is the `OrtValue` this `Value` owns. It is released
        // only by `Drop`, and `self` is alive for this borrow.
        let info = unsafe { TensorTypeAndShape::of(self.ptr.as_ptr()) }?;
        let actual = info.element_type()?;

        // (1) String tensors, rejected in Rust because the runtime does not
        //     reject them. `GetTensorMutableData` is documented "string tensors
        //     are not supported" (onnxruntime_c_api.h:1914) but the assertion
        //     that would enforce it is commented out, so it returns a pointer to
        //     an array of `std::string` -- which is not `T[]` for any `T`.
        if actual == ElementType::String {
            return Err(OrtError::UnsupportedElementType(ElementType::String));
        }

        // (2) THE TYPE GATE. Without this, `T` is whatever the caller wrote and
        //     the view spans `len * size_of::<T>()` bytes of a buffer that holds
        //     `len * size_of::<actual>()`.
        if actual != T::ELEMENT_TYPE {
            return Err(OrtError::TypeMismatch {
                requested: T::ELEMENT_TYPE,
                actual,
            });
        }

        // (3) Dimensions BEFORE any length. `GetTensorShapeElementCount`
        //     multiplies the dimensions as `size_t`, so one negative dimension
        //     makes it return `usize::MAX`; a slice built from that length would
        //     cover the whole address space.
        let dims = info.dimensions()?;
        if dims.iter().any(|&d| d < 0) {
            return Err(OrtError::NegativeDimension { shape: dims });
        }

        let mut shape: Vec<usize> = Vec::with_capacity(dims.len());
        let mut count: usize = 1;
        for &d in &dims {
            // Non-negative, checked immediately above.
            let d = d as usize;
            count = count.checked_mul(d).ok_or(OrtError::InvalidDimensions)?;
            shape.push(d);
        }
        // `ArrayView::from_shape_ptr` requires the whole span to be a valid
        // single allocation, which caps it at `isize::MAX` bytes.
        let byte_len = count
            .checked_mul(size_of::<T>())
            .ok_or(OrtError::InvalidDimensions)?;
        if byte_len > isize::MAX as usize {
            return Err(OrtError::InvalidDimensions);
        }
        // Cross-check against the runtime's own count, now that it is safe to
        // ask: the dimensions this view is built from must be the dimensions the
        // runtime sized the buffer with.
        if info.element_count()? != count {
            return Err(OrtError::InvalidDimensions);
        }

        // (4) Only now, the data pointer.
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `self.ptr` is the `OrtValue` this `Value` owns, and the
        // `IsTensor` check above established it is a tensor -- which is
        // `GetTensorMutableData`'s stated precondition. `raw` is a valid
        // out-parameter this frame owns. The returned pointer stays valid "until
        // the value is destroyed" (onnxruntime_c_api.h:1911), i.e. until this
        // `Value`'s `Drop`, which outlives the returned view.
        let status = unsafe { api.GetTensorMutableData.unwrap()(self.ptr.as_ptr(), &mut raw) };
        // SAFETY: `status` is the value `GetTensorMutableData` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetTensorMutableData)?;

        let data: *const T = if count == 0 {
            // An empty tensor has no bytes to point at, and the runtime is free
            // to report that as null. A dangling-but-aligned pointer is the
            // correct Rust spelling of "valid for zero elements", and it keeps
            // a null out of `from_shape_ptr`.
            NonNull::<T>::dangling().as_ptr()
        } else {
            if raw.is_null() {
                return Err(OrtError::PointerShouldNotBeNull("TensorData".to_owned()));
            }
            // `align_of` is always a power of two, so the mask is exactly
            // "divisible by the alignment". Written this way rather than with
            // `%` or `usize::is_multiple_of`: the latter stabilised in 1.87 and
            // the workspace's declared MSRV is 1.85.
            if (raw as usize) & (align_of::<T>() - 1) != 0 {
                return Err(OrtError::MisalignedTensorData {
                    ptr: raw as usize,
                    align: align_of::<T>(),
                });
            }
            raw as *const T
        };

        // SAFETY: every precondition of `from_shape_ptr` was established above,
        // and none of them was assumed:
        //  * `data` is non-null and aligned for `T` (checked, or dangling for an
        //    empty view);
        //  * the tensor really holds `T` -- `actual == T::ELEMENT_TYPE` -- so
        //    `count * size_of::<T>()` is exactly the buffer the runtime sized;
        //  * every dimension is non-negative and the product did not overflow,
        //    and the runtime agrees with that product;
        //  * `byte_len <= isize::MAX`, so the span is expressible as one
        //    allocation;
        //  * the data outlives the view: the pointer is valid until
        //    `ReleaseValue`, which only `self`'s `Drop` performs, and the
        //    returned `ArrayView<'_, ..>` borrows `self`.
        // The view is shared, never mutable, so the `*mut` the C API returned is
        // never written through and two overlapping views cannot alias mutably.
        Ok(unsafe { ArrayView::from_shape_ptr(IxDyn(&shape), data) })
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        // `drop` cannot return an error; reaching here means the value exists,
        // so the library already loaded. If the vtable is somehow unreachable
        // there is nothing to release through, and reporting beats panicking in
        // a destructor.
        match api() {
            Ok(api) => {
                if let Some(release) = api.ReleaseValue {
                    // SAFETY: `self.ptr` is the `OrtValue` this `Value` took
                    // ownership of. `Value` is not `Clone`, nothing else
                    // releases it, and `drop` runs exactly once -- so this
                    // releases it exactly once. Any view handed out by
                    // `try_view` borrowed `self`, so none can still exist here.
                    unsafe { release(self.ptr.as_ptr()) };
                }
            }
            Err(e) => error!(
                "Cannot reach the ONNX Runtime API to release the value: {}",
                e
            ),
        }
        // `_buffer` and `_memory_info` are dropped after this function returns.
        // That ordering is the point: the runtime borrows `_buffer` and never
        // frees it, so it must outlive the `ReleaseValue` above.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array, ArrayView1, arr2, s};

    /// The gate for UB4.
    ///
    /// `try_view::<f64>()` must keep **compiling** -- the requested type is a
    /// static choice while the tensor's type is only knowable at runtime, so a
    /// compile-fail test is impossible here in principle. The instrument is a
    /// runtime `Err`.
    #[test]
    fn requesting_the_wrong_element_type_is_an_error_not_an_oob_read() {
        let v = Value::from_array(ArrayView1::from(&[1.0_f32, 2.0]).into_dyn()).unwrap();
        match v.try_view::<f64>() {
            Err(OrtError::TypeMismatch { requested, actual }) => {
                assert_eq!(requested, ElementType::Double);
                assert_eq!(actual, ElementType::Float);
            }
            other => panic!("expected a TypeMismatch, got {:?}", other.map(|_| "Ok")),
        }
        assert!(v.try_view::<f32>().is_ok());
    }

    /// Every type that is *not* the tensor's own must be refused, not just the
    /// wider one. A gate that only caught `f64`-on-`f32` would still let
    /// `i64`-on-`f32` reinterpret the bytes.
    #[test]
    fn every_other_element_type_is_refused() {
        let v = Value::from_array(ArrayView1::from(&[1.0_f32, 2.0]).into_dyn()).unwrap();
        assert!(matches!(
            v.try_view::<f64>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        assert!(matches!(
            v.try_view::<i64>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        assert!(matches!(
            v.try_view::<i32>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        assert!(matches!(
            v.try_view::<u8>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        // ...and the narrower direction, which reads *inside* the buffer and so
        // would never crash -- the failure mode that survives testing.
        let v = Value::from_array(ArrayView1::from(&[1.0_f64, 2.0]).into_dyn()).unwrap();
        assert!(matches!(
            v.try_view::<f32>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        assert!(v.try_view::<f64>().is_ok());
    }

    /// A string tensor must be refused by *this* crate.
    ///
    /// `GetTensorMutableData` documents string tensors as unsupported and then
    /// does not enforce it, returning a pointer to `std::string[]`. Asserting
    /// the specific error (rather than merely "some error") is what pins the
    /// explicit guard: delete it and the request falls through to the type gate
    /// and reports `TypeMismatch` instead.
    #[test]
    fn a_string_tensor_is_rejected() {
        let v = string_tensor();
        assert_eq!(v.element_type().unwrap(), ElementType::String);
        match v.try_view::<u8>() {
            Err(OrtError::UnsupportedElementType(ElementType::String)) => {}
            other => panic!(
                "a string tensor must be refused as unsupported, got {:?}",
                other.map(|_| "Ok")
            ),
        }
    }

    /// Builds a real ONNX Runtime string tensor, which `from_array` cannot
    /// produce (`TensorElement` is not implemented for any string type -- by
    /// design). The `Value` owns it and releases it on drop; `_buffer` is `None`
    /// because this buffer belongs to the runtime's allocator, not to us.
    fn string_tensor() -> Value {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut allocator: *mut sys::OrtAllocator = std::ptr::null_mut();
        // SAFETY: `allocator` is a valid out-parameter this frame owns. The
        // default allocator is process-wide and must not be freed.
        let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();

        let shape = [2_i64];
        let mut out: *mut sys::OrtValue = std::ptr::null_mut();
        // SAFETY: `allocator` is the live default allocator just obtained,
        // `shape` outlives the call and has exactly `shape.len()` elements, and
        // `out` is a valid out-parameter this frame owns. The resulting tensor
        // is owned by the `Value` built below, which releases it on drop.
        let status = unsafe {
            api.CreateTensorAsOrtValue.unwrap()(
                allocator,
                shape.as_ptr(),
                shape.len(),
                ElementType::String.into(),
                &mut out,
            )
        };
        // SAFETY: `status` is the value `CreateTensorAsOrtValue` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();

        Value {
            ptr: NonNull::new(out).expect("CreateTensorAsOrtValue returned null"),
            _buffer: None,
            _memory_info: None,
        }
    }

    /// The buffer must belong to the `Value`, not to the caller.
    ///
    /// `CreateTensorWithDataAsOrtValue` only borrows, so a `Value` that kept a
    /// pointer into the caller's `Vec` would read freed memory the moment that
    /// `Vec` went out of scope. Here it goes out of scope *inside* the block,
    /// and the allocator is then churned to make a stale pointer likely to see
    /// somebody else's bytes rather than its own by luck.
    #[test]
    fn the_value_owns_its_buffer_and_outlives_the_source_array() {
        let value = {
            let source: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
            Value::from_array(ArrayView1::from(&source[..]).into_dyn()).unwrap()
        };

        let churn: Vec<Vec<f32>> = (0..256).map(|_| vec![-777.0_f32; 4]).collect();
        assert_eq!(churn.len(), 256);

        let view = value.try_view::<f32>().unwrap();
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            [10.0, 20.0, 30.0, 40.0]
        );
    }

    /// An `ArrayView` need not be contiguous, so `from_array` has to gather the
    /// elements rather than reach for one run of memory.
    #[test]
    fn a_non_contiguous_view_is_copied_element_by_element() {
        let base = arr2(&[[1_i32, 2, 3, 4], [5, 6, 7, 8]]);
        let strided = base.slice(s![.., ..;2]); // columns 0 and 2
        let value = Value::from_array(strided.into_dyn()).unwrap();

        assert_eq!(value.shape().unwrap(), vec![2, 2]);
        let view = value.try_view::<i32>().unwrap();
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), [1, 3, 5, 7]);
    }

    #[test]
    fn shape_and_element_type_round_trip() {
        let a: Array<i64, _> = Array::from_shape_vec((2, 3), (0..6_i64).collect()).unwrap();
        let value = Value::from_array(a.view().into_dyn()).unwrap();
        assert_eq!(value.shape().unwrap(), vec![2, 3]);
        assert_eq!(value.element_type().unwrap(), ElementType::Int64);
        let view = value.try_view::<i64>().unwrap();
        assert_eq!(view.shape(), &[2, 3]);
        assert_eq!(view[[1, 2]], 5);
    }

    /// A rank-0 tensor is legal: no dimensions at all, exactly one element.
    #[test]
    fn a_scalar_tensor_has_rank_zero_and_one_element() {
        let a = ndarray::arr0(7.0_f64);
        let value = Value::from_array(a.view().into_dyn()).unwrap();
        assert_eq!(value.shape().unwrap(), Vec::<i64>::new());
        let view = value.try_view::<f64>().unwrap();
        assert_eq!(view.len(), 1);
        assert_eq!(view[ndarray::IxDyn(&[])], 7.0);
    }

    /// A zero-length dimension is legal -- a dynamic batch of 0, say -- and the
    /// runtime is free to report a null data pointer for it. The view must come
    /// back empty rather than dereferencing null or building a slice from the
    /// `usize::MAX` that an unchecked length computation would produce.
    #[test]
    fn an_empty_tensor_views_as_an_empty_view() {
        let a: Array<f32, _> = Array::zeros((0, 3));
        let value = Value::from_array(a.view().into_dyn()).unwrap();
        assert_eq!(value.shape().unwrap(), vec![0, 3]);
        let view = value.try_view::<f32>().unwrap();
        assert_eq!(view.len(), 0);
        assert_eq!(view.shape(), &[0, 3]);
        assert_eq!(view.iter().count(), 0);
    }

    /// A view can be taken twice. Both are shared, so they may overlap.
    #[test]
    fn two_views_may_coexist() {
        let value = Value::from_array(ArrayView1::from(&[1.0_f32, 2.0]).into_dyn()).unwrap();
        let a = value.try_view::<f32>().unwrap();
        let b = value.try_view::<f32>().unwrap();
        assert_eq!(a.as_ptr(), b.as_ptr());
    }
}
