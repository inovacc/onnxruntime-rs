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
//! type system would connect the two. So a `Value` built here **owns** the
//! buffer it lends out, type-erased behind `Box<dyn Any + Send>`, and [`Drop`]
//! releases the `OrtValue` *before* that buffer is dropped.
//!
//! Owning it does not mean copying into it. There are two constructors and they
//! differ in exactly that:
//!
//! * [`Value::from_array`] takes an `ArrayView` and **copies**, because a view
//!   need not be contiguous -- a sliced or transposed one has no single run of
//!   memory to hand to C at all;
//! * [`Value::from_vec`] takes a `Vec<T>` by value and **moves** it in. The
//!   heap allocation is never touched: the runtime is handed a pointer to the
//!   caller's own bytes, and [`Value::from_vec`]'s own test asserts that the
//!   address `GetTensorMutableData` reports is the address the `Vec` had before
//!   the move.
//!
//! That distinction is the whole point of the second constructor. A decode loop
//! that rebuilds its inputs every step pays a fresh allocation and a fresh copy
//! per token; one that owns its buffers and rewrites them through
//! [`Value::try_view_mut`] pays neither.
//!
//! # Strings are the exception, and they own nothing
//!
//! A **string** tensor is not a buffer of `T` at all. Its storage is an array of
//! C++ `std::string` objects, so there is no Rust type whose bytes could be lent
//! to the runtime and no `T` for which `try_view::<T>()` could ever be sound --
//! which is why [`TensorElement`] is deliberately not implemented for any string
//! type and why [`Value::try_view`] refuses [`ElementType::String`] outright.
//!
//! So the string path is a different API from end to end, and it inverts the
//! ownership question rather than answering it:
//!
//! * [`Value::from_strings`] calls `CreateTensorAsOrtValue`, which asks the
//!   runtime's own **allocator** for the storage, and then `FillStringTensor`,
//!   which **copies** each string in. There is no caller buffer for the runtime
//!   to borrow, so `_buffer` is `None` -- the same shape as an inference output,
//!   and for the same reason: these bytes are the runtime's.
//! * [`Value::try_strings`] reads them back with `GetStringTensorDataLength` +
//!   `GetStringTensorContent` and returns **owned** `String`s. Owned, not
//!   borrowed, because handing out a view would mean handing out a pointer into
//!   a `std::string[]`, and that is exactly what has no sound Rust spelling.
//!
//! Because `_buffer` is `None`, a string tensor is automatically on the refusing
//! side of every rule that asks `owns_its_buffer` -- it can never be
//! borrowed mutably, and it can never be supplied to
//! [`Session::run_into`](crate::session::Session::run_into) as a pre-allocated
//! output slot. Those restrictions did not have to be extended to cover it; it
//! arrives already inside them.

use std::{
    any::Any,
    convert::TryFrom,
    ffi::{CString, c_char, c_void},
    fmt,
    mem::{align_of, size_of},
    ptr::NonNull,
};

use ndarray::{ArrayView, ArrayViewMut, Dimension, IxDyn};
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

    /// The tensor's shape as `usize` extents, plus their product, with every
    /// step that makes those numbers trustworthy already performed.
    ///
    /// The order is load-bearing and is the reason this is one function rather
    /// than a habit repeated at each call site:
    ///
    /// 1. every dimension is checked non-negative **first**, because
    ///    [`element_count`](Self::element_count) multiplies them as `size_t` and
    ///    a single negative entry makes it report `usize::MAX`;
    /// 2. the product is computed with `checked_mul`, so an overflow is an error
    ///    rather than a wrapped length;
    /// 3. only then is the runtime's own count asked for, and it must agree.
    ///
    /// Shared by [`Value::checked_tensor_data`] and [`Value::try_strings`],
    /// which need the same guarantees for different reasons -- the first sizes a
    /// view of `T`, the second sizes an offsets array the runtime writes into --
    /// and which must not come to disagree about what a valid shape is.
    fn checked_shape(&self) -> Result<(Vec<usize>, usize)> {
        let dims = self.dimensions()?;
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

        // Now that it is safe to ask: the dimensions a caller builds a length
        // from must be the dimensions the runtime sized the tensor with.
        if self.element_count()? != count {
            return Err(OrtError::InvalidDimensions);
        }
        Ok((shape, count))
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

/// Refuses every element type this crate has no code path for.
///
/// A **capability** check, and deliberately not a layout check: it reads the
/// *ONNX* type a Rust type claims and says nothing about that type's Rust
/// representation. A `T` claiming `Float` passes it whatever its size happens to
/// be.
///
/// What makes `T::ELEMENT_TYPE` describe `T`'s bytes is a different mechanism:
/// [`TensorElement`] is an `unsafe trait`, and its `# Safety` section requires
/// same size, same alignment and every-bit-pattern-valid for the type it names
/// -- an obligation an out-of-crate implementor has to write `unsafe impl` to
/// take on.
///
/// Both are needed and they do different jobs: the trait's contract rules out a
/// `T` whose bytes are not the runtime's, and this rules out an element type
/// this crate has no code path for. The two really are independent, and
/// `tests::from_array_still_rejects_an_element_type_the_crate_has_no_path_for`
/// pins that: it builds a *sound* [`TensorElement`] impl for ONNX
/// `FLOAT8E4M3FN` and this function still refuses it. `String` is the one that
/// could not be fixed by any `T`: its data is `std::string[]`, never `T[]`, so
/// it is not reached through this gate at all -- [`Value::from_strings`] does
/// not hand a Rust buffer to the runtime and therefore never asks this question.
///
/// Called from one place -- `Value::from_owned_buffer`, the tail the two
/// buffer-lending constructors share -- so `from_array` and `from_vec` cannot
/// come to disagree about what this crate can move.
fn check_movable_element_type(ty: ElementType) -> Result<()> {
    match ty {
        ElementType::Float
        | ElementType::Double
        | ElementType::Int8
        | ElementType::Int16
        | ElementType::Int32
        | ElementType::Int64
        | ElementType::Uint8
        | ElementType::Uint16
        | ElementType::Uint32
        | ElementType::Uint64
        // The two 16-bit float types, whose Rust side is `F16`/`Bf16` rather
        // than a primitive. Nothing else about this path changes: both are
        // two bytes wide and the runtime borrows the buffer as opaque bytes,
        // exactly as it does for `u16`.
        | ElementType::Float16
        | ElementType::Bfloat16 => Ok(()),
        other => Err(OrtError::UnsupportedElementType(other)),
    }
}

/// The process-wide default allocator.
///
/// Needed only by the string path: `CreateTensorAsOrtValue` asks an allocator
/// for the tensor's storage, where `CreateTensorWithDataAsOrtValue` borrows the
/// caller's. The C API documents this particular allocator as a single instance
/// shared by every caller which "should NOT be freed"
/// (`onnxruntime_c_api.h`, `GetAllocatorWithDefaultOptions`), which is why this
/// hands back a bare pointer with no guard type around it: there is nothing to
/// release, and wrapping it would invent an ownership that does not exist.
fn default_allocator() -> Result<*mut sys::OrtAllocator> {
    let api = api()?;
    let mut allocator: *mut sys::OrtAllocator = std::ptr::null_mut();
    // SAFETY: `allocator` is a valid out-parameter this frame owns and borrows
    // uniquely; the call only writes to it. Nothing is transferred -- the
    // allocator is process-wide and outlives every `Value`.
    let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator) };
    // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
    // returned, so it is null or an `OrtStatus` this process owns and has not
    // released, and it is not used again after ownership transfers here.
    unsafe { status_to_result(status) }.map_err(OrtError::Allocator)?;
    if allocator.is_null() {
        return Err(OrtError::PointerShouldNotBeNull("Allocator".to_owned()));
    }
    Ok(allocator)
}

/// A tensor owned by this process.
///
/// `Value` owns the buffer ONNX Runtime reads from. That is not incidental:
/// `CreateTensorWithDataAsOrtValue` **borrows** the caller's memory -- the C
/// header states "`ReleaseValue` won't release `p_data`"
/// (`onnxruntime_c_api.h:1894`) -- so a `Value` that did not own its buffer
/// would be a use-after-free waiting for the caller to drop a `Vec`.
///
/// Data comes out through [`try_view`](Value::try_view) and
/// [`try_view_mut`](Value::try_view_mut) and nowhere else, which is what makes
/// the element-type check unavoidable rather than advisory -- both run the same
/// checks, from the same code.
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
    /// by [`Value::from_array`] or [`Value::from_vec`].
    ///
    /// Which of the two it is also decides whether
    /// [`Value::try_view_mut`] will hand out a mutable view: `Some` is the
    /// crate's proof that these bytes are reachable from exactly one `Value` and
    /// from nothing else, which `&mut self` alone does not establish.
    ///
    /// This buffer must outlive the `OrtValue` that borrows it, i.e. it must not
    /// be freed until the [`Drop`] impl's `ReleaseValue` has run. **What
    /// guarantees that is the `Drop` impl, not this field's position.** Rust
    /// runs `Drop::drop` for the struct *first* and only then the drop glue of
    /// each field, so `ReleaseValue` precedes this `Box`'s deallocation whatever
    /// the declaration order. (Order relative to `ptr` could not matter in any
    /// case: `ptr` is a `NonNull` and has no drop glue at all.)
    ///
    /// Spelled out because the comment that used to sit here reached the right
    /// conclusion from a wrong premise, and reordering these fields on the
    /// strength of it would be a change made for a reason that was never true.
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
    /// `Send` later. All twelve types [`TensorElement`] is implemented for --
    /// the ten primitives plus [`F16`](crate::F16) and [`Bf16`](crate::Bf16) --
    /// satisfy it.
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
        let shape: Vec<i64> = array
            .shape()
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| OrtError::InvalidDimensions))
            .collect::<Result<Vec<i64>>>()?;

        // `collect` is the copy. It is also what makes the shape and the buffer
        // agree by construction: an `ArrayView`'s element count *is* the product
        // of its shape, so the length check inside `from_owned_buffer` cannot
        // fire on this path.
        Self::from_owned_buffer(array.iter().copied().collect::<Vec<T>>(), shape)
    }

    /// Builds a tensor from a `Vec`, **moving** it in -- no copy.
    ///
    /// This is [`from_array`](Self::from_array)'s counterpart and the difference
    /// is the entire reason it exists. `from_array` has to gather the elements,
    /// because an `ArrayView` need not be contiguous. A `Vec<T>` always is, and
    /// it is already a heap allocation this crate can take ownership of -- so
    /// the runtime is handed a pointer straight into the caller's own bytes and
    /// nothing is copied.
    ///
    /// Moving the `Vec` moves three words of header; the element allocation is
    /// not touched and does not move. `tests::from_vec_hands_the_runtime_the_callers_own_allocation`
    /// pins exactly that by capturing `Vec::as_ptr` *before* the move and
    /// comparing it against the address `GetTensorMutableData` reports
    /// afterwards, with `tests::from_array_copies_so_the_from_vec_comparison_is_not_vacuous`
    /// as the control that shows the comparison can fail.
    ///
    /// The buffer stays owned by the returned `Value` for the same reason it
    /// does in `from_array`: `CreateTensorWithDataAsOrtValue` borrows and
    /// "`ReleaseValue` won't release `p_data`" (`onnxruntime_c_api.h:1894`).
    /// What changes is who allocated it, not who owns it afterwards.
    ///
    /// `shape` is separate from the data because a `Vec` is flat, so it is the
    /// one place in this crate where the two can disagree -- and they are
    /// compared rather than trusted: a shape describing more elements than the
    /// buffer holds is [`OrtError::ShapeDataMismatch`], not a read off the end
    /// of the allocation.
    ///
    /// # Errors
    ///
    /// * [`OrtError::ShapeDataMismatch`] if `product(shape) != data.len()`.
    /// * [`OrtError::UnsupportedElementType`] if `T`'s element type is not one
    ///   this crate can hand to the runtime as raw bytes.
    /// * [`OrtError::InvalidDimensions`] if an extent does not fit in the C
    ///   API's signed dimension type, or the element count overflows.
    /// * [`OrtError::CreateTensorWithData`] if the runtime rejects the tensor.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> onnxruntime::Result<()> {
    /// use onnxruntime::{OrtError, Value};
    ///
    /// let mut value = Value::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
    /// assert_eq!(value.shape()?, vec![2, 3]);
    ///
    /// // The buffer is the `Value`'s now, and can be rewritten in place:
    /// value.try_view_mut::<f32>()?[[1, 2]] = 60.0;
    /// assert_eq!(value.try_view::<f32>()?[[1, 2]], 60.0);
    ///
    /// // A shape that does not describe the data is refused, not trusted:
    /// assert!(matches!(
    ///     Value::from_vec(vec![1.0_f32, 2.0], [3]),
    ///     Err(OrtError::ShapeDataMismatch { .. })
    /// ));
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_vec<T>(data: Vec<T>, shape: impl AsRef<[usize]>) -> Result<Self>
    where
        T: TensorElement + Send,
    {
        let shape: Vec<i64> = shape
            .as_ref()
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| OrtError::InvalidDimensions))
            .collect::<Result<Vec<i64>>>()?;

        // `data` is handed over by value. Moving a `Vec` moves three words of
        // header; the element allocation is not read, not written and not
        // reallocated, which is what makes this constructor free.
        Self::from_owned_buffer(data, shape)
    }

    /// Builds a **string** tensor, copying each string into the runtime's own
    /// storage.
    ///
    /// The odd one out among the constructors, and deliberately so. A string
    /// tensor's storage is an array of C++ `std::string` objects, not a run of
    /// `T`, so there is nothing for the runtime to *borrow*: this calls
    /// `CreateTensorAsOrtValue`, which asks the default allocator to create the
    /// storage, and then `FillStringTensor`, which copies the bytes in. The
    /// returned `Value` therefore has no owned buffer -- `_buffer` is `None`,
    /// the same shape as an inference output -- which is exactly right, because
    /// the bytes really are the runtime's.
    ///
    /// One consequence follows for free rather than by a new rule:
    /// [`try_view_mut`](Self::try_view_mut) and
    /// [`Session::run_into`](crate::session::Session::run_into) both refuse a
    /// tensor whose buffer this crate did not allocate, so both already refuse
    /// this one.
    ///
    /// Read it back with [`try_strings`](Self::try_strings).
    /// [`try_view`](Self::try_view) will **not** read it, whatever `T` is asked
    /// for: `GetTensorMutableData` would hand back a `std::string[]`, which is
    /// not `T[]` for any `T`, so it is refused with
    /// [`OrtError::UnsupportedElementType`].
    ///
    /// `shape` is separate from the data for the same reason it is in
    /// [`from_vec`](Self::from_vec) -- a slice is flat -- and is checked against
    /// it rather than trusted.
    ///
    /// # Errors
    ///
    /// * [`OrtError::ShapeDataMismatch`] if `product(shape) != strings.len()`.
    /// * [`OrtError::InvalidDimensions`] if an extent does not fit in the C
    ///   API's signed dimension type, or the element count overflows.
    /// * [`OrtError::CreateTensor`] if the runtime rejects the tensor.
    /// * [`OrtError::CStringNulError`] if a string contains an interior NUL
    ///   byte. `FillStringTensor` takes NUL-terminated strings and measures each
    ///   with `strlen`, so such a string cannot be handed over without being
    ///   silently truncated at the NUL.
    /// * [`OrtError::FillStringTensor`] if the runtime rejects the contents.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> onnxruntime::Result<()> {
    /// use onnxruntime::{ElementType, OrtError, Value};
    ///
    /// let value = Value::from_strings(&["olá", "", "mundo"], [3])?;
    /// assert_eq!(value.element_type()?, ElementType::String);
    /// assert_eq!(value.shape()?, vec![3]);
    /// assert_eq!(value.try_strings()?, vec!["olá", "", "mundo"]);
    ///
    /// // Not viewable as bytes -- the storage is `std::string[]`, not `u8[]`:
    /// assert!(matches!(
    ///     value.try_view::<u8>(),
    ///     Err(OrtError::UnsupportedElementType(ElementType::String))
    /// ));
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_strings<S>(strings: &[S], shape: impl AsRef<[usize]>) -> Result<Self>
    where
        S: AsRef<str>,
    {
        let shape_i64: Vec<i64> = shape
            .as_ref()
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| OrtError::InvalidDimensions))
            .collect::<Result<Vec<i64>>>()?;

        // The shape must describe the slice. Nothing is lent out on this path,
        // so a disagreement is not a memory-safety problem the way it is in
        // `from_owned_buffer` -- but a tensor the runtime sizes for more
        // elements than were supplied would silently hold empty strings the
        // caller never wrote, and one sized for fewer would silently drop the
        // tail. Both are refused for the same reason `from_vec` refuses them.
        let mut described: usize = 1;
        for &d in shape.as_ref() {
            described = described
                .checked_mul(d)
                .ok_or(OrtError::InvalidDimensions)?;
        }
        if described != strings.len() {
            return Err(OrtError::ShapeDataMismatch {
                expected: described,
                actual: strings.len(),
                shape: shape_i64,
            });
        }

        let api = api()?;
        let allocator = default_allocator()?;

        let mut out: *mut sys::OrtValue = std::ptr::null_mut();
        // SAFETY: `allocator` is the process-wide default allocator, which the
        // C API documents as always valid and never freed. `shape_i64` is a
        // local that outlives the call and has exactly `shape_i64.len()`
        // entries, each derived from a `usize` and therefore non-negative.
        // Unlike `CreateTensorWithDataAsOrtValue` this asks the runtime to
        // *allocate* the storage, so no Rust buffer is lent out and there is
        // nothing here that has to outlive the tensor. `out` is a valid
        // out-parameter this frame owns.
        let status = unsafe {
            api.CreateTensorAsOrtValue.unwrap()(
                allocator,
                shape_i64.as_ptr(),
                shape_i64.len(),
                ElementType::String.into(),
                &mut out,
            )
        };
        // SAFETY: `status` is the value `CreateTensorAsOrtValue` just returned,
        // so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateTensor)?;

        let ptr = NonNull::new(out)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("Tensor".to_owned()))?;

        // Ownership is taken **here**, before anything else that can fail. Both
        // steps below are fallible, and every early return from this point on
        // drops this `Value` and so runs `ReleaseValue` exactly once. The
        // predecessor of this constructor built its wrapper last and leaked the
        // `OrtValue` whenever a string turned out to contain a NUL byte.
        let value = Value {
            ptr,
            _buffer: None,
            _memory_info: None,
        };

        // `FillStringTensor` takes NUL-terminated UTF-8, so each string needs a
        // terminated copy. `CString::new` is also the check that the string has
        // no interior NUL -- without it the runtime's `strlen` would silently
        // truncate at the first one.
        let terminated: Vec<CString> = strings
            .iter()
            .map(|s| CString::new(s.as_ref().as_bytes()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(OrtError::CStringNulError)?;
        let pointers: Vec<*const c_char> = terminated.iter().map(|c| c.as_ptr()).collect();

        // A zero-element tensor has nothing to fill, and skipping the call keeps
        // the dangling pointer an empty `Vec` yields from reaching C at all.
        if !pointers.is_empty() {
            // SAFETY: `value.ptr` is the string `OrtValue` created above and
            // not yet released -- `value` owns it and is alive for this call.
            // `pointers` is a local slice of exactly `strings.len()` pointers,
            // each borrowed from a `CString` in `terminated`, which is still in
            // scope: every pointer is non-null, NUL-terminated and valid UTF-8
            // for the whole call. `strings.len()` is the tensor's element count,
            // checked against `shape` above, so the runtime writes exactly as
            // many strings as it allocated. `FillStringTensor` copies into the
            // tensor's own storage, which is what lets both locals be dropped
            // when this function returns.
            let status = unsafe {
                api.FillStringTensor.unwrap()(value.ptr.as_ptr(), pointers.as_ptr(), pointers.len())
            };
            // SAFETY: `status` is the value `FillStringTensor` just returned, so
            // it is null or an `OrtStatus` this process owns and has not
            // released, and it is not used again after ownership transfers here.
            unsafe { status_to_result(status) }.map_err(OrtError::FillStringTensor)?;
        }

        Ok(value)
    }

    /// Lends a buffer this crate already owns to the runtime as a tensor.
    ///
    /// The tail [`from_array`](Self::from_array) and [`from_vec`](Self::from_vec)
    /// share. Everything that can go wrong between "here is a buffer and a
    /// shape" and "here is an `OrtValue`" is decided once, here, so the two
    /// constructors cannot drift apart on the capability gate, on the
    /// shape/length agreement, or on who owns the buffer afterwards.
    ///
    /// The buffer is boxed before the pointer is taken so that the pointer is
    /// derived from a location that never moves again. (Moving a `Vec` would be
    /// fine too -- it moves three words of header, not the heap allocation --
    /// but this way the argument does not depend on that.) The box is needed
    /// regardless: `Value` stores the buffer type-erased as
    /// `Box<dyn Any + Send>`, which is what lets one field keep alive whichever
    /// `T` the tensor happens to hold.
    fn from_owned_buffer<T>(buffer: Vec<T>, shape: Vec<i64>) -> Result<Self>
    where
        T: TensorElement + Send,
    {
        check_movable_element_type(T::ELEMENT_TYPE)?;

        // The shape must describe the buffer that is about to be lent out. The
        // runtime is told the tensor has `product(shape)` elements and is free
        // to read all of them; a shape claiming more than the buffer holds would
        // be a read off the end of this allocation.
        //
        // Both callers build `shape` from `usize` extents, so every entry is
        // non-negative here -- `try_from` is the belt to that braces, not a
        // second guess at it.
        let mut described: usize = 1;
        for &d in &shape {
            let d = usize::try_from(d).map_err(|_| OrtError::InvalidDimensions)?;
            described = described
                .checked_mul(d)
                .ok_or(OrtError::InvalidDimensions)?;
        }
        if described != buffer.len() {
            return Err(OrtError::ShapeDataMismatch {
                expected: described,
                actual: buffer.len(),
                shape,
            });
        }

        let byte_len = buffer
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(OrtError::InvalidDimensions)?;
        let mut buffer = Box::new(buffer);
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
        // call, has exactly `shape.len()` elements, and was just checked to
        // describe exactly `buffer.len()` of them, so the runtime cannot read
        // past the allocation. `out` is a valid out-parameter this frame owns.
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

    /// Whether the bytes behind this tensor are an allocation *this* `Value`
    /// made, rather than one the runtime made.
    ///
    /// The single question behind two restrictions, asked in one place so they
    /// cannot drift apart: [`try_view_mut`](Self::try_view_mut) will not hand out
    /// a mutable view of a runtime-allocated buffer, and
    /// [`Session::run_into`](crate::session::Session::run_into) will not hand one
    /// to `Run` as an output slot. Both refuse for the same reason -- nothing in
    /// the C API says two `OrtValue`s never share one buffer -- and neither is a
    /// claim that a particular tensor does alias.
    pub(crate) fn owns_its_buffer(&self) -> bool {
        self._buffer.is_some()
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
        let (shape, data) = self.checked_tensor_data::<T>()?;

        // SAFETY: every precondition of `from_shape_ptr` was established by
        // `checked_tensor_data` and none of them was assumed -- see its own
        // documentation for the list. The two this call site adds:
        //  * the data outlives the view. The pointer is valid until
        //    `ReleaseValue`, which only `self`'s `Drop` performs, and the
        //    returned `ArrayView<'_, ..>` borrows `self`.
        //  * the view is shared, never mutable, so the `*mut` the C API returned
        //    is never written through and two overlapping views cannot alias
        //    mutably.
        Ok(unsafe { ArrayView::from_shape_ptr(IxDyn(&shape), data as *const T) })
    }

    /// Borrows the tensor's data as `T`, **mutably**.
    ///
    /// The read-only [`try_view`](Self::try_view) with one difference in kind:
    /// writes through the returned view land in the buffer the runtime reads
    /// from, so the *next* inference sees them. That is what makes a decode loop
    /// able to rewrite its input in place instead of rebuilding a tensor per
    /// step.
    ///
    /// Every check `try_view` performs, this performs -- they are the same code,
    /// [`checked_tensor_data`](Self::checked_tensor_data), not two copies of it.
    /// Exclusivity is `&mut self`: nothing is locked, counted or flagged,
    /// because the borrow checker already refuses to let a shared view from
    /// `try_view` coexist with this one.
    ///
    /// # Only a buffer this `Value` owns
    ///
    /// `&mut self` proves no *other Rust value* can see these bytes. It proves
    /// nothing about ONNX Runtime, and nothing in the C API says two
    /// `OrtValue`s never share one buffer -- an operator registered with an
    /// alias (ORT's `Identity` is) can make an output tensor *be* its input's
    /// buffer, which for an output produced from an initializer would mean
    /// writing into the session's own weights.
    ///
    /// So this is restricted to the case the crate can prove: a buffer the
    /// `Value` allocated itself and lends to the runtime, reachable from exactly
    /// one `Value` and from no other Rust value. Tensors from
    /// [`from_vec`](Self::from_vec) and [`from_array`](Self::from_array)
    /// qualify; an inference output does not, and asking for a mutable view of
    /// one is [`OrtError::RuntimeOwnedBuffer`]. Reading it with `try_view` is
    /// unaffected.
    ///
    /// # In-place feedback is execution-provider dependent
    ///
    /// **What this demonstrates on the CPU execution provider does not
    /// automatically hold on a device EP, and this crate has measured only
    /// CPU.**
    ///
    /// A tensor built here is CPU memory. Feeding it to a session whose
    /// operators run on the same device is what makes an in-place rewrite the
    /// next run's input: ONNX Runtime's copy step short-circuits when the source
    /// device can satisfy the target, assigning the value across rather than
    /// moving bytes --
    ///
    /// ```text
    /// // No data transfer needed if devices are identical, or the source can satisfy the target
    /// if (CanSourceSatisfyTarget(copy_info.source_device, copy_info.target_device)) {
    ///   target_mlvalue = source_mlvalue;
    ///   return Status::OK();
    /// }
    /// ```
    ///
    /// -- `onnxruntime/core/framework/utils.cc:212-217`. When the devices
    /// differ it allocates on the target and copies (`:219-233`), so the run
    /// reads a *snapshot* taken when the input was handed over. A write landing
    /// after that snapshot changes nothing the model sees; a write landing
    /// before it is copied again. Either way the buffer is no longer the one the
    /// kernel reads, and "mutate, re-run, observe" stops being a statement about
    /// the same memory.
    ///
    /// The same asymmetry is what `IOBinding::BindInput` inherits, since it
    /// routes through that function (`onnxruntime/core/session/IOBinding.cc:33`).
    ///
    /// # Errors
    ///
    /// The same set as [`try_view`](Self::try_view), plus
    /// [`OrtError::RuntimeOwnedBuffer`] for a tensor whose buffer the runtime
    /// allocated. The shared checks are reported first, so a string tensor is
    /// still [`OrtError::UnsupportedElementType`] and a mismatched request is
    /// still [`OrtError::TypeMismatch`] on this path -- the ownership rule is
    /// the *last* word, not the first, so it never masks a wronger request.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> onnxruntime::Result<()> {
    /// use onnxruntime::{OrtError, Value};
    ///
    /// let mut value = Value::from_vec(vec![1.0_f32, 2.0, 3.0], [3])?;
    /// let before = value.try_view::<f32>()?.as_ptr();
    ///
    /// for x in value.try_view_mut::<f32>()?.iter_mut() {
    ///     *x *= 10.0;
    /// }
    ///
    /// let after = value.try_view::<f32>()?;
    /// assert_eq!(after.iter().copied().collect::<Vec<_>>(), [10.0, 20.0, 30.0]);
    /// // Rewritten in place: same buffer, not a new one.
    /// assert_eq!(before, after.as_ptr());
    ///
    /// // The element-type gate is the same one, and still refuses:
    /// assert!(matches!(
    ///     value.try_view_mut::<f64>(),
    ///     Err(OrtError::TypeMismatch { .. })
    /// ));
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_view_mut<T: TensorElement>(&mut self) -> Result<ArrayViewMut<'_, T, IxDyn>> {
        let (shape, data) = self.checked_tensor_data::<T>()?;

        // Deliberately *after* the shared checks rather than before them. This
        // is the one rule the two paths do not share, and putting it first would
        // make a string tensor or a wrong-type request report "the runtime owns
        // this buffer" -- true, but not the thing the caller got wrong. Ordering
        // it last costs one branch on an error path and keeps every shared
        // check's error observable on both paths, which is what
        // `tests::try_view_mut_rejects_everything_try_view_rejects` asserts.
        if !self.owns_its_buffer() {
            return Err(OrtError::RuntimeOwnedBuffer);
        }

        // SAFETY: every precondition of `from_shape_ptr` was established by
        // `checked_tensor_data` and none of them was assumed -- see its own
        // documentation for the list. The two this call site adds, both of which
        // are about the `mut`:
        //  * the data outlives the view. The pointer is valid until
        //    `ReleaseValue`, which only `self`'s `Drop` performs, and the
        //    returned `ArrayViewMut<'_, ..>` borrows `self` mutably.
        //  * the write is exclusive. `self._buffer` is `Some`, so these bytes
        //    are a `Box<Vec<T>>` this `Value` allocated in `from_owned_buffer`;
        //    the field is private with no accessor, `Value` is not `Clone`, and
        //    no constructor produces two `Value`s over one buffer -- so this
        //    `&mut self` is the only live path to them from Rust. The runtime
        //    holds a pointer to them, but plain `Run` reads its inputs only for
        //    the duration of the call and the borrow checker forbids that call
        //    while this view is alive.
        Ok(unsafe { ArrayViewMut::from_shape_ptr(IxDyn(&shape), data) })
    }

    /// Reads a **string** tensor back as owned `String`s, in row-major order.
    ///
    /// # Why owned, and why not a view
    ///
    /// Every other read path on this type hands out an `ArrayView` borrowed from
    /// `&self`. This one cannot, and the reason is not ergonomic: a string
    /// tensor's storage is an array of C++ `std::string` objects. There is no
    /// Rust type with that layout, so there is no `T` for which a view would be
    /// anything but a reinterpretation of foreign objects -- which is exactly
    /// what [`try_view`](Self::try_view) refuses to do. The runtime's own way
    /// out is `GetStringTensorContent`, which **copies** the bytes into a buffer
    /// the caller supplies; so a copy is what the C API offers, and owned
    /// `String`s are the honest Rust spelling of it.
    ///
    /// The shape is not returned with them -- ask [`shape`](Self::shape), which
    /// reads it from the same live tensor. `strings.len()` is `product(shape)`.
    ///
    /// # The offsets are what makes this correct
    ///
    /// `GetStringTensorContent` writes every string end to end into one buffer
    /// with **no separators and no NUL terminators**, and reports where each one
    /// starts:
    ///
    /// > Given `value` is a string tensor with the strings `{ "This" "is" "a"
    /// > "test" }` [...] `s` will contain `"Thisisatest"`, `offsets` will
    /// > contain `{ 0, 4, 6, 7 }`. The length of the last string is just
    /// > `s_len - offsets[last]`.
    /// >
    /// > -- `onnxruntime_c_api.h`, `GetStringTensorContent`
    ///
    /// So element `i` spans `offsets[i]..offsets[i + 1]`, and the last one runs
    /// to the total length. Two cases make that arithmetic load-bearing rather
    /// than decorative, and both are pinned by
    /// `tests::a_string_tensor_round_trips_including_non_ascii_and_empty`:
    ///
    /// * an **empty** string contributes no bytes at all, so it shows up only as
    ///   two equal offsets -- there is no other trace of it in the buffer;
    /// * a **non-ASCII** string contributes its UTF-8 *byte* length, which is
    ///   not its character count. Anything that counted characters would slice
    ///   in the middle of a code point.
    ///
    /// # Errors
    ///
    /// * [`OrtError::IsTensorCheck`] if the `OrtValue` is not a tensor.
    /// * [`OrtError::TypeMismatch`] if the tensor does not hold strings. The
    ///   mirror of [`try_view`](Self::try_view)'s gate, from the other side:
    ///   there, `String` is the type that is refused; here it is the only one
    ///   accepted.
    /// * [`OrtError::NegativeDimension`] / [`OrtError::InvalidDimensions`] if
    ///   the reported shape cannot be trusted to size the offsets array.
    /// * [`OrtError::GetStringTensorDataLength`] or
    ///   [`OrtError::GetStringTensorContent`] if the runtime refuses the read.
    /// * [`OrtError::StringTensorOffsets`] if the offsets the runtime reports do
    ///   not describe ranges inside the buffer it filled.
    /// * [`OrtError::StringTensorNotUtf8`] if an element is not valid UTF-8.
    ///   ONNX string tensors are documented as UTF-8, but a model is free to put
    ///   arbitrary bytes in one, and inventing replacement characters would hide
    ///   that.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> onnxruntime::Result<()> {
    /// use onnxruntime::{OrtError, Value};
    ///
    /// let value = Value::from_strings(&["日本語", "", "x"], [3])?;
    /// assert_eq!(value.try_strings()?, vec!["日本語", "", "x"]);
    ///
    /// // A tensor that does not hold strings is refused, not decoded:
    /// let floats = Value::from_vec(vec![1.0_f32, 2.0], [2])?;
    /// assert!(matches!(
    ///     floats.try_strings(),
    ///     Err(OrtError::TypeMismatch { .. })
    /// ));
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_strings(&self) -> Result<Vec<String>> {
        let api = api()?;

        // (0) A tensor, first, exactly as `checked_tensor_data` does it: every
        //     call below is documented for tensors only.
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

        // (1) THE TYPE GATE, and it is the same gate `try_view` applies with the
        //     sides swapped. `GetStringTensorContent` on a non-string tensor is
        //     not merely wrong output: it would be asked to write `count`
        //     offsets and copy bytes out of storage that is not `std::string[]`.
        let actual = info.element_type()?;
        if actual != ElementType::String {
            return Err(OrtError::TypeMismatch {
                requested: ElementType::String,
                actual,
            });
        }

        // (2) Dimensions before any length -- the shared check, for the same
        //     reasons it gives. `count` is what sizes the offsets array the
        //     runtime is about to write into, so a wrong one is a write past
        //     the end of that allocation.
        let (_shape, count) = info.checked_shape()?;
        if count == 0 {
            // No elements, so no offsets to write and no bytes to read. Also the
            // case where an empty `Vec`'s dangling pointer would otherwise be
            // handed to C for the offsets array.
            return Ok(Vec::new());
        }

        // (3) How many bytes all the strings occupy together. There is no other
        //     way to size the buffer `GetStringTensorContent` fills, and it
        //     fails rather than truncating if the buffer is too small.
        let mut total: usize = 0;
        // SAFETY: `self.ptr` is the live `OrtValue` this `Value` owns, and the
        // checks above established it is a string tensor -- this call's stated
        // precondition. `total` is a valid out-parameter this frame owns.
        let status =
            unsafe { api.GetStringTensorDataLength.unwrap()(self.ptr.as_ptr(), &mut total) };
        // SAFETY: `status` is the value `GetStringTensorDataLength` just returned,
        // so it is null or an `OrtStatus` this process owns and has not released,
        // and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetStringTensorDataLength)?;

        // `total` is legitimately 0 when every element is the empty string. The
        // spare byte is so that the pointer handed to C always points into a
        // real allocation rather than at `Vec`'s dangling one; `total` is still
        // what is passed as the length, so the runtime never writes into it.
        let mut bytes = vec![0_u8; total.max(1)];
        let mut offsets = vec![0_usize; count];
        // SAFETY: `self.ptr` is the live string tensor established above.
        // `bytes` is a heap allocation of at least `total` bytes and `total` is
        // the length passed with it, so the runtime writes inside it -- and it
        // is the value the runtime itself just reported as the exact size
        // needed. `offsets` has exactly `count` elements and `count` is the
        // element count the same info object reported and cross-checked one
        // call ago, so the offsets write stays inside its allocation too. Both
        // locals outlive the call and are borrowed uniquely for it.
        let status = unsafe {
            api.GetStringTensorContent.unwrap()(
                self.ptr.as_ptr(),
                bytes.as_mut_ptr() as *mut c_void,
                total,
                offsets.as_mut_ptr(),
                count,
            )
        };
        // SAFETY: `status` is the value `GetStringTensorContent` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::GetStringTensorContent)?;

        // (4) Cut the one buffer back into `count` strings. The offsets come
        //     from the runtime, so the ranges they describe are validated
        //     rather than indexed with -- `bytes.get(..)` returning `None` is
        //     an error here, never a panic and never a read past `total`.
        let mut strings = Vec::with_capacity(count);
        for i in 0..count {
            let start = offsets[i];
            let end = if i + 1 < count { offsets[i + 1] } else { total };
            let slice = bytes.get(start..end).filter(|_| end <= total).ok_or(
                OrtError::StringTensorOffsets {
                    index: i,
                    start,
                    end,
                    total,
                },
            )?;
            let text = std::str::from_utf8(slice)
                .map_err(|source| OrtError::StringTensorNotUtf8 { index: i, source })?;
            strings.push(text.to_owned());
        }
        Ok(strings)
    }

    /// Every check [`try_view`](Self::try_view) and
    /// [`try_view_mut`](Self::try_view_mut) share, and the pointer they both
    /// build their view from.
    ///
    /// Factored out rather than duplicated because these are soundness checks:
    /// two copies of them is two places for them to drift apart, and the one
    /// that silently stopped being performed would be the one nobody notices.
    ///
    /// The order is load-bearing and is stated at each step below. On success
    /// the caller may build a view of `product(shape)` elements of `T` at the
    /// returned pointer, because all of the following were **checked**, not
    /// assumed:
    ///
    /// * the `OrtValue` is a tensor;
    /// * it does not hold strings;
    /// * it really holds `T` -- `runtime_type == T::ELEMENT_TYPE` -- so
    ///   `product(shape) * size_of::<T>()` is exactly the buffer the runtime
    ///   sized;
    /// * every dimension is non-negative, their product did not overflow, and
    ///   the runtime's own element count agrees with it;
    /// * that product's byte length is at most `isize::MAX`, so the span is
    ///   expressible as one allocation;
    /// * the pointer is non-null and aligned for `T`, or dangling-but-aligned
    ///   for an empty tensor.
    ///
    /// What it does **not** establish is the lifetime or the exclusivity of the
    /// borrow. Those belong to the caller: the pointer is valid until
    /// `ReleaseValue`, which only `self`'s `Drop` performs, and it is the
    /// caller's `&self` / `&mut self` that decides which kind of view may be
    /// built from it.
    fn checked_tensor_data<T: TensorElement>(&self) -> Result<(Vec<usize>, *mut T)> {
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

        // (3) Dimensions BEFORE any length, and the runtime's own element count
        //     cross-checked against them. All of that lives in
        //     `TensorTypeAndShape::checked_shape`, which states why each step
        //     precedes the next; `try_strings` needs the identical guarantees,
        //     and one function is what stops the two from drifting apart.
        let (shape, count) = info.checked_shape()?;

        // `ArrayView::from_shape_ptr` requires the whole span to be a valid
        // single allocation, which caps it at `isize::MAX` bytes. Only this
        // path needs it -- it is the only one that builds a view of `T`.
        let byte_len = count
            .checked_mul(size_of::<T>())
            .ok_or(OrtError::InvalidDimensions)?;
        if byte_len > isize::MAX as usize {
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

        let data: *mut T = if count == 0 {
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
            raw as *mut T
        };

        Ok((shape, data))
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
    use crate::{Bf16, F16};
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
        allocator_tensor(ElementType::String, &[2])
    }

    /// A tensor the **runtime** allocated, which is the case `_buffer: None`
    /// describes.
    ///
    /// `CreateTensorAsOrtValue` allocates the storage itself, exactly as `Run`
    /// does for an inference output -- so this is the shape of a `Value` that
    /// came out of a model, reachable from a unit test without a model. It is
    /// what [`Value::try_view_mut`] refuses, and what [`Value::try_view`] is
    /// unaffected by.
    fn allocator_tensor(element_type: ElementType, shape: &[i64]) -> Value {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut allocator: *mut sys::OrtAllocator = std::ptr::null_mut();
        // SAFETY: `allocator` is a valid out-parameter this frame owns. The
        // default allocator is process-wide and must not be freed.
        let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();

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
                element_type.into(),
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

    /// The address the runtime will actually read the tensor's bytes from.
    ///
    /// Taken straight from `GetTensorMutableData` rather than from an
    /// `ArrayView`, because this is the number the no-copy claim is *about*: it
    /// is the pointer ONNX Runtime stored when the tensor was created, and
    /// comparing it against the caller's own `Vec::as_ptr` is the only thing
    /// that distinguishes "moved in" from "copied and happens to read back the
    /// same values".
    fn tensor_data_address(value: &Value) -> usize {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `value.ptr` is the live `OrtValue` the `Value` owns and has
        // not released, and every caller below passes a tensor. `raw` is a valid
        // out-parameter this frame owns. The pointer is only compared as an
        // integer here, never dereferenced.
        let status = unsafe { api.GetTensorMutableData.unwrap()(value.ptr.as_ptr(), &mut raw) };
        // SAFETY: `status` is the value `GetTensorMutableData` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and it
        // is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();
        raw as usize
    }

    /// Attempts to build a tensor whose shape carries a **negative**
    /// ("symbolic") dimension, by handing `CreateTensorWithDataAsOrtValue` the
    /// dimensions verbatim.
    ///
    /// There is no other route: both safe constructors take `usize` extents, so
    /// a negative dimension is not expressible through them, and an inference
    /// output has concrete dimensions by definition. What this returns is the
    /// runtime's answer, whatever it is --
    /// `a_negative_dimension_cannot_be_constructed_on_this_runtime` is what
    /// records it.
    fn negative_dimension_tensor() -> Result<Value> {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut buffer: Box<Vec<f32>> = Box::new(vec![0.0_f32; 4]);
        let byte_len = buffer.len() * size_of::<f32>();
        let data_ptr = buffer.as_mut_ptr() as *mut c_void;
        let shape = [-1_i64, 4];
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default)?;

        let mut out: *mut sys::OrtValue = std::ptr::null_mut();
        // SAFETY: `memory_info.ptr` is live and is moved into the `Value` below.
        // `data_ptr`/`byte_len` describe `buffer`'s allocation exactly, and
        // `buffer` is moved into the same `Value`, so it outlives the tensor.
        // `shape` outlives the call and has exactly `shape.len()` entries. `out`
        // is a valid out-parameter this frame owns. The negative entry is the
        // point: it is the value under test, and nothing on this path builds a
        // length from it.
        let status = unsafe {
            api.CreateTensorWithDataAsOrtValue.unwrap()(
                memory_info.ptr,
                data_ptr,
                byte_len,
                shape.as_ptr(),
                shape.len(),
                ElementType::Float.into(),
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

    /// The other route to a negative dimension: let the runtime allocate.
    ///
    /// Checked as well as the borrowing one, so that
    /// `a_negative_dimension_cannot_be_constructed_on_this_runtime` is a
    /// statement about the C API rather than about one entry point of it.
    fn negative_dimension_tensor_via_allocator() -> Result<Value> {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut allocator: *mut sys::OrtAllocator = std::ptr::null_mut();
        // SAFETY: `allocator` is a valid out-parameter this frame owns. The
        // default allocator is process-wide and must not be freed.
        let status = unsafe { api.GetAllocatorWithDefaultOptions.unwrap()(&mut allocator) };
        // SAFETY: `status` is the value `GetAllocatorWithDefaultOptions` just
        // returned, so it is null or an `OrtStatus` this process owns and has not
        // released, and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::Allocator)?;

        let shape = [-1_i64, 4];
        let mut out: *mut sys::OrtValue = std::ptr::null_mut();
        // SAFETY: `allocator` is the live default allocator just obtained,
        // `shape` outlives the call and has exactly `shape.len()` entries, and
        // `out` is a valid out-parameter this frame owns. Any tensor produced is
        // owned by the `Value` built below, which releases it on drop.
        let status = unsafe {
            api.CreateTensorAsOrtValue.unwrap()(
                allocator,
                shape.as_ptr(),
                shape.len(),
                ElementType::Float.into(),
                &mut out,
            )
        };
        // SAFETY: `status` is the value `CreateTensorAsOrtValue` just returned, so
        // it is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateTensor)?;

        let ptr = NonNull::new(out)
            .ok_or_else(|| OrtError::PointerShouldNotBeNull("Tensor".to_owned()))?;
        Ok(Value {
            ptr,
            _buffer: None,
            _memory_info: None,
        })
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

    // -----------------------------------------------------------------------
    // 16-bit float storage types
    // -----------------------------------------------------------------------

    /// The bit patterns most likely to be mangled by anything that treats these
    /// as numbers rather than as storage: both zeroes, both infinities, a
    /// **signalling** NaN (exponent all ones, mantissa MSB clear, mantissa
    /// non-zero), a quiet NaN, all-ones, and the largest normal.
    ///
    /// A signalling NaN is the interesting one. Nothing in this crate performs
    /// an FP operation on these values -- they are moved as bytes -- but a build
    /// that ever loaded one into an x87/SSE register and stored it back would
    /// quieten it, turning `0x7C01` into `0x7E01`. That would be a silent data
    /// corruption, and this fixture is what would catch it.
    const F16_PATTERNS: [u16; 8] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x7C00, // +inf
        0xFC00, // -inf
        0x7C01, // signalling NaN, smallest payload
        0x7E00, // quiet NaN
        0x7BFF, // largest normal (`kMaxValueBits`, onnxruntime_float16.h:78)
        0xFFFF, // all ones
    ];

    /// The bfloat16 equivalents. The exponent field is eight bits wide here, so
    /// the NaN/infinity encodings differ: `kPositiveInfinityBits = 0x7F80` and
    /// `kMaxValueBits = 0x7F7F` (`onnxruntime_float16.h:362`, `:366`).
    const BF16_PATTERNS: [u16; 8] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x7F80, // +inf
        0xFF80, // -inf
        0x7F81, // signalling NaN, smallest payload
        0x7FC1, // quiet NaN (`kPositiveQNaNBits`)
        0x7F7F, // largest normal
        0xFFFF, // all ones
    ];

    /// The real round trip: Rust array in, ONNX Runtime buffer, view back out,
    /// bit-for-bit.
    ///
    /// This is what the unit tests in `lib.rs` cannot show. Those prove `F16`'s
    /// *Rust* layout; this proves the runtime accepted a `FLOAT16` tensor built
    /// from that layout, reported it as `FLOAT16`, and handed back the same
    /// 65 536-way-arbitrary bits it was given.
    #[test]
    fn an_f16_tensor_round_trips_through_the_runtime_bit_for_bit() {
        let data: Vec<F16> = F16_PATTERNS.iter().copied().map(F16::from_bits).collect();
        let value = Value::from_array(ArrayView1::from(&data[..]).into_dyn()).unwrap();

        assert_eq!(value.element_type().unwrap(), ElementType::Float16);
        assert_eq!(value.shape().unwrap(), vec![F16_PATTERNS.len() as i64]);

        let view = value.try_view::<F16>().unwrap();
        let back: Vec<u16> = view.iter().map(|f| f.to_bits()).collect();
        assert_eq!(back, F16_PATTERNS.to_vec());
    }

    #[test]
    fn a_bf16_tensor_round_trips_through_the_runtime_bit_for_bit() {
        let data: Vec<Bf16> = BF16_PATTERNS.iter().copied().map(Bf16::from_bits).collect();
        let value = Value::from_array(ArrayView1::from(&data[..]).into_dyn()).unwrap();

        assert_eq!(value.element_type().unwrap(), ElementType::Bfloat16);
        assert_eq!(value.shape().unwrap(), vec![BF16_PATTERNS.len() as i64]);

        let view = value.try_view::<Bf16>().unwrap();
        let back: Vec<u16> = view.iter().map(|f| f.to_bits()).collect();
        assert_eq!(back, BF16_PATTERNS.to_vec());
    }

    /// The three two-byte types must not be interchangeable.
    ///
    /// `F16`, `Bf16` and `u16` all have size 2 and alignment 2, so every
    /// *layout* check in `try_view` passes for all three. Only the element-type
    /// gate keeps them apart -- and a FLOAT16 tensor read as BFLOAT16 would be
    /// silently wrong numbers rather than a crash, which is the failure mode
    /// that survives testing.
    #[test]
    fn a_float16_tensor_is_not_viewable_as_bfloat16_or_u16() {
        let data = [F16::from_bits(0x3C00)]; // 1.0
        let value = Value::from_array(ArrayView1::from(&data[..]).into_dyn()).unwrap();

        match value.try_view::<Bf16>() {
            Err(OrtError::TypeMismatch { requested, actual }) => {
                assert_eq!(requested, ElementType::Bfloat16);
                assert_eq!(actual, ElementType::Float16);
            }
            other => panic!("expected a TypeMismatch, got {:?}", other.map(|_| "Ok")),
        }
        assert!(matches!(
            value.try_view::<u16>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        assert!(value.try_view::<F16>().is_ok());
    }

    /// A rank-2 `F16` tensor, to show the width is applied per element rather
    /// than only in the one-dimensional case.
    #[test]
    fn a_two_dimensional_f16_tensor_keeps_its_shape_and_values() {
        let a = Array::from_shape_vec(
            (2, 3),
            (0..6_u16).map(|i| F16::from_bits(0x3C00 + i)).collect(),
        )
        .unwrap();
        let value = Value::from_array(a.view().into_dyn()).unwrap();

        assert_eq!(value.shape().unwrap(), vec![2, 3]);
        let view = value.try_view::<F16>().unwrap();
        assert_eq!(view.shape(), &[2, 3]);
        assert_eq!(view[[0, 0]].to_bits(), 0x3C00);
        assert_eq!(view[[1, 2]].to_bits(), 0x3C05);
    }

    // -----------------------------------------------------------------------
    // The capability gate still rejects
    // -----------------------------------------------------------------------

    /// Storage for ONNX `FLOAT8E4M3FN`, laid out exactly as ORT's
    /// `Ort::Float8E4M3FN_t` -- a struct holding one `uint8_t value`
    /// (`onnxruntime_cxx_api.h:558`) whose size the header asserts equals
    /// `sizeof(uint8_t)` (`:567`).
    ///
    /// It exists **only** to prove that a sound `TensorElement` impl is still not
    /// enough. Widening `from_array`'s match for FLOAT16/BFLOAT16 must not
    /// accidentally widen it for everything else, and before this test nothing
    /// in the suite exercised the `UnsupportedElementType` arm at all.
    #[derive(Clone, Copy, Debug)]
    #[repr(transparent)]
    struct Fp8E4M3(u8);

    // SAFETY: this is a genuine `TensorElement` impl, not a straw man -- if it
    // were unsound the test below would prove nothing about the *capability*
    // gate, only about the trait.
    //  * Same size. `Fp8E4M3` is `#[repr(transparent)]` over `u8`, so it is one
    //    byte, which is what ORT's `Float8E4M3FN_t` is: one `uint8_t value`
    //    (`onnxruntime_cxx_api.h:558`), asserted `sizeof(...) == sizeof(uint8_t)`
    //    at `:567`.
    //  * Same alignment. `align_of::<u8>()` is 1, the weakest alignment there
    //    is, so no buffer the runtime can hand back is misaligned for it.
    //  * Every bit pattern valid. `u8` has no niche and no invalid pattern, and
    //    `Fp8E4M3` adds no invariant of its own -- its field is private to this
    //    module and never read as anything but bytes.
    unsafe impl TensorElement for Fp8E4M3 {
        const ELEMENT_TYPE: ElementType = ElementType::Float8E4M3FN;
    }

    /// The gate is a *capability* check, and it must still say no.
    ///
    /// `Fp8E4M3` satisfies every clause of the `unsafe` [`TensorElement`]
    /// contract (see the SAFETY comment above), so nothing about layout would
    /// stop it. What stops it is that this crate has no code path for FP8, and
    /// the match in [`Value::from_array`] is what says so. Asserting the specific
    /// error rather than "some error" is what pins it: delete the arm and the
    /// call would succeed, handing the runtime a byte buffer under an FP8 tag.
    #[test]
    fn from_array_still_rejects_an_element_type_the_crate_has_no_path_for() {
        let data = [Fp8E4M3(0x00), Fp8E4M3(0x7F)];
        match Value::from_array(ArrayView1::from(&data[..]).into_dyn()) {
            Err(OrtError::UnsupportedElementType(ElementType::Float8E4M3FN)) => {}
            other => panic!(
                "FLOAT8E4M3FN has no code path in this crate and must be refused, got {:?}",
                other.map(|_| "Ok")
            ),
        }
    }

    /// The capability gate is now one function shared by both constructors, so
    /// it has to still refuse on the new one too. If `from_vec` had grown its
    /// own copy of the match, this is the test that would have caught the copy
    /// being wrong -- or missing.
    #[test]
    fn from_vec_still_rejects_an_element_type_the_crate_has_no_path_for() {
        match Value::from_vec(vec![Fp8E4M3(0x00), Fp8E4M3(0x7F)], [2]) {
            Err(OrtError::UnsupportedElementType(ElementType::Float8E4M3FN)) => {}
            other => panic!(
                "FLOAT8E4M3FN has no code path in this crate and must be refused, got {:?}",
                other.map(|_| "Ok")
            ),
        }
    }

    // -----------------------------------------------------------------------
    // `from_vec` moves the buffer in
    // -----------------------------------------------------------------------

    /// **The no-copy proof.**
    ///
    /// Not "the values came back", which a copy would satisfy just as well.
    /// The `Vec`'s data address is captured *before* the move, and the address
    /// the runtime reports for the tensor afterwards has to be the same number:
    /// the runtime is reading the caller's own allocation, and nothing was
    /// duplicated.
    ///
    /// `from_array_copies_so_the_from_vec_comparison_is_not_vacuous` is the
    /// control. Without it this assertion could be passing because two distinct
    /// allocations happened to land at one address, and there would be no way to
    /// tell from inside this test.
    ///
    /// # Falsification
    ///
    /// `from_vec`'s body was changed to `Box::new(data.iter().copied().collect())`
    /// -- a copy -- and this test failed with
    /// `the runtime has to read the caller's own allocation at 0x178c36d7aa0, not a copy at 0x178c36d7660`.
    /// Reverted immediately; see `.scripts/96-D_falsify_C_from_vec_copies.out.txt`.
    /// So the equality below is a measurement of the move, not of the allocator
    /// happening to reuse an address.
    #[test]
    fn from_vec_hands_the_runtime_the_callers_own_allocation() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let before = data.as_ptr() as usize;

        let value = Value::from_vec(data, [2, 3]).unwrap();
        let after = tensor_data_address(&value);

        assert_eq!(
            before, after,
            "from_vec must MOVE the Vec in: the runtime has to read the caller's \
             own allocation at {:#x}, not a copy at {:#x}",
            before, after
        );

        // ...and the tensor really is that data, described the way it was asked
        // for. A pointer match with mangled contents would be worse than a copy.
        assert_eq!(value.shape().unwrap(), vec![2, 3]);
        assert_eq!(value.element_type().unwrap(), ElementType::Float);
        let view = value.try_view::<f32>().unwrap();
        assert_eq!(view.as_ptr() as usize, before);
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    /// The control for the test above.
    ///
    /// `from_array` copies -- it has to, because an `ArrayView` need not be
    /// contiguous -- so its tensor must **not** sit at the source's address.
    /// This is what makes the equality in `from_vec_hands_the_runtime_the_callers_own_allocation`
    /// evidence rather than a coincidence: the same measurement, taken the same
    /// way, distinguishes the two constructors.
    #[test]
    fn from_array_copies_so_the_from_vec_comparison_is_not_vacuous() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let before = data.as_ptr() as usize;

        let value = Value::from_array(ArrayView1::from(&data[..]).into_dyn()).unwrap();
        let after = tensor_data_address(&value);

        assert_ne!(
            before, after,
            "from_array copies, so the runtime must be reading a buffer of its \
             own -- if this address matched, the from_vec proof would be measuring nothing"
        );
        // The source is still the caller's, still intact, and still separately
        // addressable. (`data` is deliberately still alive here.)
        assert_eq!(data.len(), 6);
        assert_eq!(
            value
                .try_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            data
        );
    }

    /// A `Vec` is flat, so the shape arrives as a second, independent argument
    /// -- the one place in this crate where the two can disagree. A shape
    /// claiming more elements than the buffer holds would hand the runtime a
    /// licence to read past the end of the allocation, so it is refused.
    #[test]
    fn from_vec_rejects_a_shape_that_does_not_describe_the_buffer() {
        // Too many.
        match Value::from_vec(vec![1.0_f32, 2.0], [3]) {
            Err(OrtError::ShapeDataMismatch {
                shape,
                expected,
                actual,
            }) => {
                assert_eq!(shape, vec![3]);
                assert_eq!(expected, 3);
                assert_eq!(actual, 2);
            }
            other => panic!(
                "a shape describing more elements than the buffer holds must be \
                 refused, got {:?}",
                other.map(|_| "Ok")
            ),
        }
        // Too few is refused as well. It is not a memory-safety problem, but a
        // tensor silently ignoring half its data is not what the caller asked
        // for either.
        assert!(matches!(
            Value::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], [2]),
            Err(OrtError::ShapeDataMismatch { .. })
        ));
        // The right shape for the same data is accepted, so the check is not
        // simply refusing everything.
        assert!(Value::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], [2, 2]).is_ok());
    }

    /// Rank 0 and a zero-extent dimension, through the new constructor. Both
    /// were already covered for `from_array`; the point here is that the shared
    /// tail treats them identically no matter which constructor reached it.
    #[test]
    fn from_vec_handles_rank_zero_and_empty_tensors() {
        let scalar = Value::from_vec(vec![7.0_f64], [0_usize; 0]).unwrap();
        assert_eq!(scalar.shape().unwrap(), Vec::<i64>::new());
        assert_eq!(scalar.try_view::<f64>().unwrap()[IxDyn(&[])], 7.0);

        let empty = Value::from_vec(Vec::<f32>::new(), [0, 3]).unwrap();
        assert_eq!(empty.shape().unwrap(), vec![0, 3]);
        let view = empty.try_view::<f32>().unwrap();
        assert_eq!(view.len(), 0);
        assert_eq!(view.shape(), &[0, 3]);
    }

    /// The buffer belongs to the `Value`, exactly as it does for `from_array`:
    /// the source `Vec` is moved in, so there is no caller-side lifetime left to
    /// outlive -- and the allocator is churned afterwards to make a stale
    /// pointer likely to read somebody else's bytes rather than its own by luck.
    #[test]
    fn a_from_vec_tensor_owns_its_buffer_for_its_whole_life() {
        let value = {
            let source: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
            Value::from_vec(source, [4]).unwrap()
        };

        let churn: Vec<Vec<f32>> = (0..256).map(|_| vec![-777.0_f32; 4]).collect();
        assert_eq!(churn.len(), 256);

        assert_eq!(
            value
                .try_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [10.0, 20.0, 30.0, 40.0]
        );
    }

    // -----------------------------------------------------------------------
    // `try_view_mut`
    // -----------------------------------------------------------------------

    /// A write through the mutable view lands in the buffer the runtime reads,
    /// in place.
    ///
    /// Two things are asserted, and the second is the one that matters: the
    /// values changed, **and the address did not**. A `try_view_mut` that
    /// quietly reallocated would satisfy the first and be useless for the thing
    /// this API exists for.
    ///
    /// That a *model* then sees the change is a separate claim, and a unit test
    /// cannot make it. `tests/value_mut.rs` does, with an unmutated control run.
    #[test]
    fn try_view_mut_writes_through_in_place() {
        let mut value = Value::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let address = tensor_data_address(&value);

        {
            let mut view = value.try_view_mut::<f32>().unwrap();
            assert_eq!(view.shape(), &[2, 3]);
            for x in view.iter_mut() {
                *x *= -10.0;
            }
            view[[1, 2]] = 99.0;
        }

        assert_eq!(
            tensor_data_address(&value),
            address,
            "the write must land in the same buffer -- an in-place rewrite is the \
             entire point, and a reallocation would leave the runtime reading the old one"
        );
        assert_eq!(
            value
                .try_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [-10.0, -20.0, -30.0, -40.0, -50.0, 99.0]
        );
    }

    /// The mutable path runs the *same* checks as the shared one, so each of
    /// them must still fire on it. If `try_view_mut` had been written as a
    /// second copy of `try_view`, this is where a dropped check would show.
    ///
    /// Each case asserts the specific error, not merely "some error": reporting
    /// `RuntimeOwnedBuffer` for a string tensor would also be an `Err`, and
    /// would also be the wrong answer.
    #[test]
    fn try_view_mut_rejects_everything_try_view_rejects() {
        // (1) The element-type gate.
        let mut wrong_type = Value::from_vec(vec![1.0_f32, 2.0], [2]).unwrap();
        match wrong_type.try_view_mut::<f64>() {
            Err(OrtError::TypeMismatch { requested, actual }) => {
                assert_eq!(requested, ElementType::Double);
                assert_eq!(actual, ElementType::Float);
            }
            other => panic!(
                "the mutable path must apply the type gate, got {:?}",
                other.map(|_| "Ok")
            ),
        }
        assert!(matches!(
            wrong_type.try_view_mut::<i64>(),
            Err(OrtError::TypeMismatch { .. })
        ));
        // ...and the type it really holds still works, so the gate is not
        // refusing everything.
        assert!(wrong_type.try_view_mut::<f32>().is_ok());

        // (2) String tensors. Also the case that pins the ORDER: this tensor is
        //     runtime-allocated, so if the ownership rule ran first it would
        //     report `RuntimeOwnedBuffer` and the shared check would be masked.
        let mut strings = string_tensor();
        assert_eq!(strings.element_type().unwrap(), ElementType::String);
        match strings.try_view_mut::<u8>() {
            Err(OrtError::UnsupportedElementType(ElementType::String)) => {}
            other => panic!(
                "the mutable path must refuse a string tensor as unsupported, got {:?}",
                other.map(|_| "Ok")
            ),
        }

        // (3) Negative ("symbolic") dimensions. NOT asserted here, because on
        //     ONNX Runtime 1.28.0 no such tensor can be built at all -- see
        //     `a_negative_dimension_cannot_be_constructed_on_this_runtime`,
        //     which pins that refusal so this omission stops being true out
        //     loud if a later runtime starts accepting one.
    }

    /// The negative-dimension guard cannot be reached from a test on this
    /// runtime, and this is the measurement that says so rather than the
    /// assumption.
    ///
    /// `try_view`'s third check rejects a negative dimension *before* any length
    /// is computed from it, because `GetTensorShapeElementCount` multiplies the
    /// dimensions as `size_t` and one negative entry makes it report
    /// `usize::MAX`. That guard is real and it is shared by both view paths --
    /// but ONNX Runtime 1.28.0 refuses to construct such a tensor through either
    /// entry point the C API offers, so no test can feed one to it. Measured
    /// against the shipped DLL, not inferred from the headers:
    ///
    /// ```text
    /// CreateTensorWithDataAsOrtValue([-1, 4]) -> (code 2) tried creating tensor with negative value in shape
    /// CreateTensorAsOrtValue([-1, 4])         -> (code 1) tensor.cc:57 onnxruntime::Tensor::CalculateTensorStorageSize
    ///                                            Tensor shape.Size() must be >= 0
    /// ```
    ///
    /// This is recorded rather than quietly skipped for two reasons. It is the
    /// honest reason the mutable path is not asserted against a negative
    /// dimension in `try_view_mut_rejects_everything_try_view_rejects`. And it
    /// is a tripwire: if a future runtime accepts one, this test fails, and the
    /// case becomes testable on both paths.
    ///
    /// The guard is not thereby unjustified. A `Value` can also be built from a
    /// pointer this crate did not create -- `Value::from_run_output` -- and the
    /// dimensions of an inference output come from the runtime's own shape
    /// inference, which this crate does not audit.
    #[test]
    fn a_negative_dimension_cannot_be_constructed_on_this_runtime() {
        let with_data = negative_dimension_tensor()
            .map(|_| ())
            .expect_err("ORT 1.28.0 refused a negative dimension when this test was written");
        let via_allocator = negative_dimension_tensor_via_allocator()
            .map(|_| ())
            .expect_err("ORT 1.28.0 refused a negative dimension when this test was written");

        // Printed rather than matched on message text: the point is the refusal,
        // not its wording, and matching ONNX Runtime's prose would be a test
        // that breaks on a translation.
        println!("CreateTensorWithDataAsOrtValue([-1, 4]) -> {}", with_data);
        println!(
            "CreateTensorAsOrtValue([-1, 4])         -> {}",
            via_allocator
        );
    }

    /// A buffer the runtime allocated is readable and **not** writable.
    ///
    /// `&mut self` proves no other Rust value can see these bytes; it proves
    /// nothing about whether ONNX Runtime handed two `OrtValue`s the same
    /// buffer, and nothing in the C API says it did not. So the mutable path is
    /// restricted to buffers this crate allocated itself, and this is the test
    /// that says the restriction is real rather than documented.
    #[test]
    fn try_view_mut_refuses_a_buffer_the_runtime_allocated() {
        let mut runtime_owned = allocator_tensor(ElementType::Float, &[2, 3]);

        // Reading is unaffected -- this is not a general ban on the tensor.
        assert_eq!(runtime_owned.try_view::<f32>().unwrap().shape(), &[2, 3]);

        match runtime_owned.try_view_mut::<f32>() {
            Err(OrtError::RuntimeOwnedBuffer) => {}
            other => panic!(
                "a runtime-allocated buffer must not be borrowed mutably, got {:?}",
                other.map(|_| "Ok")
            ),
        }

        // ...while an identically shaped tensor this crate allocated is fine, so
        // the refusal is about ownership and not about the shape or the type.
        let mut owned = Value::from_vec(vec![0.0_f32; 6], [2, 3]).unwrap();
        assert!(owned.try_view_mut::<f32>().is_ok());
    }

    /// Both 16-bit float storage types survive an in-place rewrite bit-for-bit.
    ///
    /// The same reasoning as the round-trip tests above: these are moved as
    /// bytes, and a build that ever loaded one into a float register would
    /// quieten a signalling NaN on the way through.
    #[test]
    fn try_view_mut_preserves_f16_and_bf16_bit_patterns() {
        let mut value = Value::from_vec(vec![F16::from_bits(0); F16_PATTERNS.len()], [8]).unwrap();
        for (slot, bits) in value
            .try_view_mut::<F16>()
            .unwrap()
            .iter_mut()
            .zip(F16_PATTERNS)
        {
            *slot = F16::from_bits(bits);
        }
        assert_eq!(
            value
                .try_view::<F16>()
                .unwrap()
                .iter()
                .map(|f| f.to_bits())
                .collect::<Vec<_>>(),
            F16_PATTERNS.to_vec()
        );

        let mut value =
            Value::from_vec(vec![Bf16::from_bits(0); BF16_PATTERNS.len()], [8]).unwrap();
        for (slot, bits) in value
            .try_view_mut::<Bf16>()
            .unwrap()
            .iter_mut()
            .zip(BF16_PATTERNS)
        {
            *slot = Bf16::from_bits(bits);
        }
        assert_eq!(
            value
                .try_view::<Bf16>()
                .unwrap()
                .iter()
                .map(|f| f.to_bits())
                .collect::<Vec<_>>(),
            BF16_PATTERNS.to_vec()
        );
    }

    // -----------------------------------------------------------------------
    // String tensors
    // -----------------------------------------------------------------------

    /// The total byte length the **runtime** reports for a string tensor's
    /// contents, read straight from `GetStringTensorDataLength`.
    ///
    /// Taken from the C API rather than computed from what `try_strings`
    /// returned, for the same reason `tensor_data_address` is: it is the one
    /// number that is a statement about the runtime's storage rather than about
    /// this crate's decoding of it. A `from_strings` that mangled the encoding
    /// and a `try_strings` that unmangled it symmetrically would satisfy a
    /// round-trip and would be caught here.
    fn string_tensor_byte_length(value: &Value) -> usize {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let mut len: usize = 0;
        // SAFETY: `value.ptr` is the live `OrtValue` the `Value` owns and has
        // not released, and every caller below passes a string tensor. `len` is
        // a valid out-parameter this frame owns.
        let status =
            unsafe { api.GetStringTensorDataLength.unwrap()(value.ptr.as_ptr(), &mut len) };
        // SAFETY: `status` is the value `GetStringTensorDataLength` just returned,
        // so it is null or an `OrtStatus` this process owns and has not released,
        // and it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.unwrap();
        len
    }

    /// **The round trip**, and the two cases that make it worth running.
    ///
    /// `GetStringTensorContent` concatenates every string into one buffer with
    /// no separators and reports each one's *start* offset, so the whole read
    /// path is offset arithmetic. A fixture of equal-length ASCII words would
    /// pass under several wrong implementations. These do not:
    ///
    /// * **`""`** contributes zero bytes. It exists in the result only as two
    ///   equal offsets -- an implementation that advanced by a fixed stride, or
    ///   that treated a zero-length run as absent, loses it or shifts every
    ///   later element.
    /// * **`"héllo"` / `"日本語"`** contribute six and nine *bytes* while being
    ///   five and three *characters*. Anything counting characters slices in the
    ///   middle of a code point, which `from_utf8` then refuses -- so this is
    ///   also the case that proves the decode is byte-exact rather than lossy.
    /// * The strings have **different lengths**, so a single wrong offset
    ///   corrupts every element after it rather than being invisible.
    ///
    /// The byte length is asserted against the runtime's own count as well, so
    /// the encoding is measured on the C side and not only inferred from what
    /// came back.
    #[test]
    fn a_string_tensor_round_trips_including_non_ascii_and_empty() {
        let source = ["héllo", "", "日本語", "x", "  padded  ", "🦀"];
        let value = Value::from_strings(&source, [6]).unwrap();

        assert_eq!(value.element_type().unwrap(), ElementType::String);
        assert_eq!(value.shape().unwrap(), vec![6]);

        // 6 + 0 + 9 + 1 + 10 + 4 == 30 UTF-8 bytes, measured by the runtime.
        let expected_bytes: usize = source.iter().map(|s| s.len()).sum();
        assert_eq!(expected_bytes, 30);
        assert_eq!(
            string_tensor_byte_length(&value),
            expected_bytes,
            "the runtime must be holding the UTF-8 BYTES of these strings; a \
             character count would report {} instead",
            source.iter().map(|s| s.chars().count()).sum::<usize>()
        );

        let back = value.try_strings().unwrap();
        assert_eq!(
            back,
            source.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );
        // Spelled out once, so the failure message names the element rather
        // than dumping the whole vector.
        assert_eq!(back[1], "", "the empty string must survive as an element");
        assert_eq!(back[2], "日本語");
        assert_eq!(back[2].len(), 9);
        assert_eq!(back[5], "🦀");
    }

    /// The empty string in every position, including both ends.
    ///
    /// The first element's offset is 0 whether or not it is empty, and the last
    /// element's length is derived from the *total* rather than from a following
    /// offset -- so those two are the ones an off-by-one would still get right
    /// by accident in the fixture above. Here they cannot.
    #[test]
    fn empty_strings_survive_in_every_position() {
        for (case, source) in [
            ("leading", vec!["", "a", "bb"]),
            ("middle", vec!["a", "", "bb"]),
            ("trailing", vec!["a", "bb", ""]),
            ("all empty", vec!["", "", ""]),
        ] {
            let value = Value::from_strings(&source, [3]).unwrap();
            assert_eq!(
                value.try_strings().unwrap(),
                source,
                "the {case} empty string was not read back"
            );
        }
    }

    /// Rank > 1, in row-major order -- and the replacement for the rank-3
    /// coverage the deleted `OrtTensor` tests carried.
    #[test]
    fn from_strings_builds_a_multidimensional_string_tensor() {
        let source = [
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12",
        ];
        let value = Value::from_strings(&source, [2, 2, 3]).unwrap();

        assert_eq!(value.element_type().unwrap(), ElementType::String);
        assert_eq!(value.shape().unwrap(), vec![2, 2, 3]);
        assert_eq!(
            value.try_strings().unwrap(),
            source.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );
    }

    /// Rank 0 and a zero-extent dimension, on the string path.
    ///
    /// The empty case is the one with a code path of its own: `try_strings`
    /// returns early rather than handing C the dangling pointer an empty `Vec`
    /// yields for the offsets array, and `from_strings` skips `FillStringTensor`
    /// for the same reason.
    #[test]
    fn from_strings_handles_rank_zero_and_empty_tensors() {
        let scalar = Value::from_strings(&["only"], [0_usize; 0]).unwrap();
        assert_eq!(scalar.shape().unwrap(), Vec::<i64>::new());
        assert_eq!(scalar.try_strings().unwrap(), vec!["only".to_string()]);

        let empty = Value::from_strings::<&str>(&[], [0, 3]).unwrap();
        assert_eq!(empty.shape().unwrap(), vec![0, 3]);
        assert_eq!(empty.try_strings().unwrap(), Vec::<String>::new());

        // A tensor of nothing but empty strings is a different case from a
        // tensor of no elements, and both have to work.
        let blanks = Value::from_strings(&["", ""], [2]).unwrap();
        assert_eq!(string_tensor_byte_length(&blanks), 0);
        assert_eq!(blanks.try_strings().unwrap(), vec!["", ""]);
    }

    /// A slice is flat, so the shape arrives as a second, independent argument
    /// and the two are compared rather than trusted -- exactly as `from_vec`
    /// does it.
    #[test]
    fn from_strings_rejects_a_shape_that_does_not_describe_the_slice() {
        match Value::from_strings(&["a", "b"], [3]) {
            Err(OrtError::ShapeDataMismatch {
                shape,
                expected,
                actual,
            }) => {
                assert_eq!(shape, vec![3]);
                assert_eq!(expected, 3);
                assert_eq!(actual, 2);
            }
            other => panic!(
                "a shape describing more elements than the slice holds must be \
                 refused, got {:?}",
                other.map(|_| "Ok")
            ),
        }
        assert!(matches!(
            Value::from_strings(&["a", "b", "c", "d"], [2]),
            Err(OrtError::ShapeDataMismatch { .. })
        ));
        // The right shape for the same data is accepted, so the check is not
        // simply refusing everything.
        assert!(Value::from_strings(&["a", "b", "c", "d"], [2, 2]).is_ok());
    }

    /// **The soundness property, restated against the new constructor.**
    ///
    /// `Value` can now build a string tensor, and `try_view` must still refuse
    /// to reinterpret one as `T[]` -- for every `T`, not merely the awkward
    /// ones. `GetTensorMutableData` documents string tensors as unsupported and
    /// then does not enforce it (the guard is commented out in the runtime), so
    /// it would hand back a pointer to a `std::string[]`; this refusal is the
    /// only thing standing between that and a Rust slice over C++ objects.
    ///
    /// The specific error is asserted, not merely "some error": delete the
    /// guard and the request falls through to the type gate and reports
    /// `TypeMismatch`, which is also an `Err` and also the wrong answer.
    #[test]
    fn try_view_still_refuses_a_string_tensor_built_by_from_strings() {
        let mut value = Value::from_strings(&["héllo", "", "world"], [3]).unwrap();
        assert_eq!(value.element_type().unwrap(), ElementType::String);

        for label in ["u8", "i8", "u16", "f32", "i64", "f64"] {
            let result = match label {
                "u8" => value.try_view::<u8>().map(|_| ()),
                "i8" => value.try_view::<i8>().map(|_| ()),
                "u16" => value.try_view::<u16>().map(|_| ()),
                "f32" => value.try_view::<f32>().map(|_| ()),
                "i64" => value.try_view::<i64>().map(|_| ()),
                _ => value.try_view::<f64>().map(|_| ()),
            };
            match result {
                Err(OrtError::UnsupportedElementType(ElementType::String)) => {}
                other => panic!(
                    "try_view::<{label}> on a string tensor must be refused as \
                     unsupported, got {:?}",
                    other.map(|_| "Ok")
                ),
            }
        }

        // The mutable path too, and for the *string* reason rather than the
        // ownership one -- the shared checks run first, so the more specific
        // error is the one reported.
        match value.try_view_mut::<u8>() {
            Err(OrtError::UnsupportedElementType(ElementType::String)) => {}
            other => panic!(
                "the mutable path must refuse a string tensor as unsupported, got {:?}",
                other.map(|_| "Ok")
            ),
        }

        // ...and it is on the refusing side of the ownership rule as well,
        // without that rule having been extended to name strings: the runtime's
        // allocator owns these bytes, so `_buffer` is `None`.
        assert!(
            !value.owns_its_buffer(),
            "a string tensor's storage belongs to the runtime's allocator, so \
             the Value must not claim to own a buffer"
        );

        // The data is still reachable -- this is a restriction on *views*, not
        // on reading the tensor.
        assert_eq!(value.try_strings().unwrap(), vec!["héllo", "", "world"]);
    }

    /// `try_strings` is the mirror of `try_view`'s type gate, and it has to
    /// refuse from its own side too: a non-string tensor is not decoded, it is
    /// reported.
    #[test]
    fn try_strings_refuses_a_tensor_that_does_not_hold_strings() {
        let floats = Value::from_vec(vec![1.0_f32, 2.0, 3.0], [3]).unwrap();
        match floats.try_strings() {
            Err(OrtError::TypeMismatch { requested, actual }) => {
                assert_eq!(requested, ElementType::String);
                assert_eq!(actual, ElementType::Float);
            }
            other => panic!(
                "try_strings on a float tensor must report a type mismatch, got {:?}",
                other.map(|_| "Ok")
            ),
        }

        // A runtime-allocated string tensor with no content written into it is
        // still readable -- the refusal above is about the element type, not
        // about who allocated the storage.
        let runtime_owned = string_tensor();
        assert_eq!(runtime_owned.try_strings().unwrap(), vec!["", ""]);
    }

    /// A string with an interior NUL cannot be handed to `FillStringTensor`,
    /// which takes NUL-terminated strings and measures each with `strlen`.
    ///
    /// Refused rather than truncated: silently storing `"a"` for `"a\0b"` is a
    /// data loss the caller has no way to notice.
    #[test]
    fn from_strings_refuses_a_string_with_an_interior_nul() {
        match Value::from_strings(&["fine", "a\0b"], [2]) {
            Err(OrtError::CStringNulError(e)) => {
                assert_eq!(e.nul_position(), 1);
            }
            other => panic!(
                "a string with an interior NUL cannot be represented and must be \
                 refused, got {:?}",
                other.map(|_| "Ok")
            ),
        }
    }

    /// `from_strings` accepts anything that is `AsRef<str>`, which is what lets
    /// a caller pass the `Vec<String>` they already have without rebuilding it
    /// as a `Vec<&str>`.
    #[test]
    fn from_strings_accepts_owned_and_borrowed_strings_alike() {
        let owned: Vec<String> = vec!["a".to_owned(), "é".to_owned()];
        let borrowed: Vec<&str> = vec!["a", "é"];

        assert_eq!(
            Value::from_strings(&owned, [2])
                .unwrap()
                .try_strings()
                .unwrap(),
            owned
        );
        assert_eq!(
            Value::from_strings(&borrowed, [2])
                .unwrap()
                .try_strings()
                .unwrap(),
            owned
        );
    }

    /// Rank 3 through `from_array`, which is the coverage the deleted
    /// `orttensor_from_array_3d_i32` carried and the only place in this module
    /// that exercises a three-dimensional numeric tensor.
    #[test]
    fn from_array_builds_a_rank_three_tensor() {
        let a: Array<i32, _> = Array::from_shape_vec((3, 2, 6), (1..=36_i32).collect()).unwrap();
        let value = Value::from_array(a.view().into_dyn()).unwrap();

        assert_eq!(value.shape().unwrap(), vec![3, 2, 6]);
        assert_eq!(value.element_type().unwrap(), ElementType::Int32);
        let view = value.try_view::<i32>().unwrap();
        assert_eq!(view.shape(), &[3, 2, 6]);
        assert_eq!(view[[0, 0, 0]], 1);
        assert_eq!(view[[2, 1, 5]], 36);
    }
}
