#![warn(missing_docs)]

//! ONNX Runtime
//!
//! This crate is a (safe) wrapper around Microsoft's [ONNX Runtime](https://github.com/microsoft/onnxruntime/)
//! through its C API.
//!
//! From its [GitHub page](https://github.com/microsoft/onnxruntime/):
//!
//! > ONNX Runtime is a cross-platform, high performance ML inferencing and training accelerator.
//!
//! The (highly) unsafe [C API](https://github.com/microsoft/onnxruntime/blob/master/include/onnxruntime/core/session/onnxruntime_c_api.h)
//! is wrapped using bindgen as [`onnxruntime-sys`](https://crates.io/crates/onnxruntime-sys).
//!
//! The unsafe bindings are wrapped in this crate to expose a safe API.
//!
//! For now, efforts are concentrated on the inference API. Training is _not_ supported.
//!
//! # Example
//!
//! The C++ example that uses the C API
//! ([`C_Api_Sample.cpp`](https://github.com/microsoft/onnxruntime/blob/v1.3.1/csharp/test/Microsoft.ML.OnnxRuntime.EndToEndTests.Capi/C_Api_Sample.cpp))
//! was ported to
//! [`onnxruntime`](https://github.com/nbigaouette/onnxruntime-rs/blob/master/onnxruntime/examples/sample.rs).
//!
//! First, an environment must be created using and [`EnvBuilder`](environment/struct.EnvBuilder.html):
//!
//! ```no_run
//! # use std::error::Error;
//! # use onnxruntime::{environment::Environment, LoggingLevel};
//! # fn main() -> Result<(), Box<dyn Error>> {
//! let environment = Environment::builder()
//!     .with_name("test")
//!     .with_log_level(LoggingLevel::Verbose)
//!     .build()?;
//! # Ok(())
//! # }
//! ```
//!
//! Then a [`Session`](session/struct.Session.html) is created from the environment, some options and an ONNX archive:
//!
//! ```no_run
//! # use std::error::Error;
//! # use onnxruntime::{environment::Environment, LoggingLevel, GraphOptimizationLevel};
//! # fn main() -> Result<(), Box<dyn Error>> {
//! # let environment = Environment::builder()
//! #     .with_name("test")
//! #     .with_log_level(LoggingLevel::Verbose)
//! #     .build()?;
//! let session = environment
//!     .new_session_builder()?
//!     .with_optimization_level(GraphOptimizationLevel::Basic)?
//!     .with_number_threads(1)?
//!     .with_model_from_file("squeezenet.onnx")?;
//! # Ok(())
//! # }
//! ```
//!
#![cfg_attr(
    feature = "model-fetching",
    doc = r##"
Instead of loading a model from file using [`with_model_from_file()`](session/struct.SessionBuilder.html#method.with_model_from_file),
a model can be fetched directly from the [ONNX Model Zoo](https://github.com/onnx/models) using
[`with_model_downloaded()`](session/struct.SessionBuilder.html#method.with_model_downloaded) method
(requires the `model-fetching` feature).

```no_run
# use std::error::Error;
# use onnxruntime::{environment::Environment, download::vision::ImageClassification, LoggingLevel, GraphOptimizationLevel};
# fn main() -> Result<(), Box<dyn Error>> {
# let environment = Environment::builder()
#     .with_name("test")
#     .with_log_level(LoggingLevel::Verbose)
#     .build()?;
let mut session = environment
    .new_session_builder()?
    .with_optimization_level(GraphOptimizationLevel::Basic)?
    .with_number_threads(1)?
    .with_model_downloaded(ImageClassification::SqueezeNet)?;
# Ok(())
# }
```

See [`AvailableOnnxModel`](download/enum.AvailableOnnxModel.html) for the different models available
to download.
"##
)]
//!
//! Inference takes a [`Value`] per named input and returns an [`Outputs`], the
//! model's own outputs keyed by the model's own names.
//!
//! ```no_run
//! # use std::error::Error;
//! # use onnxruntime::{environment::Environment, LoggingLevel, GraphOptimizationLevel, Value};
//! # fn main() -> Result<(), Box<dyn Error>> {
//! # let environment = Environment::builder()
//! #     .with_name("test")
//! #     .with_log_level(LoggingLevel::Verbose)
//! #     .build()?;
//! # let session = environment
//! #     .new_session_builder()?
//! #     .with_optimization_level(GraphOptimizationLevel::Basic)?
//! #     .with_number_threads(1)?
//! #     .with_model_from_file("squeezenet.onnx")?;
//! let array = ndarray::Array::linspace(0.0_f32, 1.0, 100);
//! let input = Value::from_array(array.view().into_dyn())?;
//!
//! // One `(name, value)` pair per model input. Each `Value` carries its own
//! // element type, so `i64` token ids and `f32` images can be fed to the same
//! // model -- which the previous single-`T` signature could not express.
//! let outputs = session.run([(session.inputs[0].name.as_str(), &input)])?;
//!
//! let scores = outputs.get(&session.outputs[0].name)?.try_view::<f32>()?;
//! # Ok(())
//! # }
//! ```
//!
//! Data comes out of a [`Value`] only through
//! [`try_view::<T>()`](value::Value::try_view), which checks `T` against the
//! element type the runtime reports and ties the returned view's lifetime to the
//! `Value` it came from.
//!
//! See the [`sample.rs`](https://github.com/nbigaouette/onnxruntime-rs/blob/master/onnxruntime/examples/sample.rs)
//! example for more details.

use onnxruntime_sys as sys;

// Make functions `extern "stdcall"` for Windows 32bit.
// This behaviors like `extern "system"`.
#[cfg(all(target_os = "windows", target_arch = "x86"))]
macro_rules! extern_system_fn {
    ($(#[$meta:meta])* fn $($tt:tt)*) => ($(#[$meta])* extern "stdcall" fn $($tt)*);
    ($(#[$meta:meta])* $vis:vis fn $($tt:tt)*) => ($(#[$meta])* $vis extern "stdcall" fn $($tt)*);
    ($(#[$meta:meta])* unsafe fn $($tt:tt)*) => ($(#[$meta])* unsafe extern "stdcall" fn $($tt)*);
    ($(#[$meta:meta])* $vis:vis unsafe fn $($tt:tt)*) => ($(#[$meta])* $vis unsafe extern "stdcall" fn $($tt)*);
}

// Make functions `extern "C"` for normal targets.
// This behaviors like `extern "system"`.
#[cfg(not(all(target_os = "windows", target_arch = "x86")))]
macro_rules! extern_system_fn {
    ($(#[$meta:meta])* fn $($tt:tt)*) => ($(#[$meta])* extern "C" fn $($tt)*);
    ($(#[$meta:meta])* $vis:vis fn $($tt:tt)*) => ($(#[$meta])* $vis extern "C" fn $($tt)*);
    ($(#[$meta:meta])* unsafe fn $($tt:tt)*) => ($(#[$meta])* unsafe extern "C" fn $($tt)*);
    ($(#[$meta:meta])* $vis:vis unsafe fn $($tt:tt)*) => ($(#[$meta])* $vis unsafe extern "C" fn $($tt)*);
}

/// The crate's shared test instrument: an `OrtAllocator` that counts.
///
/// `#[cfg(test)]`, `pub(crate)`, and deliberately not public -- see the module
/// documentation for why the third copy, in `tests/contract_probes.rs`, cannot
/// use it.
#[cfg(test)]
pub(crate) mod counting_allocator;
pub mod download;
pub mod environment;
pub mod error;
pub mod io_binding;
mod memory;
pub mod outputs;
pub mod run_options;
pub mod session;
pub mod tensor;
pub mod value;

// Re-export
pub use error::{OrtApiError, OrtError, Result};
pub use io_binding::{BoundOutputs, IoBinding};
pub use outputs::Outputs;
pub use run_options::{RunOptions, TerminateHandle};
pub use value::Value;

// Re-export ndarray as it's part of the public API anyway
pub use ndarray;

/// The ONNX Runtime API table, resolved once by `onnxruntime-sys`'s loader.
///
/// This borrows rather than copying: the previous implementation returned
/// `OrtApi` **by value**, memcpy-ing 3392 bytes of function pointers on every
/// single ORT call, behind a global mutex.
///
/// The library is resolved lazily on first use and cached for the life of the
/// process, so the returned reference is `'static`. A missing or too-old
/// runtime is *reported* here as [`OrtError::Load`] rather than panicked on --
/// which is the whole reason `onnxruntime-sys` has a loader.
pub(crate) fn api() -> Result<&'static sys::OrtApi> {
    Ok(sys::runtime()?.api())
}

/// Copies a NUL-terminated C string into an owned Rust `String`.
///
/// # Safety
///
/// `raw` must be non-null and point at a NUL-terminated byte sequence that
/// stays valid and unwritten for the duration of this call.
///
/// This used to be a *safe* `fn` taking a `*const i8` and dereferencing it, so
/// its precondition was documented nowhere and enforced by nothing -- and every
/// caller was passing a pointer that had just come out of the C API. Adding
/// `unsafe` is what makes the three call sites state, individually, why the
/// pointer they hold satisfies the contract; a `// SAFETY:` comment inside a
/// safe function would have named an invariant the signature does not require.
unsafe fn char_p_to_string(raw: *const i8) -> Result<String> {
    // SAFETY: `raw` is non-null, NUL-terminated and valid for this call, which
    // is exactly what this function's contract requires of its caller.
    // `to_owned` copies before returning, so the `String` does not borrow the
    // caller's buffer and the caller stays free to release it.
    let c_string = unsafe { std::ffi::CStr::from_ptr(raw as *mut i8).to_owned() };

    match c_string.into_string() {
        Ok(string) => Ok(string),
        Err(e) => Err(OrtApiError::IntoStringError(e)),
    }
    .map_err(OrtError::StringConversion)
}

mod onnxruntime {
    //! Module containing a custom logger, used to catch the runtime's own logging and send it
    //! to Rust's tracing logging instead.

    use std::ffi::CStr;
    use tracing::{Level, debug, error, info, span, trace, warn};

    use onnxruntime_sys as sys;

    /// Runtime's logging sends the code location where the log happened, will be parsed to this struct.
    #[derive(Debug)]
    struct CodeLocation<'a> {
        file: &'a str,
        line_number: &'a str,
        function: &'a str,
    }

    impl<'a> From<&'a str> for CodeLocation<'a> {
        fn from(code_location: &'a str) -> Self {
            let mut splitter = code_location.split(' ');
            let file_and_line_number = splitter.next().unwrap_or("<unknown file:line>");
            let function = splitter.next().unwrap_or("<unknown module>");
            let mut file_and_line_number_splitter = file_and_line_number.split(':');
            let file = file_and_line_number_splitter
                .next()
                .unwrap_or("<unknown file>");
            let line_number = file_and_line_number_splitter
                .next()
                .unwrap_or("<unknown line number>");

            CodeLocation {
                file,
                line_number,
                function,
            }
        }
    }

    extern_system_fn! {
        /// Callback from C that will handle the logging, forwarding the runtime's logs to the tracing crate.
        pub(crate) fn custom_logger(
            _params: *mut std::ffi::c_void,
            severity: sys::OrtLoggingLevel,
            category: *const i8,
            logid: *const i8,
            code_location: *const i8,
            message: *const i8,
        ) {
            let log_level = match severity {
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE => Level::TRACE,
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO => Level::DEBUG,
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING => Level::INFO,
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR => Level::WARN,
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL => Level::ERROR,
                // `OrtLoggingLevel` is now a newtype wrapping a raw `c_int`, so
                // the compiler can no longer prove the 5 documented severities
                // are exhaustive. The C API defines no 6th level, and the rest
                // of this callback already treats a contract violation from
                // the runtime as fatal (see the `assert_ne!` calls above for
                // null `category`/`code_location`/`message`/`logid`) rather
                // than silently defaulting -- so an undocumented severity gets
                // the same treatment instead of being invented a meaning.
                _ => unreachable!(
                    "undocumented OrtLoggingLevel {:?} from ONNX Runtime",
                    severity
                ),
            };

            // The four borrows below share one setting, stated once: this
            // function is only ever reached as ONNX Runtime's
            // `OrtLoggingFunction`, called by the runtime from inside a call
            // this process made. Every buffer it passes belongs to the runtime
            // and is valid for the duration of the callback -- and none of the
            // borrows taken here outlives this frame, because the `span!` and
            // `trace!`/`debug!`/... calls below consume them before it returns.
            // Each `assert_ne!` turns "the runtime passed null where the C API
            // promised a string" into a panic instead of a dereference.

            assert_ne!(category, std::ptr::null());
            // SAFETY: `category` was checked non-null on the line above, and the
            // C API declares it a NUL-terminated string owned by the runtime and
            // valid for this callback. The borrow does not escape the frame.
            let category = unsafe { CStr::from_ptr(category) };
            assert_ne!(code_location, std::ptr::null());
            // SAFETY: `code_location` was checked non-null on the line above and
            // is a runtime-owned NUL-terminated string valid for this callback.
            // It is reparsed into `&str` fields that also stay inside the frame.
            let code_location = unsafe { CStr::from_ptr(code_location) }
                .to_str()
                .unwrap_or("unknown");
            assert_ne!(message, std::ptr::null());
            // SAFETY: `message` was checked non-null on the line above and is a
            // runtime-owned NUL-terminated string valid for this callback.
            let message = unsafe { CStr::from_ptr(message) };

            assert_ne!(logid, std::ptr::null());
            // SAFETY: `logid` was checked non-null on the line above and is a
            // runtime-owned NUL-terminated string valid for this callback.
            let logid = unsafe { CStr::from_ptr(logid) };

            // Parse the code location
            let code_location: CodeLocation = code_location.into();

            let span = span!(
                Level::TRACE,
                "onnxruntime",
                category = category.to_str().unwrap_or("<unknown>"),
                file = code_location.file,
                line_number = code_location.line_number,
                function = code_location.function,
                logid = logid.to_str().unwrap_or("<unknown>"),
            );
            let _enter = span.enter();

            match log_level {
                Level::TRACE => trace!("{:?}", message),
                Level::DEBUG => debug!("{:?}", message),
                Level::INFO => info!("{:?}", message),
                Level::WARN => warn!("{:?}", message),
                Level::ERROR => error!("{:?}", message),
            }
        }
    }
}

/// Logging level of the ONNX Runtime C API
#[derive(Debug)]
#[cfg_attr(not(windows), repr(u32))]
#[cfg_attr(windows, repr(i32))]
pub enum LoggingLevel {
    /// Verbose log level
    Verbose = sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE.0,
    /// Info log level
    Info = sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO.0,
    /// Warning log level
    Warning = sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING.0,
    /// Error log level
    Error = sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR.0,
    /// Fatal log level
    Fatal = sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL.0,
}

impl From<LoggingLevel> for sys::OrtLoggingLevel {
    fn from(val: LoggingLevel) -> Self {
        match val {
            LoggingLevel::Verbose => sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE,
            LoggingLevel::Info => sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
            LoggingLevel::Warning => sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
            LoggingLevel::Error => sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
            LoggingLevel::Fatal => sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL,
        }
    }
}

/// Optimization level performed by ONNX Runtime of the loaded graph
///
/// See the [official documentation](https://github.com/microsoft/onnxruntime/blob/master/docs/ONNX_Runtime_Graph_Optimizations.md)
/// for more information on the different optimization levels.
#[derive(Debug)]
#[cfg_attr(not(windows), repr(u32))]
#[cfg_attr(windows, repr(i32))]
pub enum GraphOptimizationLevel {
    /// Disable optimization
    DisableAll = sys::GraphOptimizationLevel::ORT_DISABLE_ALL.0,
    /// Basic optimization
    Basic = sys::GraphOptimizationLevel::ORT_ENABLE_BASIC.0,
    /// Extended optimization
    Extended = sys::GraphOptimizationLevel::ORT_ENABLE_EXTENDED.0,
    /// Add optimization
    All = sys::GraphOptimizationLevel::ORT_ENABLE_ALL.0,
}

impl From<GraphOptimizationLevel> for sys::GraphOptimizationLevel {
    fn from(val: GraphOptimizationLevel) -> Self {
        use GraphOptimizationLevel::*;
        match val {
            DisableAll => sys::GraphOptimizationLevel::ORT_DISABLE_ALL,
            Basic => sys::GraphOptimizationLevel::ORT_ENABLE_BASIC,
            Extended => sys::GraphOptimizationLevel::ORT_ENABLE_EXTENDED,
            All => sys::GraphOptimizationLevel::ORT_ENABLE_ALL,
        }
    }
}

/// The element type of a tensor, as reported by the ONNX Runtime.
///
/// This enum is **total** over the values the C API can report. Every value ORT
/// 1.28 defines has its own variant, and anything else -- a type added by a
/// newer runtime, or a value the runtime should never have produced -- is
/// carried as [`ElementType::Unknown`] rather than being materialised as an
/// invalid discriminant.
///
/// # Why `Unknown` exists
///
/// ONNX Runtime gains element types over time: ORT 1.8 defined 17, ORT 1.28
/// defines 27. The previous implementation `transmute`d the raw discriminant
/// reported by `GetTensorElementType` into an enum that had variants for only
/// 11 of them, so loading a model whose input or output used any of the other
/// 16 produced a value outside the enum's valid discriminants -- undefined
/// behaviour, reachable from entirely safe code.
///
/// Because a *future* runtime can report a value this build has never heard of,
/// closing that hole needs more than adding the 16 missing variants; the
/// conversion has to stay total for values that do not exist yet. That is what
/// `Unknown` is for, and why this enum is `#[non_exhaustive]`: adding a variant
/// for a newly defined ORT type is not a breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ElementType {
    /// No type declared. The runtime reports this for a tensor whose element
    /// type was never set; it is not a usable element type.
    Undefined,
    /// 32-bit IEEE floating point, equivalent to Rust's `f32`
    Float,
    /// Unsigned 8-bit int, equivalent to Rust's `u8`
    Uint8,
    /// Signed 8-bit int, equivalent to Rust's `i8`
    Int8,
    /// Unsigned 16-bit int, equivalent to Rust's `u16`
    Uint16,
    /// Signed 16-bit int, equivalent to Rust's `i16`
    Int16,
    /// Signed 32-bit int, equivalent to Rust's `i32`
    Int32,
    /// Signed 64-bit int, equivalent to Rust's `i64`
    Int64,
    /// UTF-8 string, equivalent to Rust's `String`
    String,
    /// Boolean. **Not** equivalent to Rust's `bool` -- see [`TensorElement`]
    /// for why a BOOL tensor must be read as `u8`.
    Bool,
    /// 16-bit IEEE floating point. Rust has no primitive for this.
    Float16,
    /// 64-bit IEEE floating point, equivalent to Rust's `f64`
    Double,
    /// Unsigned 32-bit int, equivalent to Rust's `u32`
    Uint32,
    /// Unsigned 64-bit int, equivalent to Rust's `u64`
    Uint64,
    /// Complex number with `f32` real and imaginary components
    Complex64,
    /// Complex number with `f64` real and imaginary components
    Complex128,
    /// Brain 16-bit floating point (non-IEEE, based on IEEE754 single precision)
    Bfloat16,
    /// 8-bit floating point, E4M3 with finite values and NaN, no infinities
    Float8E4M3FN,
    /// 8-bit floating point, E4M3 with finite values, NaN and no negative zero
    Float8E4M3FNUZ,
    /// 8-bit floating point, E5M2
    Float8E5M2,
    /// 8-bit floating point, E5M2 with finite values, NaN and no negative zero
    Float8E5M2FNUZ,
    /// Unsigned 4-bit int; two values are packed into each byte
    Uint4,
    /// Signed 4-bit int; two values are packed into each byte
    Int4,
    /// 4-bit floating point, E2M1; two values are packed into each byte
    Float4E2M1,
    /// Unsigned 2-bit int; four values are packed into each byte
    Uint2,
    /// Signed 2-bit int; four values are packed into each byte
    Int2,
    /// 8-bit floating point, E8M0 (all values are powers of two)
    Float8E8M0,
    /// A value this build of the crate does not know, carried verbatim.
    ///
    /// Reaching this variant is not an error in itself: it means the runtime is
    /// newer than this crate, or reported something outside the documented
    /// range. Either way the value is *data*, not an invalid discriminant, and
    /// callers can decide what to do with it.
    Unknown(i32),
}

impl From<sys::ONNXTensorElementDataType> for ElementType {
    /// Total conversion from the raw C enumerator.
    ///
    /// Deliberately written against `onnxruntime-sys`'s generated constants
    /// rather than integer literals, so that regenerating the bindings against
    /// a different ORT release keeps the mapping correct instead of silently
    /// shifting it.
    fn from(v: sys::ONNXTensorElementDataType) -> Self {
        use sys::ONNXTensorElementDataType as S;
        match v {
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED => Self::Undefined,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => Self::Float,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => Self::Uint8,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => Self::Int8,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => Self::Uint16,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => Self::Int16,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => Self::Int32,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => Self::Int64,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING => Self::String,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL => Self::Bool,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => Self::Float16,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE => Self::Double,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 => Self::Uint32,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 => Self::Uint64,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64 => Self::Complex64,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128 => Self::Complex128,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => Self::Bfloat16,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN => Self::Float8E4M3FN,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ => Self::Float8E4M3FNUZ,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2 => Self::Float8E5M2,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ => Self::Float8E5M2FNUZ,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 => Self::Uint4,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4 => Self::Int4,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1 => Self::Float4E2M1,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2 => Self::Uint2,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2 => Self::Int2,
            S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0 => Self::Float8E8M0,
            other => Self::Unknown(other.0),
        }
    }
}

impl From<ElementType> for sys::ONNXTensorElementDataType {
    /// Total conversion back to the raw C enumerator.
    ///
    /// Round-trips: `ElementType::from(x).into() == x` for every `x`, including
    /// values carried by [`ElementType::Unknown`].
    fn from(val: ElementType) -> Self {
        use sys::ONNXTensorElementDataType as S;
        match val {
            ElementType::Undefined => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
            ElementType::Float => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            ElementType::Uint8 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            ElementType::Int8 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
            ElementType::Uint16 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
            ElementType::Int16 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
            ElementType::Int32 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
            ElementType::Int64 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            ElementType::String => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING,
            ElementType::Bool => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
            ElementType::Float16 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            ElementType::Double => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
            ElementType::Uint32 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,
            ElementType::Uint64 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
            ElementType::Complex64 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64,
            ElementType::Complex128 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128,
            ElementType::Bfloat16 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
            ElementType::Float8E4M3FN => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN,
            ElementType::Float8E4M3FNUZ => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ,
            ElementType::Float8E5M2 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2,
            ElementType::Float8E5M2FNUZ => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ,
            ElementType::Uint4 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4,
            ElementType::Int4 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4,
            ElementType::Float4E2M1 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1,
            ElementType::Uint2 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2,
            ElementType::Int2 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2,
            ElementType::Float8E8M0 => S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0,
            ElementType::Unknown(raw) => S(raw),
        }
    }
}

/// A Rust type that corresponds 1:1 to an ONNX tensor element type.
///
/// "1:1" is strict: implementing this trait asserts that a contiguous buffer of
/// `Self` is *exactly* the byte representation the runtime uses for
/// [`Self::ELEMENT_TYPE`], because that is the assumption [`Value`] makes when
/// it lends the buffer's memory straight to the C API and when
/// [`Value::try_view`] reads a runtime-owned buffer back as `Self`.
///
/// # Why `bool` is deliberately not implemented
///
/// It is tempting to map [`ElementType::Bool`] to Rust's `bool`, and this is
/// an explicit note not to.
///
/// A Rust `bool` has exactly two valid bit patterns, `0` and `1`; producing a
/// `bool` from any other byte is *immediate undefined behaviour*, not merely a
/// surprising value. Nothing in the ONNX Runtime C API promises that a BOOL
/// tensor's buffer contains only those two bytes -- the guarantee would have to
/// hold for every execution provider, every custom op, and every model file the
/// runtime is willing to load, and no such guarantee is documented. A single
/// stray `2` in an output buffer would make safe Rust code unsound.
///
/// So BOOL tensors are read as `u8`, which has no invalid bit patterns. Callers
/// that want `bool` can convert explicitly and decide for themselves what a
/// non-`0`/`1` byte means. **Do not add `impl TensorElement for bool`.**
///
/// # The types with no Rust primitive
///
/// `Float16` and `Bfloat16` have no Rust primitive either, but that is a much
/// milder problem than `bool`'s: it is a *missing* type rather than a *wrong*
/// one. Both are supplied here as `#[repr(transparent)]` storage newtypes over
/// `u16` -- [`F16`] and [`Bf16`] -- which is exactly what ONNX Runtime's own
/// `Float16_t` and `BFloat16_t` are.
///
/// The remaining unimplemented types are the FP8/FP4 formats, the sub-byte
/// packed ints, and the complex types. They are representable as
/// [`ElementType`] values -- so a model using them can be *inspected* -- but
/// this crate cannot yet move their data. Note that a newtype for one of them
/// would still not be enough on its own: [`Value::from_array`] carries an
/// independent capability match, and an element type this crate has no code path
/// for is refused there with [`OrtError::UnsupportedElementType`] however sound
/// its `TensorElement` impl is.
///
/// # Safety
///
/// This trait is `unsafe` because [`Value::try_view`] reads a runtime-owned
/// buffer **as `Self`** on the strength of [`Self::ELEMENT_TYPE`] alone. The
/// constant is not a label; it is a claim about `Self`'s Rust layout, and
/// `try_view`'s only type check is `runtime_reported_type == Self::ELEMENT_TYPE`
/// -- so a wrong constant is not caught anywhere else.
///
/// An implementor must therefore guarantee, for the `ELEMENT_TYPE` it names:
///
/// * **Same size.** `size_of::<Self>()` equals the runtime's element width for
///   `ELEMENT_TYPE`. This is the one that turns into a buffer overrun: a
///   contiguous run of `n` elements is `n * size_of::<Self>()` bytes to Rust and
///   `n * runtime_width` bytes to the runtime, and `try_view` builds the view
///   from the runtime's element *count*.
/// * **Same alignment.** `align_of::<Self>()` is no stricter than the alignment
///   the runtime gives that buffer. (`try_view` rejects a misaligned pointer, so
///   a wrong answer here is an error rather than UB -- but it is still wrong.)
/// * **Every bit pattern valid.** Every byte sequence of length
///   `size_of::<Self>()` that the runtime can place in such a buffer must be a
///   valid `Self`. The runtime fills these buffers from model files, execution
///   providers and custom ops; nothing validates them against Rust's notion of
///   a valid value. This is why `bool` is not implemented (see above), and why
///   a type with a niche, a `NonZero*`, an enum, or a `char` must not be.
///   `tests/ui/f16_niche_wrapper.rs` is the worked example: a
///   `#[repr(transparent)] struct Bad(NonZeroU16)` claiming `Float16` has the
///   right size *and* the right alignment, and is undefined behaviour on the
///   first `+0.0` in the buffer.
///
/// A safe wrapper is not enough: a `#[repr(C)] struct Wide { a: f32, b: f32 }`
/// claiming `ElementType::Float` passes every check `try_view` performs -- the
/// element types compare equal, the count matches, `align_of` is 4 -- and the
/// resulting view spans twice the bytes the buffer holds.
/// `tests/ui/tensor_element_safe_impl.rs` pins that this can no longer be
/// written without `unsafe impl`.
///
/// Implementing this for a type this crate did not implement it for is
/// therefore an assertion about the ONNX Runtime ABI, not about Rust.
pub unsafe trait TensorElement: Copy + 'static {
    /// The ONNX element type whose in-memory representation is exactly `Self`.
    const ELEMENT_TYPE: ElementType;
}

/// Trait used to map Rust types (for example `f32`) to ONNX types (for example `Float`)
///
/// This is the wider of the two mappings: unlike [`TensorElement`] it also
/// covers Rust's string types, whose data is *not* laid out the way the runtime
/// wants it and has to be copied through `FillStringTensor` instead.
pub trait TypeToTensorElementDataType {
    /// Return the ONNX type for a Rust type
    fn tensor_element_data_type() -> ElementType;

    /// If the type is `String`, returns `Some` with utf8 contents, else `None`.
    fn try_utf8_bytes(&self) -> Option<&[u8]>;
}

/// Implements both element-type traits for a primitive from a single line.
///
/// Emitting both from one macro is deliberate: it makes it impossible for
/// [`TensorElement::ELEMENT_TYPE`] and
/// [`TypeToTensorElementDataType::tensor_element_data_type`] to disagree about
/// what a given Rust type is, which is the kind of drift that would hand the
/// runtime a buffer under the wrong type tag.
///
/// The `TensorElement` half is an `unsafe impl`: the trait is `unsafe` because a
/// wrong `ELEMENT_TYPE` is a buffer overrun in [`Value::try_view`], not a wrong
/// label. What discharges that obligation for every line below is that each
/// `$rust` is a Rust primitive whose representation is fixed by the language --
/// `f32` is IEEE-754 binary32, `i32` is a two's-complement 32-bit integer, and
/// so on -- and is *exactly* the C type ONNX Runtime uses for the matching
/// `ONNXTensorElementDataType`. All ten have no invalid bit patterns, so any
/// bytes the runtime can produce are a valid value.
macro_rules! impl_tensor_element {
    ($($rust:ty => $variant:ident),* $(,)?) => {
        $(
            // SAFETY: see the macro's own documentation -- `$rust` is a Rust
            // primitive with a language-fixed representation identical to the C
            // type ORT uses for `ElementType::$variant`: same size, same
            // alignment, and every bit pattern valid (none of the ten has a
            // niche).
            unsafe impl TensorElement for $rust {
                const ELEMENT_TYPE: ElementType = ElementType::$variant;
            }

            impl TypeToTensorElementDataType for $rust {
                fn tensor_element_data_type() -> ElementType {
                    <$rust as TensorElement>::ELEMENT_TYPE
                }

                fn try_utf8_bytes(&self) -> Option<&[u8]> {
                    None
                }
            }
        )*
    };
}

// The ten Rust primitives whose representation matches an ONNX element type
// exactly. `bool` is absent on purpose -- see `TensorElement`'s documentation.
impl_tensor_element! {
    f32 => Float,
    f64 => Double,
    i8 => Int8,
    i16 => Int16,
    i32 => Int32,
    i64 => Int64,
    u8 => Uint8,
    u16 => Uint16,
    u32 => Uint32,
    u64 => Uint64,
}

// ---------------------------------------------------------------------------
// The two 16-bit float element types, which have no Rust primitive
// ---------------------------------------------------------------------------

/// IEEE 754 binary16 storage, byte-identical to ONNX Runtime's
/// `Ort::Float16_t`.
///
/// Stable Rust has no `f16` primitive, so the ten-line table above cannot reach
/// the element type most of the interesting models are actually stored in. This
/// closes that gap for FLOAT16 and [`Bf16`] closes it for BFLOAT16.
///
/// # This is storage plus conversion, not arithmetic
///
/// There is deliberately no `Add`, no `Mul`, no `PartialOrd`: ONNX Runtime does
/// the maths, and a half-precision *arithmetic* implementation in this crate
/// would be a second, unverified numeric surface that nothing here needs.
///
/// What there is, beyond the verbatim [`from_bits`](F16::from_bits) /
/// [`to_bits`](F16::to_bits) pair, is conversion to and from `f32` -- without
/// which a FLOAT16 result can move through this API but cannot be *read as a
/// number*, which is the whole point of running the model. The two directions
/// are deliberately spelled differently, because they are not equally safe:
///
/// * [`f32::from(F16)`](#impl-From<F16>-for-f32) / [`to_f32`](F16::to_f32) is a
///   plain `From`, because widening binary16 to binary32 is **exact** for every
///   one of the 65 536 patterns -- binary32 has a wider exponent range and more
///   mantissa bits, so nothing is rounded and nothing overflows.
/// * [`from_f32_round_ties_to_even`](F16::from_f32_round_ties_to_even) is a
///   named constructor rather than a `From`, because narrowing **loses
///   information** -- silently, and by a lot. `From` reads as "the same value in
///   another type" at the call site; this conversion is not that, so it does not
///   get that spelling.
///
/// Consequently `PartialEq` compares **bit patterns, not IEEE values**: two NaNs
/// with the same payload are equal (IEEE says they are not) and `+0.0` differs
/// from `-0.0` (IEEE says they are equal). That is the right comparison for a
/// storage type and the wrong one for a number; do not read it as the latter.
/// Compare `f32::from(a)` with `f32::from(b)` if IEEE semantics are wanted.
///
/// # Why a local newtype rather than `half::f16`
///
/// Both are sound. `half` 2.7 carries an unconditional `#[derive(FromBytes)]`,
/// which is a genuine compiler-checked every-bit-pattern proof -- but only at
/// `>= 2.7`; at 2.4.1 that derive sits behind a feature flag, so a `half = "2"`
/// dependency would silently degrade this crate's soundness argument from
/// "checked by a derive" to "`from_bits` happens to be safe". A newtype adds no
/// transitive dependency and keeps another crate's `repr` out of an `unsafe
/// impl` this crate is answerable for. A `half` interop feature is purely
/// additive and can be added later without disturbing any of this.
///
/// # Example
///
/// ```
/// # fn main() -> onnxruntime::Result<()> {
/// use onnxruntime::{ndarray::ArrayView1, ElementType, F16, Value};
///
/// // 0x3C00 is 1.0 in binary16 (`kOneBits`, onnxruntime_float16.h:80).
/// let one = F16::from_bits(0x3C00);
/// let value = Value::from_array(ArrayView1::from(&[one]).into_dyn())?;
///
/// assert_eq!(value.element_type()?, ElementType::Float16);
/// assert_eq!(value.try_view::<F16>()?[[0]].to_bits(), 0x3C00);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// The `F16` with exactly these bits. Total: every `u16` is a valid binary16
    /// encoding, including every NaN payload.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The sixteen bits, verbatim. Inverse of [`from_bits`](F16::from_bits).
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Widen to `f32`. **Exact for every one of the 65 536 patterns** -- binary32
    /// has both a wider exponent range and more mantissa bits than binary16, so
    /// no value is rounded, none overflows, and none underflows.
    ///
    /// Behaviour of the awkward classes, stated rather than left to be inferred:
    ///
    /// * **Both zeros** keep their sign: `0x0000` is `+0.0`, `0x8000` is `-0.0`.
    /// * **Subnormals** become *normal* `f32`s. A binary16 subnormal is
    ///   `mantissa * 2^-24`, and `2^-24` is comfortably inside binary32's normal
    ///   range, so the result is an ordinary finite number and not a subnormal.
    /// * **Both infinities** stay infinities with their sign.
    /// * **NaN payloads survive intact.** The ten mantissa bits are shifted into
    ///   the top ten of binary32's twenty-three, and the quiet bit is the top
    ///   mantissa bit in both formats -- so a signalling NaN widens to a
    ///   signalling NaN and a quiet one to a quiet one, payload and all. That is
    ///   what makes `F16 -> f32 -> F16` bit-exact for all 65 536 patterns
    ///   (`float16_tests::every_f16_pattern_survives_the_f32_round_trip`), and it
    ///   is what ORT does here too -- `Float16Impl::ToFloatImpl` shifts
    ///   `(val & 0x7fff) << 13` and adjusts the exponent with no NaN branch that
    ///   rewrites the mantissa
    ///   (`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:300`-`:310`).
    ///   The `half` crate differs: it sets the quiet bit on every NaN it widens.
    ///
    /// # Example
    ///
    /// ```
    /// use onnxruntime::F16;
    ///
    /// // 0x3C00 is 1.0 in binary16 (`kOneBits`, onnxruntime_float16.h:80).
    /// assert_eq!(F16::from_bits(0x3C00).to_f32(), 1.0);
    /// // `From` is the same conversion, and it is a `From` because it is exact.
    /// assert_eq!(f32::from(F16::from_bits(0x7BFF)), 65504.0);
    /// // A binary16 subnormal widens into an ordinary normal binary32.
    /// assert!(f32::from(F16::from_bits(0x0001)).is_normal());
    /// ```
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        let h = self.0 as u32;
        let sign = (h & 0x8000) << 16;
        let exponent = (h >> 10) & 0x1F;
        let mantissa = h & 0x03FF;

        let bits = if exponent == 0 {
            if mantissa == 0 {
                // Signed zero: no exponent, no mantissa, sign carried through.
                sign
            } else {
                // Subnormal. Its value is exactly `mantissa * 2^-24`, which is a
                // *normal* f32, so it has to be renormalised rather than
                // reinterpreted: shift the mantissa until its leading 1 sits at
                // bit 10, and pay for each shift with one exponent step.
                //
                // With the leading 1 at bit position `p` the value is
                // `1.xxx * 2^(p - 24)`, so the biased f32 exponent is
                // `p - 24 + 127 == p + 103`, and `p == 31 - leading_zeros`.
                let leading_zeros = mantissa.leading_zeros();
                let biased_exponent = 134 - leading_zeros;
                let shifted = (mantissa << (leading_zeros - 21)) & 0x03FF;
                sign | (biased_exponent << 23) | (shifted << 13)
            }
        } else if exponent == 0x1F {
            // Infinity (mantissa 0) or NaN (mantissa non-zero). Both are the
            // all-ones exponent in binary32 too, and the mantissa moves to the
            // TOP of the wider field -- which puts binary16's quiet bit (0x0200,
            // its top mantissa bit) on binary32's quiet bit (0x0040_0000, its
            // top mantissa bit) and carries the payload with it.
            sign | 0x7F80_0000 | (mantissa << 13)
        } else {
            // Normal. Rebias 15 -> 127 (`127 - 15 == 112`) and left-align the
            // mantissa in the wider field.
            sign | ((exponent + 112) << 23) | (mantissa << 13)
        };

        f32::from_bits(bits)
    }

    /// Narrow from `f32`, rounding to nearest with **ties to even** -- IEEE 754's
    /// `roundTiesToEven`, the default rounding mode, and the one ONNX Runtime
    /// itself uses for this conversion.
    ///
    /// That last claim is checkable rather than remembered: `Float16Impl::
    /// ToUint16Impl` computes `mant_odd = (f.u >> 13) & 1`, adds a `0xfff`
    /// rounding bias, then adds `mant_odd` before truncating
    /// (`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:277`-`:286`)
    /// -- "bias by half an ulp, plus one more when the surviving mantissa is
    /// odd" is exactly ties-to-even, and is what the code below spells out
    /// branch by branch. The subnormal path says so in words too: "as long as FP
    /// addition is round-to-nearest-even this just works" (`:270`).
    ///
    /// # This is lossy, and the name says so
    ///
    /// binary16 has ten mantissa bits against binary32's twenty-three and a
    /// maximum finite magnitude of `65504`. Most `f32`s therefore cannot be
    /// represented, and the loss is not a rounding-error footnote: everything at
    /// or above `65520` becomes infinity, and everything below `2^-25` becomes
    /// zero. There is deliberately no `impl From<f32> for F16`, so this cannot
    /// happen implicitly or read as value-preserving at the call site.
    ///
    /// # The full range, explicitly
    ///
    /// * **Ties round to even.** `2049.0` is exactly halfway between the
    ///   representable `2048.0` and `2050.0`; it becomes `2048.0`, whose
    ///   mantissa is even. `2051.0` is likewise halfway between `2050.0` and
    ///   `2052.0` and becomes `2052.0`, for the same reason.
    /// * **Overflow becomes infinity**, sign preserved -- including by rounding:
    ///   `65520.0` is the midpoint between the largest finite binary16
    ///   (`65504`) and the first unrepresentable step, and ties-to-even sends it
    ///   *up*, to infinity.
    /// * **Underflow becomes a subnormal, then a signed zero.** Values below
    ///   `2^-14` are representable as subnormals down to `2^-24`; `2^-25` is an
    ///   exact tie between `2^-24` and `0`, and ties-to-even sends it to zero.
    /// * **Both zeros keep their sign**, and so does every value that underflows
    ///   to zero: `-1e-30` becomes `-0.0`, not `+0.0`.
    /// * **NaN stays NaN.** The top ten mantissa bits are kept, which preserves
    ///   the quiet bit and as much payload as the field holds. If those ten bits
    ///   are all zero -- the payload lived entirely in the thirteen bits being
    ///   dropped -- the quiet bit is set anyway, because a zero mantissa with an
    ///   all-ones exponent *is* infinity, and a NaN must never narrow into one.
    ///   Nothing else is forced, so a signalling NaN that has bits to spare stays
    ///   signalling.
    ///
    /// # Where the NaN rule differs from ORT's, and why
    ///
    /// The rounding above matches ONNX Runtime exactly. The **NaN** handling
    /// deliberately does not: ORT collapses every `f32` NaN to the single
    /// canonical quiet NaN `0x7E00` -- `val = (f.u > f32infty.u) ? 0x7e00 :
    /// 0x7c00; // NaN->qNaN and Inf->Inf` (`onnxruntime_float16.h:266`) -- and
    /// `half` keeps the payload but always sets the quiet bit. IEEE 754-2019
    /// §6.2.3 leaves payload propagation to the implementation, so all three are
    /// conforming.
    ///
    /// This crate keeps the bits because [`F16`] is documented as a **storage**
    /// type, and because it is what makes `F16 -> f32 -> F16` bit-exact for all
    /// 65 536 patterns. Nothing downstream depends on matching ORT here: this
    /// conversion is what a *caller* uses to read a result, never something the
    /// runtime sees.
    ///
    /// # Example
    ///
    /// ```
    /// use onnxruntime::F16;
    ///
    /// assert_eq!(F16::from_f32_round_ties_to_even(1.0).to_bits(), 0x3C00);
    ///
    /// // The long name is the point: this is where the value stops being the
    /// // value. 2049 is an exact tie, and it rounds DOWN to the even mantissa.
    /// assert_eq!(F16::from_f32_round_ties_to_even(2049.0).to_f32(), 2048.0);
    /// // 100 000 has no binary16 at all.
    /// assert_eq!(F16::from_f32_round_ties_to_even(1e5).to_f32(), f32::INFINITY);
    /// ```
    #[must_use]
    pub const fn from_f32_round_ties_to_even(value: f32) -> Self {
        let x = value.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exponent = (x >> 23) & 0xFF;
        let mantissa = x & 0x007F_FFFF;

        if exponent == 0xFF {
            if mantissa == 0 {
                return Self(sign | 0x7C00);
            }
            // NaN. Keep the top ten mantissa bits -- that is the quiet bit plus
            // nine of payload -- and only force the quiet bit when keeping
            // nothing would leave an all-zero mantissa, i.e. an infinity.
            let payload = (mantissa >> 13) as u16;
            let payload = if payload == 0 { 0x0200 } else { payload };
            return Self(sign | 0x7C00 | payload);
        }

        // Rebias into binary16's range. `exponent - 127 + 15 == exponent - 112`,
        // computed signed because it goes negative for everything subnormal.
        let half_exponent = exponent as i32 - 112;

        if half_exponent >= 0x1F {
            // Larger than any finite binary16, before rounding is even
            // considered: overflow to infinity, sign preserved.
            return Self(sign | 0x7C00);
        }

        if half_exponent <= 0 {
            // Subnormal territory, or too small even for that.
            if 14 - half_exponent > 24 {
                // Below half the smallest subnormal, so it cannot round up to
                // one. Signed zero -- `-1e-30` must not become `+0.0`.
                return Self(sign);
            }
            // Put the implicit leading 1 back and shift the whole significand
            // down into the subnormal field.
            let mantissa = mantissa | 0x0080_0000;
            let shift = (14 - half_exponent) as u32;
            let mut half_mantissa = mantissa >> shift;
            // Ties to even: round up when the first dropped bit is set AND
            // either something below it is set (not a tie) or the surviving low
            // bit is 1 (a tie that must go to even). The mask is exactly
            // "surviving low bit, plus every bit under the round bit".
            let round_bit = 1u32 << (shift - 1);
            if (mantissa & round_bit) != 0 && (mantissa & (3 * round_bit - 1)) != 0 {
                half_mantissa += 1;
            }
            return Self(sign | half_mantissa as u16);
        }

        // Normal. The same ties-to-even test, with the round bit now fixed at
        // the top of the thirteen bits being dropped.
        let round_bit = 0x0000_1000u32;
        let assembled = ((half_exponent as u32) << 10) | (mantissa >> 13);
        if (mantissa & round_bit) != 0 && (mantissa & (3 * round_bit - 1)) != 0 {
            // `+ 1` may carry out of the mantissa and into the exponent, which
            // is the correct answer at every step -- including the last one,
            // where 0x7BFF + 1 == 0x7C00 is infinity.
            return Self(sign | (assembled + 1) as u16);
        }
        Self(sign | assembled as u16)
    }
}

impl From<F16> for f32 {
    /// Exact. See [`F16::to_f32`], which this delegates to -- one implementation,
    /// so the free function and the trait cannot disagree.
    ///
    /// The reverse direction is deliberately **not** a `From`: see
    /// [`F16::from_f32_round_ties_to_even`].
    fn from(value: F16) -> Self {
        value.to_f32()
    }
}

/// Brain floating point (`BFLOAT16`) storage, byte-identical to ONNX Runtime's
/// `Ort::BFloat16_t`.
///
/// Same shape and same rationale as [`F16`] -- read its documentation for both.
/// The two are separate types precisely because they are *not* interchangeable:
/// both are sixteen bits wide, so no size or alignment check can tell them
/// apart, and the only thing that keeps a BFLOAT16 buffer from being read as
/// binary16 (silently wrong numbers, never a crash) is that
/// [`TensorElement::ELEMENT_TYPE`] differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    /// The `Bf16` with exactly these bits. Total: every `u16` is a valid
    /// bfloat16 encoding.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The sixteen bits, verbatim. Inverse of [`from_bits`](Bf16::from_bits).
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Widen to `f32`. **Exact**, and for a reason worth stating out loud rather
    /// than leaving implicit in the shifts: **bfloat16 *is* the top sixteen bits
    /// of an `f32`**. Same one sign bit, same eight exponent bits, same bias of
    /// 127 -- only the mantissa is shorter, seven bits against twenty-three.
    ///
    /// So widening is `bits << 16` and nothing else. There is no renormalising
    /// (a bfloat16 subnormal is an `f32` subnormal with the same encoding), no
    /// rebiasing, no special case for the infinities, and NaN payloads move
    /// across untouched with the quiet bit -- bfloat16's `0x0040`, the top of its
    /// seven-bit mantissa -- landing exactly on binary32's `0x0040_0000`.
    /// That makes `Bf16 -> f32 -> Bf16` bit-exact for all 65 536 patterns
    /// (`float16_tests::every_bf16_pattern_survives_the_f32_round_trip`).
    ///
    /// ORT is stricter here and throws the payload away -- `BFloat16Impl::
    /// ToFloatImpl` opens with `if (IsNaN()) return std::numeric_limits<float>::
    /// quiet_NaN();`
    /// (`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:517`-`:518`),
    /// so a bfloat16 NaN loses both its payload and its sign. IEEE 754-2019
    /// §6.2.3 permits either; see [`F16::from_f32_round_ties_to_even`] for why a
    /// storage type keeps the bits.
    ///
    /// # Example
    ///
    /// ```
    /// use onnxruntime::Bf16;
    ///
    /// assert_eq!(Bf16::from_bits(0x3F80).to_f32(), 1.0);
    /// // The defining property, spelled out: the bits move to the high half.
    /// assert_eq!(f32::from(Bf16::from_bits(0x4049)).to_bits(), 0x4049_0000);
    /// // And unlike binary16, bfloat16 keeps f32's exponent range -- so
    /// // f32::MAX's exponent is representable and nothing overflows.
    /// assert!(Bf16::from_f32_round_ties_to_even(3.0e38).to_f32().is_finite());
    /// ```
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }

    /// Narrow from `f32`, rounding to nearest with **ties to even**.
    ///
    /// # This is lossy, and the name says so
    ///
    /// Because bfloat16 is the top sixteen bits of an `f32`, narrowing keeps the
    /// *whole exponent* -- the range is `f32`'s, so ordinary values do not
    /// overflow to infinity or underflow to zero the way they do in
    /// [`F16::from_f32_round_ties_to_even`]. What it throws away is precision:
    /// sixteen of the twenty-three mantissa bits, leaving roughly two to three
    /// decimal digits. It is still not a `From`, for exactly that reason.
    ///
    /// # The full range, explicitly
    ///
    /// * **Ties round to even**, implemented as the standard bias-then-truncate:
    ///   add `0x7FFF` plus the low bit of the surviving half, then drop the
    ///   bottom sixteen bits. The `+ low bit` is what turns round-half-up into
    ///   round-half-to-even. This is ONNX Runtime's own expression, term for
    ///   term: `U32 += (upper_bits & 1) + kRoundToNearest`
    ///   (`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:509`)
    ///   with `kRoundToNearest = 0x7FFFU` (`:368`).
    /// * **Both zeros keep their sign**; `+0.0` and `-0.0` map to `0x0000` and
    ///   `0x8000`.
    /// * **Subnormals** on either side stay subnormals with the same exponent
    ///   field, and an `f32` subnormal too small for bfloat16's seven mantissa
    ///   bits rounds to a signed zero.
    /// * **Both infinities** pass through unchanged. A finite `f32` within one
    ///   rounding step of the largest finite bfloat16 rounds *up* to infinity,
    ///   which the carry out of the mantissa produces on its own.
    /// * **NaN stays NaN**, keeping the top seven mantissa bits -- quiet bit
    ///   included. The arithmetic path is skipped for NaN precisely because
    ///   adding a rounding bias to a NaN can carry into the exponent and produce
    ///   an infinity, and only the all-zero-payload case forces the quiet bit,
    ///   so a signalling NaN with bits to spare stays signalling. ORT instead
    ///   collapses every NaN -- sign included -- to `kPositiveQNaNBits`
    ///   (`onnxruntime_float16.h:486`-`:487`, constant at `:364`); see
    ///   [`F16::from_f32_round_ties_to_even`] for why this crate keeps the bits.
    #[must_use]
    pub const fn from_f32_round_ties_to_even(value: f32) -> Self {
        let x = value.to_bits();

        if x & 0x7FFF_FFFF > 0x7F80_0000 {
            // NaN: take the top sixteen bits verbatim, and force the quiet bit
            // only if the seven surviving mantissa bits are all zero -- an
            // all-ones exponent over an empty mantissa is infinity, and a NaN
            // must never narrow into one.
            let top = (x >> 16) as u16;
            return Self(if top & 0x007F == 0 { top | 0x0040 } else { top });
        }

        // Round to nearest, ties to even: `0x7FFF` alone would round halves up;
        // adding the surviving low bit turns a tie into "round up only when the
        // result would otherwise be odd".
        let rounded = x + 0x7FFF + ((x >> 16) & 1);
        Self((rounded >> 16) as u16)
    }
}

impl From<Bf16> for f32 {
    /// Exact. See [`Bf16::to_f32`], which this delegates to.
    ///
    /// The reverse direction is deliberately **not** a `From`: see
    /// [`Bf16::from_f32_round_ties_to_even`].
    fn from(value: Bf16) -> Self {
        value.to_f32()
    }
}

// SAFETY: written by hand rather than through `impl_tensor_element!`, because
// that macro discharges its obligation on the premise "`$rust` is a Rust
// primitive whose representation is fixed by the language" -- and `F16` is not
// one. The three clauses of `TensorElement`'s `# Safety` section, in order:
//
//  * **Same size.** `F16` is `#[repr(transparent)]` over `u16`, which the
//    reference defines as having the same size and ABI as its single non-ZST
//    field: two bytes. ORT's FLOAT16 element is `Ort::Float16_t`, a struct
//    deriving from `Float16Impl<Float16_t>` whose only data member is one
//    `uint16_t val`
//    (third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:83),
//    and the header asserts `sizeof(Float16_t) == sizeof(uint16_t)`
//    (onnxruntime_cxx_api.h:407). The runtime's *internal* storage type
//    `onnxruntime::MLFloat16` inherits the same CRTP base
//    (include/onnxruntime/core/common/float16.h:29), so the two sides of the C
//    API agree. Pinned by
//    `float16_tests::f16_is_two_bytes_with_alignment_two`.
//
//  * **Same alignment.** This one is INFERRED, not cited: there is no `alignof`
//    assertion for `Float16_t` anywhere in the vendored headers (the only
//    `alignof` in the whole include tree is about `OrtProfilingEvent`). The
//    inference is that a C struct whose only member is a `uint16_t` has
//    `alignof(uint16_t)`, and Rust's `u16` has the same alignment as C's
//    `uint16_t` on every ABI the two share. It is also the mildest of the three
//    to get wrong: `Value::try_view` compares the runtime's pointer against
//    `align_of::<T>()` and returns `OrtError::MisalignedTensorData`
//    (src/value.rs:571-576) rather than building a misaligned view, so a wrong
//    answer here is a loud error and not undefined behaviour.
//
//  * **Every bit pattern valid.** `F16` wraps a `u16` in a private field and
//    adds no invariant: it has no niche, and its only constructor
//    (`F16::from_bits`) accepts every `u16`. So all 65 536 patterns are valid
//    `F16`s -- which is exactly the set the runtime can produce, because
//    `Float16_t::FromBits` is `constexpr`/`noexcept` and performs no validation
//    at all (onnxruntime_cxx_api.h:307), and a FLOAT16 tensor's bytes come from
//    model files, execution providers and custom ops that nothing checks.
//
//    **This clause is STRUCTURAL and cannot be tested at run time**, so the
//    argument in the paragraph above is the evidence for it -- not a test. A
//    niche is invisible to any assertion a test could make: `NonZeroU16` is also
//    size 2 and alignment 2, and a `#[repr(transparent)]` wrapper carrying one
//    would satisfy every runtime check `Value::try_view` performs while being
//    instant UB to view bytes as. What `float16_tests::every_f16_bit_pattern_round_trips`
//    adds is the *reachability* half -- every one of the 65 536 patterns goes in
//    through the only constructor and comes back unchanged, so nothing is
//    normalised or rejected on the way -- which corroborates this clause without
//    establishing it. `tests/ui/f16_niche_wrapper.rs` covers the remaining
//    ground it can: the safe route to writing a niche-carrying impl is closed by
//    `TensorElement` being an `unsafe trait`.
unsafe impl TensorElement for F16 {
    const ELEMENT_TYPE: ElementType = ElementType::Float16;
}

impl TypeToTensorElementDataType for F16 {
    /// Delegates to [`TensorElement::ELEMENT_TYPE`] for the same reason
    /// `impl_tensor_element!` emits both halves at once: two independent
    /// spellings of "what ONNX type is this" can drift, and the drift would hand
    /// the runtime a buffer under the wrong type tag.
    fn tensor_element_data_type() -> ElementType {
        <Self as TensorElement>::ELEMENT_TYPE
    }

    fn try_utf8_bytes(&self) -> Option<&[u8]> {
        None
    }
}

// SAFETY: the argument is `F16`'s, clause for clause, against the bfloat16 half
// of the same headers -- `BFloat16Impl`'s only data member is one `uint16_t val`
// (onnxruntime_float16.h:372), `sizeof(BFloat16_t) == sizeof(uint16_t)` is
// asserted at onnxruntime_cxx_api.h:550, `BFloat16_t::FromBits` is
// `constexpr`/`noexcept` and validation-free (onnxruntime_cxx_api.h:448), and
// the runtime's internal `onnxruntime::BFloat16` inherits the same CRTP base
// (include/onnxruntime/core/common/float16.h:88). `Bf16` is
// `#[repr(transparent)]` over `u16` with a private field and no niche, so every
// one of the 65 536 patterns the runtime can place in a BFLOAT16 buffer is a
// valid `Bf16`. Alignment is inferred rather than cited here too, and mitigated
// the same way (src/value.rs:571-576).
//
// The same division of evidence applies: `float16_tests::bf16_is_two_bytes_with_alignment_two`
// pins the size and alignment clauses, while the no-niche clause is structural
// and untestable at run time -- this comment is its evidence.
// `float16_tests::every_bf16_bit_pattern_round_trips` corroborates it by showing
// every pattern is representable and reachable through the only constructor; it
// does not, and could not, detect a niche.
unsafe impl TensorElement for Bf16 {
    const ELEMENT_TYPE: ElementType = ElementType::Bfloat16;
}

impl TypeToTensorElementDataType for Bf16 {
    /// See [`F16`]'s impl: one source of truth, so the two traits cannot drift.
    fn tensor_element_data_type() -> ElementType {
        <Self as TensorElement>::ELEMENT_TYPE
    }

    fn try_utf8_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// Adapter for common Rust string types to Onnx strings.
///
/// It should be easy to use both `String` and `&str` as [ElementType::String] data, but
/// we can't define an automatic implementation for anything that implements `AsRef<str>` as it
/// would conflict with the implementations of [TypeToTensorElementDataType] for primitive numeric
/// types (which might implement `AsRef<str>` at some point in the future).
pub trait Utf8Data {
    /// Returns the utf8 contents.
    fn utf8_bytes(&self) -> &[u8];
}

impl Utf8Data for String {
    fn utf8_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl<'a> Utf8Data for &'a str {
    fn utf8_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl<T: Utf8Data> TypeToTensorElementDataType for T {
    fn tensor_element_data_type() -> ElementType {
        ElementType::String
    }

    fn try_utf8_bytes(&self) -> Option<&[u8]> {
        Some(self.utf8_bytes())
    }
}

/// Allocator type
#[derive(Debug, Clone)]
#[repr(i32)]
pub enum AllocatorType {
    // Invalid = sys::OrtAllocatorType::Invalid as i32,
    /// Device allocator
    Device = sys::OrtAllocatorType::OrtDeviceAllocator.0,
    /// Arena allocator
    Arena = sys::OrtAllocatorType::OrtArenaAllocator.0,
}

impl From<AllocatorType> for sys::OrtAllocatorType {
    fn from(val: AllocatorType) -> Self {
        use AllocatorType::*;
        match val {
            // Invalid => sys::OrtAllocatorType::Invalid,
            Device => sys::OrtAllocatorType::OrtDeviceAllocator,
            Arena => sys::OrtAllocatorType::OrtArenaAllocator,
        }
    }
}

/// Memory type
///
/// Only support ONNX's default type for now.
#[derive(Debug, Clone)]
#[repr(i32)]
pub enum MemType {
    // FIXME: C API's `OrtMemType_OrtMemTypeCPU` defines it equal to `OrtMemType_OrtMemTypeCPUOutput`. How to handle this??
    // CPUInput = sys::OrtMemType::OrtMemTypeCPUInput as i32,
    // CPUOutput = sys::OrtMemType::OrtMemTypeCPUOutput as i32,
    // CPU = sys::OrtMemType::OrtMemTypeCPU as i32,
    /// Default memory type
    Default = sys::OrtMemType::OrtMemTypeDefault.0,
}

impl From<MemType> for sys::OrtMemType {
    fn from(val: MemType) -> Self {
        use MemType::*;
        match val {
            // CPUInput => sys::OrtMemType::OrtMemTypeCPUInput,
            // CPUOutput => sys::OrtMemType::OrtMemTypeCPUOutput,
            // CPU => sys::OrtMemType::OrtMemTypeCPU,
            Default => sys::OrtMemType::OrtMemTypeDefault,
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_char_p_to_string() {
        let s = std::ffi::CString::new("foo").unwrap();
        let ptr = s.as_c_str().as_ptr();
        // SAFETY: `ptr` borrows `s`, a `CString` that is alive for the whole
        // statement, so it is non-null and NUL-terminated by construction and
        // nothing writes through it here.
        assert_eq!("foo", unsafe { char_p_to_string(ptr) }.unwrap());
    }
}

#[cfg(test)]
mod element_type_tests {
    use super::*;

    /// Every element type ORT 1.28 defines, paired with the raw discriminant the
    /// C header assigns it. Transcribed from
    /// `third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_c_api.h`
    /// and cross-checked against `onnxruntime-sys`'s generated constants by
    /// [`the_table_matches_the_sys_constants`].
    const ALL: &[(i32, ElementType)] = &[
        (0, ElementType::Undefined),
        (1, ElementType::Float),
        (2, ElementType::Uint8),
        (3, ElementType::Int8),
        (4, ElementType::Uint16),
        (5, ElementType::Int16),
        (6, ElementType::Int32),
        (7, ElementType::Int64),
        (8, ElementType::String),
        (9, ElementType::Bool),
        (10, ElementType::Float16),
        (11, ElementType::Double),
        (12, ElementType::Uint32),
        (13, ElementType::Uint64),
        (14, ElementType::Complex64),
        (15, ElementType::Complex128),
        (16, ElementType::Bfloat16),
        (17, ElementType::Float8E4M3FN),
        (18, ElementType::Float8E4M3FNUZ),
        (19, ElementType::Float8E5M2),
        (20, ElementType::Float8E5M2FNUZ),
        (21, ElementType::Uint4),
        (22, ElementType::Int4),
        (23, ElementType::Float4E2M1),
        (24, ElementType::Uint2),
        (25, ElementType::Int2),
        (26, ElementType::Float8E8M0),
    ];

    /// The 16 raw discriminants a 1.28 runtime can report that the pre-fix
    /// `TensorElementDataType` had **no variant for**. Feeding any of them to
    /// the old `transmute` at `session.rs` produced an invalid discriminant.
    const PREVIOUSLY_UNMAPPED: &[i32] = &[
        9, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
        // ...plus `Undefined` (0), which the old enum also had no variant for;
        // it was only kept out of the `transmute` by an explicit guard.
        0,
    ];

    #[test]
    fn the_table_matches_the_sys_constants() {
        // Anchors the hand-written table above to the generated bindings, so a
        // regenerated `onnxruntime-sys` that renumbers anything fails here
        // rather than silently invalidating every other test in this module.
        use sys::ONNXTensorElementDataType as S;
        let sys_constants = [
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
                ElementType::Undefined,
            ),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ElementType::Float),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, ElementType::Uint8),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, ElementType::Int8),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, ElementType::Uint16),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, ElementType::Int16),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, ElementType::Int32),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ElementType::Int64),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING, ElementType::String),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, ElementType::Bool),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                ElementType::Float16,
            ),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, ElementType::Double),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, ElementType::Uint32),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, ElementType::Uint64),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64,
                ElementType::Complex64,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128,
                ElementType::Complex128,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
                ElementType::Bfloat16,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN,
                ElementType::Float8E4M3FN,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ,
                ElementType::Float8E4M3FNUZ,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2,
                ElementType::Float8E5M2,
            ),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ,
                ElementType::Float8E5M2FNUZ,
            ),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4, ElementType::Uint4),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4, ElementType::Int4),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1,
                ElementType::Float4E2M1,
            ),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2, ElementType::Uint2),
            (S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2, ElementType::Int2),
            (
                S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0,
                ElementType::Float8E8M0,
            ),
        ];
        assert_eq!(
            sys_constants.len(),
            ALL.len(),
            "ORT 1.28 defines 27 element types; the table must cover all of them"
        );
        for (i, (sys_const, expected)) in sys_constants.iter().enumerate() {
            assert_eq!(
                (sys_const.0, *expected),
                ALL[i],
                "sys constant #{i} disagrees with the table"
            );
        }
    }

    #[test]
    fn every_known_raw_value_maps_to_its_own_variant() {
        for &(raw, expected) in ALL {
            assert_eq!(
                ElementType::from(sys::ONNXTensorElementDataType(raw)),
                expected,
                "raw {raw} must map to {expected:?}"
            );
        }
    }

    #[test]
    fn known_variants_are_all_distinct() {
        for (i, &(_, a)) in ALL.iter().enumerate() {
            for &(_, b) in &ALL[i + 1..] {
                assert_ne!(a, b, "two raw values collapsed onto the same variant");
            }
        }
    }

    /// Each of these was an INVALID DISCRIMINANT under the old `transmute`-based
    /// conversion, because the pre-fix enum had no variant carrying that value.
    #[test]
    fn values_the_old_enum_could_not_represent_now_map_to_real_variants() {
        for &raw in PREVIOUSLY_UNMAPPED {
            let ty = ElementType::from(sys::ONNXTensorElementDataType(raw));
            let expected = match ALL.iter().find(|(r, _)| *r == raw).map(|(_, t)| *t) {
                Some(t) => t,
                // Not `unwrap_or_else(|| panic!("... {raw} ..."))`: on this
                // crate's edition a single-literal `panic!` is passed through
                // verbatim rather than formatted, so the message would print
                // the braces instead of the value.
                None => panic!("raw {} is not in the known table", raw),
            };
            assert_eq!(ty, expected, "raw {raw} must map to {expected:?}");
            assert_ne!(
                ty,
                ElementType::Unknown(raw),
                "raw {raw} is defined by ORT 1.28 and must not fall through to Unknown"
            );
        }
    }

    /// A value ORT has not defined yet must be representable, not UB.
    #[test]
    fn a_future_element_type_is_representable() {
        assert_eq!(
            ElementType::from(sys::ONNXTensorElementDataType(9_999)),
            ElementType::Unknown(9_999)
        );
    }

    /// `GetTensorElementType` writes a C `int`; nothing in the C API constrains
    /// it to the non-negative range, so the conversion must be total over `i32`.
    #[test]
    fn out_of_range_and_negative_values_are_representable() {
        for raw in [-1_i32, 27, 100, i32::MIN, i32::MAX] {
            assert_eq!(
                ElementType::from(sys::ONNXTensorElementDataType(raw)),
                ElementType::Unknown(raw),
                "raw {raw} must be carried as Unknown"
            );
        }
    }

    #[test]
    fn conversion_round_trips_through_the_sys_newtype() {
        for &(raw, _) in ALL {
            let there = ElementType::from(sys::ONNXTensorElementDataType(raw));
            let back: sys::ONNXTensorElementDataType = there.into();
            assert_eq!(back.0, raw, "round trip lost the discriminant for {raw}");
        }
        for raw in [-1_i32, 27, 9_999, i32::MIN, i32::MAX] {
            let there = ElementType::from(sys::ONNXTensorElementDataType(raw));
            let back: sys::ONNXTensorElementDataType = there.into();
            assert_eq!(back.0, raw, "round trip lost the raw value {raw}");
        }
    }

    #[test]
    fn tensor_element_consts_match_the_sys_constants() {
        use sys::ONNXTensorElementDataType as S;
        assert_eq!(
            <f32 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        );
        assert_eq!(
            <f64 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)
        );
        assert_eq!(
            <i8 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8)
        );
        assert_eq!(
            <i16 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16)
        );
        assert_eq!(
            <i32 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
        );
        assert_eq!(
            <i64 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        );
        assert_eq!(
            <u8 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8)
        );
        assert_eq!(
            <u16 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16)
        );
        assert_eq!(
            <u32 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32)
        );
        assert_eq!(
            <u64 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64)
        );
    }

    /// The two traits must not drift: whatever `TensorElement` states as the
    /// element type is what the runtime is told when a tensor is created.
    #[test]
    fn the_two_traits_agree_for_every_primitive() {
        fn check<T: TensorElement + TypeToTensorElementDataType>() {
            assert_eq!(T::ELEMENT_TYPE, T::tensor_element_data_type());
        }
        check::<f32>();
        check::<f64>();
        check::<i8>();
        check::<i16>();
        check::<i32>();
        check::<i64>();
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
    }

    #[test]
    fn rust_strings_still_map_to_the_string_element_type() {
        assert_eq!(
            <String as TypeToTensorElementDataType>::tensor_element_data_type(),
            ElementType::String
        );
        assert_eq!(
            <&str as TypeToTensorElementDataType>::tensor_element_data_type(),
            ElementType::String
        );
    }
}

/// Layout and contract tests for the two 16-bit storage newtypes.
///
/// These are the evidence behind a hand-written `unsafe impl`, so they check the
/// three clauses of [`TensorElement`]'s `# Safety` section one at a time rather
/// than checking "it works".
#[cfg(test)]
mod float16_tests {
    use super::*;
    use core::mem::{align_of, size_of};

    // -- Clause 1 and 2: same size, same alignment ---------------------------

    /// ORT's `Float16_t` is a struct holding one `uint16_t`
    /// (`onnxruntime_float16.h:83`), and the header asserts its size equals
    /// `sizeof(uint16_t)` (`onnxruntime_cxx_api.h:407`). `F16` must be that.
    #[test]
    fn f16_is_two_bytes_with_alignment_two() {
        assert_eq!(size_of::<F16>(), 2);
        assert_eq!(align_of::<F16>(), 2);
    }

    /// `BFloat16_t` likewise: one `uint16_t` (`onnxruntime_float16.h:372`),
    /// size-asserted at `onnxruntime_cxx_api.h:550`.
    #[test]
    fn bf16_is_two_bytes_with_alignment_two() {
        assert_eq!(size_of::<Bf16>(), 2);
        assert_eq!(align_of::<Bf16>(), 2);
    }

    /// `#[repr(transparent)]` is what makes the two previous tests true, and it
    /// promises the layout is `u16`'s -- not merely that it happens to be 2/2 on
    /// this target. Stated as an equality so a target where `u16` were not
    /// 2-byte-aligned would fail here rather than silently disagree with the
    /// hard-coded numbers above.
    #[test]
    fn the_newtypes_have_exactly_u16s_layout() {
        assert_eq!(size_of::<F16>(), size_of::<u16>());
        assert_eq!(align_of::<F16>(), align_of::<u16>());
        assert_eq!(size_of::<Bf16>(), size_of::<u16>());
        assert_eq!(align_of::<Bf16>(), align_of::<u16>());
    }

    // -- Clause 3: every bit pattern valid -----------------------------------

    /// Every one of the 65 536 patterns is **representable** as an `F16` and
    /// **reachable** through the only constructor there is.
    ///
    /// # What this does prove
    ///
    /// The `unsafe` [`TensorElement`] contract requires every bit pattern the
    /// runtime can place in a FLOAT16 buffer to be a valid `F16`. This walks the
    /// producible set from the other end: ORT's `Float16Impl` is a bare
    /// `uint16_t val` (`onnxruntime_float16.h:83`) and `Float16_t::FromBits` is
    /// `constexpr`, `noexcept` and does no validation whatsoever
    /// (`onnxruntime_cxx_api.h:307`), so all 65 536 patterns are producible --
    /// including every NaN payload and every bit soup a model file can carry --
    /// and this loop constructs each of them through
    /// [`F16::from_bits`], the crate's only door in, and gets it back unchanged.
    /// That corroborates the ORT-side half of the argument: the set the runtime
    /// can produce and the set this type accepts are the same set, and no
    /// pattern is silently normalised on the way through.
    ///
    /// All 65 536, not a sample. A sampled version would be evidence for a
    /// weaker claim than the one being made.
    ///
    /// # What it does NOT prove, and cannot
    ///
    /// **It is not the clause that carries the soundness argument, and it is
    /// close to a tautology.** `from_bits(b).to_bits() == b` cannot fail for
    /// *any* `#[repr(transparent)]` newtype over `u16` with a total safe
    /// constructor -- including a wrong one. **No runtime test can detect a
    /// niche.** `struct Bad(NonZeroU16)` is also size 2 and alignment 2, and a
    /// loop like this one over `Bad` would be impossible to write only because
    /// `Bad`'s constructor is partial; a wrapper with a niche *and* a total
    /// constructor would pass a test of this shape while being unsound to
    /// transmute bytes into.
    ///
    /// The no-niche property is **structural**: `F16` wraps a `u16` in a private
    /// field, adds no invariant, and `u16` has no niche, so `F16` has none. That
    /// is a fact about the type's definition, checkable by reading it and by
    /// nothing at run time. The evidence for the third clause of the `# Safety`
    /// contract is therefore the SAFETY comment on the `unsafe impl` itself, not
    /// this test. `tests/ui/f16_niche_wrapper.rs` says the same thing from the
    /// other side: it shows the *safe* route to the mistake is closed, and says
    /// in as many words that it does not prove the compiler rejects the niche.
    #[test]
    fn every_f16_bit_pattern_round_trips() {
        for bits in 0u16..=u16::MAX {
            assert_eq!(
                F16::from_bits(bits).to_bits(),
                bits,
                "F16 lost bit pattern {bits:#06x}"
            );
        }
    }

    /// Same argument for bfloat16: `BFloat16Impl` is a bare `uint16_t val`
    /// (`onnxruntime_float16.h:372`) and `BFloat16_t::FromBits` is total
    /// (`onnxruntime_cxx_api.h:448`).
    #[test]
    fn every_bf16_bit_pattern_round_trips() {
        for bits in 0u16..=u16::MAX {
            assert_eq!(
                Bf16::from_bits(bits).to_bits(),
                bits,
                "Bf16 lost bit pattern {bits:#06x}"
            );
        }
    }

    /// `from_bits` is the *only* constructor, so no bit pattern is reachable
    /// through some other door that skips the round trip above. `Default` is the
    /// one other way to get an `F16`, and it must be an ordinary pattern
    /// (`+0.0`), not a sentinel.
    #[test]
    fn the_default_is_positive_zero() {
        assert_eq!(F16::default().to_bits(), 0);
        assert_eq!(Bf16::default().to_bits(), 0);
    }

    // -- The element-type claims themselves ----------------------------------

    #[test]
    fn the_newtypes_name_the_element_types_the_sys_constants_name() {
        use sys::ONNXTensorElementDataType as S;
        assert_eq!(
            <F16 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        );
        assert_eq!(
            <Bf16 as TensorElement>::ELEMENT_TYPE,
            ElementType::from(S::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)
        );
    }

    /// The two traits must not drift for a hand-written pair either -- that is
    /// the exact drift the `impl_tensor_element!` macro exists to prevent for the
    /// ten primitives, and these two do not go through it.
    #[test]
    fn the_two_traits_agree_for_the_newtypes() {
        assert_eq!(
            <F16 as TensorElement>::ELEMENT_TYPE,
            <F16 as TypeToTensorElementDataType>::tensor_element_data_type()
        );
        assert_eq!(
            <Bf16 as TensorElement>::ELEMENT_TYPE,
            <Bf16 as TypeToTensorElementDataType>::tensor_element_data_type()
        );
    }

    /// `F16`, `Bf16` and `u16` are all two bytes wide, so nothing about *size*
    /// keeps them apart. What keeps them apart is `ELEMENT_TYPE`, which is what
    /// `try_view`'s gate compares -- so it must differ for all three.
    #[test]
    fn the_three_two_byte_types_are_distinguishable_by_element_type() {
        let f16 = <F16 as TensorElement>::ELEMENT_TYPE;
        let bf16 = <Bf16 as TensorElement>::ELEMENT_TYPE;
        let u16_ = <u16 as TensorElement>::ELEMENT_TYPE;
        assert_ne!(f16, bf16);
        assert_ne!(f16, u16_);
        assert_ne!(bf16, u16_);
    }

    /// Equality is over the bits, not over IEEE semantics: two NaNs with the
    /// same payload compare equal (IEEE says no) and `+0.0`/`-0.0` compare
    /// unequal (IEEE says yes). Pinned because `Eq` on a float-shaped type is
    /// exactly the sort of thing a reader assumes rather than checks.
    #[test]
    fn equality_is_bitwise_not_ieee() {
        assert_eq!(F16::from_bits(0x7E00), F16::from_bits(0x7E00));
        assert_ne!(F16::from_bits(0x0000), F16::from_bits(0x8000));
        assert_eq!(Bf16::from_bits(0x7FC1), Bf16::from_bits(0x7FC1));
        assert_ne!(Bf16::from_bits(0x0000), Bf16::from_bits(0x8000));
    }

    // -- Conversion: the exhaustive, self-checking property ------------------

    /// **The strongest evidence in this module**, and the reason it is stated as
    /// a round trip rather than as a table of expected values.
    ///
    /// A hand-written `f32`/binary16 conversion and a hand-written test of it can
    /// agree with each other and both be wrong -- the author's misreading of the
    /// format lands in both. This assertion is not one the author chose: widening
    /// binary16 to binary32 is *exact* (wider exponent, more mantissa bits, so
    /// nothing rounds and nothing overflows), therefore narrowing back must
    /// return the original bits for **every one of the 65 536 patterns**, and any
    /// error in either direction that is not exactly cancelled by an equal and
    /// opposite error in the other shows up here.
    ///
    /// That includes the classes a sampled test would skip: both zeros, all 1 022
    /// subnormals, both infinities, and all 2 046 NaNs -- signalling ones
    /// included, which is why [`F16::from_f32_round_ties_to_even`] forces the
    /// quiet bit only when the payload would otherwise vanish entirely.
    #[test]
    fn every_f16_pattern_survives_the_f32_round_trip() {
        for bits in 0u16..=u16::MAX {
            let original = F16::from_bits(bits);
            let widened = f32::from(original);
            let narrowed = F16::from_f32_round_ties_to_even(widened);
            assert_eq!(
                narrowed.to_bits(),
                bits,
                "F16 {bits:#06x} -> f32 {:#010x} -> F16 {:#06x}",
                widened.to_bits(),
                narrowed.to_bits()
            );
        }
    }

    /// The same property for bfloat16, where it is nearly a tautology -- bfloat16
    /// *is* the top sixteen bits of an `f32` -- but stated anyway, because
    /// "nearly" is doing real work: the NaN branch of
    /// [`Bf16::from_f32_round_ties_to_even`] skips the rounding arithmetic
    /// entirely, and the rounding arithmetic itself must be a no-op when the
    /// bottom sixteen bits are all zero. Both are only true if written that way.
    #[test]
    fn every_bf16_pattern_survives_the_f32_round_trip() {
        for bits in 0u16..=u16::MAX {
            let original = Bf16::from_bits(bits);
            let widened = f32::from(original);
            let narrowed = Bf16::from_f32_round_ties_to_even(widened);
            assert_eq!(
                narrowed.to_bits(),
                bits,
                "Bf16 {bits:#06x} -> f32 {:#010x} -> Bf16 {:#06x}",
                widened.to_bits(),
                narrowed.to_bits()
            );
        }
    }

    /// `to_f32` and `From` must be the same function, or a caller reading through
    /// one and testing through the other proves nothing. Checked exhaustively
    /// because it is free to do so.
    #[test]
    fn the_inherent_widening_and_the_from_impl_agree() {
        for bits in 0u16..=u16::MAX {
            assert_eq!(
                F16::from_bits(bits).to_f32().to_bits(),
                f32::from(F16::from_bits(bits)).to_bits()
            );
            assert_eq!(
                Bf16::from_bits(bits).to_f32().to_bits(),
                f32::from(Bf16::from_bits(bits)).to_bits()
            );
        }
    }

    // -- Conversion: the classes the round trip cannot pin down --------------
    //
    // The round trip above proves the two directions are inverse. It does NOT
    // prove either one produces the right *number* -- a pair of conversions that
    // both scaled by two would round-trip perfectly. These check the values
    // against binary16 read straight off the format definition.

    /// Widening, against values derivable from the format by hand: the exponent
    /// bias is 15, the mantissa is ten bits with an implicit leading 1, and the
    /// subnormal step is `2^-24`.
    #[test]
    fn f16_widens_to_the_values_the_format_defines() {
        // Sign and zero.
        assert_eq!(f32::from(F16::from_bits(0x0000)), 0.0);
        assert!(f32::from(F16::from_bits(0x0000)).is_sign_positive());
        assert_eq!(f32::from(F16::from_bits(0x8000)), 0.0);
        assert!(
            f32::from(F16::from_bits(0x8000)).is_sign_negative(),
            "-0.0 must widen to -0.0, not +0.0"
        );

        // Normals. 0x3C00 is exponent 15 (unbiased 0), mantissa 0 -> 1.0.
        assert_eq!(f32::from(F16::from_bits(0x3C00)), 1.0);
        assert_eq!(f32::from(F16::from_bits(0xBC00)), -1.0);
        assert_eq!(f32::from(F16::from_bits(0x4000)), 2.0);
        assert_eq!(f32::from(F16::from_bits(0x3800)), 0.5);
        // One ulp above 1.0: mantissa 1 of 1024.
        assert_eq!(f32::from(F16::from_bits(0x3C01)), 1.0 + 1.0 / 1024.0);
        // The largest finite binary16: exponent 30 (unbiased 15), mantissa all
        // ones -> (2 - 2^-10) * 2^15 == 65504.
        assert_eq!(f32::from(F16::from_bits(0x7BFF)), 65504.0);
        // The smallest normal: exponent 1 (unbiased -14), mantissa 0.
        assert_eq!(f32::from(F16::from_bits(0x0400)), 2.0_f32.powi(-14));

        // Subnormals, which are `mantissa * 2^-24` and become NORMAL f32s.
        assert_eq!(f32::from(F16::from_bits(0x0001)), 2.0_f32.powi(-24));
        assert_eq!(f32::from(F16::from_bits(0x0002)), 2.0_f32.powi(-23));
        assert_eq!(
            f32::from(F16::from_bits(0x03FF)),
            1023.0 * 2.0_f32.powi(-24)
        );
        assert!(
            f32::from(F16::from_bits(0x0001)).is_normal(),
            "a binary16 subnormal is a NORMAL binary32"
        );
        assert!(f32::from(F16::from_bits(0x8001)).is_sign_negative());

        // Infinities.
        assert_eq!(f32::from(F16::from_bits(0x7C00)), f32::INFINITY);
        assert_eq!(f32::from(F16::from_bits(0xFC00)), f32::NEG_INFINITY);
    }

    /// NaN payloads widen intact -- the ten mantissa bits move to the top ten of
    /// twenty-three, which puts binary16's quiet bit (`0x0200`) on binary32's
    /// (`0x0040_0000`). So quiet stays quiet and signalling stays signalling.
    #[test]
    fn f16_nan_payloads_widen_intact() {
        // Canonical quiet NaN.
        let quiet = f32::from(F16::from_bits(0x7E00));
        assert!(quiet.is_nan());
        assert_eq!(quiet.to_bits(), 0x7FC0_0000);

        // Signalling NaN: quiet bit clear, payload 1.
        let signalling = f32::from(F16::from_bits(0x7C01));
        assert!(signalling.is_nan());
        assert_eq!(signalling.to_bits(), 0x7F80_2000);
        assert_eq!(
            signalling.to_bits() & 0x0040_0000,
            0,
            "a signalling binary16 NaN must not widen into a quiet binary32 NaN"
        );

        // A payload that uses the whole field, negative sign.
        let loud = f32::from(F16::from_bits(0xFFFF));
        assert!(loud.is_nan());
        assert!(loud.is_sign_negative());
        assert_eq!(loud.to_bits(), 0xFFFF_E000);
    }

    /// Narrowing, at the boundaries. Every expected value below is derived from
    /// the format, not observed from the implementation:
    /// binary16's largest finite is `65504`, its smallest normal is `2^-14`, its
    /// smallest subnormal is `2^-24`, and ties go to the even mantissa.
    #[test]
    fn f16_narrowing_rounds_ties_to_even() {
        let n = F16::from_f32_round_ties_to_even;

        // Exactly representable values are unchanged.
        assert_eq!(n(1.0).to_bits(), 0x3C00);
        assert_eq!(n(-1.0).to_bits(), 0xBC00);
        assert_eq!(n(0.0).to_bits(), 0x0000);
        assert_eq!(n(-0.0).to_bits(), 0x8000);
        assert_eq!(n(65504.0).to_bits(), 0x7BFF);

        // Above 2048 the binary16 step is 2, so 2049 and 2051 are exact ties.
        // 2048 has an even mantissa (0) and 2052 has an even mantissa (2), so
        // the two ties round in OPPOSITE directions -- which is the whole point
        // of ties-to-even and is what a round-half-up implementation gets wrong.
        assert_eq!(n(2048.0).to_bits(), 0x6800);
        assert_eq!(n(2050.0).to_bits(), 0x6801);
        assert_eq!(n(2052.0).to_bits(), 0x6802);
        assert_eq!(n(2049.0).to_bits(), 0x6800, "tie DOWN to the even mantissa");
        assert_eq!(n(2051.0).to_bits(), 0x6802, "tie UP to the even mantissa");
        // Not a tie: strictly nearer 2050.
        assert_eq!(n(2049.5).to_bits(), 0x6801);
    }

    /// Overflow and underflow, which are where a narrowing conversion stops
    /// being "a bit less precise" and starts destroying the value outright.
    #[test]
    fn f16_narrowing_overflows_and_underflows_as_the_format_requires() {
        let n = F16::from_f32_round_ties_to_even;

        // 65520 is the exact midpoint between the largest finite binary16
        // (65504) and the next step up (65536, unrepresentable). Ties-to-even
        // sends it up -- to infinity, whose mantissa field is even.
        assert_eq!(n(65519.0).to_bits(), 0x7BFF);
        assert_eq!(
            n(65520.0).to_bits(),
            0x7C00,
            "the tie rounds up to infinity"
        );
        assert_eq!(n(65536.0).to_bits(), 0x7C00);
        assert_eq!(n(1e30).to_bits(), 0x7C00);
        assert_eq!(n(-1e30).to_bits(), 0xFC00, "overflow keeps its sign");
        assert_eq!(n(f32::INFINITY).to_bits(), 0x7C00);
        assert_eq!(n(f32::NEG_INFINITY).to_bits(), 0xFC00);

        // The subnormal floor. 2^-24 is the smallest subnormal; 2^-25 is the
        // exact midpoint between it and zero, and zero is the even one.
        assert_eq!(n(2.0_f32.powi(-14)).to_bits(), 0x0400, "smallest normal");
        assert_eq!(n(2.0_f32.powi(-24)).to_bits(), 0x0001, "smallest subnormal");
        assert_eq!(
            n(2.0_f32.powi(-25)).to_bits(),
            0x0000,
            "the tie rounds to 0"
        );
        assert_eq!(
            n(1.5 * 2.0_f32.powi(-25)).to_bits(),
            0x0001,
            "above the midpoint, so it rounds up to the subnormal"
        );
        assert_eq!(n(2.0_f32.powi(-30)).to_bits(), 0x0000);
        assert_eq!(
            n(-2.0_f32.powi(-30)).to_bits(),
            0x8000,
            "underflow keeps its sign: -tiny is -0.0, not +0.0"
        );
        // An f32 subnormal is far below binary16's floor.
        assert_eq!(n(f32::from_bits(1)).to_bits(), 0x0000);
    }

    /// A NaN must never narrow into an infinity, which is the one way this
    /// conversion could turn a "no answer" into a plausible-looking answer.
    #[test]
    fn f16_narrowing_never_turns_a_nan_into_an_infinity() {
        let n = F16::from_f32_round_ties_to_even;

        // Canonical quiet NaN keeps its quiet bit.
        assert_eq!(n(f32::NAN).to_bits() & 0x7C00, 0x7C00);
        assert_ne!(
            n(f32::NAN).to_bits() & 0x03FF,
            0,
            "still a NaN, not infinity"
        );
        assert_eq!(n(f32::from_bits(0x7FC0_0000)).to_bits(), 0x7E00);

        // The dangerous case: the entire payload lives in the thirteen bits
        // being dropped, so the surviving mantissa is zero. The quiet bit is
        // forced rather than letting the result read as infinity.
        let payload_lost = f32::from_bits(0x7F80_0001);
        assert!(payload_lost.is_nan());
        assert_eq!(n(payload_lost).to_bits(), 0x7E00);
        assert_ne!(n(payload_lost).to_bits(), 0x7C00);

        // A payload with bits to spare is NOT force-quieted: signalling in,
        // signalling out. (This is a deliberate difference from the `half`
        // crate, which quiets unconditionally -- see the differential test.)
        let signalling = f32::from_bits(0x7F90_0000);
        assert!(signalling.is_nan());
        assert_eq!(n(signalling).to_bits(), 0x7C80);
        assert_eq!(n(signalling).to_bits() & 0x0200, 0);

        // Sign is carried.
        assert_eq!(n(f32::from_bits(0xFFC0_0000)).to_bits(), 0xFE00);
    }

    /// bfloat16 is the top sixteen bits of an `f32`, so the widening assertions
    /// are all "the low sixteen bits are zero and the rest is unchanged". Stated
    /// explicitly rather than left implicit in a shift.
    #[test]
    fn bf16_widens_by_taking_the_top_sixteen_bits_of_an_f32() {
        assert_eq!(f32::from(Bf16::from_bits(0x3F80)), 1.0);
        assert_eq!(f32::from(Bf16::from_bits(0xBF80)), -1.0);
        assert_eq!(f32::from(Bf16::from_bits(0x4000)), 2.0);
        assert_eq!(f32::from(Bf16::from_bits(0x0000)), 0.0);
        assert!(f32::from(Bf16::from_bits(0x8000)).is_sign_negative());
        assert_eq!(f32::from(Bf16::from_bits(0x7F80)), f32::INFINITY);
        assert_eq!(f32::from(Bf16::from_bits(0xFF80)), f32::NEG_INFINITY);
        assert!(f32::from(Bf16::from_bits(0x7FC0)).is_nan());

        // The defining property, checked over every pattern: the result is the
        // pattern in the high half and nothing in the low half.
        for bits in 0u16..=u16::MAX {
            assert_eq!(
                f32::from(Bf16::from_bits(bits)).to_bits(),
                u32::from(bits) << 16
            );
        }

        // bfloat16 keeps f32's exponent range, so its subnormals are f32
        // subnormals -- unlike binary16's, which widen into normals.
        assert!(f32::from(Bf16::from_bits(0x0001)).is_subnormal());
    }

    /// bfloat16 narrowing: same ties-to-even rule, but the exponent survives, so
    /// the failure modes are precision loss rather than overflow.
    #[test]
    fn bf16_narrowing_rounds_ties_to_even() {
        let n = Bf16::from_f32_round_ties_to_even;

        assert_eq!(n(1.0).to_bits(), 0x3F80);
        assert_eq!(n(-1.0).to_bits(), 0xBF80);
        assert_eq!(n(0.0).to_bits(), 0x0000);
        assert_eq!(n(-0.0).to_bits(), 0x8000);
        assert_eq!(n(f32::INFINITY).to_bits(), 0x7F80);
        assert_eq!(n(f32::NEG_INFINITY).to_bits(), 0xFF80);

        // 0x3F80_8000 is the exact midpoint between bfloat16 0x3F80 and 0x3F81.
        // 0x3F80 has the even mantissa, so the tie goes DOWN.
        assert_eq!(n(f32::from_bits(0x3F80_8000)).to_bits(), 0x3F80);
        // 0x3F81_8000 is the midpoint between 0x3F81 (odd) and 0x3F82 (even),
        // so the same rule sends this one UP.
        assert_eq!(n(f32::from_bits(0x3F81_8000)).to_bits(), 0x3F82);
        // Just above a midpoint is not a tie at all.
        assert_eq!(n(f32::from_bits(0x3F80_8001)).to_bits(), 0x3F81);

        // f32::MAX is above the midpoint between the largest finite bfloat16 and
        // the next step, so it rounds up -- and the next step is infinity.
        assert_eq!(n(f32::MAX).to_bits(), 0x7F80);
        assert_eq!(n(f32::MIN).to_bits(), 0xFF80);

        // An f32 subnormal stays a bfloat16 subnormal when it has the bits for
        // it, and rounds to a signed zero when it does not.
        assert_eq!(n(f32::from_bits(0x0001_0000)).to_bits(), 0x0001);
        assert_eq!(n(f32::from_bits(0x8000_0001)).to_bits(), 0x8000);
    }

    /// The bfloat16 NaN rule, which is [`F16`]'s: keep the payload, and force the
    /// quiet bit only when keeping nothing would leave an infinity.
    #[test]
    fn bf16_narrowing_never_turns_a_nan_into_an_infinity() {
        let n = Bf16::from_f32_round_ties_to_even;

        assert_eq!(n(f32::from_bits(0x7FC0_0000)).to_bits(), 0x7FC0);
        assert!(n(f32::NAN).to_bits() & 0x007F != 0);

        // Payload entirely in the sixteen dropped bits: quiet bit forced.
        let payload_lost = f32::from_bits(0x7F80_0001);
        assert!(payload_lost.is_nan());
        assert_eq!(n(payload_lost).to_bits(), 0x7FC0);
        assert_ne!(n(payload_lost).to_bits(), 0x7F80);

        // Payload with bits to spare, quiet bit clear: stays signalling.
        let signalling = f32::from_bits(0x7F81_0000);
        assert!(signalling.is_nan());
        assert_eq!(n(signalling).to_bits(), 0x7F81);
        assert_eq!(n(signalling).to_bits() & 0x0040, 0);

        assert_eq!(n(f32::from_bits(0xFFC0_0000)).to_bits(), 0xFFC0);
    }

    // -- Conversion: differential test against an implementation this crate
    //    did not write -------------------------------------------------------
    //
    // `half` is a DEV-dependency only (see this crate's Cargo.toml). It is not
    // in the public API and the "local newtype, not `half::f16`" decision stands
    // -- what it is doing here is being the one thing a local newtype cannot be:
    // a second, independently written implementation of the same IEEE
    // conversions. The exhaustive round trip above proves the two directions are
    // inverse; the hand-written tables prove a handful of values; this proves the
    // whole mapping matches somebody else's reading of the standard.

    /// The f32 bit patterns worth checking on purpose, as opposed to by luck: the
    /// image of every binary16 value, every exact midpoint between neighbouring
    /// binary16 values (the ties, where a round-half-up implementation diverges
    /// from a round-half-even one), and the named boundaries.
    fn structured_f32_bits() -> Vec<u32> {
        let mut out = Vec::with_capacity(200_000);

        for bits in 0u16..=u16::MAX {
            let lower = F16::from_bits(bits).to_f32();
            out.push(lower.to_bits());
            if bits == u16::MAX {
                continue;
            }
            let upper = F16::from_bits(bits + 1).to_f32();
            if lower.is_finite() && upper.is_finite() {
                // Both operands carry at most 11 significant bits, so the sum
                // needs at most 12 and f32 has 24: the midpoint is exact.
                out.push(((lower + upper) * 0.5).to_bits());
            }
        }

        // The same for bfloat16's grid, which lives at a completely different
        // set of exponents.
        for bits in 0u16..=u16::MAX {
            let lower = Bf16::from_bits(bits).to_f32();
            out.push(lower.to_bits());
            if bits == u16::MAX {
                continue;
            }
            let upper = Bf16::from_bits(bits + 1).to_f32();
            if lower.is_finite() && upper.is_finite() {
                out.push(((lower + upper) * 0.5).to_bits());
            }
        }

        out.extend(
            [
                0.0f32,
                -0.0,
                1.0,
                -1.0,
                65504.0,
                65519.0,
                65520.0,
                65536.0,
                2049.0,
                2051.0,
                1e30,
                -1e30,
                f32::MAX,
                f32::MIN,
                f32::MIN_POSITIVE,
                f32::INFINITY,
                f32::NEG_INFINITY,
                2.0f32.powi(-14),
                2.0f32.powi(-24),
                2.0f32.powi(-25),
                2.0f32.powi(-26),
            ]
            .iter()
            .map(|v| v.to_bits()),
        );
        // f32 subnormals, which are far below binary16's floor and right at
        // bfloat16's.
        out.extend([1u32, 2, 0x0000_FFFF, 0x0001_0000, 0x0080_0000, 0x8000_0001]);
        out
    }

    /// A deterministic sweep of the whole `u32` space. An LCG over the raw bits
    /// -- not "a random float in 0..1" -- so the sample lands on every exponent
    /// and every mantissa pattern rather than clustering near 1.0, which is
    /// exactly where a narrowing conversion is least interesting.
    fn swept_f32_bits(count: u32) -> impl Iterator<Item = u32> {
        let mut state: u32 = 0x1234_5678;
        (0..count).map(move |_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        })
    }

    /// Every non-NaN pattern, both directions of the exponent range. NaNs are
    /// held out and checked separately by
    /// [`the_one_place_this_crate_deliberately_differs_from_half`], which
    /// documents why.
    #[test]
    fn f16_widening_agrees_with_half_for_every_non_nan_pattern() {
        let mut checked = 0u32;
        for bits in 0u16..=u16::MAX {
            let mine = F16::from_bits(bits).to_f32();
            let theirs = half::f16::from_bits(bits).to_f32();
            if mine.is_nan() {
                assert!(theirs.is_nan(), "F16 {bits:#06x} is a NaN in only one impl");
                continue;
            }
            checked += 1;
            assert_eq!(
                mine.to_bits(),
                theirs.to_bits(),
                "F16 {bits:#06x}: this crate widened to {:#010x}, half to {:#010x}",
                mine.to_bits(),
                theirs.to_bits()
            );
        }
        // 65 536 patterns less the 2 046 NaNs (2 x 1 023 payloads).
        assert_eq!(checked, 65_536 - 2_046);
    }

    #[test]
    fn bf16_widening_agrees_with_half_for_every_non_nan_pattern() {
        let mut checked = 0u32;
        for bits in 0u16..=u16::MAX {
            let mine = Bf16::from_bits(bits).to_f32();
            let theirs = half::bf16::from_bits(bits).to_f32();
            if mine.is_nan() {
                assert!(theirs.is_nan());
                continue;
            }
            checked += 1;
            assert_eq!(mine.to_bits(), theirs.to_bits(), "Bf16 {bits:#06x}");
        }
        // 65 536 less the 254 NaNs (2 x 127 payloads).
        assert_eq!(checked, 65_536 - 254);
    }

    /// The divergence the differential test found, pinned so it is a decision on
    /// the record rather than an accident nobody noticed.
    ///
    /// `half` **quiets a NaN whenever it converts one**, in both directions.
    /// This crate does not: it carries the mantissa across verbatim and forces
    /// the quiet bit only when the target field is too narrow to hold any of the
    /// payload, because an all-zero mantissa under an all-ones exponent is an
    /// infinity and a NaN must never become one.
    ///
    /// Both are defensible readings. IEEE 754-2019 §6.2.3 leaves NaN payload
    /// propagation to the implementation, and the §5.4.2 rule `half` follows --
    /// `convertFormat` on a signalling NaN returns a *quiet* NaN -- is stated
    /// together with signalling the invalid-operation exception. Rust models no
    /// floating-point exception flags at all, so that half of the rule cannot be
    /// performed; quieting without signalling discards information and delivers
    /// nothing in exchange.
    ///
    /// The reading this crate takes is the one its documentation already commits
    /// to for [`F16`]: it is a **storage** type whose bits come from model files,
    /// execution providers and custom ops, and it carries them verbatim. That is
    /// also what makes `F16 -> f32 -> F16` bit-exact for all 65 536 patterns
    /// rather than for 63 490 of them.
    #[test]
    fn the_one_place_this_crate_deliberately_differs_from_half() {
        // Widening a SIGNALLING binary16 NaN (quiet bit clear, payload 1).
        let mine = F16::from_bits(0x7C01).to_f32();
        let theirs = half::f16::from_bits(0x7C01).to_f32();
        assert!(mine.is_nan() && theirs.is_nan());
        assert_eq!(
            mine.to_bits(),
            0x7F80_2000,
            "payload kept, still signalling"
        );
        assert_eq!(theirs.to_bits(), 0x7FC0_2000, "half set the quiet bit");

        // Which is exactly why `half` cannot round-trip a signalling NaN and
        // this crate can.
        assert_eq!(
            F16::from_f32_round_ties_to_even(mine).to_bits(),
            0x7C01,
            "this crate round-trips the signalling NaN"
        );
        assert_eq!(
            half::f16::from_f32(theirs).to_bits(),
            0x7E01,
            "half's round trip quiets it"
        );

        // Same story for bfloat16.
        let mine = Bf16::from_bits(0x7F81).to_f32();
        let theirs = half::bf16::from_bits(0x7F81).to_f32();
        assert!(mine.is_nan() && theirs.is_nan());
        assert_eq!(mine.to_bits(), 0x7F81_0000);
        assert_eq!(theirs.to_bits(), 0x7FC1_0000);
        assert_eq!(Bf16::from_f32_round_ties_to_even(mine).to_bits(), 0x7F81);

        // And where the payload CANNOT survive, both agree -- a NaN never
        // becomes an infinity in either implementation.
        let payload_lost = f32::from_bits(0x7F80_0001);
        assert_eq!(
            F16::from_f32_round_ties_to_even(payload_lost).to_bits(),
            half::f16::from_f32(payload_lost).to_bits()
        );
    }

    /// Narrowing, over the structured set plus a million swept patterns.
    ///
    /// **NaN inputs are excluded from the bit comparison on purpose**, and the
    /// exclusion is checked rather than assumed: `half` quiets every narrowed NaN
    /// unconditionally, this crate quiets one only when the surviving payload
    /// would otherwise be empty (which is what makes the exhaustive
    /// `F16 -> f32 -> F16` round trip exact for signalling NaNs). IEEE 754 leaves
    /// NaN payload propagation to the implementation, so this is a difference,
    /// not a defect -- but both must still produce a NaN, and that is asserted.
    #[test]
    fn f16_narrowing_agrees_with_half_on_every_non_nan_pattern_tested() {
        let mut checked = 0u64;
        let mut nans = 0u64;
        for raw in structured_f32_bits()
            .into_iter()
            .chain(swept_f32_bits(1_000_000))
        {
            let value = f32::from_bits(raw);
            let mine = F16::from_f32_round_ties_to_even(value);
            let theirs = half::f16::from_f32(value);
            if value.is_nan() {
                nans += 1;
                assert!(
                    f32::from(mine).is_nan() && theirs.is_nan(),
                    "f32 {raw:#010x} is a NaN and must narrow to one"
                );
                continue;
            }
            checked += 1;
            assert_eq!(
                mine.to_bits(),
                theirs.to_bits(),
                "f32 {raw:#010x} ({value:e}): this crate gave {:#06x}, half gave {:#06x}",
                mine.to_bits(),
                theirs.to_bits()
            );
        }
        assert!(checked > 1_100_000, "sample was smaller than intended");
        assert!(
            nans > 0,
            "the sweep never produced a NaN, so the NaN branch of this test never ran"
        );
    }

    #[test]
    fn bf16_narrowing_agrees_with_half_on_every_non_nan_pattern_tested() {
        let mut checked = 0u64;
        let mut nans = 0u64;
        for raw in structured_f32_bits()
            .into_iter()
            .chain(swept_f32_bits(1_000_000))
        {
            let value = f32::from_bits(raw);
            let mine = Bf16::from_f32_round_ties_to_even(value);
            let theirs = half::bf16::from_f32(value);
            if value.is_nan() {
                nans += 1;
                assert!(f32::from(mine).is_nan() && theirs.is_nan());
                continue;
            }
            checked += 1;
            assert_eq!(
                mine.to_bits(),
                theirs.to_bits(),
                "f32 {raw:#010x} ({value:e}): this crate gave {:#06x}, half gave {:#06x}",
                mine.to_bits(),
                theirs.to_bits()
            );
        }
        assert!(checked > 1_100_000, "sample was smaller than intended");
        assert!(nans > 0, "the sweep never produced a NaN");
    }
}
