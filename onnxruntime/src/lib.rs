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

pub mod download;
pub mod environment;
pub mod error;
mod memory;
pub mod outputs;
pub mod session;
pub mod tensor;
pub mod value;

// Re-export
pub use error::{OrtApiError, OrtError, Result};
pub use outputs::Outputs;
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
/// [`Self::ELEMENT_TYPE`], because that is the assumption
/// [`OrtTensor`](tensor/ort_tensor/struct.OrtTensor.html) makes when it hands
/// the array's memory straight to the C API.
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
/// # This is storage, not arithmetic
///
/// There is deliberately no `From<f32>`, no `Add`, no `PartialOrd`: ONNX Runtime
/// does the maths, and a half-precision arithmetic implementation in this crate
/// would be a second, unverified numeric surface that nothing here needs. The
/// whole type is [`from_bits`](F16::from_bits) and [`to_bits`](F16::to_bits) --
/// the sixteen bits, carried verbatim in both directions.
///
/// Consequently `PartialEq` compares **bit patterns, not IEEE values**: two NaNs
/// with the same payload are equal (IEEE says they are not) and `+0.0` differs
/// from `-0.0` (IEEE says they are equal). That is the right comparison for a
/// storage type and the wrong one for a number; do not read it as the latter.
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
//    Pinned exhaustively by `float16_tests::every_f16_bit_pattern_round_trips`.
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
// the same way (src/value.rs:571-576). Pinned
// by `float16_tests::bf16_is_two_bytes_with_alignment_two` and
// `float16_tests::every_bf16_bit_pattern_round_trips`.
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

    /// The clause that carries the whole soundness argument.
    ///
    /// The `unsafe` [`TensorElement`] contract requires **every** bit pattern the
    /// runtime can place in a FLOAT16 buffer to be a valid `F16`. ORT's
    /// `Float16Impl` is a bare `uint16_t val` (`onnxruntime_float16.h:83`) and
    /// `Float16_t::FromBits` is `constexpr`, `noexcept` and does no validation
    /// whatsoever (`onnxruntime_cxx_api.h:307`) -- so all 65 536 patterns are
    /// producible, including every NaN payload and every trap-representation-free
    /// bit soup a model file can carry.
    ///
    /// All 65 536, not a sample: the contract says *every*, and a sampled test
    /// would be evidence for a weaker claim than the one the `unsafe impl` makes.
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
}
