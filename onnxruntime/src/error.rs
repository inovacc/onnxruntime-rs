//! Module containing error definitions.

use std::{io, path::PathBuf, ptr::NonNull};

use thiserror::Error;

use onnxruntime_sys as sys;

use crate::{ElementType, api, char_p_to_string};

/// Type alias for the `Result`
pub type Result<T> = std::result::Result<T, OrtError>;

/// Error type centralizing all possible errors
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum OrtError {
    /// The ONNX Runtime shared library could not be located, opened, or was
    /// older than the C API version this crate requires.
    ///
    /// Every entry point that reaches the C API can return this, because the
    /// library is resolved lazily on first use rather than at load time.
    #[error("failed to load the ONNX Runtime library: {0}")]
    Load(#[from] sys::LoadError),
    /// The C API can message to the caller using a C `char *` which needs to be converted
    /// to Rust's `String`. This operation can fail.
    #[error("Failed to construct String")]
    StringConversion(OrtApiError),
    // FIXME: Move these to another enum (they are C API calls errors)
    /// An error occurred when creating an ONNX environment
    #[error("Failed to create environment: {0}")]
    Environment(OrtApiError),
    /// Error occurred when creating an ONNX session options
    #[error("Failed to create session options: {0}")]
    SessionOptions(OrtApiError),
    /// Error occurred when creating an ONNX session
    #[error("Failed to create session: {0}")]
    Session(OrtApiError),
    /// Error occurred when creating an ONNX `OrtRunOptions`
    #[error("Failed to create run options: {0}")]
    CreateRunOptions(OrtApiError),
    /// Error occurred when reading or writing a per-run option -- the tag, or
    /// the terminate flag.
    #[error("Failed to configure run options: {0}")]
    RunOptions(OrtApiError),
    /// Error occurred when creating an ONNX allocator
    #[error("Failed to get allocator: {0}")]
    Allocator(OrtApiError),
    /// Error occurred when counting ONNX input or output count
    #[error("Failed to get input or output count: {0}")]
    InOutCount(OrtApiError),
    /// Error occurred when getting ONNX input name
    #[error("Failed to get input name: {0}")]
    InputName(OrtApiError),
    /// Error occurred when getting ONNX type information
    #[error("Failed to get type info: {0}")]
    GetTypeInfo(OrtApiError),
    /// Error occurred when casting ONNX type information to tensor information
    #[error("Failed to cast type info to tensor info: {0}")]
    CastTypeInfoToTensorInfo(OrtApiError),
    /// Error occurred when getting tensor elements type
    #[error("Failed to get tensor element type: {0}")]
    TensorElementType(OrtApiError),
    /// Error occurred when getting ONNX dimensions count
    #[error("Failed to get dimensions count: {0}")]
    GetDimensionsCount(OrtApiError),
    /// Error occurred when getting ONNX dimensions
    #[error("Failed to get dimensions: {0}")]
    GetDimensions(OrtApiError),
    /// Error occurred when creating CPU memory information
    ///
    /// The message used to read "Failed to get dimensions" -- a copy of
    /// [`OrtError::GetDimensions`](Self::GetDimensions) directly above, left
    /// behind when this variant was added next to it. A failed
    /// `CreateCpuMemoryInfo` therefore reported a shape problem, sending the next
    /// reader to look at a tensor's dimensions instead of at the memory
    /// description that actually failed. Same defect class as the
    /// `PointerShouldBeNull` inversion recorded in `docs/BUGS.md` BUG-003: only
    /// the string was ever wrong, on a branch nothing had entered.
    #[error("Failed to create CPU memory information: {0}")]
    CreateCpuMemoryInfo(OrtApiError),
    /// Error occurred when creating ONNX tensor
    #[error("Failed to create tensor: {0}")]
    CreateTensor(OrtApiError),
    /// Error occurred when creating ONNX tensor with specific data
    #[error("Failed to create tensor with data: {0}")]
    CreateTensorWithData(OrtApiError),
    /// Error occurred when filling a tensor with string data
    #[error("Failed to fill string tensor: {0}")]
    FillStringTensor(OrtApiError),
    /// Error occurred when asking how many bytes a string tensor's contents
    /// occupy in total.
    ///
    /// The first half of the read path [`Value::try_strings`](crate::Value::try_strings)
    /// takes: `GetStringTensorContent` writes every string into one caller-supplied
    /// buffer, and this is the only way to learn how big that buffer has to be.
    #[error("Failed to get string tensor data length: {0}")]
    GetStringTensorDataLength(OrtApiError),
    /// Error occurred when reading a string tensor's contents.
    #[error("Failed to get string tensor content: {0}")]
    GetStringTensorContent(OrtApiError),
    /// Error occurred when checking if ONNX tensor was properly initialized
    #[error("Failed to check if tensor: {0}")]
    IsTensor(OrtApiError),
    /// Error occurred when getting tensor type and shape
    #[error("Failed to get tensor type and shape: {0}")]
    GetTensorTypeAndShape(OrtApiError),
    /// Error occurred when ONNX inference operation was called
    #[error("Failed to run: {0}")]
    Run(OrtApiError),
    /// Error occurred when extracting data from an ONNX tensor into an C array to be used as an `ndarray::ArrayView`
    #[error("Failed to get tensor data: {0}")]
    GetTensorMutableData(OrtApiError),
    /// Error occurred when creating an `OrtIoBinding` for a session.
    #[error("Failed to create an IO binding: {0}")]
    CreateIoBinding(OrtApiError),
    /// Error occurred when binding a tensor to a named model input.
    #[error("Failed to bind the input {name:?}: {source}")]
    BindInput {
        /// The model input the tensor was being bound to.
        name: String,
        /// What the runtime reported.
        source: OrtApiError,
    },
    /// Error occurred when binding a tensor, or a device, to a named model
    /// output.
    #[error("Failed to bind the output {name:?}: {source}")]
    BindOutput {
        /// The model output the tensor or device was being bound to.
        name: String,
        /// What the runtime reported.
        source: OrtApiError,
    },
    /// Error occurred when running a model through an
    /// [`IoBinding`](crate::IoBinding).
    ///
    /// Distinct from [`OrtError::Run`] because the two calls are distinct and
    /// can fail for different reasons: `RunWithBinding` additionally fails with
    /// `ORT_INVALID_ARGUMENT` and "At least one output should be requested."
    /// when no output is bound (`inference_session.cc:3098-3099`), which plain
    /// `Run` cannot do -- it always requests every output the model declares.
    #[error("Failed to run with an IO binding: {0}")]
    RunWithBinding(OrtApiError),
    /// Error occurred when reading the names of an `OrtIoBinding`'s bound
    /// outputs.
    #[error("Failed to get the bound output names: {0}")]
    GetBoundOutputNames(OrtApiError),
    /// Error occurred when reading the values of an `OrtIoBinding`'s bound
    /// outputs.
    #[error("Failed to get the bound output values: {0}")]
    GetBoundOutputValues(OrtApiError),
    /// The runtime reported a different number of bound output *names* than
    /// bound output *values*.
    ///
    /// Unreachable in ONNX Runtime 1.28.0 -- `IOBinding::BindOutputImpl` pushes
    /// onto `output_names_` and `outputs_` together and enforces that they stay
    /// the same length (`IOBinding.cc:91-101`) -- and nothing this crate does
    /// between the two reads can change either. It is reported rather than
    /// assumed away because [`BoundOutputs`](crate::BoundOutputs) pairs the two
    /// arrays positionally, and a future runtime that broke the lockstep would
    /// otherwise silently mislabel every result.
    #[error(
        "the runtime reported {names} bound output names but {values} bound output values; they must agree"
    )]
    BoundOutputMismatch {
        /// How many names `GetBoundOutputNames` reported.
        names: usize,
        /// How many values `GetBoundOutputValues` reported.
        values: usize,
    },
    /// Error occurred when synchronizing an [`IoBinding`](crate::IoBinding)'s
    /// bound **inputs**.
    ///
    /// Its own variant rather than a shared one, for the reason
    /// [`OrtError::RunWithBinding`] is distinct from [`OrtError::Run`]: the two
    /// synchronisation barriers are distinct C calls over distinct node-info maps
    /// (`IOBinding.cc:71-79`) and one can fail while the other does not.
    #[error("Failed to synchronize the bound inputs: {0}")]
    SynchronizeBoundInputs(OrtApiError),
    /// Error occurred when synchronizing an [`IoBinding`](crate::IoBinding)'s
    /// bound **outputs**.
    ///
    /// See [`OrtError::SynchronizeBoundInputs`].
    #[error("Failed to synchronize the bound outputs: {0}")]
    SynchronizeBoundOutputs(OrtApiError),

    /// Error occurred when downloading a pre-trained ONNX model from the [ONNX Model Zoo](https://github.com/onnx/models)
    #[error("Failed to download ONNX model: {0}")]
    DownloadError(#[from] OrtDownloadError),

    // `NonMatchingDimensions(NonMatchingDimensionsError)` used to sit here, and
    // the `NonMatchingDimensionsError` enum below it. Both are deleted: Plan 2
    // Task 6 replaced the positional `validate_input_shapes` that was their only
    // producer with the by-name `validate_inputs`, which reports
    // `UnknownInputName` / `MissingInput` / `DuplicateInput` /
    // `InputShapeMismatch` instead -- errors that can name *which* input is
    // wrong, which the positional ones could not. Nothing has constructed them
    // since, and nothing could: the constructor was private. See
    // `docs/BACKLOG.md` BL-013.
    /// File does not exists
    #[error("File {filename:?} does not exists")]
    FileDoesNotExists {
        /// Path which does not exists
        filename: PathBuf,
    },
    /// Path is an invalid UTF-8
    #[error("Path {path:?} cannot be converted to UTF-8")]
    NonUtf8Path {
        /// Path with invalid UTF-8
        path: PathBuf,
    },
    /// Attempt to build a Rust `CString` from a null pointer
    #[error("Failed to build CString when original contains null: {0}")]
    CStringNulError(#[from] std::ffi::NulError),
    /// Ort pointer should not have been null
    #[error("{0} pointer should not be null")]
    PointerShouldNotBeNull(String),
    /// ONNX Model has invalid dimensions
    #[error("Invalid dimensions")]
    InvalidDimensions,
    /// A shape was supplied that does not describe the buffer supplied with it.
    ///
    /// [`Value::from_vec`](crate::Value::from_vec) takes ownership of the
    /// caller's `Vec` and lends the runtime a pointer *into that allocation*,
    /// telling it the tensor spans `product(shape)` elements. A shape claiming
    /// more elements than the buffer holds would therefore be a read off the end
    /// of the allocation, so the two are compared rather than trusted to agree.
    ///
    /// The mismatch is only reachable from `from_vec`, where the shape and the
    /// data arrive as two independent arguments.
    /// [`from_array`](crate::Value::from_array) derives both from one
    /// `ArrayView` and cannot produce a disagreement.
    #[error("shape {shape:?} describes {expected} elements, but the buffer holds {actual}")]
    ShapeDataMismatch {
        /// The shape as it would have been handed to the runtime.
        shape: Vec<i64>,
        /// How many elements that shape describes.
        expected: usize,
        /// How many elements the supplied buffer actually holds.
        actual: usize,
    },
    /// A mutable view was asked for on a tensor whose buffer the runtime
    /// allocated.
    ///
    /// [`Value::try_view_mut`](crate::Value::try_view_mut) hands out a
    /// `&mut`-shaped view, so it must know that nothing else can be reading
    /// those bytes. `&mut self` establishes that for every *Rust* path, because
    /// [`Value`](crate::Value) is not `Clone` and owns its `OrtValue` alone --
    /// but it says nothing about whether ONNX Runtime handed two `OrtValue`s the
    /// same buffer, and nothing in the C API promises it did not. An operator
    /// registered with an alias (ORT's `Identity` is) can make an output tensor
    /// *be* its input's buffer, which for a graph output produced from an
    /// initializer would mean writing into the session's own weights.
    ///
    /// So the mutable path is restricted to the case this crate can actually
    /// prove: a buffer the `Value` itself allocated and lends to the runtime,
    /// reachable from exactly one `Value` and from no other Rust value. That is
    /// every tensor built by [`Value::from_vec`](crate::Value::from_vec) or
    /// [`Value::from_array`](crate::Value::from_array); it is not an inference
    /// output.
    ///
    /// This is conservative, not a claim that a given output *does* alias.
    /// Reading such a tensor with [`Value::try_view`](crate::Value::try_view) is
    /// unaffected.
    #[error(
        "this tensor's data was allocated by the runtime, so it cannot be borrowed mutably; only a tensor built by Value::from_vec or Value::from_array owns the buffer it lends out"
    )]
    RuntimeOwnedBuffer,
    /// The runtime type was undefined
    #[error("Undefined Tensor Element Type")]
    UndefinedTensorElementType,
    /// A tensor was asked for in an element type this crate cannot move data in
    ///
    /// [`ElementType`] is deliberately total over everything the runtime can
    /// report, which is wider than the set of types with an exactly matching
    /// Rust representation. Reaching this is a limitation, not undefined
    /// behaviour.
    #[error("Unsupported tensor element type: {0:?}")]
    UnsupportedElementType(ElementType),
    /// A tensor's data was asked for as a Rust type the tensor does not hold.
    ///
    /// This is the runtime half of the output-type check. The requested type is
    /// a *static* choice -- the caller writes `try_view::<f64>()` -- while what
    /// the tensor holds is only knowable once the runtime says so, which is why
    /// this is an `Err` and not a compile error. Before it existed, the
    /// requested type was simply believed: asking for `f64` on a `f32` tensor
    /// produced a view spanning twice the bytes the buffer holds.
    #[error("Tensor element type mismatch: requested {requested:?}, tensor holds {actual:?}")]
    TypeMismatch {
        /// The element type implied by the Rust type the caller asked for.
        requested: ElementType,
        /// The element type the runtime reports for the tensor.
        actual: ElementType,
    },
    /// A tensor reported a negative dimension.
    ///
    /// The C API's dimension type is signed, and a symbolic ("dynamic")
    /// dimension is reported as a negative number. It must be rejected *before*
    /// any length is computed from the shape: `GetTensorShapeElementCount`
    /// multiplies the dimensions as `size_t`, so a single negative dimension
    /// makes it report `usize::MAX`.
    #[error("Tensor shape contains a negative dimension: {shape:?}")]
    NegativeDimension {
        /// The shape as the runtime reported it, negative entries included.
        shape: Vec<i64>,
    },
    /// The runtime returned a tensor data pointer that is not aligned for the
    /// requested element type.
    ///
    /// Alignment is a precondition of building a Rust reference or slice, not a
    /// stylistic preference, and nothing in the C API promises it -- so it is
    /// checked rather than assumed.
    #[error("Tensor data pointer {ptr:#x} is not aligned for a {align}-byte element")]
    MisalignedTensorData {
        /// The address the runtime returned.
        ptr: usize,
        /// The alignment the requested Rust type requires.
        align: usize,
    },
    /// A string tensor's contents could not be cut apart with the offsets the
    /// runtime reported for them.
    ///
    /// `GetStringTensorContent` writes every string end to end into one buffer
    /// and reports the *start* offset of each, so element `i` spans
    /// `offsets[i]..offsets[i + 1]` and the last runs to the total length. Those
    /// numbers come from the runtime, and
    /// [`Value::try_strings`](crate::Value::try_strings) builds slice ranges out
    /// of them -- so they are checked to lie inside the buffer rather than
    /// indexed with, which would be a panic at best.
    ///
    /// Reaching this means the runtime reported offsets that are not
    /// non-decreasing or that run past the length it itself reported.
    #[error(
        "string tensor element {index} spans {start}..{end} of a {total}-byte buffer, which is not a valid range"
    )]
    StringTensorOffsets {
        /// The element whose range could not be taken.
        index: usize,
        /// The start offset the runtime reported for it.
        start: usize,
        /// Where it would end -- the next element's start offset, or the total
        /// length for the last element.
        end: usize,
        /// The total byte length the runtime reported for all the strings.
        total: usize,
    },
    /// A string tensor element was not valid UTF-8.
    ///
    /// ONNX string tensors are documented as UTF-8, but nothing enforces it for
    /// a tensor a model produced, so this is reported rather than papered over
    /// with replacement characters -- a silently mangled string is harder to
    /// notice than a refused one.
    #[error("string tensor element {index} is not valid UTF-8: {source}")]
    StringTensorNotUtf8 {
        /// The element that failed to decode.
        index: usize,
        /// What was wrong with its bytes.
        source: std::str::Utf8Error,
    },
    /// Error occurred when checking if ONNX tensor was properly initialized
    #[error("Failed to check if tensor")]
    IsTensorCheck,

    /// A name was passed to [`IoBinding::bind_input`](crate::IoBinding::bind_input)
    /// that the model does not declare as an input.
    ///
    /// The names the model *does* declare are carried along, because the
    /// overwhelmingly likely cause is a typo or a stale assumption about the
    /// graph, and the answer is one field away.
    ///
    /// # Deliberately *not* what `Session::run` reports
    ///
    /// `Session::run` raises [`OrtError::UnknownFeedName`] instead, because it
    /// accepts a second family of names -- the model's overridable initializers
    /// -- and this variant can only name the inputs. An `IoBinding` accepts
    /// declared inputs and nothing else, so here the input list *is* the whole
    /// set of acceptable names and this error says all there is to say. Extending
    /// `IoBinding` to bind an overridable initializer is not done and not
    /// measured; see `docs/BACKLOG.md` BL-018.
    #[error("the model has no input named {name:?}; its inputs are {available:?}")]
    UnknownInputName {
        /// The name the caller supplied.
        name: String,
        /// Every input name the model declares, in the model's own order.
        available: Vec<String>,
    },
    /// A model input received no value.
    ///
    /// `Run` requires a value per declared input, and the C API states the
    /// input count "must also match the number of inputs passed to OrtApi::Run"
    /// (`onnxruntime_c_api.h:1676`).
    #[error("no value was supplied for the model input {name:?}")]
    MissingInput {
        /// The model input that went unfed.
        name: String,
    },
    /// The same model input received more than one value.
    #[error("more than one value was supplied for the model input {name:?}")]
    DuplicateInput {
        /// The model input that was fed twice.
        name: String,
    },
    /// A supplied input's shape does not match the shape the model declares.
    ///
    /// A `None` in `expected` is a symbolic ("dynamic") dimension, which matches
    /// any extent; only the concrete ones are compared.
    #[error("input {name:?} has shape {actual:?}, but the model declares {expected:?}")]
    InputShapeMismatch {
        /// The model input the value was supplied for.
        name: String,
        /// The shape the runtime reports for the supplied tensor.
        actual: Vec<i64>,
        /// The shape the model declares; `None` is a dynamic dimension.
        expected: Vec<Option<u32>>,
    },
    /// A name was passed to [`Session::run`](crate::session::Session::run) that
    /// the model neither declares as an input nor exposes as an overridable
    /// initializer.
    ///
    /// **Both** lists are carried, because both are feedable and a caller who
    /// only saw one of them would be told the truth about half the graph. ONNX
    /// Runtime keeps them apart at the source: a genuinely optional input --
    /// one exported with a baked-in default -- is reported by
    /// `SessionGetOverridableInitializerCount` /
    /// `SessionGetOverridableInitializerName` and is deliberately **absent** from
    /// `SessionGetInputCount` (`onnxruntime_c_api.h:1709`, `:1772`), so listing
    /// only the inputs would have named nothing a caller could use to reach it.
    ///
    /// Deliberately *not* [`OrtError::UnknownInputName`], which
    /// [`IoBinding::bind_input`](crate::IoBinding::bind_input) still raises: a
    /// binding accepts declared inputs only, so there the input list is the whole
    /// set of acceptable names.
    #[error(
        "the model has no input or overridable initializer named {name:?}; its inputs are {inputs:?} and its overridable initializers are {overridable_initializers:?}"
    )]
    UnknownFeedName {
        /// The name the caller supplied.
        name: String,
        /// Every input name the model declares, in the model's own order.
        inputs: Vec<String>,
        /// Every overridable initializer the model exposes, in the model's own
        /// order. Empty for the many models that expose none.
        overridable_initializers: Vec<String>,
    },
    /// The same overridable initializer received more than one override value.
    ///
    /// The sibling of [`OrtError::DuplicateInput`], and separate from it so the
    /// message names what the caller actually fed. An overridable initializer is
    /// **optional**, so unlike a duplicated input this is never accompanied by a
    /// missing-value complaint elsewhere -- the mistake is entirely local to the
    /// one name.
    #[error("more than one value was supplied for the overridable initializer {name:?}")]
    DuplicateInitializerOverride {
        /// The overridable initializer that was fed twice.
        name: String,
    },
    /// An override value's shape does not match the shape the model declares for
    /// that overridable initializer.
    ///
    /// A `None` in `expected` is a symbolic ("dynamic") dimension, which matches
    /// any extent; only the concrete ones are compared -- the same rule
    /// [`OrtError::InputShapeMismatch`] applies to a declared input.
    ///
    /// It is a **separate variant** rather than a reuse of `InputShapeMismatch`
    /// because the two name different things: an initializer the model already
    /// holds a value for, versus an input it has none for. Telling a caller their
    /// *input* `optional_input` is the wrong shape, when the model declares no
    /// such input at all, would send them looking in the wrong list.
    #[error(
        "override for initializer {name:?} has shape {actual:?}, but the model declares {expected:?}"
    )]
    InitializerShapeMismatch {
        /// The overridable initializer the value was supplied for.
        name: String,
        /// The shape the runtime reports for the supplied tensor.
        actual: Vec<i64>,
        /// The shape the model declares; `None` is a dynamic dimension.
        expected: Vec<Option<u32>>,
    },
    /// A result set was asked for an output name the model does not produce.
    #[error("this run produced no output named {name:?}; it produced {available:?}")]
    UnknownOutputName {
        /// The name the caller asked for.
        name: String,
        /// Every output name the model produces, in the model's own order.
        available: Vec<String>,
    },
    /// A pre-allocated output buffer was supplied under a name the model does
    /// not declare as an output.
    ///
    /// Deliberately *not* [`OrtError::UnknownOutputName`], which is about
    /// looking a name up in a result set that already exists. This one is
    /// raised **before** the run, while the caller's buffers are being matched
    /// against the graph, so "this run produced no output named ..." would be
    /// describing a run that has not happened.
    ///
    /// [`IoBinding::bind_output`](crate::IoBinding::bind_output) and
    /// [`IoBinding::bind_output_to_device`](crate::IoBinding::bind_output_to_device)
    /// raise the same variant, for the same reason and at the same point: the
    /// name is checked against the graph before it reaches the runtime.
    #[error("the model has no output named {name:?}; its outputs are {available:?}")]
    UndeclaredOutput {
        /// The name the caller supplied a buffer under.
        name: String,
        /// Every output name the model declares, in the model's own order.
        available: Vec<String>,
    },
    /// The same model output was given more than one pre-allocated buffer.
    #[error("more than one buffer was supplied for the model output {name:?}")]
    DuplicateOutput {
        /// The model output that was given a buffer twice.
        name: String,
    },
    /// A pre-allocated output buffer's shape disagrees with the shape the model
    /// declares for that output.
    ///
    /// Output reuse is **exact-shape**: ONNX Runtime writes into a correctly
    /// shaped pre-allocated output in place and rejects every other shape, and
    /// it does not resize, truncate or reinterpret one that does not fit -- not
    /// even a shape with the same element count.
    ///
    /// A `None` in `expected` is a symbolic ("dynamic") dimension. Only the
    /// concrete ones can be compared here, because the extent a dynamic
    /// dimension takes is decided by the inputs of the run that has not started
    /// yet; a dynamic mismatch is therefore reported by the runtime as
    /// [`OrtError::Run`] instead.
    #[error("output buffer {name:?} has shape {actual:?}, but the model declares {expected:?}")]
    OutputShapeMismatch {
        /// The model output the buffer was supplied for.
        name: String,
        /// The shape the runtime reports for the supplied tensor.
        actual: Vec<i64>,
        /// The shape the model declares; `None` is a dynamic dimension.
        expected: Vec<Option<u32>>,
    },
    /// A tensor whose buffer the *runtime* allocated -- an earlier inference
    /// output -- was supplied as a pre-allocated output buffer.
    ///
    /// The sibling of [`OrtError::RuntimeOwnedBuffer`], and refused for exactly
    /// the same reason: nothing in the C API says two `OrtValue`s never share one
    /// buffer, and an operator registered with an alias (ORT's `Identity` is) can
    /// make an output tensor *be* its input's buffer -- which for an output
    /// produced from an initializer would mean the next run writes into the
    /// session's own weights. This crate can prove a buffer is reachable from
    /// exactly one place only for the ones it allocated itself, so those are the
    /// only ones it will hand to `Run` as an output.
    ///
    /// Conservative, not a claim that a given output *does* alias. Build the
    /// buffer with [`Value::from_vec`](crate::Value::from_vec) or
    /// [`Value::from_array`](crate::Value::from_array) and the restriction does
    /// not apply; reading an inference output with
    /// [`Value::try_view`](crate::Value::try_view) is unaffected.
    #[error(
        "the buffer supplied for output {name:?} was allocated by the runtime; only a tensor built by Value::from_vec or Value::from_array may be supplied as a pre-allocated output"
    )]
    RuntimeOwnedOutputBuffer {
        /// The model output the buffer was supplied for.
        name: String,
    },
    /// A pre-allocated output buffer holds a different element type from the one
    /// the model declares for that output.
    #[error("output buffer {name:?} holds {actual:?}, but the model declares {expected:?}")]
    OutputTypeMismatch {
        /// The model output the buffer was supplied for.
        name: String,
        /// The element type the runtime reports for the supplied tensor.
        actual: ElementType,
        /// The element type the model declares for that output.
        expected: ElementType,
    },
}

/// Error details when ONNX C API fail
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum OrtApiError {
    /// Details as reported by the ONNX C API in case of error
    #[error("Error calling ONNX Runtime C function: {0}")]
    Msg(String),
    /// Details as reported by the ONNX C API in case of error cannot be converted to UTF-8
    #[error("Error calling ONNX Runtime C function and failed to convert error message to UTF-8")]
    IntoStringError(std::ffi::IntoStringError),
    /// An `OrtStatus` the C API returned, carrying both of the things the status
    /// object holds: the `OrtErrorCode` it was created with, and its message.
    ///
    /// The previous conversion read only the message and discarded the code,
    /// which is the field that distinguishes (for example) `ORT_NO_SUCHFILE`
    /// from a generic `ORT_FAIL`. Both are read out of the status *before* it is
    /// released -- see [`Status`].
    #[error("Error calling ONNX Runtime C function (code {code}): {msg}")]
    Status {
        /// Raw `OrtErrorCode` discriminant the status was created with.
        ///
        /// Carried as the raw `i32` rather than a Rust enum for the same reason
        /// [`crate::ElementType`] carries `Unknown`: the C API can define new
        /// codes, and a value this build has never heard of is data, not an
        /// invalid discriminant.
        code: i32,
        /// The message the status carried, copied before the status was released.
        msg: String,
    },
}

/// Error from downloading pre-trained model from the [ONNX Model Zoo](https://github.com/onnx/models).
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum OrtDownloadError {
    /// Generic input/output error
    #[error("Error downloading data to file: {0}")]
    IoError(#[from] io::Error),
    #[cfg(feature = "model-fetching")]
    /// Download error by ureq
    #[error("Error downloading data to file: {0}")]
    UreqError(#[from] Box<ureq::Error>),
    /// Error getting content-length from an HTTP GET request
    #[error("Error getting content-length")]
    ContentLengthError,
    /// Mismatch between amount of downloaded and expected bytes
    #[error("Error copying data to file: expected {expected} length, received {io}")]
    CopyError {
        /// Expected amount of bytes to download
        expected: u64,
        /// Number of bytes read from network and written to file
        io: u64,
    },
}

/// An owned, non-null `OrtStatus` handed back by the ONNX Runtime C API.
///
/// # Why this type is private
///
/// It replaces `pub struct OrtStatusWrapper(*const sys::OrtStatus)` and its two
/// public `From` impls. The tuple field was already private, but the
/// `From<*const OrtStatus>` impl was not, so *entirely safe* user code could
/// write
///
/// ```ignore
/// let bogus = 0xdead_beef_usize as *const onnxruntime_sys::OrtStatus;
/// let _: std::result::Result<(), OrtApiError> = OrtStatusWrapper::from(bogus).into();
/// ```
///
/// and the second `From` impl then passed that integer to `GetErrorMessage`,
/// which dereferences it. `Status` is `pub(crate)` and its only constructor is
/// an `unsafe fn`, so the pointer can no longer originate in safe code.
/// `tests/ui/status_from_raw_pointer.rs` is a compile-fail test that pins this:
/// a runtime test cannot prove a construction is no longer *expressible*.
///
/// # Why it owns rather than borrows
///
/// Every `OrtStatus` the C API produces must be handed back with
/// `ReleaseStatus`. The crate had **zero** `ReleaseStatus` call sites across
/// every one of its `status_to_result` callers, so every error the runtime ever
/// reported leaked its status object. [`Drop`] releases it on every path --
/// success, error, and unwind alike.
pub(crate) struct Status(NonNull<sys::OrtStatus>);

impl Status {
    /// Takes ownership of a status pointer returned by an `OrtApi` function.
    ///
    /// `None` means the pointer was null, which is how the C API spells
    /// *success* -- so `None` is "no error", not "no status".
    ///
    /// # Safety
    ///
    /// `ptr` must be either null, or a live `OrtStatus` that this process owns
    /// and has not released -- in practice, the value an `OrtApi` function just
    /// returned. Ownership transfers to the returned `Status`: the caller must
    /// not release `ptr` itself, must not call this twice with the same `ptr`,
    /// and must not dereference `ptr` afterwards.
    pub(crate) unsafe fn from_raw(ptr: *mut sys::OrtStatus) -> Option<Self> {
        NonNull::new(ptr).map(Self)
    }

    /// Consumes the status into the error it describes, then releases it.
    ///
    /// Both the error code and the message are read **while the status is still
    /// alive**, and the message is copied into an owned `String` before `Drop`
    /// calls `ReleaseStatus`. That order is load-bearing: `GetErrorMessage`
    /// returns a buffer owned *by the status object*, so reading it after the
    /// release would be a use-after-free -- one that would keep printing the
    /// right text most of the time and so would not show up in testing.
    pub(crate) fn into_api_error(self) -> OrtApiError {
        // Resolved first so that a load failure returns before anything is read
        // out of the status. This cannot realistically fail -- holding a
        // non-null `OrtStatus` implies the library already loaded -- but this
        // conversion has nowhere to report an `OrtError::Load`, so a load
        // failure is *reported* as a message rather than panicked on. `self`
        // still drops on this path, so the status is released either way.
        let api = match api() {
            Ok(api) => api,
            Err(e) => return OrtApiError::Msg(e.to_string()),
        };

        // SAFETY: `self.0` is the live, unreleased `OrtStatus` that
        // `Status::from_raw`'s contract promised; nothing has released it,
        // because only `Drop` does that and `self` is still alive here.
        // `GetErrorCode` only reads the status.
        let code = unsafe { api.GetErrorCode.unwrap()(self.0.as_ptr()) }.0;

        // SAFETY: same live-status invariant. `GetErrorMessage` returns a
        // NUL-terminated buffer owned by the status and valid only until
        // `ReleaseStatus`, which is why `char_p_to_string` copies it into an
        // owned `String` here -- before the `Drop` at the end of this function.
        let raw: *const i8 = unsafe { api.GetErrorMessage.unwrap()(self.0.as_ptr()) };

        // SAFETY: `raw` is what `GetErrorMessage` just returned for a live
        // status. The C API documents it as the status's NUL-terminated message
        // buffer, so it is non-null and valid until `ReleaseStatus` -- and the
        // release is `self`'s `Drop`, which runs after this statement. Nothing
        // between here and there writes through it.
        match unsafe { char_p_to_string(raw) } {
            Ok(msg) => OrtApiError::Status { code, msg },
            // `char_p_to_string` builds exactly one error shape. Matching it
            // rather than `unreachable!()`-ing keeps a panic out of the error
            // path if that ever stops being true.
            Err(OrtError::StringConversion(OrtApiError::IntoStringError(e))) => {
                OrtApiError::IntoStringError(e)
            }
            Err(other) => OrtApiError::Msg(other.to_string()),
        }
        // `self` drops here: `ReleaseStatus`.
    }
}

impl Drop for Status {
    fn drop(&mut self) {
        // A `Status` can only exist if the library already loaded, so `api()`
        // succeeding is the normal case. If it somehow does not, there is no
        // vtable to reach `ReleaseStatus` through, and leaking this one object
        // beats panicking in a destructor. Same reasoning for the `if let` on
        // the vtable slot instead of the `unwrap()` used elsewhere.
        if let Ok(api) = api() {
            if let Some(release) = api.ReleaseStatus {
                // SAFETY: `self.0` is the live `OrtStatus` `Status::from_raw`'s
                // contract promised and nothing else can have released it --
                // ownership transferred to this `Status`, which is not `Clone`,
                // and `drop` runs exactly once. So this releases it exactly
                // once. Nothing reads the status after this point:
                // `into_api_error` copies the message out first.
                unsafe { release(self.0.as_ptr()) };
            }
        }
    }
}

// `assert_null_pointer` used to live here. Its only seven callers were in
// `session.rs`, each one placed *after* the `status_to_result(status)?` that had
// already consumed and released the same status -- so each was checking a
// pointer whose value was, by construction, null on every path that reached it:
// a non-null status makes `status_to_result` return `Err`, and the `?` returns
// before the assertion. It was never UB (the pointer was only compared, never
// dereferenced) and it never fired; it was dead code that read like a check.
// Removed with those callers.

/// Refuses a null `ptr`, naming it, and returns `Ok(())` for anything else.
///
/// # The message used to say the opposite of what happened
///
/// This returned `OrtError::PointerShouldBeNull` -- "`{0}` pointer should be
/// null" -- on the path where a pointer *was* null and should not have been. A
/// session that failed because ONNX Runtime handed back a null `OrtSession`
/// reported "Session pointer should be null", sending the next reader looking
/// for a bug in the opposite place (`docs/BUGS.md` BUG-003).
///
/// Only the message was ever wrong: the condition, the early return and all ten
/// call sites were right, so nothing computed a different answer. That is also
/// why it survived -- a wrong string on a branch no test entered costs nothing
/// until the branch is entered for real, at which point it costs a debugging
/// session. `error::assert_tests` now enters it.
///
/// `OrtError::PointerShouldBeNull` was deleted with this fix rather than left
/// behind: it was the only reference to it in the crate, so keeping it would
/// have left a `pub` variant a caller can match on and never reach -- the same
/// defect `docs/BACKLOG.md` BL-013 recorded for
/// `OrtError::NonMatchingDimensions`, closed the same way. Its sibling
/// `assert_null_pointer`, the only thing that could ever have produced it
/// honestly, was already deleted in Plan 2 Task 6 (see the note above this
/// function).
///
/// Written as an `if` rather than the previous
/// `(!ptr.is_null()).then(|| ()).ok_or_else(...)`: with the predicate and the
/// error name on separate lines of one expression, the two can disagree without
/// either line looking wrong on its own, which is exactly what happened.
pub(crate) fn assert_not_null_pointer<T>(ptr: *const T, name: &str) -> Result<()> {
    if ptr.is_null() {
        return Err(OrtError::PointerShouldNotBeNull(name.to_owned()));
    }
    Ok(())
}

/// Turns the `OrtStatus` an `OrtApi` function returned into a `Result`, and
/// releases the status either way.
///
/// This is the single funnel every `OrtStatus` this crate receives passes
/// through, which is what makes "`ReleaseStatus` on every path" a property of
/// one function rather than of the **33** call sites that feed it -- 30 in the
/// library and 3 in unit tests, drawn from the 27 status-returning `OrtApi`
/// functions this crate calls.
///
/// That claim is checkable, and it was **false as shipped**: this paragraph used
/// to say 24, and `SessionBuilder::with_optimization_level` was calling
/// `SetSessionGraphOptimizationLevel` -- an `ORT_API2_STATUS`
/// (`onnxruntime_c_api.h:1581-1582`), so it returns an `OrtStatusPtr` -- while
/// discarding the return value entirely. A failure there leaked the status
/// object *and* was reported to the caller as `Ok`. It is routed now.
///
/// To re-derive the number rather than trust it: list every `OrtApi` vtable slot
/// named anywhere under `src/`, keep the ones the C header declares with
/// `ORT_API2_STATUS` (the `Release*` family and `GetErrorMessage` /
/// `GetErrorCode` / `CreateStatus` return void or a plain value and have nothing
/// to route), and check that each invocation binds its result and hands it here.
///
/// # Safety
///
/// `status` must be null, or the `OrtStatus` an `OrtApi` function just returned:
/// owned by this process and not yet released. Ownership transfers -- the status
/// is released before this function returns, on both the `Ok` and the `Err`
/// path -- so the caller must not release it, must not pass the same pointer
/// twice, and must not dereference it afterwards.
pub(crate) unsafe fn status_to_result(
    status: *mut sys::OrtStatus,
) -> std::result::Result<(), OrtApiError> {
    // SAFETY: forwarded verbatim from this function's own contract, which is
    // `Status::from_raw`'s contract.
    match unsafe { Status::from_raw(status) } {
        // Null: the C API's spelling of success. Nothing to release.
        None => Ok(()),
        // Non-null: read code + message, then `Status`'s `Drop` releases it.
        Some(status) => Err(status.into_api_error()),
    }
}

#[cfg(test)]
mod assert_tests {
    use super::*;

    /// The failing path, which is the one that was wrong.
    ///
    /// `assert_not_null_pointer` reported `PointerShouldBeNull` -- the inverse
    /// of the condition it had just checked -- for the whole life of the
    /// function, across ten call sites, without a single test entering the
    /// branch. That is the shape of the defect as much as the message is: a
    /// diagnostic nothing exercises is a diagnostic nobody has read.
    ///
    /// The rendered string is compared, not just the variant, because the
    /// variant was never the thing a reader saw. Reverting the fix turns this
    /// into a compile error (the variant is gone); reintroducing the variant
    /// *and* the inverted arm turns it into a failure on this line.
    #[test]
    fn a_null_pointer_is_reported_as_one_that_should_not_be_null() {
        let err = assert_not_null_pointer(std::ptr::null::<sys::OrtSession>(), "Session")
            .expect_err("a null pointer must be refused");

        assert!(
            matches!(&err, OrtError::PointerShouldNotBeNull(name) if name == "Session"),
            "expected PointerShouldNotBeNull(\"Session\"), got {:?}",
            err
        );
        assert_eq!(
            err.to_string(),
            "Session pointer should not be null",
            "the message must describe what happened, not its opposite"
        );
    }

    /// The passing path: a real address is accepted and nothing is dereferenced.
    #[test]
    fn a_non_null_pointer_is_accepted() {
        let live = 0_u8;
        assert!(assert_not_null_pointer(&raw const live, "Allocator").is_ok());
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;

    /// Round-trips a status the runtime itself created: `CreateStatus` with a
    /// known code and message, in through [`Status`], back out as an
    /// [`OrtApiError`] -- and released by [`Drop`] on the way.
    ///
    /// This is the ordering test. `GetErrorMessage` hands back a buffer owned by
    /// the status object and valid only until `ReleaseStatus`, so an
    /// `into_api_error` that released first would be reading freed memory --
    /// precisely the bug that keeps printing the right text on a quiet run.
    /// Comparing against the exact string that went in is what makes a reused
    /// allocation fail loudly instead of passing by luck.
    #[test]
    fn a_status_round_trips_its_code_and_message_and_is_released() {
        let api = api().expect("the tests need a loadable ONNX Runtime; see .cargo/config.toml");
        let sent = "task-4 status round trip";
        let msg = std::ffi::CString::new(sent).unwrap();

        // SAFETY: `CreateStatus` copies the message ("Its contents will be
        // copied" -- onnxruntime_c_api.h) and returns a fresh `OrtStatus` this
        // process owns and has not released, which is exactly what
        // `Status::from_raw` requires. `msg` outlives the call.
        let raw = unsafe {
            api.CreateStatus.unwrap()(sys::OrtErrorCode::ORT_INVALID_ARGUMENT, msg.as_ptr())
        };

        // SAFETY: `raw` is the pointer `CreateStatus` just returned; ownership
        // moves into this `Status` and nothing else releases it, so the `Drop`
        // that runs when `into_api_error` returns releases it exactly once.
        let status = unsafe { Status::from_raw(raw) }.expect("CreateStatus returned null");

        match status.into_api_error() {
            OrtApiError::Status { code, msg } => {
                assert_eq!(
                    code,
                    sys::OrtErrorCode::ORT_INVALID_ARGUMENT.0,
                    "the error code must be read out of the status, not invented"
                );
                assert_eq!(
                    msg, sent,
                    "the message must be copied while the status is still alive"
                );
            }
            // Not a single-literal `panic!` with an inline capture: on this
            // crate's edition that would print the braces instead of the value.
            other => panic!("expected OrtApiError::Status, got {:?}", other),
        }
    }

    /// Null is how the C API spells success. It must stay `Ok`, and must not
    /// become a `Status` whose `Drop` would hand null to `ReleaseStatus`.
    #[test]
    fn a_null_status_is_success() {
        // SAFETY: null is explicitly permitted by `status_to_result`'s contract.
        assert!(unsafe { status_to_result(std::ptr::null_mut()) }.is_ok());
    }
}
