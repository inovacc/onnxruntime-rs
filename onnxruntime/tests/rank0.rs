//! Rank-0 (scalar) model I/O.
//!
//! `Value` has always handled rank 0 deliberately -- `TensorTypeAndShape::dimensions`
//! skips `GetDimensions` for `num_dims == 0`, and `src/value.rs` has a unit test
//! for it. `Session` did not: `get_tensor_dimensions` rejected `num_dims == 0`
//! with `OrtError::InvalidDimensions`, and because that function runs for every
//! input and output of every model at load time, **any** model declaring a
//! scalar failed the whole `with_model_from_file` call. The two halves of the
//! crate disagreed about the same ONNX concept.
//!
//! This is the session-level half, which no unit test could reach: the rejection
//! lived on the path from `SessionGet{Input,Output}TypeInfo`, so it needed a real
//! model with a real rank-0 tensor.
//!
//! # Falsification
//!
//! Restore the old guard in `src/session.rs` --
//!
//! ```text
//! (num_dims != 0).then(|| ()).ok_or(OrtError::InvalidDimensions)?;
//! ```
//!
//! -- and this test fails at `with_model_from_file` with
//! `InvalidDimensions`, before a single assertion runs. Confirmed on
//! 2026-08-06; a regression test that cannot fail against the pre-fix code is
//! not evidence.
use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, LoggingLevel, Value, environment::Environment, ndarray::IxDyn, ndarray::arr0,
};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
}

/// `abs_0d_input.onnx` is a single `Abs` node whose input and output are both
/// scalars -- upstream's own fixture for exactly this shape, vendored under
/// `tests/data/` (see the README there for provenance).
#[test]
fn a_model_with_scalar_input_and_output_loads_runs_and_reports_rank_zero() {
    let environment = Environment::builder()
        .with_name("rank0")
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap();

    // The load itself is the regression: this `unwrap` is what used to fail.
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(data_dir().join("abs_0d_input.onnx"))
        .unwrap();

    // A scalar has no dimensions at all -- an empty `Vec`, not a `[1]`.
    assert_eq!(session.inputs.len(), 1);
    assert_eq!(session.outputs.len(), 1);
    assert_eq!(
        session.inputs[0].dimensions,
        Vec::<Option<u32>>::new(),
        "a rank-0 input must report zero dimensions, not one dimension of extent 1"
    );
    assert_eq!(
        session.outputs[0].dimensions,
        Vec::<Option<u32>>::new(),
        "a rank-0 output must report zero dimensions"
    );
    assert_eq!(session.inputs[0].input_type, ElementType::Float);
    assert_eq!(session.outputs[0].output_type, ElementType::Float);

    // And it runs. `Abs(-3.5) == 3.5` is enough to show the scalar made the
    // whole round trip rather than being silently reshaped on the way.
    let input = Value::from_array(arr0(-3.5_f32).view().into_dyn()).unwrap();
    let produced = session
        .run([(session.inputs[0].name.as_str(), &input)])
        .unwrap();

    assert_eq!(produced.len(), 1);
    let out = produced.get(&session.outputs[0].name).unwrap();
    assert_eq!(out.element_type().unwrap(), ElementType::Float);
    assert_eq!(
        out.shape().unwrap(),
        Vec::<i64>::new(),
        "the runtime reports the output as rank 0 too"
    );

    let view = out.try_view::<f32>().unwrap();
    assert_eq!(view.len(), 1);
    assert_eq!(view[IxDyn(&[])], 3.5_f32);
}
