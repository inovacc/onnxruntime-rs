//! **Tier 1: heterogeneous typed I/O through a real encoder.**
//!
//! `i64` token ids in, `f32` embeddings out — the exact shape the previous API
//! could not express, because `run<TIn, TOut>` took a single element type
//! across *all* inputs and a single one across *all* outputs. A model with
//! three `i64` inputs and two `f32` outputs was not awkward to write, it was
//! inexpressible.
//!
//! # Two fixtures, because one could not do both jobs
//!
//! The plan asked for one model that is both a Tier-1 encoder *and* carries an
//! upstream-authored expected output. **No such fixture exists in the pinned
//! submodule**, and that was measured rather than assumed:
//!
//! * `bert_toy_optimized.onnx` is the only model in the submodule's 874 with
//!   the Tier-1 shape. It has **no** expected-output data: all twelve
//!   `test_data_set_*` directories were enumerated and none belongs to it.
//!   Upstream uses this model only to build *training* graphs
//!   (`orttraining/orttraining/test/graph/gradient_graph_builder_test.cc:552`
//!   and `:1297`) and never checks an inference result against a baseline.
//! * The five `test_torch_embedding*` directories do have exactly the right
//!   heterogeneity — `f32` weights plus `i64` indices in, `f32` out — but they
//!   contain **only** `.pb` files. There is no model to run them against.
//!
//! So the two properties are carried by two fixtures, and neither test pretends
//! to the other's evidence:
//!
//! * [`bert_toy_encoder_runs_with_heterogeneous_io`] runs the encoder end to
//!   end and checks everything that can be checked without a baseline — the
//!   declared names and element types, the output shapes the fed batch implies,
//!   finiteness, and that the element-type gate still refuses a wrong `T`.
//!   It makes **no** claim about the numbers being right.
//! * [`every_i64_input_of_the_encoder_reaches_the_graph`] closes the obvious
//!   hole in that: "three values in, two out" would also be satisfied by a run
//!   that silently dropped two of the three feeds.
//! * [`the_golden_output_matches_the_upstream_expected_output`] is the numeric
//!   check, against a `.pb` file upstream wrote.
//! * [`a_perturbed_input_breaks_the_golden_comparison`] is its falsification:
//!   the negative control that proves the comparison can fail at all.
//!
//! Fixture provenance and licence: `tests/data/README.md`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use onnxruntime::{
    ElementType, LoggingLevel, OrtError, Value,
    environment::Environment,
    ndarray::{Array2, ArrayD, IxDyn},
};

// ---------------------------------------------------------------------------
// Tolerance
// ---------------------------------------------------------------------------

/// Absolute term of the closeness rule.
///
/// This is `onnx_test_runner`'s own default (`-a`, "Specify custom absolute
/// tolerance values for output value comparison. default: 1e-5",
/// `onnxruntime/test/onnx/main.cc:65`, set at `:236`). Taking upstream's number
/// rather than inventing one matters: a tolerance chosen *after* seeing the
/// deviation is not a tolerance, it is a fitted constant. The measured worst
/// deviation is printed by the test so the margin is visible instead of implied.
const ATOL: f64 = 1e-5;

/// Relative term of the closeness rule; `onnx_test_runner`'s `-t` default
/// (`onnxruntime/test/onnx/main.cc:64`, set at `:237`).
const RTOL: f64 = 1e-5;

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

/// **The Tier-1 test.** Three `i64` inputs in, two `f32` outputs out, in one
/// call, through the safe API.
#[test]
fn bert_toy_encoder_runs_with_heterogeneous_io() {
    let environment = environment("tier1_bert");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(data_dir().join("bert_toy_optimized.onnx"))
        .unwrap();

    // ---- what the model actually declares, read from the session ----------
    //
    // Asserted rather than merely printed. These names are the load-bearing
    // half of the by-name `run`: if a future fixture swap changed them, every
    // feed below would be an `UnknownInputName` and the reason would be here.
    let inputs: Vec<(&str, ElementType, &[Option<u32>])> = session
        .inputs
        .iter()
        .map(|i| (i.name.as_str(), i.input_type, i.dimensions.as_slice()))
        .collect();
    let outputs: Vec<(&str, ElementType, &[Option<u32>])> = session
        .outputs
        .iter()
        .map(|o| (o.name.as_str(), o.output_type, o.dimensions.as_slice()))
        .collect();

    // Printed because the report has to state what the model really is, and a
    // silent pass would leave that to a comment that could rot.
    println!("bert_toy_optimized.onnx inputs:  {inputs:#?}");
    println!("bert_toy_optimized.onnx outputs: {outputs:#?}");

    // `None` is a symbolic ("dynamic") dimension: the graph declares `batch`
    // and `max_seq_len_in_batch`, which the runtime reports as -1.
    assert_eq!(
        inputs,
        vec![
            ("input_ids", ElementType::Int64, [None, None].as_slice()),
            (
                "token_type_ids",
                ElementType::Int64,
                [None, None].as_slice()
            ),
            ("input_mask", ElementType::Int64, [None, None].as_slice()),
        ],
        "the encoder's declared inputs"
    );
    assert_eq!(
        outputs,
        vec![
            (
                "prediction_scores",
                ElementType::Float,
                [None, None, Some(VOCAB as u32)].as_slice()
            ),
            (
                "seq_relationship_score",
                ElementType::Float,
                [None, Some(2)].as_slice()
            ),
        ],
        "the encoder's declared outputs"
    );

    // ---- feed i64, read f32 ----------------------------------------------
    let ids = token_ids();
    let types = token_type_ids();
    let mask = attention_mask();

    let ids = Value::from_array(ids.view()).unwrap();
    let types = Value::from_array(types.view()).unwrap();
    let mask = Value::from_array(mask.view()).unwrap();

    // Three values, three element types carried individually. The old
    // signature had one `TIn` for the whole call.
    for value in [&ids, &types, &mask] {
        assert_eq!(value.element_type().unwrap(), ElementType::Int64);
    }

    let produced = session
        .run([
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ])
        .unwrap();

    assert_eq!(produced.len(), 2);
    assert_eq!(
        produced.names().collect::<Vec<_>>(),
        ["prediction_scores", "seq_relationship_score"],
        "outputs are keyed by the model's own names, not by ours"
    );

    // ---- the outputs are f32, with the shapes the fed batch implies -------
    let scores = produced.get("prediction_scores").unwrap();
    assert_eq!(scores.element_type().unwrap(), ElementType::Float);
    let scores = scores.try_view::<f32>().unwrap();
    assert_eq!(
        scores.shape(),
        &[BATCH, SEQ, VOCAB],
        "the MLM head emits one logit per vocabulary entry per position"
    );

    let relationship = produced.get("seq_relationship_score").unwrap();
    assert_eq!(relationship.element_type().unwrap(), ElementType::Float);
    let relationship = relationship.try_view::<f32>().unwrap();
    assert_eq!(relationship.shape(), &[BATCH, 2]);

    // Nothing here claims the numbers are *right* — there is no baseline for
    // this model. Finiteness is a real property of a working forward pass all
    // the same: a NaN would mean the embedding lookup or the LayerNorm ran on
    // garbage, which is exactly what feeding an `i64` buffer under the wrong
    // type tag would produce.
    assert!(
        scores.iter().all(|v| v.is_finite()),
        "prediction_scores contains a non-finite value"
    );
    assert!(
        relationship.iter().all(|v| v.is_finite()),
        "seq_relationship_score contains a non-finite value"
    );
    println!(
        "prediction_scores[0, 0, ..4] = {:?}; seq_relationship_score = {:?}",
        scores.iter().take(4).copied().collect::<Vec<f32>>(),
        relationship.iter().copied().collect::<Vec<f32>>()
    );

    // ---- and the type gate still holds on a real inference output --------
    //
    // UB4's instrument, applied to a tensor this crate did not construct: the
    // runtime allocated it, so `try_view` has to ask the runtime what it holds
    // rather than remember what it was built from.
    assert!(
        matches!(
            produced.get("prediction_scores").unwrap().try_view::<i64>(),
            Err(OrtError::TypeMismatch { .. })
        ),
        "an f32 output must not be readable as i64"
    );
}

/// Each of the three `i64` inputs must actually reach the graph.
///
/// Without this, [`bert_toy_encoder_runs_with_heterogeneous_io`] would pass
/// just as happily against a `run` that fed only the first value and left the
/// other two on the floor: the output shapes and types would be identical.
/// Changing one input at a time and requiring the output to move is the
/// cheapest thing that distinguishes those two worlds.
#[test]
fn every_i64_input_of_the_encoder_reaches_the_graph() {
    let environment = environment("tier1_bert_inputs");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(data_dir().join("bert_toy_optimized.onnx"))
        .unwrap();

    let baseline = {
        let (ids, types, mask) = (token_ids(), token_type_ids(), attention_mask());
        encode(&session, &ids, &types, &mask)
    };

    // `input_ids`: a different token at one position.
    let mut ids = token_ids();
    ids[[0, 1]] = (ids[[0, 1]] + 1) % VOCAB as i64;
    let moved_by_ids = encode(&session, &ids, &token_type_ids(), &attention_mask());

    // `token_type_ids`: the same tokens, assigned to the other segment.
    let mut types = token_type_ids();
    types[[0, 1]] = 1 - types[[0, 1]];
    let moved_by_types = encode(&session, &token_ids(), &types, &attention_mask());

    // `input_mask`: the same tokens, one position masked out of attention.
    let mut mask = attention_mask();
    mask[[0, 1]] = 0;
    let moved_by_mask = encode(&session, &token_ids(), &token_type_ids(), &mask);

    for (name, moved) in [
        ("input_ids", &moved_by_ids),
        ("token_type_ids", &moved_by_types),
        ("input_mask", &moved_by_mask),
    ] {
        let delta = max_abs_diff(&baseline, moved);
        println!("changing {name} moved prediction_scores by {delta:e}");
        assert!(
            delta > 0.0,
            "changing {name} left prediction_scores bit-identical, so that \
             input never reached the graph"
        );
    }
}

/// **The numeric check**, against an expected output upstream wrote.
///
/// The oracle is not this crate's own previous output — comparing a program
/// against itself proves only that it is deterministic — and it is not Python:
/// `onnxruntime` is not installed here, and `import onnxruntime` from the
/// repository root *succeeds anyway*, spuriously, because a directory of that
/// name makes a PEP 420 namespace package. It is `output_0.pb`, written by
/// ONNX Runtime's own test data.
#[test]
fn the_golden_output_matches_the_upstream_expected_output() {
    let (worst, _) = run_golden(Perturbation::None);
    println!("golden comparison: worst deviation {worst:?}");
    assert!(
        worst.is_ok(),
        "the vendored model disagrees with upstream's own expected output: {}",
        worst.unwrap_err()
    );
}

/// **Falsification.** Perturb one input value; the comparison must fail.
///
/// A golden test that cannot fail is not evidence — it is a shape assertion
/// wearing a numeric costume. This is the negative control, kept in the suite
/// rather than run once by hand, so the day the comparison stops being able to
/// fail is the day this test goes red.
#[test]
fn a_perturbed_input_breaks_the_golden_comparison() {
    let (clean, clean_first) = run_golden(Perturbation::None);
    let (perturbed, perturbed_first) = run_golden(Perturbation::FirstInputPlusOne);

    println!("clean run     : first output = {clean_first:?}, comparison = {clean:?}");
    println!("perturbed run : first output = {perturbed_first:?}, comparison = {perturbed:?}");

    assert!(
        clean.is_ok(),
        "the control run must pass, or the falsification proves nothing: {}",
        clean.clone().unwrap_err()
    );
    assert!(
        perturbed.is_err(),
        "perturbing one input value left the comparison passing (worst \
         deviation {:?}), so the comparison cannot fail and is not evidence",
        perturbed
    );
    assert_ne!(
        clean_first, perturbed_first,
        "the perturbation did not change the model's output at all"
    );
}

// ---------------------------------------------------------------------------
// The encoder's inputs
// ---------------------------------------------------------------------------

/// Two sequences of seven tokens each.
const BATCH: usize = 2;
/// Well under `position_embeddings.weight`'s first dimension of 512.
const SEQ: usize = 7;
/// `word_embeddings.weight` is `[99, 32]`, so a token id of 99 or more would
/// index off the end of the embedding table.
const VOCAB: usize = 99;

fn token_ids() -> Array2<i64> {
    // Ids chosen only to be in range and not all equal; there is no vocabulary
    // file for this toy model, so no id spells anything.
    Array2::from_shape_vec(
        (BATCH, SEQ),
        vec![
            1, 7, 13, 42, 5, 98, 0, //
            2, 3, 5, 7, 11, 13, 17,
        ],
    )
    .unwrap()
}

fn token_type_ids() -> Array2<i64> {
    // Segment A then segment B, the way a sentence-pair task feeds BERT.
    // `token_type_embeddings.weight` is `[16, 32]`, so 0 and 1 are in range.
    Array2::from_shape_vec(
        (BATCH, SEQ),
        vec![
            0, 0, 0, 1, 1, 1, 1, //
            0, 0, 0, 0, 1, 1, 1,
        ],
    )
    .unwrap()
}

fn attention_mask() -> Array2<i64> {
    // Every position attended to; the masked variant is built by the
    // differential test above.
    Array2::from_elem((BATCH, SEQ), 1)
}

/// Runs the encoder and returns `prediction_scores` as a flat `Vec`.
fn encode(
    session: &onnxruntime::session::Session<'_>,
    ids: &Array2<i64>,
    types: &Array2<i64>,
    mask: &Array2<i64>,
) -> Vec<f32> {
    let ids = Value::from_array(ids.view()).unwrap();
    let types = Value::from_array(types.view()).unwrap();
    let mask = Value::from_array(mask.view()).unwrap();

    let produced = session
        .run([
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ])
        .unwrap();

    produced
        .get("prediction_scores")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------
// The golden run
// ---------------------------------------------------------------------------

/// What to do to the input before feeding it.
#[derive(Debug, Clone, Copy)]
enum Perturbation {
    /// Feed upstream's input exactly as written.
    None,
    /// Add one to the first element. One value, one input, nothing else.
    FirstInputPlusOne,
}

/// Loads the golden fixture, runs it, and compares against the expected `.pb`.
///
/// Returns the comparison verdict — `Ok(worst absolute deviation)` or `Err`
/// describing the first value outside tolerance — together with the model's
/// own first output value, so a caller can show that a perturbation really did
/// change the output rather than only the verdict.
fn run_golden(perturbation: Perturbation) -> (Result<f64, String>, f32) {
    let dir = data_dir().join("test_voice_commands");
    let (inputs, expected) = read_test_data_set(&dir.join("test_data_set_0"));

    let environment = environment(match perturbation {
        Perturbation::None => "tier1_golden",
        Perturbation::FirstInputPlusOne => "tier1_golden_perturbed",
    });
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(dir.join("model.onnx"))
        .unwrap();

    // The ONNX test-data convention is positional: `input_0.pb` is the first
    // declared input. Checked rather than assumed, because a mismatch here
    // would silently compare the wrong tensors.
    assert_eq!(
        inputs.len(),
        session.inputs.len(),
        "the fixture has {} input(s) but the model declares {}",
        inputs.len(),
        session.inputs.len()
    );
    assert_eq!(
        expected.len(),
        session.outputs.len(),
        "the fixture has {} expected output(s) but the model declares {}",
        expected.len(),
        session.outputs.len()
    );

    let values: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, tensor)| {
            let mut floats = tensor.floats().to_vec();
            if i == 0 {
                if let Perturbation::FirstInputPlusOne = perturbation {
                    floats[0] += 1.0;
                }
            }
            let shape: Vec<usize> = tensor.dims.iter().map(|&d| d as usize).collect();
            let array = ArrayD::from_shape_vec(IxDyn(&shape), floats).unwrap();
            Value::from_array(array.view()).unwrap()
        })
        .collect();

    let feeds: Vec<(&str, &Value)> = session
        .inputs
        .iter()
        .map(|i| i.name.as_str())
        .zip(values.iter())
        .collect();
    let produced = session.run(feeds).unwrap();

    let mut worst: Result<f64, String> = Ok(0.0);
    let mut first_value = f32::NAN;

    for (index, declared) in session.outputs.iter().enumerate() {
        let value = produced.get(&declared.name).unwrap();
        assert_eq!(value.element_type().unwrap(), ElementType::Float);
        let view = value.try_view::<f32>().unwrap();
        let actual = view.as_slice().expect("a run output is contiguous");
        if index == 0 {
            first_value = actual[0];
        }

        let baseline = &expected[index];
        let baseline_shape: Vec<usize> = baseline.dims.iter().map(|&d| d as usize).collect();
        assert_eq!(
            view.shape(),
            baseline_shape.as_slice(),
            "output {:?} has shape {:?}, upstream's baseline has {:?}",
            declared.name,
            view.shape(),
            baseline_shape
        );

        match (worst.clone(), compare(actual, baseline.floats())) {
            (Ok(previous), Ok(next)) => worst = Ok(previous.max(next)),
            (Ok(_), Err(e)) => worst = Err(e),
            (Err(e), _) => worst = Err(e),
        }
    }

    (worst, first_value)
}

/// ONNX Runtime's own element-wise closeness rule.
///
/// ```text
/// tol  = per_sample_tolerance + relative_per_sample_tolerance * |expected|
/// pass = |actual - expected| <= tol
/// ```
///
/// — `onnxruntime/test/util/compare_ortvalue.cc:162-163`. Reimplemented rather
/// than approximated with `assert_relative_eq!` so that the rule this crate
/// tests itself against is upstream's rule and not a lookalike.
///
/// Returns the largest absolute deviation when every element passes, or a
/// description of the worst offender when one does not.
fn compare(actual: &[f32], expected: &[f32]) -> Result<f64, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "length {} != expected length {}",
            actual.len(),
            expected.len()
        ));
    }

    let mut worst_ok = 0.0_f64;
    let mut failure: Option<String> = None;

    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let (a, e) = (f64::from(*a), f64::from(*e));
        let diff = (a - e).abs();
        let tol = ATOL + RTOL * e.abs();
        if diff <= tol {
            worst_ok = worst_ok.max(diff);
        } else if failure.is_none() {
            failure = Some(format!(
                "element {index}: actual {a:e}, expected {e:e}, |diff| {diff:e} > tol {tol:e} \
                 (atol {ATOL:e} + rtol {RTOL:e} * |expected|)"
            ));
        }
    }

    match failure {
        Some(message) => Err(message),
        None => Ok(worst_ok),
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
}

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

/// Reads one upstream `test_data_set_*` directory into `(inputs, outputs)`.
///
/// **Globbed, never templated.** Filenames inside these directories are not
/// uniform upstream: `test_voice_commands/test_data_set_0/` holds `input_0.pb`
/// and `output_0.pb`, while `squeezenet/test_data_set_0/` holds
/// `test_data_0_input.pb` and `test_data_0_output.pb`. Building a name from a
/// pattern works for one and silently finds nothing for the other, so this
/// reads whatever `.pb` files are there and classifies them by substring.
///
/// Ordering is by the first run of digits in the filename, numerically — not
/// lexicographically, which would put `input_10.pb` before `input_2.pb`.
fn read_test_data_set(dir: &Path) -> (Vec<TensorProto>, Vec<TensorProto>) {
    let mut inputs: Vec<(usize, TensorProto)> = Vec::new();
    let mut outputs: Vec<(usize, TensorProto)> = Vec::new();

    let entries =
        fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("pb") {
            continue;
        }
        let name = path
            .file_name()
            .expect("a file with an extension has a name")
            .to_string_lossy()
            .into_owned();
        let bytes =
            fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let tensor =
            TensorProto::decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

        let ordinal = ordinal_in(&name);
        if name.contains("input") {
            inputs.push((ordinal, tensor));
        } else if name.contains("output") {
            outputs.push((ordinal, tensor));
        } else {
            panic!(
                "{name}: a .pb in a test_data_set directory that is neither an input nor an output"
            );
        }
    }

    inputs.sort_by_key(|(ordinal, _)| *ordinal);
    outputs.sort_by_key(|(ordinal, _)| *ordinal);
    assert!(!inputs.is_empty(), "no input .pb in {}", dir.display());
    assert!(!outputs.is_empty(), "no output .pb in {}", dir.display());

    (
        inputs.into_iter().map(|(_, t)| t).collect(),
        outputs.into_iter().map(|(_, t)| t).collect(),
    )
}

/// The first run of decimal digits in `name`, as a number.
///
/// `input_0.pb` and `test_data_0_input.pb` both yield 0, which is the point:
/// the ordinal is in a different place in the two upstream conventions.
fn ordinal_in(name: &str) -> usize {
    let digits: String = name
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(char::is_ascii_digit)
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("{name}: no ordinal in the filename"))
}

// ---------------------------------------------------------------------------
// Just enough protobuf to read an ONNX TensorProto
// ---------------------------------------------------------------------------

/// A decoded ONNX `TensorProto`.
///
/// Hand-decoded rather than pulled in through `prost`/`protobuf` plus the
/// generated `onnx.proto3`: the two messages this suite reads use six field
/// numbers between them, and a build-time protobuf toolchain is a much larger
/// thing to add to a crate whose whole point is a small, auditable dependency
/// surface.
///
/// Field numbers are from ONNX's `onnx.proto`:
/// `1 dims` (repeated int64), `2 data_type` (int32), `4 float_data`
/// (repeated float), `7 int64_data` (repeated int64), `8 name` (string),
/// `9 raw_data` (bytes). `raw_data` is documented as little-endian, which is
/// what `from_le_bytes` below assumes.
#[derive(Debug, Clone, PartialEq)]
struct TensorProto {
    name: String,
    dims: Vec<i64>,
    data: TensorData,
}

#[derive(Debug, Clone, PartialEq)]
enum TensorData {
    Float(Vec<f32>),
    Int64(Vec<i64>),
}

impl TensorProto {
    /// ONNX `TensorProto.DataType.FLOAT`.
    const FLOAT: u64 = 1;
    /// ONNX `TensorProto.DataType.INT64`.
    const INT64: u64 = 7;

    fn floats(&self) -> &[f32] {
        match &self.data {
            TensorData::Float(v) => v,
            TensorData::Int64(_) => {
                panic!("{}: expected a FLOAT tensor, found INT64", self.name)
            }
        }
    }

    fn decode(buf: &[u8]) -> Result<Self, String> {
        let mut name = String::new();
        let mut dims: Vec<i64> = Vec::new();
        let mut data_type: u64 = 0;
        let mut raw: Option<&[u8]> = None;
        let mut floats: Vec<f32> = Vec::new();
        let mut int64s: Vec<i64> = Vec::new();

        let mut pos = 0usize;
        while pos < buf.len() {
            let key = varint(buf, &mut pos)?;
            let (field, wire) = (key >> 3, key & 7);
            match (field, wire) {
                // dims: packed, or one varint per occurrence
                (1, 0) => dims.push(varint(buf, &mut pos)? as i64),
                (1, 2) => {
                    let end = length_delimited_end(buf, &mut pos)?;
                    while pos < end {
                        dims.push(varint(buf, &mut pos)? as i64);
                    }
                }
                (2, 0) => data_type = varint(buf, &mut pos)?,
                // float_data
                (4, 5) => floats.push(f32::from_le_bytes(fixed::<4>(buf, &mut pos)?)),
                (4, 2) => {
                    let end = length_delimited_end(buf, &mut pos)?;
                    while pos < end {
                        floats.push(f32::from_le_bytes(fixed::<4>(buf, &mut pos)?));
                    }
                }
                // int64_data
                (7, 0) => int64s.push(varint(buf, &mut pos)? as i64),
                (7, 2) => {
                    let end = length_delimited_end(buf, &mut pos)?;
                    while pos < end {
                        int64s.push(varint(buf, &mut pos)? as i64);
                    }
                }
                // name
                (8, 2) => {
                    let end = length_delimited_end(buf, &mut pos)?;
                    name = String::from_utf8(buf[pos..end].to_vec())
                        .map_err(|e| format!("name is not UTF-8: {e}"))?;
                    pos = end;
                }
                // raw_data
                (9, 2) => {
                    let end = length_delimited_end(buf, &mut pos)?;
                    raw = Some(&buf[pos..end]);
                    pos = end;
                }
                // Anything else in the message is skipped by wire type. A
                // TensorProto carries segment/doc_string/external_data fields
                // this suite has no use for, and skipping them by shape is what
                // makes that safe.
                (_, 0) => {
                    varint(buf, &mut pos)?;
                }
                (_, 1) => pos += 8,
                (_, 2) => pos = length_delimited_end(buf, &mut pos)?,
                (_, 5) => pos += 4,
                (_, other) => return Err(format!("unsupported protobuf wire type {other}")),
            }
        }

        let data = match (data_type, raw) {
            (Self::FLOAT, Some(raw)) => {
                if raw.len() % 4 != 0 {
                    return Err(format!("raw_data of {} bytes is not f32-sized", raw.len()));
                }
                TensorData::Float(
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            }
            (Self::FLOAT, None) => TensorData::Float(floats),
            (Self::INT64, Some(raw)) => {
                if raw.len() % 8 != 0 {
                    return Err(format!("raw_data of {} bytes is not i64-sized", raw.len()));
                }
                TensorData::Int64(
                    raw.chunks_exact(8)
                        .map(|c| {
                            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        })
                        .collect(),
                )
            }
            (Self::INT64, None) => TensorData::Int64(int64s),
            (other, _) => {
                return Err(format!(
                    "TensorProto data_type {other} is not one this test reads (FLOAT or INT64)"
                ));
            }
        };

        let declared: i64 = dims.iter().product();
        let present = match &data {
            TensorData::Float(v) => v.len(),
            TensorData::Int64(v) => v.len(),
        };
        if declared < 0 || declared as usize != present {
            return Err(format!(
                "dims {dims:?} declare {declared} elements but {present} are present"
            ));
        }

        Ok(TensorProto { name, dims, data })
    }
}

/// Reads a base-128 varint, advancing `pos`.
fn varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *buf
            .get(*pos)
            .ok_or_else(|| format!("truncated varint at byte {}", *pos))?;
        *pos += 1;
        result |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 63 {
            return Err(format!("varint longer than 64 bits at byte {}", *pos));
        }
    }
}

/// Reads a length prefix and returns the end offset of the payload, leaving
/// `pos` at its start.
fn length_delimited_end(buf: &[u8], pos: &mut usize) -> Result<usize, String> {
    let len = varint(buf, pos)? as usize;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| format!("length {len} overflows at byte {}", *pos))?;
    if end > buf.len() {
        return Err(format!(
            "length-delimited field runs to {end}, past the {} byte message",
            buf.len()
        ));
    }
    Ok(end)
}

/// Reads `N` fixed bytes, advancing `pos`.
fn fixed<const N: usize>(buf: &[u8], pos: &mut usize) -> Result<[u8; N], String> {
    let end = *pos + N;
    if end > buf.len() {
        return Err(format!("truncated {N}-byte field at {}", *pos));
    }
    let mut out = [0u8; N];
    out.copy_from_slice(&buf[*pos..end]);
    *pos = end;
    Ok(out)
}
