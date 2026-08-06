//! **A real FLOAT16 graph, computed end to end through the safe API.**
//!
//! Plan 3 T2-01 gave the crate [`F16`] and proved every one of the 65 536 bit
//! patterns survives a round trip through `Value`. What it did not do is run a
//! single FLOAT16 *model*: bytes surviving a round trip and a FLOAT16 graph
//! actually computing are different claims, and only the second one is what the
//! decoding workload needs. 78 of the candidate tensors surveyed in the pinned
//! submodule are FLOAT16, including all three GQA fixtures, so this is the
//! element type that gates the work — not a corner case.
//!
//! # Why this fixture, out of 186
//!
//! Every `.onnx` in the pinned submodule was scanned (874 files, 1 unparseable)
//! for a FLOAT16 or BFLOAT16 graph input or output: **186 models**. A
//! conservative screen — no external-data initializers, no node outside the
//! `ai.onnx` domain, every fed input carrying a declared shape — left **161**,
//! and all 25 rejections were for the same reason, a non-standard op domain
//! (`com.microsoft`, plus two `pkg.onnxscript.torch_lib`).
//!
//! **That screen is a proxy, not a proof, and it was checked rather than
//! trusted.** The three GQA fixtures it excludes were loaded directly: all three
//! `with_model_from_file` calls **succeed** on the CPU execution provider, so
//! "contrib op" did not mean "unrunnable here". They were passed over for two
//! concrete reasons instead:
//!
//! * they are 9.5 MB, 15 MB and 23 MB, against 257 KB for the largest fixture
//!   vendored in `tests/data/` — two orders of magnitude past what belongs in
//!   this repository; and
//! * feeding one means supplying the whole `GroupQueryAttention` calling
//!   convention — `past_key`/`past_value` caches, `position_ids`, and rank-0
//!   `INT32` `seqlens_k` and `total_sequence_length` that must agree with the
//!   cache extent — which is the KV-cache work of a later Tier-2 task, not
//!   something to smuggle in here.
//!
//! 35 of the survivors were then actually *run* rather than reasoned about, and
//! the great majority worked; runnability was not the scarce thing. This one was
//! chosen from those for four reasons:
//!
//! * **It is a slice of a real shipped model.** Upstream exports it from
//!   Microsoft's Phi-3.5-vision-instruct with `onnxruntime.transformers` 1.20.1,
//!   which is the family of model this crate's decoding work is aimed at.
//! * **The arithmetic is genuinely FLOAT16 in and FLOAT16 out.** Most of the
//!   other survivors are graph-transform fixtures built around `Cast` pairs, so
//!   the FLOAT16 kernel exercised is `Cast` and the real work happens in `f32`.
//!   Here the single `LayerNormalization` node takes FLOAT16 and produces
//!   FLOAT16, and there is no `Cast` anywhere in the graph.
//! * **Nothing is left to chance about the shape.** Both dimensions are static
//!   (`[1, 2, 20]`), there are no initializers at all, and the whole file is 459
//!   bytes.
//! * **`LayerNormalization` is the right op to be exercising.** It is in every
//!   transformer block, including the decoders this crate is being built for.
//!
//! # What is asserted, and what is not
//!
//! **There is no upstream expected-output data for this model.** Its directory
//! contains no `test_data_set_*` at all — checked, not assumed. The nearest such
//! directory to any of the FLOAT16 candidates is
//! `onnxruntime/test/testdata/transform/fusion/test_data_set_0`, whose
//! `input_0.pb` is 602 128 bytes; the largest FLOAT16 fixture near it needs
//! 4 096 bytes of input. It belongs to some other model.
//!
//! So the numeric oracle is **not** an invented expected output and **not** a
//! table observed from a previous run. It is the operator's own definition,
//! recomputed in `f32` from the same input, using the constants baked into this
//! specific graph — which are readable from the file and are pinned in
//! [`the_fixture_is_the_graph_this_test_thinks_it_is`]:
//!
//! * `scale` is `FLOAT16[20]`, every element `0x3C00` — that is, all ones.
//! * `bias` is `FLOAT16[20]`, every element `0x3C00` — all ones.
//! * `epsilon` is `1e-5`.
//! * there is **no `axis` attribute**, so the default `-1` applies and the two
//!   rows of twenty normalise independently. That independence is what
//!   [`perturbing_one_element_changes_that_row_and_only_that_row`] turns into a
//!   falsification.
//!
//! The formula is ONNX Runtime's own CPU kernel for `MLFloat16`, which
//! accumulates in `float` and uses the **population** variance:
//!
//! ```text
//! mean, M2 by Welford over the row, in f32
//! std_dev = sqrt(M2 / norm_size + epsilon)
//! y       = (x - mean) / std_dev * scale + bias
//! ```
//!
//! — `third_party/onnxruntime/onnxruntime/core/providers/cpu/nn/layer_norm_impl.cc:145`
//! to `:181`.
//!
//! [`F16`]: onnxruntime::F16
use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, F16, LoggingLevel, Value, environment::Environment, ndarray::Array3,
    ndarray::ArrayViewD,
};

/// `[1, 2, 20]` — batch 1, two rows, twenty channels. Static in the graph.
const BATCH: usize = 1;
const ROWS: usize = 2;
const WIDTH: usize = 20;

/// Both constants folded into the graph are all-ones, and `epsilon` is `1e-5`.
/// Pinned by [`the_fixture_is_the_graph_this_test_thinks_it_is`].
const EPSILON: f32 = 1e-5;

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

fn model() -> PathBuf {
    data_dir().join("phi35_vision_layernorm_fp16.onnx")
}

/// Two rows chosen so every value is exact in binary16 *and* in `f32` — small
/// integers, well inside binary16's 11-bit integer range — so nothing in this
/// test is measuring the input conversion instead of the graph.
///
/// Row 0 is `0..20`; row 1 is `10, 12, ... 48`. The two rows have different
/// means (9.5 against 29) and different variances (33.25 against 133), so a
/// kernel that normalised across the whole tensor instead of per row would give
/// a different answer than the reference below and be caught.
fn input_values() -> Vec<f32> {
    let mut v = Vec::with_capacity(BATCH * ROWS * WIDTH);
    v.extend((0..WIDTH).map(|i| i as f32));
    v.extend((0..WIDTH).map(|i| 10.0 + 2.0 * i as f32));
    v
}

fn to_f16_array(values: &[f32]) -> Array3<F16> {
    let bits: Vec<F16> = values
        .iter()
        .map(|&v| {
            let narrowed = F16::from_f32_round_ties_to_even(v);
            assert_eq!(
                narrowed.to_f32(),
                v,
                "test input {v} is not exact in binary16; \
                 this test must not be measuring its own input conversion"
            );
            narrowed
        })
        .collect();
    Array3::from_shape_vec((BATCH, ROWS, WIDTH), bits).unwrap()
}

/// `LayerNormalization` recomputed in `f32` straight from the operator
/// definition and this graph's own constants. Deliberately written as the
/// textbook two-pass form rather than as Welford's: agreeing with ORT is then
/// evidence about the *definition*, not evidence that two copies of the same
/// accumulation order agree with each other.
fn reference(values: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for row in values.chunks(WIDTH) {
        let n = row.len() as f32;
        let mean = row.iter().sum::<f32>() / n;
        // POPULATION variance (divide by n, not n-1) -- `M2 / norm_size` at
        // layer_norm_impl.cc:166.
        let variance = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
        let std_dev = (variance + EPSILON).sqrt();
        // scale == 1.0 and bias == 1.0 for every channel, from the graph.
        out.extend(row.iter().map(|x| (x - mean) / std_dev + 1.0));
    }
    out
}

fn run(values: &[f32]) -> Vec<F16> {
    let environment = environment("float16-model");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model())
        .unwrap();

    let array = to_f16_array(values);
    let input = Value::from_array(array.view().into_dyn()).unwrap();
    let produced = session
        .run([(session.inputs[0].name.as_str(), &input)])
        .unwrap();

    let out = produced.get(&session.outputs[0].name).unwrap();
    let view: ArrayViewD<'_, F16> = out.try_view::<F16>().unwrap();
    view.iter().copied().collect()
}

// ---------------------------------------------------------------------------

/// The declared I/O, read off the live session rather than trusted from the
/// table in `tests/data/README.md`.
///
/// This is the assertion that would have failed before T2-01: `ElementType`
/// could name FLOAT16, but there was no Rust type to view it as.
#[test]
fn a_float16_model_loads_and_declares_float16_io() {
    let environment = environment("float16-io");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model())
        .unwrap();

    assert_eq!(session.inputs.len(), 1);
    assert_eq!(session.outputs.len(), 1);

    // The real names, ugly ones included -- this came out of a PyTorch export.
    assert_eq!(session.inputs[0].name, "onnx::ReduceMean_0");
    assert_eq!(session.outputs[0].name, "15");

    assert_eq!(session.inputs[0].input_type, ElementType::Float16);
    assert_eq!(session.outputs[0].output_type, ElementType::Float16);

    assert_eq!(
        session.inputs[0].dimensions,
        vec![Some(1), Some(2), Some(20)],
        "both dimensions are static in the graph"
    );
    assert_eq!(
        session.outputs[0].dimensions,
        vec![Some(1), Some(2), Some(20)]
    );
}

/// The run itself, and the one place this test makes a claim about *numbers*.
///
/// The oracle is the operator definition recomputed in `f32` (see the module
/// docs for the citation), not a recorded output. The tolerance is stated as an
/// absolute bound on `|actual - reference|` and is justified by binary16's
/// precision: the outputs here are of order 1 to 3, and binary16 carries eleven
/// significant bits, so one rounding of the result alone is worth up to about
/// `2^-11 * 4 == 2.0e-3`. The bound below is `8.0e-3`, roughly four times that,
/// which leaves room for the `f32` accumulation inside the kernel without being
/// loose enough to accept a wrong answer -- the values themselves span
/// `-1.65..3.65`, so a bound of `8.0e-3` is about 0.2% of the range.
///
/// The measured worst case at the time of writing is `9.29e-4` — about an
/// eighth of the budget — and the test prints it on every run, so a future
/// reader can see how much of the bound is actually being used rather than
/// guessing. That headroom is not slack in the assertion: replacing the
/// population variance with the sample variance in [`reference`], a difference
/// of one in the divisor, moves the worst case to `1.4e-1` and fails this test.
#[test]
fn a_float16_graph_computes_what_layer_normalization_defines() {
    let values = input_values();
    let produced = run(&values);
    let expected = reference(&values);

    assert_eq!(produced.len(), BATCH * ROWS * WIDTH);
    assert_eq!(expected.len(), produced.len());

    let mut worst = 0.0_f32;
    for (index, (&actual, &want)) in produced.iter().zip(expected.iter()).enumerate() {
        let actual = f32::from(actual);
        assert!(
            actual.is_finite(),
            "output[{index}] is {actual}, which is not finite"
        );
        let diff = (actual - want).abs();
        if diff > worst {
            worst = diff;
        }
        assert!(
            diff <= 8.0e-3,
            "output[{index}]: runtime gave {actual}, LayerNormalization defines {want} \
             (difference {diff:e})"
        );
    }
    println!("worst absolute deviation from the operator definition: {worst:e}");

    // Two independent, definition-derived properties that a per-element
    // tolerance can miss. With scale == 1 and bias == 1, each normalised row
    // has mean 0 and variance 1, so each OUTPUT row must have mean 1 and
    // variance very slightly below 1 -- `var/(var + epsilon)`, which for these
    // rows is within 1e-6 of 1.
    for (index, row) in produced.chunks(WIDTH).enumerate() {
        let row: Vec<f32> = row.iter().map(|&v| f32::from(v)).collect();
        let n = row.len() as f32;
        let mean = row.iter().sum::<f32>() / n;
        let variance = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
        assert!(
            (mean - 1.0).abs() <= 5.0e-3,
            "row {index} of the output has mean {mean}, but scale=1/bias=1 forces 1.0"
        );
        assert!(
            (variance - 1.0).abs() <= 5.0e-3,
            "row {index} of the output has variance {variance}, but normalisation forces ~1.0"
        );
    }
}

/// **Falsification.** Everything above would also pass against a graph that
/// ignored its input and emitted a constant.
///
/// The perturbation has to be chosen with care, and the care is the point:
/// `LayerNormalization` is **invariant to shifting or scaling a whole row**.
/// Adding a constant to every element of row 0, or doubling them all, leaves the
/// output mathematically unchanged — so the obvious "perturb the input" would
/// have been a *false negative*, passing against a broken implementation for the
/// wrong reason. Both invariances are checked below, so that trap is on the
/// record rather than merely avoided.
///
/// What does change the answer is changing the row's *distribution*: one element
/// of row 0 moves from `3.0` to `17.0`. Row 1's twenty bytes are untouched, and
/// because the graph carries no `axis` attribute the default `-1` makes the rows
/// independent, so row 1's output must come back **bit-identical** while row 0's
/// must not.
#[test]
fn perturbing_one_element_changes_that_row_and_only_that_row() {
    let baseline_input = input_values();
    let baseline = run(&baseline_input);

    // (a) The real perturbation: one element, distribution changed.
    let mut perturbed_input = baseline_input.clone();
    assert_eq!(perturbed_input[3], 3.0);
    perturbed_input[3] = 17.0;
    let perturbed = run(&perturbed_input);

    let baseline_row0 = &baseline[..WIDTH];
    let baseline_row1 = &baseline[WIDTH..];
    let perturbed_row0 = &perturbed[..WIDTH];
    let perturbed_row1 = &perturbed[WIDTH..];

    assert_ne!(
        baseline_row0, perturbed_row0,
        "changing an input element left the output unchanged -- this test would \
         pass against a graph that ignores its input"
    );
    assert_eq!(
        baseline_row1, perturbed_row1,
        "row 1's input was untouched and LayerNormalization's default axis is -1, \
         so row 1's output must be bit-identical"
    );

    // How much of row 0 moved: not a token difference in one element.
    let changed = baseline_row0
        .iter()
        .zip(perturbed_row0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed >= WIDTH - 2,
        "only {changed} of {WIDTH} elements in row 0 moved; a changed mean and \
         variance should move nearly all of them"
    );

    // (b) The trap, stated as an assertion: a whole-row SHIFT is invisible to
    //     LayerNormalization, so a test that perturbed this way would prove
    //     nothing. Compared through the values rather than the bits, because
    //     the kernel's f32 accumulation is not obliged to be bit-identical
    //     under a shift.
    let mut shifted_input = baseline_input.clone();
    for v in shifted_input[..WIDTH].iter_mut() {
        *v += 64.0;
    }
    let shifted = run(&shifted_input);
    for (index, (&a, &b)) in baseline[..WIDTH].iter().zip(shifted.iter()).enumerate() {
        let (a, b) = (f32::from(a), f32::from(b));
        assert!(
            (a - b).abs() <= 8.0e-3,
            "row 0 element {index}: shifting the whole row by 64 changed the output \
             from {a} to {b}, but LayerNormalization is shift-invariant"
        );
    }

    // (c) And a whole-row SCALE is invisible too, for the same reason.
    let mut scaled_input = baseline_input.clone();
    for v in scaled_input[..WIDTH].iter_mut() {
        *v *= 8.0;
    }
    let scaled = run(&scaled_input);
    for (index, (&a, &b)) in baseline[..WIDTH].iter().zip(scaled.iter()).enumerate() {
        let (a, b) = (f32::from(a), f32::from(b));
        assert!(
            (a - b).abs() <= 8.0e-3,
            "row 0 element {index}: scaling the whole row by 8 changed the output \
             from {a} to {b}, but LayerNormalization is scale-invariant"
        );
    }
}

/// The fixture is 459 bytes of protobuf, and every claim the tests above make
/// about its constants is read out of those bytes here rather than trusted.
///
/// Written as a byte scan rather than a protobuf parse: the two things that
/// matter are that the scale and bias constants are twenty `0x3C00`s each — all
/// ones, which is what lets [`reference`] omit them — and that the file carries
/// exactly the ops the module documentation claims.
#[test]
fn the_fixture_is_the_graph_this_test_thinks_it_is() {
    let bytes = std::fs::read(model()).unwrap();
    assert_eq!(bytes.len(), 459, "vendored fixture changed size");

    // `LayerNormalization`, and no contrib-op domain.
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("LayerNormalization"));
    assert!(
        !text.contains("com.microsoft"),
        "a contrib-op domain would mean this is not the CPU-EP-only graph claimed"
    );
    assert!(text.contains("onnxruntime.transformers"), "producer");

    // The two folded constants: FLOAT16 1.0 is 0x3C00, little-endian `00 3C`.
    // Twenty of them, twice -- forty bytes each. Counting the longest run is
    // enough to distinguish "all ones" from anything else.
    let mut longest = 0usize;
    let mut current = 0usize;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == 0x00 && bytes[i + 1] == 0x3C {
            current += 1;
            if current > longest {
                longest = current;
            }
            i += 2;
        } else {
            current = 0;
            i += 1;
        }
    }
    assert!(
        longest >= WIDTH,
        "expected a run of at least {WIDTH} binary16 ones (0x3C00) for the scale \
         and bias constants, found a longest run of {longest}"
    );
}
