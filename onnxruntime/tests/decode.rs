//! **A KV-cache decode loop, on a real 12-layer decoder, through the safe API.**
//!
//! Every other Tier-2 piece is a capability in isolation: `F16` round-trips,
//! `RunOptions` cancels, `from_vec` moves a buffer in, `run_into` writes into
//! one the caller owns, `IoBinding` aliases a tensor across the input/output
//! boundary. This file is the one that puts them in the shape the crate exists
//! for — feed a token, get a cache back, feed that cache in as the next step's
//! past, repeat — and asserts what has to hold for that to be a decode loop
//! rather than twelve unrelated inferences.
//!
//! # There is no numeric oracle here, and that is measured, not assumed
//!
//! `gpt2_past.onnx` has **no `test_data_set_*` directory beside it** — the
//! vendoring script looked, and found zero
//! (`.scripts/100-D_vendor_gpt2_fixtures.out.txt`). `gpt2_past_mask_one_layer.onnx`
//! *does* sit next to one, and it belongs to something else: that directory's
//! `input_0.pb` is a `FLOAT [1, 3, 224, 224]` image tensor and its `output_0.pb`
//! is `FLOAT [1, 802816]`, in a directory shared by 245 `.onnx` files, while this
//! fixture's only tensor input is `INT64` token ids
//! (`.scripts/101-D_inspect_vendored_fixtures.out.txt`). Checked, not assumed.
//!
//! **So no expected output is stated anywhere in this file, and none is
//! invented.** Not one number produced by either model is compared against a
//! constant. What is asserted is structure — shapes, growth, carry-forward,
//! acceptance, refusal — plus two comparisons of the model against *itself under
//! a different input*, which is a difference test and not an oracle.
//!
//! Concretely, the values in `last_state` and in every `present_N` are
//! **unverified**. Nothing here says they are right; there is nothing in-tree to
//! say it against.
//!
//! # The invariant
//!
//! For every layer `N`, at every step:
//!
//! ```text
//! present_N.shape[3] == past_N.shape[3] + new_tokens
//! ```
//!
//! Axis 3 is the sequence axis: `past_N` is declared
//! `FLOAT [2, batch_size, 2, seq_len, 2]` and `present_N`
//! `FLOAT [2, batch_size, 2, seq_len_plus_1, 2]`, read out of the file itself.
//! Axis 0 is the key/value pair, axis 2 the attention heads, axis 4 the head
//! size; those three must not move, and that is asserted too.
//!
//! It is asserted for **all twelve layers**, not for layer 0 with the other
//! eleven assumed to follow. A graph-transform bug that dropped one layer's
//! cache would be invisible to a layer-0-only check, and twelve is the entire
//! reason this fixture was chosen over a one-layer toy.
//!
//! `new_tokens` is only ever 1 on `gpt2_past.onnx` — it declares `input_ids` as
//! `INT64 [batch_size, 1]`, so the general form of the invariant and the special
//! case `+ 1` are indistinguishable there. `gpt2_past_mask_one_layer.onnx` is what
//! separates them: its `input_ids` is `[batch_size, seq_len]`, so
//! [`mask_and_positions_grow_with_the_cache`] prefills **three** tokens and the
//! `+ new_tokens` form has to be right for the first step to pass.
//!
//! # Would this pass against a model that ignored its `past` inputs?
//!
//! The shape invariant alone: **no, but only barely**. A model that ignored
//! `past` would emit `present_N` with `shape[3] == new_tokens`, which stops
//! matching `past + new_tokens` from step 1 onwards. That is a real check, but it
//! is a check on arithmetic the model does about a *shape*, and a model could
//! satisfy it while discarding every number in the cache. Two further tests close
//! that:
//!
//! * [`each_step_carries_the_previous_cache_forward_unchanged`] — every element
//!   of the `past` handed in reappears, bit-identical, at the same index of
//!   `present`, for all twelve layers at every step. A model that regenerated the
//!   cache instead of concatenating onto it fails this.
//! * [`the_cache_contents_reach_the_computation_not_only_its_shape`] — the same
//!   token, the same cache *shape*, different cache *contents* produces a
//!   different `last_state`. A model that read only the extent of `past` fails
//!   this.
//!
//! And [`feeding_the_same_past_twice_does_not_grow_the_cache`] is the control in
//! the other direction: it shows the growth assertion is capable of failing, so a
//! pass means the feedback wiring is right rather than that the assertion is
//! vacuous.
//!
//! # The eight-step ceiling is tested, not avoided
//!
//! `gpt2_past.onnx` accepts exactly **8 steps** — `past_seq_len` 0 through 8 — and
//! refuses the ninth. [`eight_steps_is_this_fixtures_ceiling`] runs all eight and
//! then asserts the refusal, with the runtime's own message. A loop that merely
//! stopped at seven would look identical to a loop that stopped early for no
//! reason, and this repository has already been bitten once by exactly that: an
//! earlier probe's hardcoded `1..=7` bound coincided with the real limit and hid
//! itself.
//!
//! [`F16`]: onnxruntime::F16
use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, GraphOptimizationLevel, LoggingLevel, OrtApiError, OrtError, Value,
    environment::Environment, outputs::Outputs, session::Session,
};

/// The twelve transformer blocks the fixture carries, and the whole reason it
/// was picked: the invariant is asserted for every one of them.
const LAYERS: usize = 12;

/// `past_N` / `present_N` are `[key_and_value, batch, heads, seq, head_size]`.
/// Only `seq` may move between a step's input and its output.
const KV: usize = 2;
const BATCH: usize = 1;
const HEADS: usize = 2;
const HEAD_SIZE: usize = 2;
/// Axis 3 of a `past_N`/`present_N` tensor — the one the cache grows along.
const SEQ_AXIS: usize = 3;

/// `gpt2_past.onnx` declares `input_ids` as `INT64 [batch_size, 1]`, so a step
/// can never present more than one new token to it.
const NEW_TOKENS_PER_STEP: i64 = 1;

/// `wte.weight_resize` is `FLOAT [20, 4]`, so a token id must be in `0..20`.
/// Read out of the file, `.scripts/101-D_inspect_vendored_fixtures.out.txt`.
const TOKEN: i64 = 5;

/// 8 accepted steps take `past_seq_len` from 0 to 8; the 9th is refused.
/// [`eight_steps_is_this_fixtures_ceiling`] proves both halves.
const ACCEPTED_STEPS: usize = 8;

const PAST: [&str; LAYERS] = [
    "past_0", "past_1", "past_2", "past_3", "past_4", "past_5", "past_6", "past_7", "past_8",
    "past_9", "past_10", "past_11",
];

const PRESENT: [&str; LAYERS] = [
    "present_0",
    "present_1",
    "present_2",
    "present_3",
    "present_4",
    "present_5",
    "present_6",
    "present_7",
    "present_8",
    "present_9",
    "present_10",
    "present_11",
];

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

fn session<'e>(environment: &'e Environment, file: &str) -> Session<'e> {
    environment
        .new_session_builder()
        .unwrap()
        .with_optimization_level(GraphOptimizationLevel::Basic)
        .unwrap()
        .with_number_threads(1)
        .unwrap()
        .with_model_from_file(data_dir().join(file))
        .unwrap()
}

/// One `input_ids` tensor, `INT64 [1, 1]`.
fn token(id: i64) -> Value {
    Value::from_vec(vec![id], [BATCH, 1]).unwrap()
}

/// An all-zero `past_N` holding `seq` positions. `seq == 0` is a genuinely empty
/// tensor — no elements at all — which is what step 0 of a decode feeds.
fn empty_cache(seq: usize) -> Value {
    let elements = KV * BATCH * HEADS * seq * HEAD_SIZE;
    Value::from_vec(vec![0.0_f32; elements], [KV, BATCH, HEADS, seq, HEAD_SIZE]).unwrap()
}

/// Twelve of them, one per layer.
fn empty_caches(seq: usize) -> Vec<Value> {
    (0..LAYERS).map(|_| empty_cache(seq)).collect()
}

/// The step-0 run: one token, twelve empty pasts.
fn prefill(session: &Session<'_>, ids: &Value, seeds: &[Value]) -> Outputs {
    let mut inputs: Vec<(&str, &Value)> = Vec::with_capacity(LAYERS + 1);
    inputs.push(("input_ids", ids));
    for (name, seed) in PAST.iter().zip(seeds.iter()) {
        inputs.push((name, seed));
    }
    session.run(inputs).unwrap()
}

/// One decode step: feed `previous`'s `present_N` straight back in as `past_N`.
///
/// The caches are **borrowed out of the previous step's [`Outputs`]**, not copied
/// — `Session::run` takes `&Value`, and an inference output is a `Value` like any
/// other, so the loop hands the runtime back the very tensors it just produced.
fn decode_step(
    session: &Session<'_>,
    ids: &Value,
    previous: &Outputs,
) -> Result<Outputs, OrtError> {
    let mut inputs: Vec<(&str, &Value)> = Vec::with_capacity(LAYERS + 1);
    inputs.push(("input_ids", ids));
    for (past_name, present_name) in PAST.iter().zip(PRESENT.iter()) {
        inputs.push((past_name, previous.get(present_name)?));
    }
    session.run(inputs)
}

fn shape_of(outputs: &Outputs, name: &str) -> Vec<i64> {
    outputs.get(name).unwrap().shape().unwrap()
}

/// `present.shape == past.shape` on every axis but the sequence one, where it is
/// longer by exactly `new_tokens`.
fn assert_grew_by(past: &[i64], present: &[i64], new_tokens: i64, what: &str) {
    assert_eq!(
        past.len(),
        present.len(),
        "{what}: rank changed, {past:?} -> {present:?}"
    );
    assert_eq!(
        present[SEQ_AXIS],
        past[SEQ_AXIS] + new_tokens,
        "{what}: sequence axis, {past:?} -> {present:?}"
    );
    for (axis, (before, after)) in past.iter().zip(present.iter()).enumerate() {
        if axis == SEQ_AXIS {
            continue;
        }
        assert_eq!(
            before, after,
            "{what}: axis {axis} moved, {past:?} -> {present:?}"
        );
    }
}

/// Does every element of `past` reappear, unchanged, at the same index of
/// `present`?
///
/// This is what "the cache was carried forward" means concretely, and it is
/// exact equality on `f32` bit patterns rather than an epsilon comparison: a
/// concatenation copies bytes, so anything but exact equality would mean the
/// values had been recomputed.
fn prefix_is_carried_forward(past: &Value, present: &Value) -> bool {
    let past_shape = past.shape().unwrap();
    let old = past.try_view::<f32>().unwrap();
    let new = present.try_view::<f32>().unwrap();
    let seq = past_shape[SEQ_AXIS] as usize;

    for kv in 0..past_shape[0] as usize {
        for batch in 0..past_shape[1] as usize {
            for head in 0..past_shape[2] as usize {
                for position in 0..seq {
                    for element in 0..past_shape[4] as usize {
                        let index = [kv, batch, head, position, element];
                        if old[index] != new[index] {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// The fixture is the graph these tests think it is
// ---------------------------------------------------------------------------

/// Every name, element type and declared shape this file depends on, read back
/// out of the live session rather than trusted from the table in
/// `tests/data/README.md`.
///
/// If the vendored bytes are ever replaced by a different model, this is the
/// test that says so, instead of eleven others failing in ways that look like
/// crate bugs.
#[test]
fn the_fixture_is_the_graph_this_test_thinks_it_is() {
    let environment = environment("decode_fixture");
    let session = session(&environment, "gpt2_past.onnx");

    // 1 token stream + 12 caches in; 1 hidden state + 12 caches out.
    assert_eq!(session.inputs.len(), LAYERS + 1);
    assert_eq!(session.outputs.len(), LAYERS + 1);

    assert_eq!(session.inputs[0].name, "input_ids");
    assert_eq!(session.inputs[0].input_type, ElementType::Int64);
    // `[batch_size, 1]`: the batch is dynamic, and a step is exactly one token.
    assert_eq!(session.inputs[0].dimensions, vec![None, Some(1)]);

    // `[2, batch_size, 2, seq_len, 2]` -- key/value, batch, heads, sequence,
    // head size. Only batch and sequence are dynamic.
    let cache_shape = vec![Some(2), None, Some(2), None, Some(2)];
    for (input, expected) in session.inputs[1..].iter().zip(PAST.iter()) {
        assert_eq!(&input.name, expected);
        assert_eq!(input.input_type, ElementType::Float);
        assert_eq!(input.dimensions, cache_shape, "{expected}");
    }

    assert_eq!(session.outputs[0].name, "last_state");
    assert_eq!(session.outputs[0].output_type, ElementType::Float);
    // `[batch_size, seq_len_plus_1, 4]` -- the hidden width is 4 in this toy.
    assert_eq!(
        session.outputs[0].dimensions,
        vec![None, None, Some(4)],
        "last_state"
    );

    for (output, expected) in session.outputs[1..].iter().zip(PRESENT.iter()) {
        assert_eq!(&output.name, expected);
        assert_eq!(output.output_type, ElementType::Float);
        assert_eq!(output.dimensions, cache_shape, "{expected}");
    }
}

// ---------------------------------------------------------------------------
// Step 0: the empty past
// ---------------------------------------------------------------------------

/// **A cache with `seq_len == 0` is accepted**, and that is the whole of step 0.
///
/// It is not a degenerate case to be worked around: a decode starts with nothing
/// cached, so the first run of every generation feeds twelve tensors that hold no
/// elements at all. `Value::from_vec(vec![], [2, 1, 2, 0, 2])` describes zero
/// elements, and the runtime takes it.
///
/// After it, every one of the twelve caches holds exactly one position — the
/// token just consumed — which is `0 + new_tokens`, the same invariant every
/// later step obeys.
#[test]
fn an_empty_past_is_accepted_at_step_zero() {
    let environment = environment("decode_step_zero");
    let session = session(&environment, "gpt2_past.onnx");

    let seeds = empty_caches(0);
    for seed in &seeds {
        assert_eq!(seed.shape().unwrap()[SEQ_AXIS], 0);
    }

    let ids = token(TOKEN);
    let outputs = prefill(&session, &ids, &seeds);

    for (present_name, seed) in PRESENT.iter().zip(seeds.iter()) {
        let past = seed.shape().unwrap();
        let present = shape_of(&outputs, present_name);
        assert_grew_by(&past, &present, NEW_TOKENS_PER_STEP, present_name);
    }

    // The hidden state comes back for the one token that was fed.
    assert_eq!(
        shape_of(&outputs, "last_state"),
        vec![BATCH as i64, NEW_TOKENS_PER_STEP, 4]
    );
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

/// **The loop accepts its own output as the next step's input**, and every one of
/// the twelve caches grows by exactly one position per step.
///
/// Seven decode steps after the prefill, which is the fixture's whole runway
/// ([`eight_steps_is_this_fixtures_ceiling`] proves the eighth is refused). At
/// each step the assertion is made for all twelve layers against the shape
/// actually fed in as that layer's `past`, not against a counter this test keeps.
#[test]
fn every_layers_cache_grows_by_exactly_one_token_per_step() {
    let environment = environment("decode_loop");
    let session = session(&environment, "gpt2_past.onnx");

    let ids = token(TOKEN);
    let seeds = empty_caches(0);
    let mut previous = prefill(&session, &ids, &seeds);

    for step in 1..ACCEPTED_STEPS {
        // What this step is about to hand in as `past_N`, per layer.
        let fed: Vec<Vec<i64>> = PRESENT
            .iter()
            .map(|name| shape_of(&previous, name))
            .collect();

        let outputs = decode_step(&session, &ids, &previous).unwrap();

        for (present_name, past) in PRESENT.iter().zip(fed.iter()) {
            let present = shape_of(&outputs, present_name);
            assert_grew_by(
                past,
                &present,
                NEW_TOKENS_PER_STEP,
                &format!("step {step} {present_name}"),
            );
        }

        // The runtime agrees with the arithmetic: after `step` decode steps on
        // top of the prefill, the cache holds `step + 1` positions.
        assert_eq!(
            shape_of(&outputs, "present_0")[SEQ_AXIS],
            step as i64 + NEW_TOKENS_PER_STEP,
            "step {step}"
        );

        previous = outputs;
    }

    assert_eq!(
        shape_of(&previous, "present_11")[SEQ_AXIS],
        ACCEPTED_STEPS as i64,
        "eight accepted steps take the cache to eight positions"
    );
}

/// **Every element handed in as `past` reappears, unchanged, in `present`.**
///
/// The shape invariant on its own is satisfied by any model that emits a tensor
/// one row longer than the one it was given; it says nothing about whether the
/// contents survived. This says it: for all twelve layers, at every step, the
/// first `past_seq_len` positions of `present_N` are bit-identical to `past_N`.
///
/// That is what a KV cache *is* — the new key/value row concatenated onto the
/// ones already there — and a model that recomputed the whole cache from the
/// current token would fail here while passing the shape check.
#[test]
fn each_step_carries_the_previous_cache_forward_unchanged() {
    let environment = environment("decode_carry_forward");
    let session = session(&environment, "gpt2_past.onnx");

    let ids = token(TOKEN);
    let seeds = empty_caches(0);
    let mut previous = prefill(&session, &ids, &seeds);

    for step in 1..ACCEPTED_STEPS {
        let outputs = decode_step(&session, &ids, &previous).unwrap();

        // Both sides are `PRESENT` names, and that is not a copy-paste slip: the
        // tensor fed in as this step's `past_N` IS the previous step's
        // `present_N`, so it is looked up in `previous` under the name it was
        // produced under. Changing the left side to `PAST` would look like the
        // fix and would in fact break the test — `previous` is an `Outputs`, and
        // a model's outputs are named `present_N`; there is no `past_N` key in
        // it to find.
        for (name_it_was_produced_under, present_name) in PRESENT.iter().zip(PRESENT.iter()) {
            let past = previous.get(name_it_was_produced_under).unwrap();
            let present = outputs.get(present_name).unwrap();
            assert!(
                prefix_is_carried_forward(past, present),
                "step {step} {present_name}: the {} cached positions handed in \
                 did not survive into the output",
                past.shape().unwrap()[SEQ_AXIS]
            );
        }

        previous = outputs;
    }
}

/// **The cache's contents reach the computation, not only its extent.**
///
/// Same token, same cache *shape*, different cache *contents*: one run is fed the
/// real cache the prefill produced, the other an all-zero cache of identical
/// shape. If the graph read only `past`'s sequence length, both runs would
/// produce the same `last_state`. They do not.
///
/// This is a difference test between the model and itself, so it needs no
/// expected output and states none. Which of the two answers is *correct* is not
/// claimed here and cannot be, for want of an oracle.
#[test]
fn the_cache_contents_reach_the_computation_not_only_its_shape() {
    let environment = environment("decode_contents_matter");
    let session = session(&environment, "gpt2_past.onnx");

    let ids = token(TOKEN);
    let prefilled = prefill(&session, &ids, &empty_caches(0));

    // One position cached, holding what the prefill actually produced.
    let with_real_cache = decode_step(&session, &ids, &prefilled).unwrap();

    // One position cached, holding zeros. Same shape, by construction.
    let zeros = empty_caches(1);
    for (real_name, zero) in PRESENT.iter().zip(zeros.iter()) {
        assert_eq!(
            shape_of(&prefilled, real_name),
            zero.shape().unwrap(),
            "the two caches must differ only in their contents"
        );
    }
    let with_zero_cache = prefill(&session, &ids, &zeros);

    let real = with_real_cache.get("last_state").unwrap();
    let zeroed = with_zero_cache.get("last_state").unwrap();
    assert_eq!(real.shape().unwrap(), zeroed.shape().unwrap());

    let real_view = real.try_view::<f32>().unwrap();
    let zero_view = zeroed.try_view::<f32>().unwrap();
    assert!(
        real_view.iter().zip(zero_view.iter()).any(|(a, b)| a != b),
        "a model that ignored the contents of `past` would give the same \
         last_state for both: {real_view:?} vs {zero_view:?}"
    );
}

/// The control for [`every_layers_cache_grows_by_exactly_one_token_per_step`]:
/// **the growth assertion is capable of failing.**
///
/// The perturbation is the obvious wiring mistake — feed the step's own `past`
/// again instead of the `present` it produced. The cache then does not grow, so
/// `present.shape[3] == past.shape[3] + 1` is false for the *second* step, and
/// `assert_grew_by` would fire.
///
/// Without this, a green [`every_layers_cache_grows_by_exactly_one_token_per_step`]
/// would be consistent with an assertion that cannot fail. With it, the two
/// together say the feedback wiring is what is being checked.
#[test]
fn feeding_the_same_past_twice_does_not_grow_the_cache() {
    let environment = environment("decode_control");
    let session = session(&environment, "gpt2_past.onnx");

    let ids = token(TOKEN);
    let seeds = empty_caches(0);

    let first = prefill(&session, &ids, &seeds);
    assert_eq!(shape_of(&first, "present_0")[SEQ_AXIS], 1);

    // The mistake: the same empty seeds again, rather than `first`'s caches.
    let second = prefill(&session, &ids, &seeds);
    assert_eq!(
        shape_of(&second, "present_0")[SEQ_AXIS],
        1,
        "re-feeding the empty past cannot produce a two-position cache"
    );

    // Which is exactly the comparison the real loop makes, and it is false here.
    let fed = shape_of(&first, "present_0");
    let got = shape_of(&second, "present_0");
    assert_ne!(
        got[SEQ_AXIS],
        fed[SEQ_AXIS] + NEW_TOKENS_PER_STEP,
        "broken feedback must not satisfy the growth invariant"
    );
}

// ---------------------------------------------------------------------------
// The ceiling
// ---------------------------------------------------------------------------

/// **Eight steps, then a refusal** — and the refusal is asserted, not avoided.
///
/// `gpt2_past.onnx` is a toy export whose position table `wpe.weight_resize` is
/// `FLOAT [8, 4]`; the graph's `Gather_31` reads it with the current position as
/// the index (`.scripts/101-D_inspect_vendored_fixtures.out.txt` reads both facts
/// straight out of the file). So the ninth step asks for index 8 of an 8-row
/// table and the runtime refuses, naming the node and the range.
///
/// The loop below is bounded by [`ACCEPTED_STEPS`] and then deliberately takes
/// one step past it. A test that simply stopped at eight would be
/// indistinguishable from a test that stopped early by accident — which has
/// already happened here once, in an earlier probe whose hardcoded bound
/// coincided with the real limit.
///
/// What the 8-row table *means* is not asserted. The bound of 8 is measured
/// twice — from the DLL's message and from the file's initializer — and that is
/// all this test claims.
#[test]
fn eight_steps_is_this_fixtures_ceiling() {
    let environment = environment("decode_ceiling");
    let session = session(&environment, "gpt2_past.onnx");

    let ids = token(TOKEN);
    let mut previous = prefill(&session, &ids, &empty_caches(0));

    for step in 1..ACCEPTED_STEPS {
        previous = decode_step(&session, &ids, &previous)
            .unwrap_or_else(|e| panic!("step {step} must be accepted, got {e}"));
    }
    assert_eq!(
        shape_of(&previous, "present_0")[SEQ_AXIS],
        ACCEPTED_STEPS as i64,
        "eight accepted steps"
    );

    // The ninth.
    match decode_step(&session, &ids, &previous) {
        Err(OrtError::Run(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2, "message was: {msg}");
            assert!(
                msg.contains("Gather_31"),
                "expected the position lookup to be named, got: {msg}"
            );
            assert!(
                msg.contains("idx=8 must be within the inclusive range [-8,7]"),
                "expected the 8-row bound to be named, got: {msg}"
            );
        }
        other => panic!(
            "step {ACCEPTED_STEPS} must be refused, got {:?}",
            other.map(|outputs| shape_of(&outputs, "present_0"))
        ),
    }
}

// ---------------------------------------------------------------------------
// What `IoBinding` can and cannot do for this loop
// ---------------------------------------------------------------------------

/// **`IoBinding`'s aliasing cannot drive a *growing* cache**, and this is the
/// measurement that says so rather than an argument.
///
/// [`IoBinding::bind_input_output`] is the one thing `run_into` structurally
/// cannot express: one tensor serving as both an input and an output of the same
/// run. On a graph exported with `past_present_share_buffer=1`, where `past` and
/// `present` are declared at the *same* shape, that is a true in-place KV cache.
///
/// This fixture is not such a graph. `present_N` is one position longer than
/// `past_N` at every step, so there is no single buffer for the two to share, and
/// the failure is worth pinning precisely:
///
/// * the **bind succeeds**. Both names are declared, and both declare their
///   sequence axis as dynamic, so nothing checkable is wrong at bind time. That
///   is now a statement about a check that really runs: since the Plan 3 final
///   review `bind_input_output` applies `run_into`'s full element-type and
///   concrete-dimension validation, and this buffer passes it — the only
///   disagreement is on the one axis the model declares dynamic, which neither
///   entry point can check ahead of a run.
/// * the **run fails**, inside `Concat`, because the pre-allocated output has the
///   *past* extent while the computed output has the *present* one.
///
/// So the answer to "could `IoBinding` drive this loop" is: not by aliasing, for
/// a reason that is a property of the graph and not of this crate.
///
/// [`IoBinding::bind_input_output`]: onnxruntime::io_binding::IoBinding::bind_input_output
#[test]
fn io_binding_aliasing_cannot_drive_a_growing_cache() {
    let environment = environment("decode_io_binding_alias");
    let session = session(&environment, "gpt2_past.onnx");

    let mut binding = session.io_binding().unwrap();
    binding.bind_input("input_ids", token(TOKEN)).unwrap();

    // One empty buffer, offered as both `past_0` and `present_0`. Accepted:
    // nothing statically contradicts it.
    binding
        .bind_input_output("past_0", "present_0", empty_cache(0))
        .expect("both names are declared and the sequence axis is dynamic");

    for name in &PAST[1..] {
        binding.bind_input(name, empty_cache(0)).unwrap();
    }
    binding.bind_output_to_device("last_state").unwrap();
    for name in &PRESENT[1..] {
        binding.bind_output_to_device(name).unwrap();
    }

    match binding.run() {
        Err(OrtError::RunWithBinding(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2, "message was: {msg}");
            assert!(
                msg.contains("present_0"),
                "expected the aliased output to be named, got: {msg}"
            );
            assert!(
                msg.contains("has shape {2,1,2,0,2}")
                    && msg.contains("computed output shape for this run is {2,1,2,1,2}"),
                "expected the past/present extent mismatch, got: {msg}"
            );
        }
        other => panic!(
            "a growing cache cannot be aliased in place, got {:?}",
            other.map(|_| "Ok")
        ),
    }
}

/// What `IoBinding` *can* do here: run a step with the runtime allocating the
/// growing outputs. What it cannot do is close the loop without a copy.
///
/// [`IoBinding::bind_output_to_device`] exists for outputs whose shape the caller
/// cannot predict, which is exactly a growing cache, and a decode step through it
/// works. Feeding the result back is where it stops being free:
/// [`BoundOutputs`] hands out `&Value`, while [`IoBinding::bind_input`] takes an
/// owned `Value`, so the only route from one step to the next is a copy through
/// [`Value::try_view`] and [`Value::from_array`].
///
/// `Session::run` has no such gap — it takes `&Value` for inputs, so the loop in
/// [`every_layers_cache_grows_by_exactly_one_token_per_step`] hands the runtime
/// back the very tensors it produced, with nothing copied. For *this* fixture the
/// plain `run` path is therefore the better one, and that is a statement about
/// growing caches, not about `IoBinding`.
///
/// Filed as `docs/BACKLOG.md` **BL-022**, which records the part that is not
/// obvious: an `into_values()` on [`BoundOutputs`] would close this for an
/// output bound with `bind_output_to_device` (the runtime owns that tensor) and
/// would be a **use-after-free** for one bound with `bind_output` (the returned
/// `OrtValue` points into a buffer the binding owns). The borrow this test works
/// around is not an oversight.
///
/// [`IoBinding::bind_output_to_device`]: onnxruntime::io_binding::IoBinding::bind_output_to_device
/// [`IoBinding::bind_input`]: onnxruntime::io_binding::IoBinding::bind_input
/// [`BoundOutputs`]: onnxruntime::io_binding::BoundOutputs
#[test]
fn io_binding_runs_a_step_but_closing_the_loop_costs_a_copy() {
    let environment = environment("decode_io_binding_step");
    let session = session(&environment, "gpt2_past.onnx");

    let mut binding = session.io_binding().unwrap();
    binding.bind_input("input_ids", token(TOKEN)).unwrap();
    for name in &PAST {
        binding.bind_input(name, empty_cache(0)).unwrap();
    }
    binding.bind_output_to_device("last_state").unwrap();
    for name in &PRESENT {
        binding.bind_output_to_device(name).unwrap();
    }

    let bound = binding.run().unwrap();
    for name in &PRESENT {
        assert_eq!(
            bound.get(name).unwrap().shape().unwrap(),
            vec![
                KV as i64,
                BATCH as i64,
                HEADS as i64,
                NEW_TOKENS_PER_STEP,
                HEAD_SIZE as i64
            ],
            "{name}"
        );
    }

    // The next step would need these as owned `Value`s. They are borrowed, so
    // this is the copy -- and it is the reason the loop above does not use a
    // binding.
    let copied =
        Value::from_array(bound.get("present_0").unwrap().try_view::<f32>().unwrap()).unwrap();
    assert_eq!(
        copied.shape().unwrap(),
        bound.get("present_0").unwrap().shape().unwrap()
    );
}

// ---------------------------------------------------------------------------
// The mask / position fixture
// ---------------------------------------------------------------------------

/// The second fixture's own I/O, read back out of its session.
///
/// It is the counterpart to [`the_fixture_is_the_graph_this_test_thinks_it_is`]:
/// one layer instead of twelve, but with the two inputs a real decoder has to
/// grow alongside the cache — `attention_mask`, which must cover
/// `past + new` positions, and `position_ids`, which must continue where the last
/// step left off.
///
/// Its `input_ids` is `[batch_size, seq_len]` rather than `[batch_size, 1]`, which
/// is why it can prefill several tokens at once and why it is the fixture that
/// distinguishes `+ new_tokens` from `+ 1`.
#[test]
fn the_mask_fixture_is_the_graph_this_test_thinks_it_is() {
    let environment = environment("decode_mask_fixture");
    let session = session(&environment, "gpt2_past_mask_one_layer.onnx");

    assert_eq!(session.inputs.len(), 4);
    let names: Vec<&str> = session.inputs.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(
        names,
        ["input_ids", "past_0", "attention_mask", "position_ids"]
    );

    assert_eq!(session.inputs[0].input_type, ElementType::Int64);
    assert_eq!(session.inputs[0].dimensions, vec![None, None]);

    assert_eq!(session.inputs[1].input_type, ElementType::Float);
    assert_eq!(
        session.inputs[1].dimensions,
        vec![Some(2), None, Some(2), None, Some(2)]
    );

    // The mask is FLOAT, not INT64 -- worth pinning, because the shape of the
    // mistake it prevents is silent.
    assert_eq!(session.inputs[2].input_type, ElementType::Float);
    assert_eq!(session.inputs[2].dimensions, vec![None, None]);

    assert_eq!(session.inputs[3].input_type, ElementType::Int64);
    assert_eq!(session.inputs[3].dimensions, vec![None, None]);

    assert_eq!(session.outputs[0].name, "present_0");
    assert_eq!(session.outputs[0].output_type, ElementType::Float);
    assert_eq!(
        session.outputs[0].dimensions,
        vec![Some(2), None, Some(2), None, Some(2)]
    );
}

/// **`attention_mask` and `position_ids` grow with the cache**, and the cache
/// grows by `new_tokens` rather than by one.
///
/// A three-token prefill followed by single-token steps, which is what a real
/// generation does. At every step:
///
/// * `attention_mask` is `[batch, past + new]` — one entry per position the model
///   may attend to, cached ones included;
/// * `position_ids` is `[batch, new]`, continuing from `past`;
/// * `present_0.shape[3] == past_0.shape[3] + new_tokens`, with `new_tokens == 3`
///   on the first step. That step is the reason this fixture is here: on
///   `gpt2_past.onnx` the general invariant and the constant `+ 1` are the same
///   assertion.
///
/// The `*_with_past` whisper decoders were **not** used for this. They declare
/// their `past_*` inputs at a static extent — `past_key_self` is
/// `FLOAT [2, 2, 10, 5]`, not a dynamic sequence axis — so a second step is
/// refused by this crate's own input validation before the runtime is reached.
/// That is the fixture being wrong for the job, and picking one would have made
/// it look like a crate defect.
///
/// This fixture has the same eight-position ceiling as the other, for the same
/// reason: its `transformer.wpe.weight_resize` is `FLOAT [8, 4]` too. The loop
/// runs to that ceiling and the refusal is asserted, exactly as in
/// [`eight_steps_is_this_fixtures_ceiling`].
#[test]
fn mask_and_positions_grow_with_the_cache() {
    let environment = environment("decode_mask_growth");
    let session = session(&environment, "gpt2_past_mask_one_layer.onnx");

    /// Three tokens prefilled, then one at a time.
    const PREFILL_TOKENS: usize = 3;
    /// `wpe` is `[8, 4]` here as well, so position 8 does not exist.
    const POSITIONS: usize = 8;

    let mut cached = 0usize;
    let mut previous: Option<Outputs> = None;

    let mut step = 0usize;
    loop {
        let new_tokens = if step == 0 { PREFILL_TOKENS } else { 1 };
        let total = cached + new_tokens;

        let ids = Value::from_vec(vec![TOKEN; new_tokens], [BATCH, new_tokens]).unwrap();
        let positions = Value::from_vec(
            (cached..total).map(|p| p as i64).collect::<Vec<i64>>(),
            [BATCH, new_tokens],
        )
        .unwrap();
        // One FLOAT per position the model may attend to -- the cached ones and
        // the new ones together.
        let mask = Value::from_vec(vec![1.0_f32; total], [BATCH, total]).unwrap();
        let seed = empty_cache(cached);

        let fed = match previous.as_ref() {
            Some(outputs) => outputs.get("present_0").unwrap(),
            None => &seed,
        };
        let fed_shape = fed.shape().unwrap();
        assert_eq!(fed_shape[SEQ_AXIS] as usize, cached);

        let result = session.run([
            ("input_ids", &ids),
            ("position_ids", &positions),
            ("attention_mask", &mask),
            ("past_0", fed),
        ]);

        if total > POSITIONS {
            // Position `POSITIONS` does not exist in the table, so this step must
            // be refused -- the same limit as the twelve-layer fixture.
            match result {
                Err(OrtError::Run(OrtApiError::Status { code, msg })) => {
                    assert_eq!(code, 2, "message was: {msg}");
                    assert!(
                        msg.contains(&format!(
                            "idx={POSITIONS} must be within the inclusive range [-{POSITIONS},{}]",
                            POSITIONS - 1
                        )),
                        "expected the position table bound, got: {msg}"
                    );
                }
                other => panic!(
                    "position {POSITIONS} must be refused, got {:?}",
                    other.map(|_| "Ok")
                ),
            }
            break;
        }

        let outputs = result.unwrap_or_else(|e| panic!("step {step} must be accepted, got {e}"));
        let present = shape_of(&outputs, "present_0");
        assert_grew_by(
            &fed_shape,
            &present,
            new_tokens as i64,
            &format!("step {step} present_0"),
        );
        assert_eq!(present[SEQ_AXIS] as usize, total, "step {step}");

        // The mask covered exactly the positions that are now cached.
        assert_eq!(mask.shape().unwrap(), vec![BATCH as i64, total as i64]);
        assert_eq!(
            positions.shape().unwrap(),
            vec![BATCH as i64, new_tokens as i64]
        );

        cached = present[SEQ_AXIS] as usize;
        previous = Some(outputs);
        step += 1;
    }

    assert_eq!(
        cached, POSITIONS,
        "the loop must reach the position table's last row before being refused"
    );
}
