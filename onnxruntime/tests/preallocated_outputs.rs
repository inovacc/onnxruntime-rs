//! Pre-allocated outputs through plain `Run` — the public half of T2-04.
//!
//! `Session::run` lets ONNX Runtime allocate a fresh output tensor per call.
//! `Session::run_into` hands it buffers the caller already owns, which is what a
//! decoding loop wants: one allocation for the whole generation instead of one
//! per step. No `IoBinding` is involved — `Run`'s output array has always
//! accepted a non-null entry ("an array of nullptr values, in this case
//! ::OrtValue objects will be allocated and pointers to them will be set into
//! the `outputs` array", `onnxruntime_c_api.h:1418-1420`).
//!
//! # What this file can and cannot prove about the double free
//!
//! The defect T2-04 removes is that the crate's own output-slot guard used to
//! release **every** non-null slot. Handed a caller-owned output, it released an
//! `OrtValue` the caller's [`Value`] also releases — a double free caused by
//! this crate, not by the runtime, which leaves a caller's slot completely alone
//! (measured across four failure classes: pre-execution rejection,
//! mid-execution kernel error, output-shape rejection, and termination).
//!
//! A double free is not a reportable event. It is undefined behaviour, and
//! whether it faults, corrupts a later allocation, or does nothing visible at
//! all is up to the allocator's internal state — so a test cannot assert on it.
//! This file therefore does the realistic half: it pre-allocates outputs, runs,
//! reads the results, drops everything, and keeps going — repeatedly, so a
//! corrupted heap has many chances to surface. **The deterministic detection
//! lives in `src/session.rs`'s unit tests**, where a caller-supplied
//! `OrtAllocator` turns "was this released?" into an integer, and
//! `a_borrowed_output_slot_is_not_released_by_the_guard` reads it *before*
//! anything releases it a second time. That test fails against the old `Drop`
//! and passes against the new one, with no undefined behaviour on either path.
//!
//! # Exact shape, and its two enforcement sites
//!
//! Output reuse is strictly exact-shape: a correctly shaped buffer is written
//! into in place, and every other shape is rejected rather than resized — a
//! `[2, 13]` buffer for a `[1, 26]` output is rejected even though the element
//! counts agree. Two different things do the rejecting, and this file has a test
//! for each:
//!
//! * a **concrete** dimension, a rank, or an element type that disagrees with
//!   the model is caught by this crate *before the run starts*;
//! * a **dynamic** dimension can only be checked once the inputs have fixed its
//!   extent, so it is the runtime that rejects it, mid-run, naming the node.

use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, LoggingLevel, OrtError, RunOptions, Value, environment::Environment,
    session::Session,
};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
}

/// `input_1` `FLOAT [1, 6]` -> `dense_1` `FLOAT [1, 26]`. Entirely static, which
/// is what makes it the fixture for the pre-execution rejection cases.
fn voice_model() -> PathBuf {
    data_dir().join("test_voice_commands").join("model.onnx")
}

/// Three `i64` inputs -> two `f32` outputs, both with dynamic leading
/// dimensions. The fixture for the mixed case (one output pre-allocated, one
/// not) and for the dynamic rejection.
fn bert_model() -> PathBuf {
    data_dir().join("bert_toy_optimized.onnx")
}

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

fn voice_session(environment: &Environment) -> Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(voice_model())
        .unwrap()
}

fn bert_session(environment: &Environment) -> Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(bert_model())
        .unwrap()
}

const INPUT: [f32; 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];

/// A value no dense layer will produce, so "still sentinel" and "written into"
/// are never the same observation.
const SENTINEL: f32 = -12_345.75;

/// The result `run` produces when the runtime allocates the output itself.
fn allocated_by_the_runtime(session: &Session<'_>, input: &Value) -> Vec<f32> {
    let outputs = session
        .run([(session.inputs[0].name.as_str(), input)])
        .unwrap();
    assert_eq!(outputs.len(), 1);
    outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}

/// The load-bearing equivalence: a pre-allocated output holds exactly what the
/// runtime would have put in one it allocated itself.
///
/// Compared bit for bit rather than approximately. The same graph fed the same
/// bytes produces the same bits, and a tolerance would let a *nearly* right
/// answer -- a partially written buffer, say -- pass for the right one.
#[test]
fn a_preallocated_output_holds_what_the_runtime_would_have_allocated() {
    let environment = environment("prealloc_equivalence");
    let session = voice_session(&environment);

    assert_eq!(session.outputs.len(), 1);
    assert_eq!(session.outputs[0].output_type, ElementType::Float);
    assert_eq!(session.outputs[0].dimensions, vec![Some(1), Some(26)]);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let expected = allocated_by_the_runtime(&session, &input);
    assert_eq!(expected.len(), 26);

    let mut mine = Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap();
    let buffer = mine.try_view::<f32>().unwrap().as_ptr();

    let rest = session
        .run_into(
            [(session.inputs[0].name.as_str(), &input)],
            [(session.outputs[0].name.as_str(), &mut mine)],
        )
        .unwrap();

    assert!(
        rest.is_empty(),
        "every output was pre-allocated, so the runtime allocated none of them"
    );

    let got: Vec<f32> = mine.try_view::<f32>().unwrap().iter().copied().collect();
    assert_eq!(
        got, expected,
        "a pre-allocated output must hold the same result as one the runtime \
         allocated, or output reuse is not reuse"
    );
    assert!(
        !got.contains(&SENTINEL),
        "every element must have been written; a leftover sentinel is a partial write"
    );
    assert_eq!(
        mine.try_view::<f32>().unwrap().as_ptr(),
        buffer,
        "the runtime must write into the caller's own allocation, not swap in another"
    );
}

/// The realistic shape of the double free: pre-allocate, run, drop both the
/// buffer and the guard, repeat.
///
/// Under the pre-T2-04 `Drop` every iteration released the caller's `OrtValue`
/// twice. This test cannot *assert* that -- undefined behaviour has no defined
/// symptom -- so it does the next best thing: it repeats the cycle enough times
/// that a corrupted allocator has many chances to surface, and it checks after
/// every iteration that the runtime still produces the right answer. The
/// deterministic proof is `session::tests::a_borrowed_output_slot_is_not_released_by_the_guard`.
#[test]
fn a_buffer_and_the_run_that_filled_it_can_both_be_dropped_repeatedly() {
    let environment = environment("prealloc_drop_cycle");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let expected = allocated_by_the_runtime(&session, &input);

    for step in 0..64_u32 {
        let mut mine = Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap();
        {
            let rest = session
                .run_into(
                    [(session.inputs[0].name.as_str(), &input)],
                    [(session.outputs[0].name.as_str(), &mut mine)],
                )
                .unwrap();
            assert!(rest.is_empty());
            // `rest` -- and with it the run's output-slot guard -- drops here,
            // while `mine` is still alive. That ordering is the hazard: the
            // guard used to release what `mine` owns.
        }

        let got: Vec<f32> = mine.try_view::<f32>().unwrap().iter().copied().collect();
        assert_eq!(got, expected, "step {step} produced a different result");

        // ...and now the caller's value drops, performing the single release
        // that is actually correct.
        drop(mine);

        // A run that allocates its own output, in between, so a heap the double
        // free had corrupted has to satisfy the runtime's allocator too.
        assert_eq!(allocated_by_the_runtime(&session, &input), expected);
    }
}

/// The decoding shape: one buffer, many runs, no reallocation.
#[test]
fn one_output_buffer_serves_a_loop_of_runs_without_moving() {
    let environment = environment("prealloc_loop");
    let session = voice_session(&environment);

    let mut input = Value::from_vec(vec![0.0_f32; 6], [1, 6]).unwrap();
    let mut out = Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap();
    let buffer = out.try_view::<f32>().unwrap().as_ptr();

    let mut seen: Vec<Vec<f32>> = Vec::new();
    for step in 0..8_u32 {
        for (i, slot) in input.try_view_mut::<f32>().unwrap().iter_mut().enumerate() {
            *slot = (step as f32) + (i as f32) / 10.0;
        }

        session
            .run_into(
                [(session.inputs[0].name.as_str(), &input)],
                [(session.outputs[0].name.as_str(), &mut out)],
            )
            .unwrap();

        assert_eq!(
            out.try_view::<f32>().unwrap().as_ptr(),
            buffer,
            "step {step} moved the output buffer"
        );
        seen.push(out.try_view::<f32>().unwrap().iter().copied().collect());
    }

    // Eight distinct inputs must give eight distinct outputs, or the loop is
    // re-reading one stale buffer and the "no reallocation" claim is vacuous.
    for (i, a) in seen.iter().enumerate() {
        for (j, b) in seen.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "steps {i} and {j} produced the same output");
        }
    }
}

/// Partial pre-allocation: one output supplied, the other still the runtime's.
#[test]
fn an_output_the_caller_did_not_preallocate_still_comes_back() {
    let environment = environment("prealloc_mixed");
    let session = bert_session(&environment);

    assert_eq!(session.outputs.len(), 2);
    assert_eq!(session.outputs[1].name, "seq_relationship_score");
    assert_eq!(session.outputs[1].dimensions, vec![None, Some(2)]);

    let ids = Value::from_vec(vec![1_i64, 2, 3, 4], [1, 4]).unwrap();
    let types = Value::from_vec(vec![0_i64; 4], [1, 4]).unwrap();
    let mask = Value::from_vec(vec![1_i64; 4], [1, 4]).unwrap();

    let mut relationship = Value::from_vec(vec![SENTINEL; 2], [1, 2]).unwrap();

    let rest = session
        .run_into(
            [
                ("input_ids", &ids),
                ("token_type_ids", &types),
                ("input_mask", &mask),
            ],
            [("seq_relationship_score", &mut relationship)],
        )
        .unwrap();

    // Exactly the output that was NOT pre-allocated, under the model's own name.
    assert_eq!(rest.len(), 1);
    assert_eq!(rest.names().collect::<Vec<_>>(), vec!["prediction_scores"]);
    assert_eq!(rest[0].try_view::<f32>().unwrap().shape(), &[1, 4, 99]);

    let mine: Vec<f32> = relationship
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(mine.len(), 2);
    assert!(
        !mine.contains(&SENTINEL),
        "the pre-allocated output was not written into: {mine:?}"
    );

    // ...and it matches what a fully runtime-allocated run produces.
    let all = session
        .run([
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ])
        .unwrap();
    let reference: Vec<f32> = all
        .get("seq_relationship_score")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(mine, reference);
}

/// A run that fails *after* the runtime has the caller's buffer must leave it
/// alone -- and the crate must not release it either.
///
/// The failure is a genuine mid-execution one: a token id outside the embedding
/// table, which only a running `Gather` can detect, i.e. after the execution
/// frame was built from the caller's fetches. That is the moment at which the
/// old `Drop` would have released the caller's `OrtValue` on the way out.
#[test]
fn a_failed_run_leaves_the_preallocated_buffer_intact_and_usable() {
    let environment = environment("prealloc_failed_run");
    let session = bert_session(&environment);

    // 5000 is far outside the toy vocabulary of 99.
    let ids = Value::from_vec(vec![5000_i64, 2, 3, 4], [1, 4]).unwrap();
    let types = Value::from_vec(vec![0_i64; 4], [1, 4]).unwrap();
    let mask = Value::from_vec(vec![1_i64; 4], [1, 4]).unwrap();

    let mut relationship = Value::from_vec(vec![SENTINEL; 2], [1, 2]).unwrap();
    let buffer = relationship.try_view::<f32>().unwrap().as_ptr();

    match session.run_into(
        [
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ],
        [("seq_relationship_score", &mut relationship)],
    ) {
        Err(OrtError::Run(e)) => {
            let message = e.to_string();
            assert!(
                message.contains("Gather"),
                "expected the out-of-bounds gather, got: {message}"
            );
        }
        other => panic!(
            "an out-of-range token id must fail the run, got {:?}",
            other.map(|o| o.len())
        ),
    }

    // The buffer is untouched, still the caller's, and still readable.
    assert_eq!(relationship.try_view::<f32>().unwrap().as_ptr(), buffer);
    assert_eq!(
        relationship
            .try_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![SENTINEL; 2],
        "a failed run must not write into the caller's output buffer"
    );

    // And it can be handed straight back into a run that succeeds, which it
    // could not be if either side had released it.
    let ids = Value::from_vec(vec![1_i64, 2, 3, 4], [1, 4]).unwrap();
    session
        .run_into(
            [
                ("input_ids", &ids),
                ("token_type_ids", &types),
                ("input_mask", &mask),
            ],
            [("seq_relationship_score", &mut relationship)],
        )
        .unwrap();
    assert_eq!(relationship.try_view::<f32>().unwrap().as_ptr(), buffer);
    assert!(
        !relationship
            .try_view::<f32>()
            .unwrap()
            .iter()
            .any(|v| *v == SENTINEL)
    );
}

/// A cancelled run is a failed run, and the same guarantee holds on that path.
///
/// The flag is set *before* the call rather than from a watchdog thread, so the
/// failure is deterministic and this test carries no timing.
#[test]
fn a_terminated_run_leaves_the_preallocated_buffer_intact() {
    let environment = environment("prealloc_terminated");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut mine = Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap();

    let options = RunOptions::new().unwrap();
    options.terminate().unwrap();

    match session.run_into_with_options(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut mine)],
        &options,
    ) {
        Err(OrtError::Run(e)) => assert!(
            e.to_string().contains("terminate flag"),
            "expected the termination error, got: {e}"
        ),
        other => panic!(
            "a pre-set terminate flag must fail the run, got {:?}",
            other.map(|o| o.len())
        ),
    }

    assert_eq!(
        mine.try_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![SENTINEL; 26],
        "a terminated run must not have written into the caller's buffer"
    );

    // The same options, cleared, and the same buffer: both are still usable.
    options.unset_terminate().unwrap();
    session
        .run_into_with_options(
            [(session.inputs[0].name.as_str(), &input)],
            [(session.outputs[0].name.as_str(), &mut mine)],
            &options,
        )
        .unwrap();
    assert!(
        !mine
            .try_view::<f32>()
            .unwrap()
            .iter()
            .any(|v| *v == SENTINEL)
    );
}

/// A concrete dimension that disagrees is refused before anything executes.
#[test]
fn a_wrong_concrete_shape_is_rejected_before_the_run() {
    let environment = environment("prealloc_wrong_shape");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut undersized = Value::from_vec(vec![0.0_f32; 25], [1, 25]).unwrap();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut undersized)],
    ) {
        Err(OrtError::OutputShapeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, session.outputs[0].name);
            assert_eq!(actual, vec![1, 25]);
            assert_eq!(expected, vec![Some(1), Some(26)]);
        }
        other => panic!(
            "expected OutputShapeMismatch, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// The same element count in a different shape is refused too.
///
/// This is the case that distinguishes a shape check from a byte-length check:
/// `[2, 13]` and `[1, 26]` are both 26 floats. ONNX Runtime rejects it as well
/// -- measured -- but this crate rejects it earlier, naming the output.
#[test]
fn a_same_element_count_but_different_shape_is_rejected() {
    let environment = environment("prealloc_reshaped");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut reshaped = Value::from_vec(vec![0.0_f32; 26], [2, 13]).unwrap();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut reshaped)],
    ) {
        Err(OrtError::OutputShapeMismatch { actual, .. }) => assert_eq!(actual, vec![2, 13]),
        other => panic!(
            "expected OutputShapeMismatch, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// A rank that disagrees is a shape mismatch, not a silent flatten.
#[test]
fn a_wrong_rank_is_rejected() {
    let environment = environment("prealloc_wrong_rank");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut flat = Value::from_vec(vec![0.0_f32; 26], [26]).unwrap();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut flat)],
    ) {
        Err(OrtError::OutputShapeMismatch { actual, .. }) => assert_eq!(actual, vec![26]),
        other => panic!(
            "expected OutputShapeMismatch, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// The element type is checked, and checked before the shape.
#[test]
fn a_wrong_element_type_is_rejected_and_named() {
    let environment = environment("prealloc_wrong_type");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    // Wrong type AND, deliberately, the right shape -- so the reported error is
    // attributable to the type alone.
    let mut wrong = Value::from_vec(vec![0.0_f64; 26], [1, 26]).unwrap();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut wrong)],
    ) {
        Err(OrtError::OutputTypeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, session.outputs[0].name);
            assert_eq!(actual, ElementType::Double);
            assert_eq!(expected, ElementType::Float);
        }
        other => panic!(
            "expected OutputTypeMismatch, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// A dynamic dimension is the runtime's to reject, and it says so in its own
/// words.
///
/// This is the other half of the exact-shape rule. `prediction_scores` is
/// declared `[batch, max_seq_len_in_batch, 99]`, so a buffer of `[1, 4, 99]`
/// passes every check this crate can make -- and then the run is fed a sequence
/// of length 5, which only the execution frame can notice.
#[test]
fn a_dynamic_dimension_mismatch_is_reported_by_the_runtime() {
    let environment = environment("prealloc_dynamic");
    let session = bert_session(&environment);

    let ids = Value::from_vec(vec![1_i64, 2, 3, 4, 5], [1, 5]).unwrap();
    let types = Value::from_vec(vec![0_i64; 5], [1, 5]).unwrap();
    let mask = Value::from_vec(vec![1_i64; 5], [1, 5]).unwrap();

    // Sized for a sequence of 4, fed a sequence of 5.
    let mut scores = Value::from_vec(vec![SENTINEL; 4 * 99], [1, 4, 99]).unwrap();

    match session.run_into(
        [
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ],
        [("prediction_scores", &mut scores)],
    ) {
        Err(OrtError::Run(e)) => {
            let message = e.to_string();
            assert!(
                message.contains("computed output shape"),
                "expected the runtime's pre-allocated-output rejection, got: {message}"
            );
        }
        other => panic!(
            "a dynamic-dimension mismatch must fail the run, got {:?}",
            other.map(|o| o.len())
        ),
    }

    // Still the caller's, still untouched.
    assert_eq!(
        scores
            .try_view::<f32>()
            .unwrap()
            .iter()
            .filter(|v| **v == SENTINEL)
            .count(),
        4 * 99
    );
}

/// A name the model does not declare carries the names it does.
#[test]
fn an_unknown_output_name_carries_the_real_ones() {
    let environment = environment("prealloc_unknown_name");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut mine = Value::from_vec(vec![0.0_f32; 26], [1, 26]).unwrap();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [("dense_2", &mut mine)],
    ) {
        Err(OrtError::UndeclaredOutput { name, available }) => {
            assert_eq!(name, "dense_2");
            assert_eq!(available, vec![session.outputs[0].name.clone()]);
        }
        other => panic!(
            "expected UndeclaredOutput, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// An earlier inference *output* is not accepted as a pre-allocated buffer.
///
/// The same restriction `Value::try_view_mut` applies, asked from the other
/// side, and deliberately not relaxed here: nothing in the C API says two
/// `OrtValue`s never share one buffer, so a runtime-allocated output handed back
/// as an output slot could have the next run write into an initializer. This
/// crate can only prove exclusive ownership of buffers it allocated itself.
#[test]
fn a_runtime_allocated_output_cannot_be_supplied_as_a_buffer() {
    let environment = environment("prealloc_runtime_owned");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();

    // Shape and element type are exactly right, so the refusal is attributable
    // to ownership alone.
    let outputs = session
        .run([(session.inputs[0].name.as_str(), &input)])
        .unwrap();
    let (_, mut produced) = outputs.into_iter().next().unwrap();
    assert_eq!(produced.try_view::<f32>().unwrap().shape(), &[1, 26]);

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(session.outputs[0].name.as_str(), &mut produced)],
    ) {
        Err(OrtError::RuntimeOwnedOutputBuffer { name }) => {
            assert_eq!(name, session.outputs[0].name);
        }
        other => panic!(
            "expected RuntimeOwnedOutputBuffer, got {:?}",
            other.map(|o| o.len())
        ),
    }

    // Reading it is unaffected, exactly as with `try_view_mut`.
    assert_eq!(produced.try_view::<f32>().unwrap().shape(), &[1, 26]);
    assert!(matches!(
        produced.try_view_mut::<f32>(),
        Err(OrtError::RuntimeOwnedBuffer)
    ));
}

/// The ownership rule is the *last* check, not the first.
///
/// A runtime-allocated buffer of the wrong shape must report the shape, because
/// that is the wronger thing about the request. Without this, the two rules
/// could silently swap order and the more useful error would disappear.
#[test]
fn a_wronger_request_is_reported_before_the_ownership_rule() {
    let environment = environment("prealloc_error_order");
    let session = bert_session(&environment);

    let ids = Value::from_vec(vec![1_i64, 2, 3, 4], [1, 4]).unwrap();
    let types = Value::from_vec(vec![0_i64; 4], [1, 4]).unwrap();
    let mask = Value::from_vec(vec![1_i64; 4], [1, 4]).unwrap();

    // A runtime-allocated `prediction_scores` -- `[1, 4, 99]` -- offered for
    // `seq_relationship_score`, which is `[batch, 2]`. Both rules apply; the
    // shape one must win.
    let outputs = session
        .run([
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ])
        .unwrap();
    let mut scores = outputs
        .into_iter()
        .find(|(name, _)| name == "prediction_scores")
        .map(|(_, value)| value)
        .unwrap();

    match session.run_into(
        [
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("input_mask", &mask),
        ],
        [("seq_relationship_score", &mut scores)],
    ) {
        Err(OrtError::OutputShapeMismatch { actual, .. }) => assert_eq!(actual, vec![1, 4, 99]),
        other => panic!(
            "the shape mismatch must be reported ahead of the ownership rule, got {:?}",
            other.map(|o| o.len())
        ),
    }
}

/// One output, two buffers: refused rather than silently resolved.
#[test]
fn the_same_output_cannot_be_given_two_buffers() {
    let environment = environment("prealloc_duplicate");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let mut first = Value::from_vec(vec![0.0_f32; 26], [1, 26]).unwrap();
    let mut second = Value::from_vec(vec![0.0_f32; 26], [1, 26]).unwrap();
    let name = session.outputs[0].name.clone();

    match session.run_into(
        [(session.inputs[0].name.as_str(), &input)],
        [(name.as_str(), &mut first), (name.as_str(), &mut second)],
    ) {
        Err(OrtError::DuplicateOutput { name: reported }) => assert_eq!(reported, name),
        other => panic!("expected DuplicateOutput, got {:?}", other.map(|o| o.len())),
    }
}

/// `run_into` with no buffers at all must behave exactly like `run`.
///
/// The four entry points share one body, and this is what pins the empty case to
/// the same answer rather than to a subtly different one.
#[test]
fn run_into_with_no_buffers_is_run() {
    let environment = environment("prealloc_empty");
    let session = voice_session(&environment);

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let expected = allocated_by_the_runtime(&session, &input);

    let outputs = session
        .run_into(
            [(session.inputs[0].name.as_str(), &input)],
            [] as [(&str, &mut Value); 0],
        )
        .unwrap();

    assert_eq!(outputs.len(), 1);
    assert_eq!(
        outputs.names().collect::<Vec<_>>(),
        vec![session.outputs[0].name.as_str()]
    );
    assert_eq!(
        outputs[0]
            .try_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        expected
    );
}
