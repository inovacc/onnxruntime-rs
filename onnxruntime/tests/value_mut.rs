//! Does a write through [`Value::try_view_mut`] actually reach the model?
//!
//! The unit tests in `src/value.rs` prove the write lands in the buffer and that
//! the buffer does not move. Neither of them can prove the thing the API exists
//! for: that the *next inference* reads the new bytes. That needs a session, a
//! real graph, and an output that changes — which is what this file is.
//!
//! # Why the control run is not optional
//!
//! "Mutate, re-run, the output changed" is not evidence on its own. A model that
//! ignored its input entirely would produce the same output both times and the
//! assertion would fail loudly — fine. But a model that produced *drifting*
//! output for any reason at all would produce a different output the second time
//! whether or not the mutation landed, and the assertion would pass while
//! proving nothing.
//!
//! So the mutation is bracketed by two controls:
//!
//! * **Before.** The same tensor is run twice, untouched, and the two outputs
//!   must be bit-for-bit identical. That is what establishes that a difference
//!   later is attributable to the mutation and not to the act of running again.
//! * **After.** The output produced by the mutated-in-place tensor must equal,
//!   bit-for-bit, the output produced by a *freshly built* tensor holding the
//!   same numbers. A partial write — the first element updated and the rest
//!   stale — would change the output and would still fail this.
//!
//! The mutation is then undone in place and the original output must come back,
//! which closes the loop: the same buffer, rewritten twice, drives the model
//! both ways.
//!
//! # Falsification
//!
//! Both were done, on 2026-08-06, against this file:
//!
//! * **Remove the write** inside the mutation block, and
//!   `a_write_through_try_view_mut_changes_what_the_next_run_computes` fails at
//!   the `assert_ne!` — "the run after the mutation must see the new input" —
//!   with the two 26-element outputs printed identical.
//!   (`.scripts/97-D_falsify_A_no_write.out.txt`)
//! * **Write only the first element** (`.take(1)`) and it gets *past* that
//!   `assert_ne!` — a partial write does change the output — and fails at the
//!   fresh-tensor comparison instead.
//!   (`.scripts/97-D_falsify_B_partial_write.out.txt`)
//!
//! The second is the one worth noting: it is the case a test with only the
//! `assert_ne!` would have passed. A regression test that cannot fail is not
//! evidence.
//!
//! # This is measured on the CPU execution provider, and only there
//!
//! **What this file demonstrates does not automatically hold on a device EP.**
//!
//! A tensor built by `Value::from_vec` is CPU memory. ONNX Runtime's copy step
//! short-circuits when the source device can already satisfy the target,
//! assigning the value across rather than moving bytes —
//!
//! ```text
//! // No data transfer needed if devices are identical, or the source can satisfy the target
//! if (CanSourceSatisfyTarget(copy_info.source_device, copy_info.target_device)) {
//!   target_mlvalue = source_mlvalue;
//!   return Status::OK();
//! }
//! ```
//!
//! — `onnxruntime/core/framework/utils.cc:212-217`. When the devices differ it
//! allocates on the target and copies (`:219-233`), so what the kernel reads is
//! a snapshot taken when the input was handed over, not this buffer. An
//! in-place rewrite after that point changes nothing the model sees. The same
//! asymmetry is what `IOBinding::BindInput` inherits, because it routes through
//! that same function (`onnxruntime/core/session/IOBinding.cc:33`).
//!
//! This crate has measured CPU. It has not measured a GPU EP, and nothing here
//! should be read as a claim about one.

use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, LoggingLevel, OrtError, Value, environment::Environment, session::Session,
};

/// The model: `input_1` `FLOAT [1, 6]` → `dense_1` `FLOAT [1, 26]`.
///
/// Chosen because it is small, static-shaped, and a genuine dense layer rather
/// than an element-wise op — so a single changed input element propagates to
/// every one of the 26 outputs, which makes a partial write detectable.
/// Provenance and licence: `tests/data/README.md`.
fn model() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("test_voice_commands")
        .join("model.onnx")
}

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

/// Feeds one tensor and returns the single output as a flat `Vec`.
///
/// The comparisons in this file are `==` on `Vec<f32>`, deliberately: the same
/// graph fed the same bytes on the same build produces the same bits, and a
/// tolerance would let a *nearly* unchanged output pass for an unchanged one.
fn run_once<'i>(session: &'i Session<'_>, input: &'i Value) -> Vec<f32> {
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

const BASELINE: [f32; 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
const MUTATED: [f32; 6] = [-3.0, 7.5, 0.0, 11.25, -0.5, 2.0];

#[test]
fn a_write_through_try_view_mut_changes_what_the_next_run_computes() {
    let environment = environment("value_mut_write_through");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model())
        .unwrap();

    // The fixture is the graph this test thinks it is. Asserted rather than
    // trusted: a different model would make every comparison below meaningless
    // in a way that still looked like a pass.
    assert_eq!(session.inputs.len(), 1);
    assert_eq!(session.outputs.len(), 1);
    assert_eq!(session.inputs[0].input_type, ElementType::Float);
    assert_eq!(session.outputs[0].output_type, ElementType::Float);
    assert_eq!(session.inputs[0].dimensions, vec![Some(1), Some(6)]);
    assert_eq!(session.outputs[0].dimensions, vec![Some(1), Some(26)]);

    let mut input = Value::from_vec(BASELINE.to_vec(), [1, 6]).unwrap();
    let buffer = input.try_view::<f32>().unwrap().as_ptr();

    let baseline = run_once(&session, &input);
    assert_eq!(baseline.len(), 26);

    // CONTROL (before). Running the same untouched tensor again must reproduce
    // the output exactly. Without this, a difference after the mutation could
    // just as well be the second run differing from the first.
    assert_eq!(
        run_once(&session, &input),
        baseline,
        "the same tensor run twice must produce the same output, or nothing \
         below is attributable to the mutation"
    );

    // THE MUTATION. In place, through the buffer the runtime already holds.
    {
        let mut view = input.try_view_mut::<f32>().unwrap();
        assert_eq!(view.shape(), &[1, 6]);
        for (slot, value) in view.iter_mut().zip(MUTATED) {
            *slot = value;
        }
    }
    assert_eq!(
        input.try_view::<f32>().unwrap().as_ptr(),
        buffer,
        "the rewrite must be in place: a reallocated buffer would leave the \
         runtime pointing at the old bytes"
    );

    let mutated = run_once(&session, &input);
    assert_ne!(
        mutated, baseline,
        "the run after the mutation must see the new input -- if this is equal, \
         the write never reached the model"
    );

    // CONTROL (after). The strong one. Equal to what a *freshly built* tensor of
    // the same numbers produces, bit for bit -- so the whole buffer was
    // rewritten, not merely some of it.
    let fresh = Value::from_vec(MUTATED.to_vec(), [1, 6]).unwrap();
    assert_eq!(
        run_once(&session, &fresh),
        mutated,
        "an in-place rewrite must be indistinguishable from a tensor built with \
         those values; a partial write would differ here while still differing \
         from the baseline"
    );

    // ...and back again, through the same buffer, to the original output.
    {
        let mut view = input.try_view_mut::<f32>().unwrap();
        for (slot, value) in view.iter_mut().zip(BASELINE) {
            *slot = value;
        }
    }
    assert_eq!(
        run_once(&session, &input),
        baseline,
        "rewriting the original values back must restore the original output"
    );
    assert_eq!(input.try_view::<f32>().unwrap().as_ptr(), buffer);
}

/// One buffer, many runs, no reallocation — the reason `from_vec` and
/// `try_view_mut` exist.
///
/// The address is captured once and re-checked after every rewrite. Eight
/// distinct inputs produce eight distinct outputs, so the loop is genuinely
/// feeding new data rather than re-running the same tensor and finding it
/// unchanged.
#[test]
fn one_buffer_serves_repeated_runs_without_reallocating() {
    let environment = environment("value_mut_buffer_reuse");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model())
        .unwrap();

    let mut input = Value::from_vec(vec![0.0_f32; 6], [1, 6]).unwrap();
    let buffer = input.try_view::<f32>().unwrap().as_ptr();

    let mut seen: Vec<Vec<f32>> = Vec::new();
    for step in 0..8_u32 {
        for (i, slot) in input.try_view_mut::<f32>().unwrap().iter_mut().enumerate() {
            *slot = (step as f32) + (i as f32) / 10.0;
        }
        assert_eq!(
            input.try_view::<f32>().unwrap().as_ptr(),
            buffer,
            "step {step} moved the buffer"
        );
        seen.push(run_once(&session, &input));
    }

    for (i, a) in seen.iter().enumerate() {
        for (j, b) in seen.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "steps {i} and {j} produced the same output");
        }
    }
}

/// An inference output is readable and not writable.
///
/// `&mut self` proves no other Rust value can see the bytes; it proves nothing
/// about whether ONNX Runtime handed two `OrtValue`s the same buffer, and the C
/// API does not say it did not. So the mutable path is restricted to buffers
/// this crate allocated itself — and this is that restriction on a genuine
/// `Run` output rather than on a stand-in built by `CreateTensorAsOrtValue`.
#[test]
fn an_inference_output_cannot_be_borrowed_mutably() {
    let environment = environment("value_mut_output_is_read_only");
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model())
        .unwrap();

    let input = Value::from_vec(BASELINE.to_vec(), [1, 6]).unwrap();
    let outputs = session
        .run([(session.inputs[0].name.as_str(), &input)])
        .unwrap();

    let (name, mut produced) = outputs.into_iter().next().unwrap();
    assert_eq!(name, session.outputs[0].name);

    // Reading is unaffected.
    assert_eq!(produced.try_view::<f32>().unwrap().shape(), &[1, 26]);

    match produced.try_view_mut::<f32>() {
        Err(OrtError::RuntimeOwnedBuffer) => {}
        other => panic!(
            "an inference output's buffer belongs to the runtime and must not be \
             borrowed mutably, got {:?}",
            other.map(|_| "Ok")
        ),
    }
}
