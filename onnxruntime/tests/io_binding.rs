//! `IoBinding` — tensors bound once and reused across runs, and the one thing
//! plain `Run` structurally cannot express.
//!
//! `Session::run_into` already covers output-buffer reuse, so this file is not
//! about that. It is about the two things an `IoBinding` adds:
//!
//! * **bindings that persist.** A decode loop binds its buffers once and rewrites
//!   them in place per step; nothing is re-validated, re-named or rebound.
//! * **one tensor as both an input and an output of the same run** — the second
//!   half of `ISS-006`, which `run_into` cannot express because it takes inputs
//!   as `&Value` and outputs as `&mut Value`.
//!
//! # The soundness question this file exists to answer
//!
//! `BindInput` **retains** the `OrtValue` and does not deep-copy it: on the
//! same-device path `utils::CopyOneInputAcrossDevices` short-circuits to
//! `target_mlvalue = source_mlvalue` (`utils.cc:212-217`), a refcount bump. That
//! refcount does **not** keep the Rust allocation alive, because
//! `CreateTensorWithDataAsOrtValue` only borrows — "`ReleaseValue` won't release
//! `p_data`" (`onnxruntime_c_api.h:1894`). So a binding that let the caller keep
//! and drop the `Value` would leave the runtime reading freed memory.
//!
//! [`a_bound_input_is_retained_not_dropped`] is the falsification: it binds a
//! tensor, then fills the heap with a poison pattern in blocks of exactly that
//! size, and asserts the run still produces the right answer. Its control,
//! [`the_poison_would_have_been_visible`], shows that a poisoned input is not
//! merely a different answer but a *failed run* — without which "the answer was
//! right" would be evidence of nothing.
//!
//! # What is deliberately *not* tested here
//!
//! Whether the bookkeeping arrays `GetBoundOutputNames` and
//! `GetBoundOutputValues` allocate are freed. Those never reach Rust's
//! allocator, so nothing in an integration test can see them; the instrument is
//! a caller-supplied `OrtAllocator`, and it lives in `src/io_binding.rs`'s unit
//! tests, where the binding's allocator field is reachable.

use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, LoggingLevel, OrtApiError, OrtError, RunOptions, Value, environment::Environment,
    session::Session,
};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
}

/// `input_1` `FLOAT [1, 6]` -> `dense_1` `FLOAT [1, 26]`, entirely static.
fn voice_model() -> PathBuf {
    data_dir().join("test_voice_commands").join("model.onnx")
}

/// Three `i64` inputs -> two `f32` outputs. The fixture for bind order, because
/// it is the only vendored model with more than one output.
fn bert_model() -> PathBuf {
    data_dir().join("bert_toy_optimized.onnx")
}

/// A single `Abs` node whose input and output are both rank-0 `FLOAT` — the same
/// shape, which is what makes aliasing expressible at all.
fn abs_model() -> PathBuf {
    data_dir().join("abs_0d_input.onnx")
}

/// A model inside the pinned `third_party/onnxruntime` submodule.
///
/// Canonicalized for the reason `tests/contract_probes.rs::submodule_model`
/// spells out and `docs/BUGS.md` BUG-005 records: the path reaches
/// `CreateSession` as a plain UTF-16 string, which Win32 refuses at 260
/// characters, while Rust's own `Path::exists` says `true` for the very same
/// file because `std::fs` rewrites long paths into the `\\?\` verbatim form.
/// Taking the workspace root from `.parent()` instead of appending `..` drops
/// the `\onnxruntime\..` round-trip the string used to carry, and
/// `canonicalize` returns the verbatim form, which lifts the ceiling instead of
/// squeezing under it.
///
/// The un-canonicalized path is returned when `canonicalize` fails — i.e. when
/// the submodule is not checked out — so the caller's own "run `git submodule
/// update --init`" assertion still names a path a human can act on.
fn submodule_model(relative: &str) -> PathBuf {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("CARGO_MANIFEST_DIR is a crate directory, so it has a parent");
    let raw = workspace_root
        .join("third_party")
        .join("onnxruntime")
        .join(relative);
    match std::fs::canonicalize(&raw) {
        Ok(canonical) => canonical,
        Err(_) => raw,
    }
}

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

fn session(environment: &Environment, model: PathBuf) -> Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model)
        .unwrap()
}

const INPUT: [f32; 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];

/// The value recycled heap blocks are filled with.
///
/// Chosen to be **outside** the voice model's embedding index range -- it reads
/// `input_1` as indices into a 109-row table -- so a run that read a poisoned
/// buffer would not merely compute something else, it would fail outright.
/// [`the_poison_would_have_been_visible`] pins that.
const POISON: f32 = -98_765.5;

/// A value no dense layer produces, so "still sentinel" and "written into" are
/// never the same observation.
const SENTINEL: f32 = -12_345.75;

/// What plain `run` produces for `INPUT` — the reference every bound run is
/// compared against, bit for bit.
fn reference(session: &Session<'_>, input: [f32; 6]) -> Vec<f32> {
    let value = Value::from_vec(input.to_vec(), [1, 6]).unwrap();
    let outputs = session.run([("input_1", &value)]).unwrap();
    outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}

// ---------------------------------------------------------------------------
// The basics
// ---------------------------------------------------------------------------

/// Bind an input, bind an output to the device, run — and get the same numbers
/// plain `run` gives.
///
/// Compared bit for bit rather than approximately: the same graph fed the same
/// bytes produces the same bits, and a tolerance would let a *nearly* right
/// answer — a partially written buffer, say — pass for the right one.
#[test]
fn a_bound_run_produces_what_plain_run_produces() {
    let environment = environment("io_binding_basic");
    let session = session(&environment, voice_model());
    let expected = reference(&session, INPUT);

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();

    let outputs = binding.run().unwrap();
    assert_eq!(outputs.len(), 1);
    assert!(!outputs.is_empty());
    assert_eq!(outputs.names().collect::<Vec<_>>(), ["dense_1"]);

    let actual: Vec<f32> = outputs
        .get("dense_1")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(actual, expected);

    // ...and positionally, which is the same value.
    assert_eq!(
        outputs[0].try_view::<f32>().unwrap().as_ptr(),
        outputs
            .get("dense_1")
            .unwrap()
            .try_view::<f32>()
            .unwrap()
            .as_ptr()
    );

    // Iteration yields the same pair.
    let pairs: Vec<&str> = (&outputs).into_iter().map(|(name, _)| name).collect();
    assert_eq!(pairs, ["dense_1"]);
    assert_eq!(outputs.iter().count(), 1);
}

/// `run_with_options` is the same run with a per-run options object attached.
#[test]
fn a_bound_run_accepts_run_options() {
    let environment = environment("io_binding_options");
    let session = session(&environment, voice_model());
    let expected = reference(&session, INPUT);

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();

    let mut options = RunOptions::new().unwrap();
    options.set_tag("io-binding").unwrap();

    let outputs = binding.run_with_options(&options).unwrap();
    let actual: Vec<f32> = outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(actual, expected);

    // The options were not consumed and the tag survived the run.
    assert_eq!(options.tag().unwrap(), "io-binding");
}

// ---------------------------------------------------------------------------
// Retention — the load-bearing property
// ---------------------------------------------------------------------------

/// **The falsification for retention.**
///
/// The tensor is moved into the binding and the caller keeps nothing. If the
/// binding did not hold it — if `bind_input` dropped its argument after handing
/// the pointer to ONNX Runtime — the `Box<Vec<f32>>` behind it would be freed at
/// that moment, because `ReleaseValue` never frees `p_data`
/// (`onnxruntime_c_api.h:1894`) and the runtime's own refcount is on the
/// `OrtValue`, not on the Rust allocation.
///
/// The instrument is heap reuse: after the bind, thousands of blocks of exactly
/// the freed size are allocated and filled with [`POISON`]. A freed input buffer
/// would be handed straight back out and overwritten, and the run below would
/// then fail outright -- `POISON` is outside the model's embedding index range,
/// which [`the_poison_would_have_been_visible`] is the control for. So both the
/// `unwrap` and the value comparison are load-bearing here.
#[test]
fn a_bound_input_is_retained_not_dropped() {
    let environment = environment("io_binding_retention");
    let session = session(&environment, voice_model());
    let expected = reference(&session, INPUT);

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();

    // Same element count as the bound input, so a recycled block is the same
    // size class. `Vec::with_capacity(6)` rather than a larger one for exactly
    // that reason.
    let churn: Vec<Vec<f32>> = (0..8192).map(|_| vec![POISON; 6]).collect();

    let outputs = binding.run().unwrap();
    let actual: Vec<f32> = outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        actual, expected,
        "the bound input was not the one that was bound"
    );

    // ...and the tensor is still reachable through the binding afterwards, with
    // its data intact.
    drop(outputs);
    let held: Vec<f32> = binding
        .input("input_1")
        .expect("the binding still holds the input it was given")
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(held, INPUT.to_vec());

    drop(churn);
}

/// The control for [`a_bound_input_is_retained_not_dropped`]: a poisoned input
/// is not merely a different answer, it is a **failed run**.
///
/// Without this, "the run produced the expected numbers" would be consistent
/// with a model that ignores its input, and the retention test would be evidence
/// of nothing. With it, the link is direct: the retention test calls
/// `binding.run().unwrap()`, and this shows that a buffer holding [`POISON`]
/// makes exactly that call return `Err`.
///
/// The voice model reads `input_1` as indices into a 109-row embedding table, so
/// `-98765.5` is out of bounds and the `Gather` says so.
#[test]
fn the_poison_would_have_been_visible() {
    let environment = environment("io_binding_control");
    let session = session(&environment, voice_model());

    let poisoned = Value::from_vec(vec![POISON; 6], [1, 6]).unwrap();
    match session.run([("input_1", &poisoned)]) {
        Err(OrtError::Run(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2);
            assert!(
                msg.contains("out of data bounds"),
                "unexpected message: {msg}"
            );
        }
        other => panic!(
            "a poisoned input must be visible, got {:?}",
            other.map(|_| "Ok")
        ),
    }

    // ...and the model is genuinely input-dependent, so "the numbers matched"
    // is a statement about the buffer and not about a constant graph.
    assert_ne!(
        reference(&session, INPUT),
        reference(&session, [9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    );
}

// ---------------------------------------------------------------------------
// Bind order, and names that are not NUL-terminated
// ---------------------------------------------------------------------------

/// `BoundOutputs` is **bind order**, not model order — which is why it is not
/// `Outputs`.
///
/// The model declares `prediction_scores` then `seq_relationship_score`. Binding
/// them the other way round must produce the other order. An implementation that
/// reused `Outputs`, or that read the names out of the session instead of out of
/// the binding, would return model order and fail here.
///
/// This is also the test that pins the **name slicing**. `GetBoundOutputNames`
/// returns one contiguous buffer of non-NUL-terminated UTF-8 plus a lengths
/// array (`onnxruntime_c_api.cc:1310-1332`); the blob here is
/// `"seq_relationship_scoreprediction_scores"` with no NUL anywhere in it, so a
/// `CStr::from_ptr` would read past the allocation. The exact-equality assertions
/// below are what make that visible rather than merely likely.
#[test]
fn bound_outputs_are_in_bind_order_and_their_names_are_sliced_by_length() {
    let environment = environment("io_binding_order");
    let session = session(&environment, bert_model());

    assert_eq!(
        session
            .outputs
            .iter()
            .map(|o| o.name.as_str())
            .collect::<Vec<_>>(),
        ["prediction_scores", "seq_relationship_score"],
        "the model's own order, which this test must NOT reproduce"
    );

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input(
            "input_ids",
            Value::from_vec(vec![1_i64, 2, 3, 4], [1, 4]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input(
            "token_type_ids",
            Value::from_vec(vec![0_i64; 4], [1, 4]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input(
            "input_mask",
            Value::from_vec(vec![1_i64; 4], [1, 4]).unwrap(),
        )
        .unwrap();

    // Deliberately the reverse of the model's order.
    binding
        .bind_output_to_device("seq_relationship_score")
        .unwrap();
    binding.bind_output_to_device("prediction_scores").unwrap();

    let outputs = binding.run().unwrap();
    assert_eq!(
        outputs.names().collect::<Vec<_>>(),
        ["seq_relationship_score", "prediction_scores"],
        "bind order, not model order"
    );

    // Shapes confirm the names are attached to the right tensors, so a correct
    // order with swapped values could not pass.
    assert_eq!(outputs[0].try_view::<f32>().unwrap().shape(), &[1, 2]);
    assert_eq!(outputs[1].try_view::<f32>().unwrap().shape(), &[1, 4, 99]);
    assert_eq!(
        outputs
            .get("seq_relationship_score")
            .unwrap()
            .try_view::<f32>()
            .unwrap()
            .shape(),
        &[1, 2]
    );
    assert_eq!(
        outputs
            .get("prediction_scores")
            .unwrap()
            .try_view::<f32>()
            .unwrap()
            .shape(),
        &[1, 4, 99]
    );

    // A name nobody bound is reported with the names that were bound.
    match outputs.get("dense_1") {
        Err(OrtError::UnknownOutputName { name, available }) => {
            assert_eq!(name, "dense_1");
            assert_eq!(available, ["seq_relationship_score", "prediction_scores"]);
        }
        other => panic!("expected UnknownOutputName, got {:?}", other.map(|_| "Ok")),
    }
}

// ---------------------------------------------------------------------------
// At least one output
// ---------------------------------------------------------------------------

/// A run with no bound output is refused by ONNX Runtime, and this crate lets it
/// do the refusing.
///
/// `ORT_INVALID_ARGUMENT` (code 2) and "At least one output should be
/// requested." (`inference_session.cc:3098-3099`). Plain `Session::run` cannot
/// reach this error at all — it always requests every output the model declares
/// — which is exactly why it needs a test here.
///
/// The **code** is asserted, not merely that an error came back: an error from a
/// missing input, a bad name or an unloadable library would all be `Err` too.
#[test]
fn a_run_with_no_bound_output_is_refused() {
    let environment = environment("io_binding_no_output");
    let session = session(&environment, voice_model());

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();

    match binding.run() {
        Err(OrtError::RunWithBinding(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2, "ORT_INVALID_ARGUMENT");
            assert!(
                msg.contains("At least one output should be requested"),
                "unexpected message: {msg}"
            );
        }
        other => panic!(
            "a run with no bound output must be refused, got {:?}",
            other.map(|_| "Ok")
        ),
    }

    // Bind one and the same binding runs.
    binding.bind_output_to_device("dense_1").unwrap();
    assert_eq!(binding.run().unwrap().len(), 1);

    // ...and clearing the outputs puts it back where it was, which is what makes
    // the first half attributable to the absence of an output rather than to
    // some other state the binding was in.
    binding.clear_outputs();
    match binding.run() {
        Err(OrtError::RunWithBinding(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2);
            assert!(msg.contains("At least one output should be requested"));
        }
        other => panic!("expected the same refusal, got {:?}", other.map(|_| "Ok")),
    }
}

// ---------------------------------------------------------------------------
// ISS-006: one tensor as both input and output
// ---------------------------------------------------------------------------

/// **The capability `ISS-006` recorded as missing.**
///
/// `Session::run_into` takes inputs as `&Value` and outputs as `&mut Value`, so
/// the borrow checker forbids one `Value` being both — recorded as "One `Value`
/// cannot be both an input and an output of the same call". ONNX Runtime accepts
/// the aliasing; this crate simply had no shape for it.
///
/// `bind_input_output` is that shape, and it is sound for the reason the
/// refusal existed: the binding *owns* the tensor, so no second Rust reference
/// to the buffer can exist while the runtime writes through it.
///
/// `abs_0d_input.onnx` is the fixture because its input and output are declared
/// at the **same** shape (both rank-0 `FLOAT`), which is the precondition for
/// aliasing to be legal at all — a pre-allocated output whose shape differs from
/// the computed one is rejected.
#[test]
fn one_tensor_can_be_both_an_input_and_an_output() {
    let environment = environment("io_binding_alias");
    let session = session(&environment, abs_model());

    let input_name = session.inputs[0].name.clone();
    let output_name = session.outputs[0].name.clone();

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input_output(
            &input_name,
            &output_name,
            Value::from_vec(vec![-5.0_f32], []).unwrap(),
        )
        .unwrap();

    let outputs = binding.run().unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs.names().collect::<Vec<_>>(), [output_name.as_str()]);
    assert_eq!(outputs[0].try_view::<f32>().unwrap()[[]], 5.0);
    drop(outputs);

    // The point of aliasing: the *input* tensor is where the answer landed.
    // One buffer, rewritten in place, no second allocation.
    let held = binding
        .input(&input_name)
        .expect("still bound as the input");
    assert_eq!(held.try_view::<f32>().unwrap()[[]], 5.0);
    assert!(
        std::ptr::eq(
            binding
                .input(&input_name)
                .unwrap()
                .try_view::<f32>()
                .unwrap()
                .as_ptr(),
            binding
                .output(&output_name)
                .unwrap()
                .try_view::<f32>()
                .unwrap()
                .as_ptr(),
        ),
        "the input and the output must be the same buffer, or nothing was aliased"
    );

    // Feed it again from its own result: |5.0| is 5.0, and the buffer never moved.
    let before = binding
        .input(&input_name)
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .as_ptr();
    binding
        .input_mut(&input_name)
        .unwrap()
        .try_view_mut::<f32>()
        .unwrap()[[]] = -7.5;
    let outputs = binding.run().unwrap();
    assert_eq!(outputs[0].try_view::<f32>().unwrap()[[]], 7.5);
    drop(outputs);
    assert_eq!(
        binding
            .input(&input_name)
            .unwrap()
            .try_view::<f32>()
            .unwrap()
            .as_ptr(),
        before,
        "the aliased buffer moved between runs"
    );
}

// ---------------------------------------------------------------------------
// Persistence across runs — the decode-loop shape
// ---------------------------------------------------------------------------

/// Bind once, rewrite in place, run many times: the same two buffers for the
/// whole loop.
///
/// Both addresses are captured before the loop and re-checked every step, so a
/// silent reallocation would fail rather than merely be slower. The eight
/// results are then compared pairwise: eight distinct inputs must give eight
/// distinct outputs, or the loop is re-reading one stale buffer and the "no
/// reallocation" claim is vacuous.
#[test]
fn one_binding_serves_many_runs_without_reallocating() {
    let environment = environment("io_binding_loop");
    let session = session(&environment, voice_model());

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input(
            "input_1",
            Value::from_vec(vec![0.0_f32; 6], [1, 6]).unwrap(),
        )
        .unwrap();
    binding
        .bind_output(
            "dense_1",
            Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap(),
        )
        .unwrap();

    let input_buffer = binding
        .input("input_1")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .as_ptr();
    let output_buffer = binding
        .output("dense_1")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .as_ptr();

    let mut seen: Vec<Vec<f32>> = Vec::new();
    for step in 0..8_u32 {
        for (i, slot) in binding
            .input_mut("input_1")
            .unwrap()
            .try_view_mut::<f32>()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *slot = (step as f32) + (i as f32) / 10.0;
        }

        let outputs = binding.run().unwrap();
        assert_eq!(outputs.len(), 1);
        seen.push(
            outputs[0]
                .try_view::<f32>()
                .unwrap()
                .iter()
                .copied()
                .collect(),
        );
        drop(outputs);

        assert_eq!(
            binding
                .input("input_1")
                .unwrap()
                .try_view::<f32>()
                .unwrap()
                .as_ptr(),
            input_buffer,
            "step {step} moved the input buffer"
        );
        assert_eq!(
            binding
                .output("dense_1")
                .unwrap()
                .try_view::<f32>()
                .unwrap()
                .as_ptr(),
            output_buffer,
            "step {step} moved the output buffer"
        );
    }

    for (i, a) in seen.iter().enumerate() {
        for (j, b) in seen.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "steps {i} and {j} produced the same output");
        }
    }

    // The caller's own bound output holds the last step's result, which is what
    // "written into in place" means.
    let held: Vec<f32> = binding
        .output("dense_1")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(held, *seen.last().unwrap());
    assert!(!held.contains(&SENTINEL));
}

// ---------------------------------------------------------------------------
// The synchronisation barriers — wiring only, and that is the entire claim
// ---------------------------------------------------------------------------

/// `synchronize_inputs` and `synchronize_outputs` reach the runtime, hand it the
/// binding, and route the status back.
///
/// # What this test does NOT show
///
/// **It shows nothing whatsoever about synchronisation**, and the fact that it
/// passes is not evidence that any device was synchronised. On the CPU execution
/// provider -- the only one this crate can select, and the only one anything in
/// this repository has ever run against -- both calls are documented no-ops and
/// are no-ops in the source: `SyncProviders` collects only providers that are
/// `!= kCpuExecutionProvider` (`IOBinding.cc:55`), so on a CPU-only graph the set
/// is empty, the `Sync()` loop (`:60-67`) never runs, and `Status::OK()` comes
/// back having called nothing.
///
/// Two specific things this test is therefore unable to detect, said plainly so
/// that a later reader does not mistake a green run for coverage:
///
/// * an implementation that swapped the two vtable slots -- `synchronize_inputs`
///   calling `SynchronizeBoundOutputs` and vice versa -- would pass this test,
///   because both are no-ops over different node-info maps and neither produces
///   an observable difference on CPU;
/// * an implementation that did nothing at all beyond returning `Ok(())` would
///   pass every assertion below except by way of the deliberate mutation
///   recorded in the report for this change, which is why that mutation was run.
///
/// # What it does show
///
/// That the vtable slot exists in the loaded 1.28.0 runtime and is reachable,
/// that the binding pointer is accepted, that the returned `OrtStatus` is routed
/// rather than dropped, and that calling the barriers around a run leaves the
/// numbers bit-identical to a run without them -- which is what "no-op" means
/// where it can be observed at all.
#[test]
fn the_synchronisation_barriers_are_wired_up_and_change_nothing_on_cpu() {
    let environment = environment("io_binding_sync");
    let session = session(&environment, voice_model());
    let expected = reference(&session, INPUT);

    let mut binding = session.io_binding().unwrap();

    // Before anything is bound. `SyncProviders` walks the *session's* node-info
    // maps, not the binding's feeds, so an empty binding is a legal argument --
    // and if that ever stopped being true this would be the first thing to fail.
    binding.synchronize_inputs().unwrap();
    binding.synchronize_outputs().unwrap();

    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();

    // The documented ordering: inputs before the run, outputs after it.
    binding.synchronize_inputs().unwrap();

    let outputs = binding.run().unwrap();
    assert_eq!(outputs.len(), 1);
    let produced: Vec<f32> = outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    drop(outputs);

    binding.synchronize_outputs().unwrap();

    // Bit for bit, not approximately: a barrier that perturbed the result would
    // be a defect however small the perturbation.
    assert_eq!(
        produced, expected,
        "synchronising around the run must not change the numbers"
    );

    // And they are still callable afterwards -- the calls are not one-shot and
    // do not consume the binding's state.
    binding.synchronize_inputs().unwrap();
    binding.synchronize_outputs().unwrap();

    let again = binding.run().unwrap();
    assert_eq!(
        again[0]
            .try_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<f32>>(),
        expected,
        "a second run after synchronising must still produce the reference"
    );
}

// ---------------------------------------------------------------------------
// Rebinding, clearing, and names the model does not declare
// ---------------------------------------------------------------------------

/// Binding a name twice replaces the first binding rather than adding a second
/// (`IOBinding.cc:15-24`), and the displaced tensor is released rather than
/// leaked.
#[test]
fn rebinding_a_name_replaces_the_previous_tensor() {
    let environment = environment("io_binding_rebind");
    let session = session(&environment, voice_model());
    let second = [9.0_f32, 8.0, 7.0, 6.0, 5.0, 4.0];
    let expected = reference(&session, second);
    assert_ne!(
        expected,
        reference(&session, INPUT),
        "the two inputs must give different answers, or 'the second one won' is vacuous"
    );

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding
        .bind_input("input_1", Value::from_vec(second.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();

    // Exactly one tensor is held for that name, and it is the second one.
    assert_eq!(
        binding
            .input("input_1")
            .unwrap()
            .try_view::<f32>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        second.to_vec()
    );

    let outputs = binding.run().unwrap();
    let actual: Vec<f32> = outputs[0]
        .try_view::<f32>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(actual, expected);
}

/// Clearing releases the tensors that served only the cleared role, and leaves
/// the other role's alone.
#[test]
fn clearing_one_side_leaves_the_other_bound() {
    let environment = environment("io_binding_clear");
    let session = session(&environment, voice_model());

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding
        .bind_output(
            "dense_1",
            Value::from_vec(vec![SENTINEL; 26], [1, 26]).unwrap(),
        )
        .unwrap();

    binding.clear_inputs();
    assert!(binding.input("input_1").is_none());
    assert!(
        binding.output("dense_1").is_some(),
        "clearing the inputs must not touch the outputs"
    );

    binding.clear_outputs();
    assert!(binding.output("dense_1").is_none());
}

/// A tensor bound under *both* roles survives clearing one of them.
///
/// This is the case a naive "drop everything with this name" would get wrong:
/// the runtime still holds the tensor for the other role, so releasing it would
/// be a use-after-free rather than a tidy-up.
#[test]
fn an_aliased_tensor_survives_clearing_one_of_its_roles() {
    let environment = environment("io_binding_alias_clear");
    let session = session(&environment, abs_model());
    let input_name = session.inputs[0].name.clone();
    let output_name = session.outputs[0].name.clone();

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input_output(
            &input_name,
            &output_name,
            Value::from_vec(vec![-3.0_f32], []).unwrap(),
        )
        .unwrap();

    binding.clear_outputs();
    assert!(binding.output(&output_name).is_none());
    let still_there = binding
        .input(&input_name)
        .expect("still bound as the input, so still alive");
    assert_eq!(still_there.try_view::<f32>().unwrap()[[]], -3.0);

    // And the reverse, from a fresh binding.
    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input_output(
            &input_name,
            &output_name,
            Value::from_vec(vec![-4.0_f32], []).unwrap(),
        )
        .unwrap();
    binding.clear_inputs();
    assert!(binding.input(&input_name).is_none());
    assert_eq!(
        binding
            .output(&output_name)
            .expect("still bound as the output")
            .try_view::<f32>()
            .unwrap()[[]],
        -4.0
    );
}

/// A name the model does not declare is refused here, by this crate, naming the
/// ones it does declare — rather than reaching the runtime.
#[test]
fn a_name_the_model_does_not_declare_is_refused() {
    let environment = environment("io_binding_names");
    let session = session(&environment, voice_model());
    let mut binding = session.io_binding().unwrap();

    match binding.bind_input("nope", Value::from_vec(vec![0.0_f32; 6], [1, 6]).unwrap()) {
        Err(OrtError::UnknownInputName { name, available }) => {
            assert_eq!(name, "nope");
            assert_eq!(available, ["input_1"]);
        }
        other => panic!("expected UnknownInputName, got {:?}", other.map(|_| "Ok")),
    }

    match binding.bind_output("nope", Value::from_vec(vec![0.0_f32; 26], [1, 26]).unwrap()) {
        Err(OrtError::UndeclaredOutput { name, available }) => {
            assert_eq!(name, "nope");
            assert_eq!(available, ["dense_1"]);
        }
        other => panic!("expected UndeclaredOutput, got {:?}", other.map(|_| "Ok")),
    }

    match binding.bind_output_to_device("nope") {
        Err(OrtError::UndeclaredOutput { name, .. }) => assert_eq!(name, "nope"),
        other => panic!("expected UndeclaredOutput, got {:?}", other.map(|_| "Ok")),
    }

    // The refusals left the binding usable.
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();
    binding.bind_output_to_device("dense_1").unwrap();
    assert_eq!(binding.run().unwrap().len(), 1);
}

/// A tensor whose buffer the *runtime* allocated is refused as a bound output,
/// exactly as `Session::run_into` refuses it.
///
/// `IoBinding` relaxes nothing here, and that is worth a test rather than a
/// comment: `BindOutput` itself enforces no such rule, so the restriction would
/// have lapsed on this path by simple omission. `ISS-006`'s first half is
/// unchanged.
///
/// Binding one as an *input* is unaffected — an input is only read — and the
/// second half of this test pins that, so the refusal cannot quietly widen into
/// "runtime-allocated tensors are not usable with a binding".
#[test]
fn a_runtime_allocated_buffer_is_refused_as_a_bound_output() {
    let environment = environment("io_binding_owned");
    let voice = session(&environment, voice_model());

    let input = Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap();
    let produced = voice.run([("input_1", &input)]).unwrap();
    let (_, produced) = produced.into_iter().next().unwrap();

    let mut binding = voice.io_binding().unwrap();
    match binding.bind_output("dense_1", produced) {
        Err(OrtError::RuntimeOwnedOutputBuffer { name }) => assert_eq!(name, "dense_1"),
        other => panic!(
            "expected RuntimeOwnedOutputBuffer, got {:?}",
            other.map(|_| "Ok")
        ),
    }

    // ...but the same tensor is fine as an *input*, because an input is read
    // rather than written. `abs_0d_input.onnx` is used because its input type
    // and rank match what an inference output of it looks like.
    let abs = session(&environment, abs_model());
    let seed = Value::from_vec(vec![-2.0_f32], []).unwrap();
    let first = abs
        .run([(abs.inputs[0].name.as_str(), &seed)])
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
        .1;

    let mut binding = abs.io_binding().unwrap();
    binding.bind_input(&abs.inputs[0].name, first).unwrap();
    binding.bind_output_to_device(&abs.outputs[0].name).unwrap();
    let outputs = binding.run().unwrap();
    assert_eq!(outputs[0].try_view::<f32>().unwrap()[[]], 2.0);
}

/// A bound output of the wrong shape is refused **before** the run, with the
/// same error `Session::run_into` would have given.
///
/// Exact-shape output reuse is the same rule `Session::run_into` documents, and
/// `IoBinding` does not soften it — nor, since the Plan 3 final review, does it
/// diagnose it differently. This used to reach the runtime and come back as an
/// opaque `RunWithBinding`, while the identical mistake through `run_into`
/// produced a named `OutputShapeMismatch` carrying both shapes. Two rigours for
/// one capability; the check now lives in one function that both paths call
/// (`session::check_preallocated_output`).
///
/// The assertion is on the *named* error and on both shapes, which is strictly
/// more than the old form asserted (an ORT status code and a substring).
#[test]
fn a_bound_output_of_the_wrong_shape_is_refused_before_the_run() {
    let environment = environment("io_binding_shape");
    let session = session(&environment, voice_model());

    // What the model actually declares, read from the session rather than
    // assumed — the error must report exactly this.
    let declared = session
        .outputs
        .iter()
        .find(|o| o.name == "dense_1")
        .expect("the voice model declares dense_1")
        .dimensions
        .clone();

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input("input_1", Value::from_vec(INPUT.to_vec(), [1, 6]).unwrap())
        .unwrap();

    match binding.bind_output(
        "dense_1",
        Value::from_vec(vec![0.0_f32; 64], [1, 64]).unwrap(),
    ) {
        Err(OrtError::OutputShapeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, "dense_1");
            assert_eq!(actual, vec![1, 64]);
            assert_eq!(expected, declared);
        }
        other => panic!(
            "expected OutputShapeMismatch, got {:?}",
            other.map(|()| "Ok")
        ),
    }

    // The refusal is a refusal, not a silent no-op: nothing was bound, so the
    // binding still has no output and the runtime says so.
    match binding.run() {
        Err(OrtError::RunWithBinding(OrtApiError::Status { code, msg })) => {
            assert_eq!(code, 2, "ORT_INVALID_ARGUMENT");
            assert!(
                msg.contains("At least one output should be requested"),
                "the failed bind must not have bound anything: {msg}"
            );
        }
        other => panic!("expected a rejection, got {:?}", other.map(|_| "Ok")),
    }
}

/// A bound output of the wrong *element type* is refused before the run too, and
/// the type is reported before the shape.
///
/// The companion to the test above: `check_preallocated_output` checks the
/// element type first, because a buffer of the wrong type is wrong whatever its
/// shape. `dense_1` is `FLOAT`; this hands it an `f64` buffer whose shape is
/// *also* wrong, and requires the report to name the type — which is what pins
/// the ordering rather than merely the existence of the check.
#[test]
fn a_bound_output_of_the_wrong_element_type_is_refused_before_the_run() {
    let environment = environment("io_binding_type");
    let session = session(&environment, voice_model());

    let declared = session
        .outputs
        .iter()
        .find(|o| o.name == "dense_1")
        .expect("the voice model declares dense_1")
        .output_type;
    assert_eq!(
        declared,
        ElementType::Float,
        "the fixture's own declaration"
    );

    let mut binding = session.io_binding().unwrap();
    match binding.bind_output(
        "dense_1",
        Value::from_vec(vec![0.0_f64; 64], [1, 64]).unwrap(),
    ) {
        Err(OrtError::OutputTypeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, "dense_1");
            assert_eq!(actual, ElementType::Double);
            assert_eq!(expected, ElementType::Float);
        }
        other => panic!(
            "expected OutputTypeMismatch, got {:?}",
            other.map(|()| "Ok")
        ),
    }
}

// ---------------------------------------------------------------------------
// The strong form of aliasing: a real in-place KV cache
// ---------------------------------------------------------------------------

/// One buffer serving as `past_k` and `present_k` across three decode steps —
/// the in-place KV cache `ISS-006` said this crate could not express.
///
/// `#[ignore]`d for the reason every probe that reads `third_party/` is:
/// `tests/data/README.md` establishes that the default `cargo test` must never
/// need the submodule, and `dmmha_self_attn.onnx` is not vendored. Run it with
///
/// ```text
/// cargo test -p onnxruntime --test io_binding -- --ignored --nocapture
/// ```
///
/// The fixture is the only kind that can work: its single
/// `DecoderMaskedMultiHeadAttention` node carries `past_present_share_buffer=1`,
/// which is what makes it declare `past_k` and `present_k` at the *same* shape
/// (`FLOAT [batch, 2, max_sequence_length, 32]`). A plain growing cache — where
/// `present` is one row longer than `past` — cannot alias, because the runtime
/// rejects a pre-allocated output whose shape differs from the computed one.
///
/// The instrument is a sentinel count. `2 * 4 * 32 = 256` cells start at
/// [`SENTINEL`]; one decode step writes `num_heads (2) x head_size (32) = 64` of
/// them, so the count must fall 256 -> 192 -> 128 -> 64 and no faster. A copy
/// into a second buffer would leave the caller's at 256.
#[test]
#[ignore = "needs the third_party/onnxruntime submodule: git submodule update --init"]
fn an_in_place_kv_cache_through_one_binding() {
    const MAX_SEQ: usize = 4;
    const HEADS: usize = 2;
    const HEAD_SIZE: usize = 32;
    const HIDDEN: usize = HEADS * HEAD_SIZE;
    const CELLS: usize = HEADS * MAX_SEQ * HEAD_SIZE;

    let model = submodule_model("onnxruntime/test/testdata/dmmha_self_attn.onnx");
    assert!(
        model.exists(),
        "dmmha_self_attn.onnx is missing: {}\nrun `git submodule update --init` first",
        model.display()
    );

    let environment = environment("io_binding_kv");
    let session = session(&environment, model);

    let mut binding = session.io_binding().unwrap();
    binding
        .bind_input(
            "q",
            Value::from_vec(vec![0.10_f32; HIDDEN], [1, 1, HIDDEN]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input(
            "k",
            Value::from_vec(vec![0.20_f32; HIDDEN], [1, 1, HIDDEN]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input(
            "v",
            Value::from_vec(vec![0.30_f32; HIDDEN], [1, 1, HIDDEN]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input(
            "b",
            Value::from_vec(vec![0.0_f32; HIDDEN * 3], [HIDDEN * 3]).unwrap(),
        )
        .unwrap();
    binding
        .bind_input("past_seq_len", Value::from_vec(vec![0_i32], [1]).unwrap())
        .unwrap();
    binding
        .bind_input("beam_width", Value::from_vec(vec![1_i32], [1]).unwrap())
        .unwrap();
    binding
        .bind_input(
            "cache_indir",
            Value::from_vec(vec![0_i32; MAX_SEQ], [1, 1, MAX_SEQ]).unwrap(),
        )
        .unwrap();

    // The cache: ONE tensor per side, bound as the `past_*` input and as the
    // `present_*` output of the same run.
    for (past, present) in [("past_k", "present_k"), ("past_v", "present_v")] {
        binding
            .bind_input_output(
                past,
                present,
                Value::from_vec(vec![SENTINEL; CELLS], [1, HEADS, MAX_SEQ, HEAD_SIZE]).unwrap(),
            )
            .unwrap();
    }
    binding.bind_output_to_device("o").unwrap();

    let k_buffer = binding
        .input("past_k")
        .unwrap()
        .try_view::<f32>()
        .unwrap()
        .as_ptr();

    let mut sentinels: Vec<usize> = Vec::new();
    for step in 0..3_i32 {
        binding
            .input_mut("past_seq_len")
            .unwrap()
            .try_view_mut::<i32>()
            .unwrap()[[0]] = step;

        let outputs = binding.run().unwrap();
        assert_eq!(outputs.len(), 3);
        drop(outputs);

        let cache = binding.input("past_k").unwrap();
        let view = cache.try_view::<f32>().unwrap();
        assert_eq!(
            view.as_ptr(),
            k_buffer,
            "step {step} moved the cache buffer, so it is not in place"
        );
        sentinels.push(view.iter().filter(|x| **x == SENTINEL).count());
    }

    assert_eq!(
        sentinels,
        vec![
            CELLS - HEADS * HEAD_SIZE,
            CELLS - 2 * HEADS * HEAD_SIZE,
            CELLS - 3 * HEADS * HEAD_SIZE
        ],
        "exactly one position row per step must be written, in place"
    );
    println!("in-place KV cache through IoBinding: sentinels {CELLS} -> {sentinels:?}");
}
