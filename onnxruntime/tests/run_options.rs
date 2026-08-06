//! Cancellation: does terminating from another thread actually stop a run, and
//! is the `RunOptions` still usable afterwards?
//!
//! # Why both halves matter, and why the second one matters more
//!
//! The obvious assertion is "a terminated run returns `Err`". On its own it is
//! nearly worthless: a `RunOptions` that was *permanently* poisoned by its first
//! cancellation would satisfy it and still be useless, because the flag stays
//! set and every later run fails at its first executor step. The C API says so
//! itself -- `RunOptionsUnsetTerminate` exists "so the OrtRunOptions instance
//! can be used in a new OrtApi::Run call without it instantly terminating"
//! (`onnxruntime_c_api.h:1864`). So the load-bearing assertion is the second
//! one: *the same* options, after `unset_terminate`, run to completion and
//! produce the same output as an untouched run.
//!
//! # What is deterministic here and what is not
//!
//! `a_terminate_from_another_thread_fails_the_run` and its reuse half are
//! **timing-free**: a second thread sets the flag and is *joined* before the run
//! starts, so the ordering is established by `join`, not by luck. What it proves
//! is that a cross-thread `RunOptionsSetTerminate` reaches the run and fails it,
//! and that `unset_terminate` undoes that -- not that an inference already
//! executing can be interrupted part-way.
//!
//! `another_thread_cancels_a_session_that_is_running_flat_out` closes part of
//! that gap without introducing a sleep: the cancelling thread fires
//! immediately, the running thread loops, and the loop is guaranteed to observe
//! the failure because once the flag is set *every* subsequent run fails.
//! Whether the flag landed inside a `Run` or between two of them is not
//! something it can tell -- and it does not claim to.
//!
//! Interrupting a genuinely in-flight inference needs a model slow enough to
//! catch mid-execution, which is a timing question and therefore lives in
//! `mid_flight_termination_is_measured_not_asserted`, which is `#[ignore]`d. A
//! flaky timing-dependent test in the default suite would be worse than an
//! honest gap.
//!
//! # A note on what does *not* cross the thread boundary
//!
//! Neither `Session` nor `RunOptions` is `Send` here. Only `TerminateHandle` is,
//! and the C API's sanction for that is specific: "If a currently executing
//! session needs to be force terminated, this can be called from another thread"
//! (`onnxruntime_c_api.h:1854`). These tests are shaped by that sentence -- the
//! session and the options stay put; the capability travels.

use std::{
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use ndarray::{Array, ArrayD, IxDyn};
use onnxruntime::{
    GraphOptimizationLevel, LoggingLevel, OrtApiError, OrtError, RunOptions, Value,
    environment::Environment, session::Session,
};

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(file)
}

fn session(environment: &Environment, model: PathBuf) -> Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_optimization_level(GraphOptimizationLevel::Basic)
        .unwrap()
        .with_model_from_file(model)
        .unwrap()
}

/// `upsample.onnx` declares one FLOAT input of shape `[None, None, None, 3]`.
/// Small and fast: these tests are about cancellation, not about arithmetic.
fn upsample_input() -> Value {
    let array: Array<f32, _> = Array::zeros((1, 4, 4, 3));
    Value::from_array(array.view().into_dyn()).unwrap()
}

/// The error a terminated run reports.
///
/// Matched on the runtime's own message rather than on "some error", so that a
/// run failing for an *unrelated* reason -- a bad feed, a missing input --
/// cannot be mistaken for a successful cancellation. The text comes from
/// `core/framework/stream_execution_context.cc:233`.
fn assert_is_termination(error: &OrtError) {
    match error {
        OrtError::Run(OrtApiError::Status { code, msg }) => {
            assert!(
                msg.contains("terminate flag"),
                "the run failed, but not because it was terminated: code {code} — {msg}"
            );
        }
        other => panic!("expected OrtError::Run carrying a status, got {other:?}"),
    }
}

// ===========================================================================
// The falsification, both halves, with no timing anywhere
// ===========================================================================

/// **Both halves of the falsification.**
///
/// 1. A run whose `RunOptions` were terminated *from another thread* returns
///    `Err`, and the error is the runtime's terminate error rather than any
///    other failure.
/// 2. The **same** `RunOptions`, after `unset_terminate`, runs to completion and
///    produces the same output as an untouched run.
///
/// The second half is what makes the first one mean anything. It is also what
/// `onnxruntime_c_api.h:1864` documents, in exactly these words.
#[test]
fn a_terminate_from_another_thread_fails_the_run_and_the_same_options_then_work() {
    let environment = environment("run_options_terminate");
    let session = session(&environment, data("upsample.onnx"));
    let input = upsample_input();
    let name = session.inputs[0].name.clone();

    // The control: what an uncancelled run produces, so the reuse half has
    // something to be equal to. Copied out of the `Outputs` before it is
    // dropped -- a view borrows the `Value` it came from.
    let control = session.run([(name.as_str(), &input)]).unwrap();
    let expected: ArrayD<f32> = control[0].try_view::<f32>().unwrap().to_owned();
    drop(control);
    assert_eq!(expected.shape(), &[1, 8, 8, 3]);

    let options = RunOptions::new().unwrap();

    // ---- half 1: terminated from another thread -> Err ---------------------
    //
    // The handle is *moved* into the thread and the thread is joined, so the
    // flag is provably set by a different thread and provably set before the
    // run below starts. No sleep, no timing assumption.
    let handle = options.terminate_handle();
    let terminating_thread = thread::spawn(move || handle.terminate());
    terminating_thread
        .join()
        .expect("the terminating thread must not panic")
        .expect("RunOptionsSetTerminate must succeed");

    match session.run_with_options([(name.as_str(), &input)], &options) {
        Err(e) => assert_is_termination(&e),
        Ok(_) => panic!(
            "a run whose options carry the terminate flag must fail; \
             onnxruntime_c_api.h:1864 says so by describing what unsetting it is for"
        ),
    }

    // The same run without the options still works, which shows the failure
    // above belongs to the options and not to the session.
    assert!(
        session.run([(name.as_str(), &input)]).is_ok(),
        "terminating a RunOptions must not damage the Session"
    );

    // ---- half 2: the SAME options, unset, run to completion -----------------
    options.unset_terminate().unwrap();

    let outputs = session
        .run_with_options([(name.as_str(), &input)], &options)
        .expect(
            "after unset_terminate the same RunOptions must be reusable \
             (onnxruntime_c_api.h:1864)",
        );
    let actual = outputs[0].try_view::<f32>().unwrap();
    assert_eq!(
        actual.to_owned(),
        expected,
        "the reused options must produce the same result as an untouched run"
    );

    // And it is reusable more than once, not just the one time.
    assert!(
        session
            .run_with_options([(name.as_str(), &input)], &options)
            .is_ok()
    );
}

/// A second thread cancels a session that is running back-to-back inferences.
///
/// **What this proves:** a `TerminateHandle` sent to another thread reaches a
/// session that is actively running and fails it, without any sleep or timing
/// assumption -- once the flag is set, *every* subsequent run fails at its first
/// executor step (`stream_execution_context.cc:232-237`), so the loop below
/// cannot miss it.
///
/// **What this does not prove:** that the flag landed *inside* a `Run` rather
/// than between two of them. See
/// `mid_flight_termination_is_measured_not_asserted` for that question, and for
/// why it is not asserted here.
#[test]
fn another_thread_cancels_a_session_that_is_running_flat_out() {
    /// Far more iterations than a thread spawn can possibly outlast, so that
    /// exhausting it is a real failure rather than a tight budget.
    const MAX_RUNS: usize = 100_000;
    /// A wall-clock stop as well, so a pathologically slow machine reports a
    /// timeout instead of spinning for the whole test timeout.
    const BUDGET: Duration = Duration::from_secs(60);

    let environment = environment("run_options_cancel_loop");
    let session = session(&environment, data("upsample.onnx"));
    let input = upsample_input();
    let name = session.inputs[0].name.clone();

    let options = RunOptions::new().unwrap();
    let handle = options.terminate_handle();

    // The cancelling thread fires as soon as it is scheduled. It is deliberately
    // NOT synchronised with the loop: whichever moment it lands in, the loop
    // observes the consequence.
    let (started, cancelled) = mpsc::channel();
    let canceller = thread::spawn(move || {
        let outcome = handle.terminate();
        let _ = started.send(());
        outcome
    });

    let began = Instant::now();
    let mut completed = 0usize;
    let mut failure = None;
    while completed < MAX_RUNS && began.elapsed() < BUDGET {
        match session.run_with_options([(name.as_str(), &input)], &options) {
            Ok(_) => completed += 1,
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
    }
    let elapsed = began.elapsed();

    canceller
        .join()
        .expect("the cancelling thread must not panic")
        .expect("RunOptionsSetTerminate must succeed");
    // Only read after the join, so this is a fact about ordering rather than a
    // poll.
    assert!(
        cancelled.try_recv().is_ok(),
        "the cancelling thread must have run"
    );

    println!(
        "{completed} runs completed before the cross-thread terminate took effect, \
         in {elapsed:?}"
    );

    match failure {
        Some(e) => assert_is_termination(&e),
        None => panic!(
            "{completed} runs in {elapsed:?} and none was cancelled; the terminate \
             flag set by the other thread never took effect"
        ),
    }
}

/// Fresh options change nothing: `run_with_options` and `run` agree.
///
/// Without this, "the terminated run failed" would be consistent with
/// `run_with_options` being broken in general.
#[test]
fn run_with_untouched_options_matches_plain_run() {
    let environment = environment("run_options_equivalence");
    let session = session(&environment, data("upsample.onnx"));
    let input = upsample_input();
    let name = session.inputs[0].name.clone();

    let plain = session.run([(name.as_str(), &input)]).unwrap();
    let options = RunOptions::new().unwrap();
    let with_options = session
        .run_with_options([(name.as_str(), &input)], &options)
        .unwrap();

    assert_eq!(
        with_options.names().collect::<Vec<_>>(),
        plain.names().collect::<Vec<_>>()
    );
    assert_eq!(
        with_options[0].try_view::<f32>().unwrap().to_owned(),
        plain[0].try_view::<f32>().unwrap().to_owned()
    );
}

/// The same options carry a tag across a run, and every error `run` can report
/// `run_with_options` reports identically.
#[test]
fn options_carry_a_tag_and_report_the_same_errors_as_run() {
    let environment = environment("run_options_tag");
    let session = session(&environment, data("upsample.onnx"));
    let input = upsample_input();
    let name = session.inputs[0].name.clone();

    let mut options = RunOptions::new().unwrap();
    options.set_tag("t2-02-tag").unwrap();
    assert!(
        session
            .run_with_options([(name.as_str(), &input)], &options)
            .is_ok()
    );
    assert_eq!(
        options.tag().unwrap(),
        "t2-02-tag",
        "the run must not disturb the tag"
    );

    // The crate's own validation runs before the C call on this path too.
    match session.run_with_options([("definitely-not-an-input", &input)], &options) {
        Err(OrtError::UnknownFeedName {
            name: reported,
            overridable_initializers,
            ..
        }) => {
            assert_eq!(reported, "definitely-not-an-input");
            assert!(
                overridable_initializers.is_empty(),
                "upsample.onnx exposes no overridable initializer"
            );
        }
        other => panic!("expected UnknownFeedName, got {:?}", other.map(|_| "Ok")),
    }

    let none: [(&str, &Value); 0] = [];
    assert!(matches!(
        session.run_with_options(none, &options),
        Err(OrtError::MissingInput { .. })
    ));
}

// ===========================================================================
// The timing question, kept out of the default suite on purpose
// ===========================================================================

/// bert_toy's ids must be in `0..99` and its sequences at most 512 long
/// (`tests/data/README.md`). This feed is sized to make one inference take long
/// enough to be caught part-way, and nothing about it is load-bearing beyond
/// that.
const BATCH: usize = 16;
const SEQ: usize = 512;

fn bert_feed() -> (ArrayD<i64>, ArrayD<i64>, ArrayD<i64>) {
    let shape = IxDyn(&[BATCH, SEQ]);
    let ids = ArrayD::from_shape_fn(shape.clone(), |i| (i[1] % 99) as i64);
    let types = ArrayD::zeros(shape.clone());
    let mask = ArrayD::ones(shape);
    (ids, types, mask)
}

/// **Can a run already inside the executor be interrupted?**
///
/// `#[ignore]`d because the only honest instrument for it is wall-clock time,
/// and a timing-dependent assertion in the default suite would be a flake
/// waiting to happen. This prints its measurements instead of asserting them:
///
/// * how long one uninterrupted `[16, 512]` bert_toy inference takes;
/// * how long the same inference takes when a watchdog thread terminates it
///   part-way, and what it returns.
///
/// If the terminated run comes back *much faster* than the baseline and with the
/// runtime's terminate error, it was stopped mid-execution. If it comes back
/// `Ok`, the watchdog was simply too late -- reported, not papered over.
///
/// ```text
/// cargo test -p onnxruntime --test run_options -- --ignored --nocapture
/// ```
#[test]
#[ignore = "timing measurement, not a regression test; run with --ignored"]
fn mid_flight_termination_is_measured_not_asserted() {
    let environment = environment("run_options_midflight");
    let session = session(&environment, data("bert_toy_optimized.onnx"));
    let (ids, types, mask) = bert_feed();
    let ids = Value::from_array(ids.view()).unwrap();
    let types = Value::from_array(types.view()).unwrap();
    let mask = Value::from_array(mask.view()).unwrap();
    let names: Vec<String> = session.inputs.iter().map(|i| i.name.clone()).collect();
    let feed = || {
        [
            (names[0].as_str(), &ids),
            (names[1].as_str(), &types),
            (names[2].as_str(), &mask),
        ]
    };

    // Warm-up, so the baseline is not measuring one-off initialisation.
    session.run(feed()).unwrap();

    let started = Instant::now();
    session.run(feed()).unwrap();
    let baseline = started.elapsed();
    println!("uninterrupted [{BATCH}, {SEQ}] bert_toy inference: {baseline:?}");

    // Fire the watchdog at roughly half the baseline, i.e. while the executor
    // should still be walking the graph.
    let fire_after = baseline / 2;
    let options = RunOptions::new().unwrap();
    let handle = options.terminate_handle();
    let watchdog = thread::spawn(move || {
        thread::sleep(fire_after);
        handle.terminate()
    });

    let started = Instant::now();
    let result = session.run_with_options(feed(), &options);
    let interrupted = started.elapsed();
    watchdog
        .join()
        .expect("the watchdog must not panic")
        .expect("RunOptionsSetTerminate must succeed");

    match &result {
        Ok(_) => println!(
            "terminated run: completed anyway in {interrupted:?} (watchdog fired at \
             {fire_after:?} — too late; the run was NOT interrupted)"
        ),
        Err(e) => println!("terminated run: failed after {interrupted:?} with {e}"),
    }
    println!(
        "verdict: baseline {baseline:?}, watchdog at {fire_after:?}, run returned after \
         {interrupted:?} — mid-execution interruption is {}",
        match &result {
            Err(_) if interrupted < baseline => "SUPPORTED (failed sooner than a full run)",
            Err(_) => "NOT shown (failed, but not sooner than a full run)",
            Ok(_) => "NOT shown (the run completed)",
        }
    );

    // The one thing worth asserting is that the flag, once set, is not silently
    // ignored: the *next* run must fail, and it must fail for the right reason.
    let next = session
        .run_with_options(feed(), &options)
        .expect_err("the terminate flag is still set, so the next run must fail");
    assert_is_termination(&next);

    options.unset_terminate().unwrap();
    assert!(
        session.run_with_options(feed(), &options).is_ok(),
        "unset_terminate must make these same options usable again"
    );
}
