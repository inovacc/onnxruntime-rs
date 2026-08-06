//! Does a **failed** inference give its memory back?
//!
//! This is the instrument for leak **a**. Before the RAII sweep, `Session::run`
//! turned every input name into a `CString`, called `into_raw()` on it, and
//! reclaimed the pointers with `CString::from_raw` *after* a successful `Run`.
//! Two `?` sat between those two points, and one of them was the failed
//! inference itself -- so a model that rejected its input leaked one heap
//! allocation per input name, on every single call. A retry loop around a bad
//! request leaked forever.
//!
//! # Why a whole test binary, and a global allocator
//!
//! There is no Miri here: every allocation of interest crosses an FFI boundary
//! into a dynamically loaded C++ library, which Miri cannot execute. Process
//! working-set is too coarse and too noisy to see a few hundred bytes. But leak
//! **a** is a *Rust-heap* leak -- `CString` allocates through Rust's global
//! allocator -- so counting Rust's own allocations catches it exactly, and
//! catches nothing else: ONNX Runtime allocates through its own C++ allocator
//! and never appears in these numbers.
//!
//! The counter is **per thread**, because `cargo test` runs the tests in this
//! binary on separate threads in parallel and a shared counter would measure
//! all of them at once.
//!
//! This is a separate integration-test binary rather than a unit test because a
//! unit test creating an `Environment` would race
//! `environment::tests::env_is_initialized`, which asserts that the process-wide
//! environment singleton is *not* yet initialised.
//!
//! # The instrument must be able to fail
//!
//! Every measurement below is paired with a control that leaks deliberately, in
//! exactly the shape the pre-fix code leaked (`CString::into_raw`, same string,
//! same count), and asserts that the counter sees it. A leak test that cannot
//! report a leak is not evidence.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ffi::CString,
    os::raw::c_char,
    path::{Path, PathBuf},
};

use ndarray::Array;
use onnxruntime::{
    GraphOptimizationLevel, LoggingLevel, OrtError, Value, environment::Environment,
};

thread_local! {
    /// Net bytes allocated minus freed, on this thread.
    ///
    /// `const`-initialised so that touching it never itself allocates, which
    /// would re-enter the allocator below.
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

/// The system allocator, plus a per-thread byte counter.
struct CountingAllocator;

// SAFETY: every method forwards to `System`, which is a correct `GlobalAlloc`,
// and adds only bookkeeping that neither allocates nor touches the returned
// memory. `realloc` and `alloc_zeroed` are deliberately left as the trait's
// default implementations, which are defined in terms of `alloc`/`dealloc`, so
// the accounting stays consistent without being restated.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is forwarded unchanged from this function's own
        // contract, which is what `System::alloc` requires.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            // `try_with`, not `with`: after a thread's TLS has been destroyed an
            // allocation can still happen, and panicking there would abort.
            let _ = LIVE_BYTES.try_with(|live| live.set(live.get() + layout.size() as isize));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = LIVE_BYTES.try_with(|live| live.set(live.get() - layout.size() as isize));
        // SAFETY: `ptr` and `layout` are forwarded unchanged from this
        // function's own contract, which is what `System::dealloc` requires.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn live_bytes() -> isize {
    LIVE_BYTES.with(|live| live.get())
}

/// Bytes a `CString` of `s` occupies: the text plus its NUL.
fn cstring_bytes(s: &str) -> usize {
    s.len() + 1
}

fn upsample_model() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("upsample.onnx")
}

fn upsample_session(environment: &Environment) -> onnxruntime::session::Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_optimization_level(GraphOptimizationLevel::Basic)
        .unwrap()
        .with_model_from_file(upsample_model())
        .unwrap()
}

fn environment(name: &str) -> Environment {
    Environment::builder()
        .with_name(name)
        .with_log_level(LoggingLevel::Warning)
        .build()
        .unwrap()
}

/// How many times to repeat, so that the pre-fix leak is far larger than any
/// plausible measurement slack.
const RUNS: usize = 2_000;

/// Slack allowed on the "nothing leaked" side. Any real per-call leak of even
/// one byte would be `RUNS` bytes and would still have to fit under this, which
/// is why the control below has to show the counter catching `RUNS` copies of
/// the same string.
const SLACK_BYTES: isize = 4 * 1024;

/// **The measurement.** `RUNS` failed inferences must return every Rust byte
/// they took.
#[test]
fn a_failed_run_reclaims_its_input_names() {
    let environment = environment("run_failure_leak");
    let session = upsample_session(&environment);

    // `upsample.onnx` declares one FLOAT input of shape [None, None, None, 3].
    // This value matches the *shape*, so the crate's own validation passes and
    // the C `Run` is genuinely reached, and deliberately mismatches the
    // *element type*, so the runtime is the thing that rejects it. That is the
    // path that used to leak.
    let wrong_type: Array<i64, _> = Array::zeros((1, 2, 2, 3));
    let bad = Value::from_array(wrong_type.view().into_dyn()).unwrap();
    let name = session.inputs[0].name.clone();

    // Warm-up. The first call pays for whatever the runtime and this crate
    // initialise lazily; that is not a leak and must not be counted as one.
    match session.run([(name.as_str(), &bad)]) {
        Err(OrtError::Run(_)) => {}
        other => panic!(
            "the wrong element type must be rejected by the runtime, got {:?}",
            other.map(|_| "Ok")
        ),
    }

    let before = live_bytes();
    for _ in 0..RUNS {
        let result = session.run([(name.as_str(), &bad)]);
        assert!(result.is_err(), "every one of these runs must fail");
        drop(result);
    }
    let after_fix = live_bytes() - before;

    // The control: the same `RUNS` names, leaked exactly the way the pre-fix
    // `run` leaked them. The `Vec` is sized first so its own allocation is not
    // part of the measured window.
    let mut leaked: Vec<*mut c_char> = Vec::with_capacity(RUNS);
    let before_leaky = live_bytes();
    for _ in 0..RUNS {
        leaked.push(CString::new(name.as_str()).unwrap().into_raw());
    }
    let pre_fix_shape = live_bytes() - before_leaky;
    for ptr in leaked {
        // SAFETY: each pointer came from `CString::into_raw` a few lines above,
        // has not been freed, and is turned back into its `CString` exactly
        // once -- which is what `from_raw` requires, and what the pre-fix code
        // did only on the success path.
        drop(unsafe { CString::from_raw(ptr) });
    }

    let expected_leak = (RUNS * cstring_bytes(&name)) as isize;

    // Printed rather than only asserted: the numbers are the evidence, and a
    // test that passes silently tells the reader nothing about the margin it
    // passed by. (`cargo test -- --nocapture`.)
    println!(
        "input name {:?} ({} bytes as a CString); {} failed runs moved the Rust \
         heap by {} bytes; {} pre-fix-shaped leaks move it by {} bytes \
         (>= {} expected); slack allowed: {}",
        name,
        cstring_bytes(&name),
        RUNS,
        after_fix,
        RUNS,
        pre_fix_shape,
        expected_leak,
        SLACK_BYTES
    );

    assert!(
        pre_fix_shape >= expected_leak,
        "the instrument cannot see the leak it exists to see: {} leaked \
         CStrings of {:?} moved the counter by {} bytes, expected at least {}",
        RUNS,
        name,
        pre_fix_shape,
        expected_leak
    );
    assert!(
        pre_fix_shape > SLACK_BYTES,
        "the pre-fix leak ({} bytes over {} calls) must be larger than the \
         slack this test allows ({}), or passing proves nothing",
        pre_fix_shape,
        RUNS,
        SLACK_BYTES
    );
    assert!(
        after_fix.abs() < SLACK_BYTES,
        "{} failed inferences moved the Rust heap by {} bytes; the same number \
         of pre-fix-shaped leaks moves it by {}",
        RUNS,
        after_fix,
        pre_fix_shape
    );
}

/// A successful run, by name and by index -- the shape the new interface exists
/// for.
#[test]
fn a_successful_run_is_keyed_by_the_models_own_output_names() {
    let environment = environment("run_failure_ok");
    let session = upsample_session(&environment);

    let array: Array<f32, _> = Array::zeros((1, 4, 4, 3));
    let input = Value::from_array(array.view().into_dyn()).unwrap();
    let input_name = session.inputs[0].name.clone();

    let outputs = session.run([(input_name.as_str(), &input)]).unwrap();
    assert_eq!(outputs.len(), 1);

    // `upsample.onnx` doubles both spatial dimensions.
    let by_index = outputs[0].try_view::<f32>().unwrap();
    assert_eq!(by_index.shape(), &[1, 8, 8, 3]);

    let output_name = session.outputs[0].name.clone();
    let by_name = outputs
        .get(&output_name)
        .unwrap()
        .try_view::<f32>()
        .unwrap();
    assert_eq!(
        by_name.as_ptr(),
        by_index.as_ptr(),
        "the name and the index must reach the same tensor"
    );
    assert_eq!(
        outputs.names().collect::<Vec<_>>(),
        vec![output_name.as_str()]
    );

    match outputs.get("not-an-output-of-this-model") {
        Err(OrtError::UnknownOutputName { name, available }) => {
            assert_eq!(name, "not-an-output-of-this-model");
            assert_eq!(available, vec![output_name]);
        }
        other => panic!("an unknown output name must be an error, got {:?}", other),
    }

    // The element type is checked, not believed.
    assert!(matches!(
        outputs[0].try_view::<i64>(),
        Err(OrtError::TypeMismatch { .. })
    ));
}

/// A name the model does not declare must be reported *with* the names it does
/// -- **both** families of them.
///
/// The variant is `UnknownFeedName` rather than `UnknownInputName` because
/// `Session::run` accepts two families of name since `docs/BACKLOG.md` BL-018:
/// the declared inputs and the overridable initializers. `upsample.onnx` exposes
/// none of the second kind, and the empty list is asserted rather than ignored --
/// "this model has no tunables" is a fact about the model, and an implementation
/// that had simply stopped populating the field would otherwise look identical.
/// `UnknownInputName` still exists and is still raised, by `IoBinding::bind_input`,
/// which accepts declared inputs only.
#[test]
fn an_unknown_input_name_carries_the_real_ones() {
    let environment = environment("run_failure_names");
    let session = upsample_session(&environment);

    let array: Array<f32, _> = Array::zeros((1, 4, 4, 3));
    let input = Value::from_array(array.view().into_dyn()).unwrap();

    match session.run([("definitely-not-an-input", &input)]) {
        Err(OrtError::UnknownFeedName {
            name,
            inputs,
            overridable_initializers,
        }) => {
            assert_eq!(name, "definitely-not-an-input");
            assert_eq!(inputs, vec![session.inputs[0].name.clone()]);
            assert!(
                overridable_initializers.is_empty(),
                "upsample.onnx exposes no overridable initializer, got {overridable_initializers:?}"
            );
        }
        other => panic!("expected UnknownFeedName, got {:?}", other.map(|_| "Ok")),
    }
}

/// Feeding nothing at all is a named error, not a runtime complaint.
#[test]
fn a_model_input_left_unfed_is_reported() {
    let environment = environment("run_failure_missing");
    let session = upsample_session(&environment);

    let none: [(&str, &Value); 0] = [];
    match session.run(none) {
        Err(OrtError::MissingInput { name }) => {
            assert_eq!(name, session.inputs[0].name);
        }
        other => panic!("expected MissingInput, got {:?}", other.map(|_| "Ok")),
    }
}

/// A shape that disagrees with a concrete dimension is rejected before the C
/// call. The symbolic dimensions are not: only the model can judge those.
#[test]
fn a_concrete_dimension_mismatch_is_rejected_before_the_runtime_sees_it() {
    let environment = environment("run_failure_shape");
    let session = upsample_session(&environment);

    // The model declares [None, None, None, 3]; the last dimension is the only
    // concrete one.
    let wrong: Array<f32, _> = Array::zeros((1, 4, 4, 5));
    let input = Value::from_array(wrong.view().into_dyn()).unwrap();
    let name = session.inputs[0].name.clone();

    match session.run([(name.as_str(), &input)]) {
        Err(OrtError::InputShapeMismatch {
            name: reported,
            actual,
            expected,
        }) => {
            assert_eq!(reported, name);
            assert_eq!(actual, vec![1, 4, 4, 5]);
            assert_eq!(expected, session.inputs[0].dimensions);
        }
        other => panic!("expected InputShapeMismatch, got {:?}", other.map(|_| "Ok")),
    }

    // ...and a shape that only differs in the symbolic dimensions is accepted.
    let fine: Array<f32, _> = Array::zeros((2, 7, 5, 3));
    let input = Value::from_array(fine.view().into_dyn()).unwrap();
    assert!(session.run([(name.as_str(), &input)]).is_ok());
}
