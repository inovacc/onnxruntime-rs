//! Overridable initializers — the model's genuinely **optional** inputs.
//!
//! ONNX Runtime splits a graph's feedable tensors in two. `SessionGetInputCount`
//! / `SessionGetInputName` report the ones that *must* be fed;
//! `SessionGetOverridableInitializerCount` /
//! `SessionGetOverridableInitializerName` /
//! `SessionGetOverridableInitializerTypeInfo` report the ones that already have a
//! value and *may* be replaced (`onnxruntime_c_api.h:1709`, `:1739`, `:1772`).
//! An initializer lands in the second list by being named in the graph's `input`
//! list as well as its `initializer` list — that is the whole of the ONNX-level
//! condition, and it is what the exporter opts into.
//!
//! This crate called only the first family, so:
//!
//! * `Session::inputs` did not mention an overridable initializer at all, and
//! * `Session::run` rejected its name outright, because the name was not in
//!   `self.inputs`.
//!
//! A model exposing a tunable therefore could not have it tuned through this API
//! by any route. That is `docs/BACKLOG.md` **BL-018**, and this file is its
//! evidence.
//!
//! # The falsification
//!
//! [`overriding_the_initializer_changes_the_output`] is the one test that decides
//! whether the feature works. It runs the same graph twice with the same required
//! inputs and asserts the results **differ**, in the exact direction the override
//! predicts. An implementation that accepted the name, returned `Ok`, and quietly
//! dropped the value would pass every other test in this file and fail that one.
//!
//! # The fixture
//!
//! `tests/data/optional_inputs_ir4.onnx`, vendored from upstream (see
//! `tests/data/README.md` for the provenance table and the licence). Upstream
//! wrote it for exactly this question — its graph is named
//! `ModelWithOptionalInputs` — and it is 433 bytes:
//!
//! ```text
//! required_input       FLOAT [1]   (declared input)
//! other_required_input FLOAT [1]   (declared input)
//! optional_input       FLOAT [1]   (overridable initializer, default 1.0)
//!
//! add_output      = required_input + optional_input
//! identity_output = other_required_input
//! ```
//!
//! The `Add` node is what makes the override observable: `identity_output` is
//! the control that must *not* move when `optional_input` does.

use std::path::{Path, PathBuf};

use onnxruntime::{
    ElementType, LoggingLevel, OrtError, Value, environment::Environment, session::Session,
};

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

fn session(environment: &Environment, model: PathBuf) -> Session<'_> {
    environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file(model)
        .unwrap()
}

fn optional_inputs_model() -> PathBuf {
    data_dir().join("optional_inputs_ir4.onnx")
}

/// A one-element `FLOAT` tensor, the shape every tensor in this fixture has.
fn scalar(v: f32) -> Value {
    Value::from_vec(vec![v], [1]).unwrap()
}

fn only(value: &Value) -> f32 {
    let view = value.try_view::<f32>().unwrap();
    assert_eq!(view.len(), 1);
    view.iter().copied().next().unwrap()
}

// ---------------------------------------------------------------------------
// Introspection: the two families are reported, and reported apart
// ---------------------------------------------------------------------------

/// The session reports two required inputs and one overridable initializer, and
/// the initializer is **not** among the inputs.
///
/// The absence is the substantive half. It is what makes `run`'s "every declared
/// input must be fed" rule correct rather than the bug it looks like from
/// outside: the optional one was never in that list to begin with.
#[test]
fn an_overridable_initializer_is_reported_apart_from_the_required_inputs() {
    let environment = environment("overridable_introspect");
    let session = session(&environment, optional_inputs_model());

    let input_names: Vec<&str> = session.inputs.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(
        input_names,
        ["required_input", "other_required_input"],
        "SessionGetInputCount must report only the required inputs"
    );
    assert!(
        !input_names.contains(&"optional_input"),
        "an overridable initializer must not appear among the declared inputs"
    );

    assert_eq!(
        session.overridable_initializers.len(),
        1,
        "the model exposes exactly one overridable initializer"
    );
    let initializer = &session.overridable_initializers[0];
    assert_eq!(initializer.name, "optional_input");
    assert_eq!(initializer.initializer_type, ElementType::Float);
    assert_eq!(initializer.dimensions, vec![Some(1)]);
    assert_eq!(
        initializer.dimensions().collect::<Vec<_>>(),
        vec![Some(1_usize)],
        "the usize iterator must agree with the stored dimensions"
    );

    // Outputs are unaffected by any of this.
    let output_names: Vec<&str> = session.outputs.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(output_names, ["add_output", "identity_output"]);
}

/// A model with **no** overridable initializer loads, and reports an empty list.
///
/// Worth its own test because zero is where the obvious implementation breaks:
/// the crate's shared `extract_io_count` rejects a count of zero with "No nodes
/// in model", which is a defensible reading for inputs and outputs and simply
/// wrong here. Routing the initializer count through it would have made **every
/// ordinary model** fail to load — a regression far larger than the feature.
#[test]
fn a_model_with_no_overridable_initializers_loads_and_reports_none() {
    let environment = environment("overridable_none");
    let session = session(
        &environment,
        data_dir().join("test_voice_commands").join("model.onnx"),
    );

    assert!(
        session.overridable_initializers.is_empty(),
        "this model exposes none, and that must not be an error"
    );
    assert_eq!(session.inputs.len(), 1);
    assert_eq!(session.outputs.len(), 1);
}

// ---------------------------------------------------------------------------
// The falsification
// ---------------------------------------------------------------------------

/// **The test that decides whether BL-018 is actually closed.**
///
/// Two runs of one graph, identical in every respect except that the second
/// supplies a value for `optional_input`. If the outputs are equal, the override
/// did nothing and the feature does not work — whatever the API returned.
///
/// Three assertions carry the weight, in increasing strength:
///
/// 1. the default run gives `10 + 1 == 11`, which pins the initializer's baked-in
///    value at `1.0` **behaviourally**, without this test having to parse the
///    file;
/// 2. the overridden run gives `10 + 100 == 110`, the exact value the override
///    predicts — not merely "something else", which a corrupted feed would also
///    produce;
/// 3. `identity_output` is `7.0` in both runs. It is the control: it shares the
///    session, the run and the output array with `add_output` and does not depend
///    on `optional_input`, so a change there would mean the two runs differed for
///    some reason other than the override.
#[test]
fn overriding_the_initializer_changes_the_output() {
    let environment = environment("overridable_falsify");
    let session = session(&environment, optional_inputs_model());

    let required = scalar(10.0);
    let other = scalar(7.0);

    // Run 1 — the model's own value for `optional_input`.
    let defaulted = session
        .run([
            ("required_input", &required),
            ("other_required_input", &other),
        ])
        .unwrap();
    let defaulted_add = only(defaulted.get("add_output").unwrap());
    let defaulted_identity = only(defaulted.get("identity_output").unwrap());

    assert_eq!(
        defaulted_add, 11.0,
        "10 + the initializer's baked-in 1.0; if this is not 11 the fixture is not the graph this test assumes"
    );
    assert_eq!(defaulted_identity, 7.0);

    // Run 2 — the same inputs, with the initializer overridden.
    let override_value = scalar(100.0);
    let overridden = session
        .run([
            ("required_input", &required),
            ("other_required_input", &other),
            ("optional_input", &override_value),
        ])
        .unwrap();
    let overridden_add = only(overridden.get("add_output").unwrap());
    let overridden_identity = only(overridden.get("identity_output").unwrap());

    assert_eq!(
        overridden_add, 110.0,
        "10 + the supplied 100.0 -- the exact value the override predicts"
    );
    assert_eq!(
        overridden_identity, 7.0,
        "the output that does not depend on the initializer must not move"
    );

    // Stated as its own assertion because it is the claim, not a corollary.
    assert_ne!(
        defaulted_add, overridden_add,
        "an override that does not change the output is not an override"
    );
}

/// The override lasts for **one run**, and the next run without it is back to the
/// model's own value.
///
/// `Run` takes the feeds per call and the C API says nothing about them
/// persisting, so this pins that the crate is not accidentally caching an
/// override on the session.
#[test]
fn an_override_does_not_persist_into_the_next_run() {
    let environment = environment("overridable_transient");
    let session = session(&environment, optional_inputs_model());

    let required = scalar(10.0);
    let other = scalar(0.0);
    let override_value = scalar(100.0);

    let overridden = session
        .run([
            ("required_input", &required),
            ("other_required_input", &other),
            ("optional_input", &override_value),
        ])
        .unwrap();
    assert_eq!(only(overridden.get("add_output").unwrap()), 110.0);
    drop(overridden);

    let after = session
        .run([
            ("required_input", &required),
            ("other_required_input", &other),
        ])
        .unwrap();
    assert_eq!(
        only(after.get("add_output").unwrap()),
        11.0,
        "the initializer must be back to the value baked into the model"
    );
}

// ---------------------------------------------------------------------------
// The rules that differ between the two families, and the ones that do not
// ---------------------------------------------------------------------------

/// Leaving an overridable initializer unfed is the ordinary case, not
/// `MissingInput` — while leaving a *required* input unfed still is.
///
/// Both halves in one test on purpose: the interesting property is the
/// **difference**, and asserting only the permissive half would pass for an
/// implementation that had stopped requiring anything.
#[test]
fn only_the_required_inputs_are_required() {
    let environment = environment("overridable_required");
    let session = session(&environment, optional_inputs_model());

    let required = scalar(3.0);
    let other = scalar(4.0);

    // Both required inputs, no override: fine.
    assert!(
        session
            .run([
                ("required_input", &required),
                ("other_required_input", &other),
            ])
            .is_ok()
    );

    // One required input missing: still an error, and it names the input.
    match session.run([("required_input", &required)]) {
        Err(OrtError::MissingInput { name }) => {
            assert_eq!(name, "other_required_input");
        }
        other => panic!(
            "expected MissingInput for the unfed required input, got {:?}",
            other.map(|_| "Ok")
        ),
    }
}

/// A name in neither family is refused, and the error names **both** lists.
///
/// Listing only the inputs would have been actively misleading now that a second
/// family is feedable: a caller who fed `optional_input` before this change was
/// told the model's inputs were `["required_input", "other_required_input"]`,
/// which is true and useless — it names nothing they could have used to reach the
/// initializer.
#[test]
fn a_name_in_neither_family_names_both_families() {
    let environment = environment("overridable_unknown");
    let session = session(&environment, optional_inputs_model());

    let value = scalar(1.0);
    match session.run([("definitely-not-a-feed", &value)]) {
        Err(OrtError::UnknownFeedName {
            name,
            inputs,
            overridable_initializers,
        }) => {
            assert_eq!(name, "definitely-not-a-feed");
            assert_eq!(inputs, ["required_input", "other_required_input"]);
            assert_eq!(
                overridable_initializers,
                ["optional_input"],
                "the overridable initializers must be named too -- they are feedable"
            );
        }
        other => panic!("expected UnknownFeedName, got {:?}", other.map(|_| "Ok")),
    }
}

/// The same initializer supplied twice is its own error, naming the initializer.
#[test]
fn one_initializer_cannot_be_overridden_twice() {
    let environment = environment("overridable_duplicate");
    let session = session(&environment, optional_inputs_model());

    let required = scalar(1.0);
    let other = scalar(1.0);
    let a = scalar(2.0);
    let b = scalar(3.0);

    match session.run([
        ("required_input", &required),
        ("other_required_input", &other),
        ("optional_input", &a),
        ("optional_input", &b),
    ]) {
        Err(OrtError::DuplicateInitializerOverride { name }) => {
            assert_eq!(name, "optional_input");
        }
        other => panic!(
            "expected DuplicateInitializerOverride, got {:?}",
            other.map(|_| "Ok")
        ),
    }
}

/// An override whose shape disagrees with the model's declaration is refused
/// before the C call, with an **initializer-named** error.
///
/// Deliberately not `InputShapeMismatch`: the model declares no input called
/// `optional_input`, so a message about "input `optional_input`" would send the
/// reader looking in a list that does not contain the name.
#[test]
fn an_override_of_the_wrong_shape_is_refused_and_names_the_initializer() {
    let environment = environment("overridable_shape");
    let session = session(&environment, optional_inputs_model());

    let required = scalar(1.0);
    let other = scalar(1.0);
    // The model declares `[1]`; this is `[3]`.
    let wrong = Value::from_vec(vec![1.0_f32, 2.0, 3.0], [3]).unwrap();

    match session.run([
        ("required_input", &required),
        ("other_required_input", &other),
        ("optional_input", &wrong),
    ]) {
        Err(OrtError::InitializerShapeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, "optional_input");
            assert_eq!(actual, vec![3]);
            assert_eq!(expected, vec![Some(1)]);
        }
        other => panic!(
            "expected InitializerShapeMismatch, got {:?}",
            other.map(|_| "Ok")
        ),
    }

    // And the rendered message says initializer, not input.
    let err = session
        .run([
            ("required_input", &required),
            ("other_required_input", &other),
            ("optional_input", &wrong),
        ])
        .expect_err("the wrong shape must still be refused");
    let rendered = err.to_string();
    assert!(
        rendered.contains("initializer") && rendered.contains("optional_input"),
        "the message must name the initializer; got {rendered:?}"
    );
}

/// A *required* input of the wrong shape still reports `InputShapeMismatch`.
///
/// The other side of the split above. Without it, an implementation that reported
/// everything as an initializer problem would pass the test before this one.
#[test]
fn a_required_input_of_the_wrong_shape_still_reports_the_input_error() {
    let environment = environment("overridable_shape_input");
    let session = session(&environment, optional_inputs_model());

    let wrong = Value::from_vec(vec![1.0_f32, 2.0, 3.0], [3]).unwrap();
    let other = scalar(1.0);

    match session.run([("required_input", &wrong), ("other_required_input", &other)]) {
        Err(OrtError::InputShapeMismatch {
            name,
            actual,
            expected,
        }) => {
            assert_eq!(name, "required_input");
            assert_eq!(actual, vec![3]);
            assert_eq!(expected, vec![Some(1)]);
        }
        other => panic!("expected InputShapeMismatch, got {:?}", other.map(|_| "Ok")),
    }
}
