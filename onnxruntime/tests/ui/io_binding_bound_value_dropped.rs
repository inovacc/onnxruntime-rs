//! A tensor that is bound cannot be dropped by the caller.
//!
//! This is the compile-fail half of the single most important property in
//! `io_binding.rs`. `BindInput` retains the `OrtValue` without retaining the
//! Rust allocation behind it -- `CreateTensorWithDataAsOrtValue` only borrows,
//! and "`ReleaseValue` won't release `p_data`" (`onnxruntime_c_api.h:1894`) --
//! so a caller who could still drop the `Value` would leave ONNX Runtime reading
//! freed memory. `bind_input` therefore takes the `Value` **by value**, and the
//! program below no longer compiles: E0382, use of moved value.
//!
//! # Two ways this fixture could rot into a gate that tests nothing
//!
//! **Failing for the wrong reason.** If `Value` were renamed, `from_vec`
//! removed, or `io_binding` gone, this would fail with E0433/E0599/E0308 and
//! look just as green. Check the `.stderr` next to this file still says
//! **E0382** and still points at `binding.bind_input(...)` as the move. Delete
//! the `drop(value)` line and the rest of the file must compile clean; that is
//! what makes the E0382 attributable to the drop alone.
//!
//! **Passing for a reason that is not retention.** E0382 proves the caller
//! cannot drop the tensor. It does not, by itself, prove the binding *keeps* it
//! rather than dropping it internally -- a `bind_input` that took the `Value`
//! and immediately discarded it would produce exactly this error. That half is
//! not a compile-time property and is falsified at runtime instead, by
//! `tests/io_binding.rs::a_bound_input_is_retained_not_dropped`, which poisons
//! the heap after the bind and asserts the run still computes the right answer.
//! The two together are the gate; neither alone is.
//!
//! To confirm this gate can still fail, change `bind_input` to take
//! `&Value` -- the unsound shape -- and re-run: trybuild then reports "Expected
//! test case to fail to compile, but it succeeded".
use onnxruntime::{environment::Environment, Value};

fn main() {
    let environment = Environment::builder().with_name("ui").build().unwrap();
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file("tests/data/test_voice_commands/model.onnx")
        .unwrap();
    let mut binding = session.io_binding().unwrap();

    let value = Value::from_vec(vec![0.0f32; 6], [1, 6]).unwrap();
    binding.bind_input("input_1", value).unwrap();
    drop(value);
}
