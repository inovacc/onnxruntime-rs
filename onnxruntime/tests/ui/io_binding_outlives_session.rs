//! An `IoBinding` must not outlive the `Session` it was created from.
//!
//! ONNX Runtime's `IOBinding` stores `const SessionState& session_state_`
//! (`IOBinding.h:101`) -- a raw C++ reference, with no refcount and no
//! ownership. Nothing in the C API stops a caller releasing the session first
//! and then running the binding, and the result would be a dereference of a
//! destroyed object. `Session::io_binding` returns `IoBinding<'_>` borrowed from
//! `&self`, so the borrow checker refuses the program below: E0505, cannot move
//! out of `session` because it is borrowed.
//!
//! # Two ways this fixture could rot into a gate that tests nothing
//!
//! **Failing for the wrong reason.** Written without the `binding.run()` line,
//! non-lexical lifetimes would end the borrow at `io_binding()` and this would
//! *compile* -- so the later use is not decoration, it is what keeps the borrow
//! alive across the `drop`. Written with `session` behind a reference it would
//! fail with E0716 or E0597 instead, which is a different property. Check the
//! `.stderr` next to this file still says **E0505**, still names `session`, and
//! still points at `drop(session)`.
//!
//! **Failing for a reason unrelated to the lifetime.** If `io_binding` or `run`
//! were renamed this would fail with E0599 and look just as green. Delete the
//! `drop(session)` line and the rest of the file must compile clean.
//!
//! To confirm the gate can still fail, give `IoBinding` an unconstrained
//! lifetime -- `pub fn io_binding<'any>(&self) -> Result<IoBinding<'any>>`, the
//! unsound shape -- and re-run: trybuild then reports "Expected test case to
//! fail to compile, but it succeeded".
use onnxruntime::environment::Environment;

fn main() {
    let environment = Environment::builder().with_name("ui").build().unwrap();
    let session = environment
        .new_session_builder()
        .unwrap()
        .with_model_from_file("tests/data/test_voice_commands/model.onnx")
        .unwrap();

    let mut binding = session.io_binding().unwrap();
    drop(session);
    let _ = binding.run();
}
