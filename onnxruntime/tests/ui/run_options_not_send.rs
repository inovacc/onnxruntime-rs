//! The capability may cross a thread boundary. The options may not.
//!
//! T2-02's whole design rests on a distinction that no runtime test can check,
//! because checking it means observing that something does **not** exist:
//!
//! * `TerminateHandle` is `Send`, because `onnxruntime_c_api.h:1854` states that
//!   `RunOptionsSetTerminate` "can be called from another thread" to force a
//!   currently executing session to fail.
//! * `RunOptions` is **not** `Send`, because that sentence sanctions terminating
//!   and nothing else. `set_tag` writes a `std::string`
//!   (`core/framework/run_options.cc:30-34`) that a running `Run` reads, and no
//!   line of the C API says two threads may do that.
//!
//! A unit test can assert the first half -- `run_options::tests::the_handle_is_send_and_sync`
//! does, and the compiler checks it. It cannot assert the second: there is
//! nothing to run once the construction is rejected. This fixture is that
//! assertion, in the only form it can take.
//!
//! # What must be in the `.stderr`
//!
//! Two **E0277**s -- one for `Sync`, one for `Send` -- both naming
//! `NonNull<onnxruntime_sys::OrtRunOptions>` as the offending field, both with
//! the chain `run_options::Shared` -> `Arc<run_options::Shared>` ->
//! `onnxruntime::RunOptions`, and both pointing at the **second** `spawn`.
//!
//! The first `spawn` -- the one that moves a `TerminateHandle` -- must NOT
//! appear in the errors at all. That absence is half the assertion: if
//! `TerminateHandle` ever lost its `Send`, this fixture would still "fail to
//! compile" and still look green, while the capability split would be broken in
//! the other direction. The positive half is checked separately, by the
//! compiler, in `run_options::tests::the_handle_is_send_and_sync`.
//!
//! # How this fixture could rot into a gate that tests nothing
//!
//! If `RunOptions::new` or `terminate_handle` were renamed, this would fail with
//! E0599/E0432 and look just as green. Check the `.stderr` still says E0277,
//! still names `RunOptions` in the "required because it appears within the type"
//! chain, and still points at line 58 rather than at a `use`.
//!
//! Falsified on 2026-08-06 by deleting the second `spawn`: `cargo test --test ui`
//! then reported "Expected test case to fail to compile, but it succeeded",
//! proving the `!Send` on `RunOptions` is the only thing carrying this failure.
//! Reverted immediately.
use onnxruntime::RunOptions;

fn main() {
    let options = RunOptions::new().unwrap();

    // This is fine, and is the point of the type: the terminate capability
    // travels to another thread while the session and the options stay here.
    let handle = options.terminate_handle();
    std::thread::spawn(move || {
        let _ = handle.terminate();
    });

    // This must not compile. `RunOptions` holds an `Arc<Shared>` over a raw
    // pointer and claims no auto trait, so it stays on the thread that made it.
    std::thread::spawn(move || {
        let _ = options.unset_terminate();
    });
}
