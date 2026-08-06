//! Compile-fail tests.
//!
//! Some of this crate's defects were defects of what the API *permitted*, not of
//! what it computed. UB3 -- safe code handing ONNX Runtime an arbitrary pointer
//! to dereference -- was demonstrated by compile-acceptance: a program that
//! should not have been expressible compiled cleanly. No runtime assertion can
//! prove that hole is closed, because there is no longer anything to run. Only a
//! compile-fail test proves the construction is no longer expressible.
//!
//! Each fixture in `tests/ui/` is a whole program that MUST NOT compile, paired
//! with the exact compiler output in a `.stderr` file next to it. Regenerate
//! those with `TRYBUILD=overwrite cargo test --test ui` after an intentional
//! change, and read the diff -- a fixture that starts failing for a *different*
//! reason than the one it was written for is a hollow gate.

#[test]
fn compile_fail_fixtures() {
    trybuild::TestCases::new().compile_fail("tests/ui/*.rs");
}
