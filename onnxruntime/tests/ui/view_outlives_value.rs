//! A view into a tensor must not outlive the tensor.
//!
//! The equivalent program COMPILED, and ran, against the falsification baseline
//! (`1180c78`): `OrtOwnedTensor` dereferenced to an `ArrayView<'t, ...>` whose
//! `'t` was not constrained by `&self`, so safe code could clone the view out of
//! the tensor, drop the tensor -- running `ReleaseValue` -- and read freed
//! memory. `Value::try_view` returns `ArrayView<'_, T, IxDyn>` borrowed from
//! `&self`, so the same program is now a borrow-check error, E0505.
//!
//! # Two ways this fixture could rot into a gate that tests nothing
//!
//! **Failing for the wrong reason.** Written as `let escaped = *view;` this
//! would fail with E0507 -- `ArrayView<_, IxDyn>` is not `Copy`, because
//! `IxDynImpl` is not -- and it would fail that way *even against code with the
//! defect still in it*. The escape has to be spelled `.clone()`. Check the
//! `.stderr` next to this file still says E0505 and still points at `drop`.
//!
//! **Failing for a reason unrelated to the escape.** If `Value` were renamed,
//! or `try_view` removed, this would fail with E0433/E0599 and look just as
//! green. Delete the `drop(value)` line and the rest of the file must compile
//! clean; that is what makes the E0505 attributable to the escape alone.
//!
//! To confirm the gate can still fail, widen `try_view`'s return lifetime to one
//! unconstrained by `&self` -- `fn try_view<'v, T>(&self) -> Result<ArrayView<'v,
//! T, IxDyn>>`, the pre-fix shape -- and re-run: trybuild then reports
//! "Expected test case to fail to compile, but it succeeded".
use onnxruntime::{ndarray::ArrayView1, Value};

fn main() {
    let value = Value::from_array(ArrayView1::from(&[1.0f32, 2.0]).into_dyn()).unwrap();
    let escaped = value.try_view::<f32>().unwrap().clone();
    drop(value);
    let _ = escaped[[0]];
}
