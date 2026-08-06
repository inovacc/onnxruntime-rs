//! A niche-carrying wrapper must not become a `TensorElement` by accident.
//!
//! `F16` opens a door that did not exist while the only `TensorElement` types
//! were Rust primitives: a two-byte `#[repr(transparent)]` newtype is now an
//! *obviously reasonable-looking* thing to write, and the wrong one is
//! immediate undefined behaviour rather than a wrong answer.
//!
//! `Bad` below is that wrong one. It passes every check `Value::try_view`
//! performs:
//!
//!   * the type gate compares `actual == T::ELEMENT_TYPE`, and
//!     `Float16 == Float16`;
//!   * `size_of::<Bad>()` is 2 -- exactly the runtime's FLOAT16 element width
//!     (`onnxruntime_cxx_api.h:407`), so the element count and the byte length
//!     both agree;
//!   * `align_of::<Bad>()` is 2, so the alignment check passes.
//!
//! What it fails is the third clause of the trait's `# Safety` section, the one
//! no runtime check can reach: **every bit pattern valid**. `NonZeroU16` has a
//! niche at `0x0000`, and `0x0000` is `+0.0` in binary16 -- the single most
//! common value in any real FLOAT16 tensor. Producing a `Bad` from those bytes
//! is instant UB, and `try_view` would produce a whole array of them.
//!
//! # What this fixture actually proves, and what it does not
//!
//! It proves the *safe* route is closed: `TensorElement` is an `unsafe trait`,
//! so this file must fail with **E0200** ("the trait `TensorElement` requires an
//! `unsafe impl` declaration"). A downstream crate cannot reach the UB above
//! without writing `unsafe impl` and thereby taking on the obligation in
//! writing.
//!
//! It does **not** prove the compiler rejects the niche. It cannot: an `unsafe
//! impl` of this exact type still compiles, and that is by design -- an `unsafe
//! trait` exists precisely for invariants the compiler cannot check. The gate
//! being tested is the acknowledgement, not the analysis.
//!
//! # How this fixture could rot into a gate that tests nothing
//!
//! The failure mode `tests/ui.rs` warns about: it could start failing for a
//! reason unrelated to the missing `unsafe`. If `F16` were renamed this would
//! fail with E0432/E0412 and look just as green; if `ELEMENT_TYPE` were removed,
//! E0437. Check the `.stderr` next to this file still says **E0200** and still
//! points at the `impl` line -- not at a `use`, and not at `try_view`.
//!
//! Falsified on 2026-08-06 by changing `impl` to `unsafe impl` in this file:
//! `cargo test --test ui` then reported "Expected test case to fail to compile,
//! but it succeeded", proving the missing `unsafe` is the only thing carrying
//! this failure. Reverted immediately.
use onnxruntime::{ElementType, F16, TensorElement, Value, ndarray::ArrayView1};

/// Size 2, alignment 2 -- and a niche at `0x0000`, which is `+0.0`.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Bad(core::num::NonZeroU16);

impl TensorElement for Bad {
    const ELEMENT_TYPE: ElementType = ElementType::Float16;
}

fn main() {
    // A perfectly ordinary FLOAT16 tensor: three zeroes, i.e. three `+0.0`s.
    let zeros = [F16::from_bits(0), F16::from_bits(0), F16::from_bits(0)];
    let value = Value::from_array(ArrayView1::from(&zeros[..]).into_dyn()).unwrap();
    // Three `NonZeroU16`s read out of three zero words.
    let view = value.try_view::<Bad>().unwrap();
    println!("{}", view[[0]].0);
}
