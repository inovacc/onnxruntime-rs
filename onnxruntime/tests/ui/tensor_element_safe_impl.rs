//! A safe `impl TensorElement` must not be expressible.
//!
//! `Value::try_view::<T>()` trusts `T::ELEMENT_TYPE` to describe `T`'s **Rust
//! layout**, not merely to name an ONNX type. While `TensorElement` was a *safe*
//! trait, an out-of-crate implementor could break that correspondence without
//! writing a single `unsafe` token, and every check in `try_view` would still
//! pass:
//!
//!   * the type gate compares `actual == T::ELEMENT_TYPE`, and `Float == Float`;
//!   * the element count is the runtime's own count, and it matches;
//!   * `align_of::<Wide>()` is 4, so the alignment check passes;
//!   * `byte_len` is `N * 8`, well under `isize::MAX`.
//!
//! `from_shape_ptr` then builds a view spanning `N * 8` bytes over an `N * 4`
//! byte buffer. That is UB4, and in Rust a *safe* trait whose wrong
//! implementation causes UB is an unsound API — the fault is the crate's, not
//! the implementor's.
//!
//! `TensorElement` is now an `unsafe trait`, so this file must FAIL to compile
//! with **E0200** ("the trait `TensorElement` requires an `unsafe impl`
//! declaration"). The obligation is stated in the trait's own `# Safety`
//! section; writing `unsafe impl` is how a downstream crate acknowledges it.
//!
//! # How this fixture could rot into a gate that tests nothing
//!
//! Exactly the failure mode `tests/ui.rs` warns about for
//! `status_from_raw_pointer.rs`: it could start failing for a reason unrelated
//! to the safe `impl`. If `TensorElement` were renamed or `ELEMENT_TYPE`
//! removed, this would fail with E0432/E0437 and look just as green. Check the
//! `.stderr` next to this file still says **E0200** and still points at the
//! `impl` line — not at the `use`, and not at `try_view`.
//!
//! Falsified on 2026-08-06: with `TensorElement` still declared `pub trait`,
//! this exact file compiled and `cargo test --test ui` reported "Expected test
//! case to fail to compile, but it succeeded".
use onnxruntime::{ndarray::ArrayView1, ElementType, TensorElement, Value};

/// Two `f32`s: size 8, align 4. Claims to *be* an ONNX `FLOAT`, which is size 4.
#[derive(Clone, Copy)]
#[repr(C)]
struct Wide {
    a: f32,
    b: f32,
}

impl TensorElement for Wide {
    const ELEMENT_TYPE: ElementType = ElementType::Float;
}

fn main() {
    let value = Value::from_array(ArrayView1::from(&[1.0_f32, 2.0, 3.0, 4.0]).into_dyn()).unwrap();
    // Four `f32`s in, four `Wide`s (thirty-two bytes) out of a sixteen-byte
    // buffer.
    let view = value.try_view::<Wide>().unwrap();
    println!("{} {}", view[[3]].a, view[[3]].b);
}
