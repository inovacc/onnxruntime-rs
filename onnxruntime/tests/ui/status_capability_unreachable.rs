//! Safe code must not be able to reach the status funnel **under any name**.
//!
//! `status_from_raw_pointer.rs` next to this file records a single
//! `E0433: cannot find OrtStatusWrapper in error`. That proves a *name* is
//! absent, which is not the same thing as proving the *capability* is: re-add a
//! public safe constructor under any other name and that fixture stays green
//! while the hole is wide open again.
//!
//! `tests/ui.rs` already warns about exactly this failure mode -- "a fixture
//! that starts failing for a *different* reason than the one it was written for
//! is a hollow gate" -- and the same reasoning applies to a fixture that keeps
//! failing for a reason that has stopped being load-bearing. So this file goes
//! at the capability **as it exists today**, by its real current names:
//!
//!   * `error::Status`, the owning wrapper, and its constructor `from_raw`;
//!   * `error::status_to_result`, the funnel every `OrtStatus` passes through.
//!
//! Both are `pub(crate)`, so both lines below must fail with **E0603**
//! ("private") -- and `Status::from_raw` additionally with **E0624** ("private
//! associated function"), which is a second, independent barrier: even if the
//! type were exported, its constructor still would not be. Were either ever
//! made fully `pub`, the `unsafe fn` would still stop safe code, and that
//! failure would be **E0133** ("call to unsafe function is unsafe and requires
//! unsafe block") -- an acceptable outcome for this fixture too.
//!
//! What is NOT acceptable is this file compiling. What is also not acceptable is
//! it failing with **E0433** ("cannot find ... in `error`"): that would mean the
//! items were renamed and this gate had rotted back into pinning a name instead
//! of the capability -- the exact defect it exists to cover. Read the `.stderr`
//! and check the codes.
//!
//! `onnxruntime_sys::OrtStatus` is named directly because `sys` is a private
//! alias inside the safe crate and is not nameable from here.
fn main() {
    let bogus = 0xdead_beef_usize as *mut onnxruntime_sys::OrtStatus;

    // The owning wrapper and its only constructor.
    let _wrapped = onnxruntime::error::Status::from_raw(bogus);

    // The funnel itself: it dereferences the pointer via `GetErrorCode` and
    // `GetErrorMessage`, then releases it.
    let _routed = onnxruntime::error::status_to_result(bogus);
}
