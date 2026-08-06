# Safe Layer Rebuild (Plan 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring the safe `onnxruntime` crate back into the workspace on the ORT 1.28 `-sys` foundation, with all four UB paths and five leaks closed, and Tier 1 (text-embedding encoders + vision) running end to end.

**Architecture:** The safe layer stops copying a 424-entry `OrtApi` by value behind a global mutex and instead borrows `sys::runtime()?.api()`. A `Value` owns its tensor buffer and hands out data only through `try_view::<T>(&self)`, which checks the runtime element type and ties the view's lifetime to the borrow — closing two UB paths structurally. Every ORT-allocated resource gets an RAII guard.

**Tech Stack:** Rust 1.96.0 edition 2024, `x86_64-pc-windows-msvc`, ONNX Runtime 1.28.0, ndarray, thiserror 2, trybuild.

## Global Constraints

- Windows x86_64 only. Linux/macOS deferred by decision (Windows-first), not blocked.
- `onnxruntime-sys` is complete and **must not be modified** by this plan. It exposes `runtime()`, `Runtime::api() -> &OrtApi`, `LoadError`, 424 newtype-enum bindings, `ORT_API_VERSION = 28`.
- **All C enums are newtypes.** Variants are associated constants; `.0` yields the integer. There is no `OnnxEnumInt`.
- Only `OrtGetApiBase` is resolved by name. Everything else is a vtable member reached through `sys::runtime()?.api()`.
- Edition 2024. `unsafe_op_in_unsafe_fn` and `undocumented_unsafe_blocks` are **deny** once `[lints] workspace = true` lands (Task 7) — every `unsafe` block needs a `// SAFETY:` naming a real invariant.
- **`CreateTensorWithDataAsOrtValue` BORROWS** the caller's buffer — `onnxruntime_c_api.h:1894`: "ReleaseValue won't release p_data". A `Value` must own the buffer it hands ORT.
- **`GetTensorMutableData` does not reject string tensors** (the guard is commented out in ORT; it returns `std::string[]`). Gate on element type in Rust.
- **`GetTensorShapeElementCount` returns `usize::MAX`** when any dimension is negative. Never allocate from it without checking.
- `CreateSession` takes `*const wchar_t` (= `c_ushort`) — UTF-16 paths.
- Never `cargo publish`. No CI, packaging, or badges.
- Every shell command goes to `.scripts/{NN}-C_{verb}_{target}.ps1`. This plan uses batch letter **C**.
- Commit messages via single-quoted PowerShell here-string. No AI attribution. Do not push.

---

## File Structure

| Path | Responsibility | Action |
|---|---|---|
| `onnxruntime/src/lib.rs` | crate root, `ElementType`, `TensorElement`, api access | Modify |
| `onnxruntime/src/error.rs` | `Error` enum + private RAII `Status` | Rewrite |
| `onnxruntime/src/value.rs` | `Value`: owns a tensor, `try_view::<T>` | Create |
| `onnxruntime/src/session.rs` | `Session::run(&self, …) -> Outputs`, RAII names | Modify |
| `onnxruntime/src/outputs.rs` | `Outputs`: named result set | Create |
| `onnxruntime/tests/ui/` | trybuild compile-fail fixtures | Create |
| `onnxruntime/tests/data/` | vendored upstream fixtures | Add files |

---

## Task 1: Unblock the compile and capture the falsification baseline

**Files:** Modify `onnxruntime/src/lib.rs` (26 sites)

**Interfaces:** Produces: a compiling safe crate that still contains every UB path — the baseline every later falsification test is measured against.

- [ ] **Step 1: Record the pre-fix state**

Write `.scripts/00-C_baseline_check.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
cargo check --manifest-path onnxruntime\Cargo.toml --message-format short 2>&1 |
    Tee-Object -FilePath '.scripts/00-C_baseline_check.out.txt'
Write-Output "EXIT: $LASTEXITCODE"
```

Run it. Expected: exit 101, 6 errors. Record them verbatim — this is the "before".

- [ ] **Step 2: Resolve `OnnxEnumInt`**

`onnxruntime/src/lib.rs:153` imports `sys::OnnxEnumInt`, which Task 3 of Plan 1 deleted. All 23 `as OnnxEnumInt` casts exist because the old bindings made enum discriminants `i32` on Windows and `u32` elsewhere. Newtype enums carry their own repr, so the alias is obsolete.

Delete the import. Replace every `X as OnnxEnumInt` with `X.0` — the newtype's inner value. There are 23 such sites: lines 294, 296, 298, 300, 302, 326, 328, 330, 332, 355, 357, 359, 361, 363, 365, 367, 369, 375, 377, 379, 501, 503, 528.

Do **not** re-introduce a platform-conditional alias.

- [ ] **Step 3: Make the `E0004` match total**

`onnxruntime/src/lib.rs:243` matches on what is now a newtype, so the compiler can no longer prove exhaustiveness. Add a wildcard arm. Do not invent a variant — map unknown values to whatever the existing code treats as the unrecognised case, and if there is none, that is a finding to report rather than paper over.

- [ ] **Step 4: Leave `OrtGetApiBase` alone**

`lib.rs:164` calls `sys::OrtGetApiBase`, which is deliberately blocklisted. **Task 2 owns this.** For Task 1, do the minimum that compiles — if that is impossible without touching the bootstrap, stop and report; do not design the bootstrap here.

- [ ] **Step 5: Verify**

Run `cargo check --manifest-path onnxruntime\Cargo.toml --all-targets`. Expected: exit 0.

- [ ] **Step 6: Commit**

```
fix(onnxruntime): compile against the ORT 1.28 newtype bindings

23 `as OnnxEnumInt` casts become `.0`, the deleted alias import goes, and
the newtype match gains a wildcard arm.

cargo check reported only 6 errors because E0432 on the missing alias
poisoned the type and masked 20 of the casts; the true count was 26.

This makes the crate compile. It does NOT fix the four UB paths or the
five leaks - that is deliberate. This commit is the falsification
baseline: every soundness fixture in the tasks that follow must be shown
to compile (or pass) against THIS commit before its fix is trusted.
```

---

## Task 2: Bootstrap onto `sys::runtime()`

**Files:** Modify `onnxruntime/src/lib.rs`, `onnxruntime/src/error.rs`

**Interfaces:** Produces `pub(crate) fn api() -> Result<&'static sys::OrtApi>`; removes `g_ort()` and `call_ort`.

- [ ] **Step 1: Replace the bootstrap**

`lib.rs` currently holds a `lazy_static` `Arc<Mutex<AtomicPtr>>` and `g_ort() -> sys::OrtApi` that **copies all 424 function pointers by value** on every call, behind a global mutex, at 34 call sites.

Replace with:

```rust
/// The ONNX Runtime API table, resolved once by `onnxruntime-sys`'s loader.
///
/// This borrows rather than copying: the previous implementation returned
/// `OrtApi` **by value**, memcpy-ing 3392 bytes of function pointers on every
/// single ORT call, behind a global mutex.
pub(crate) fn api() -> Result<&'static sys::OrtApi> {
    Ok(sys::runtime()?.api())
}
```

`LoadError` is **plumbed, not `expect`ed**. Panicking on a missing runtime reintroduces exactly what `onnxruntime-sys`'s loader was built to remove. Add to `Error`:

```rust
#[error("failed to load the ONNX Runtime library: {0}")]
Load(#[from] sys::LoadError),
```

Then `api()?` at each of the 34 sites. `call_ort` (`error.rs`) is rebound or deleted — 6 sites.

- [ ] **Step 2: Verify the copy is gone**

```powershell
# no by-value OrtApi remains
Select-String -Path onnxruntime\src\*.rs -Pattern 'g_ort|lazy_static|Mutex<.*AtomicPtr'
```
Expected: no matches.

- [ ] **Step 3: Verify and commit**

`cargo check --manifest-path onnxruntime\Cargo.toml --all-targets` → 0. Report how many `unsafe` blocks this deleted.

---

## Task 3: `ElementType` — close UB1

**Files:** Modify `onnxruntime/src/lib.rs`; test in same file

- [ ] **Step 1: Write the failing test**

```rust
#[cfg(test)]
mod element_type_tests {
    use super::*;

    /// Every one of these was an INVALID DISCRIMINANT under the old
    /// `transmute`-based conversion, because the enum had no variant for it.
    #[test]
    fn values_with_no_rust_primitive_become_unknown_not_ub() {
        for raw in [9, 10, 14, 15, 16, 17, 21, 26] {
            let ty = ElementType::from(sys::ONNXTensorElementDataType(raw));
            assert_ne!(ty, ElementType::Undefined, "raw {raw} must not collapse to Undefined");
        }
    }

    /// A value ORT has not defined yet must be representable, not UB.
    #[test]
    fn a_future_element_type_is_representable() {
        assert_eq!(
            ElementType::from(sys::ONNXTensorElementDataType(9_999)),
            ElementType::Unknown(9_999)
        );
    }

    #[test]
    fn known_values_round_trip() {
        assert_eq!(ElementType::from(sys::ONNXTensorElementDataType(1)), ElementType::Float);
        assert_eq!(ElementType::from(sys::ONNXTensorElementDataType(7)), ElementType::Int64);
    }
}
```

Run it. It must **fail to compile** (`ElementType` does not exist yet). Record that as RED.

- [ ] **Step 2: Implement**

```rust
/// The element type of a tensor, as reported by the runtime.
///
/// `Unknown` exists because ONNX Runtime adds element types over time: ORT 1.8
/// defined 17, ORT 1.28 defines 27. The previous implementation `transmute`d the
/// raw discriminant into an enum carrying only 11 variants, so **16 of the 27
/// values a 1.28 runtime can return** produced an invalid discriminant -
/// undefined behaviour reachable from entirely safe code.
///
/// That is not an argument, it is a compiler verdict: re-doing the same
/// transmute in a `const` context against the pre-fix code yields exactly 16
/// `E0080` "it is undefined behavior to use this value" errors, for raw values
/// 0, 9, 10, 14, 15, 16 and 17..=26.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementType {
    Undefined, Float, Uint8, Int8, Uint16, Int16, Int32, Int64, String, Bool,
    Float16, Double, Uint32, Uint64, Complex64, Complex128, Bfloat16,
    Float8E4M3FN, Float8E4M3FNUZ, Float8E5M2, Float8E5M2FNUZ,
    Uint4, Int4, Float4E2M1, Uint2, Int2, Float8E8M0,
    /// A value this build does not know. Carries the raw discriminant.
    Unknown(i32),
}

impl From<sys::ONNXTensorElementDataType> for ElementType {
    fn from(v: sys::ONNXTensorElementDataType) -> Self {
        match v.0 {
            0 => Self::Undefined, 1 => Self::Float, 2 => Self::Uint8, 3 => Self::Int8,
            4 => Self::Uint16, 5 => Self::Int16, 6 => Self::Int32, 7 => Self::Int64,
            8 => Self::String, 9 => Self::Bool, 10 => Self::Float16, 11 => Self::Double,
            12 => Self::Uint32, 13 => Self::Uint64, 14 => Self::Complex64,
            15 => Self::Complex128, 16 => Self::Bfloat16, 17 => Self::Float8E4M3FN,
            18 => Self::Float8E4M3FNUZ, 19 => Self::Float8E5M2, 20 => Self::Float8E5M2FNUZ,
            21 => Self::Uint4, 22 => Self::Int4, 23 => Self::Float4E2M1,
            24 => Self::Uint2, 25 => Self::Int2, 26 => Self::Float8E8M0,
            other => Self::Unknown(other),
        }
    }
}

/// A Rust type that corresponds 1:1 to an ONNX tensor element type.
///
/// `bool` is deliberately NOT implemented: ONNX Runtime does not guarantee a
/// BOOL tensor contains only 0 or 1, and materialising a `bool` from any other
/// byte is undefined behaviour. Read BOOL tensors as `u8`.
pub trait TensorElement: Copy + 'static {
    const ELEMENT_TYPE: ElementType;
}

macro_rules! impl_tensor_element {
    ($($rust:ty => $variant:ident),* $(,)?) => {
        $(impl TensorElement for $rust {
            const ELEMENT_TYPE: ElementType = ElementType::$variant;
        })*
    };
}

impl_tensor_element! {
    f32 => Float, f64 => Double,
    i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64,
    u8 => Uint8, u16 => Uint16, u32 => Uint32, u64 => Uint64,
}
```

- [ ] **Step 3: GREEN, then delete the transmute**

Run the tests → pass. Then remove the `transmute` at `session.rs:727` and its `TensorElementDataType` type, routing everything through `ElementType`. Re-run.

- [ ] **Step 4: Commit**

---

## Task 4: Private RAII `Status` — close UB3 and leak d

**Files:** Rewrite `onnxruntime/src/error.rs`; create `onnxruntime/tests/ui/status_from_raw_pointer.rs`

- [ ] **Step 1: Add trybuild and write the compile-fail fixture**

Add to `onnxruntime/Cargo.toml` `[dev-dependencies]`: `trybuild = "1.0"`.

`onnxruntime/tests/ui/status_from_raw_pointer.rs`:

```rust
//! Safe code must not be able to hand ONNX Runtime an arbitrary pointer.
//!
//! Before the fix this COMPILED: `OrtStatusWrapper` was public and carried a
//! public `From<*const OrtStatus>`, so `GetErrorMessage` would dereference any
//! integer safe code chose. This file must FAIL to compile.
fn main() {
    let bogus = 0xdead_beef_usize as *const onnxruntime_sys::OrtStatus;
    let wrapper = onnxruntime::error::OrtStatusWrapper::from(bogus);
    let _: onnxruntime::error::Result<()> = wrapper.into();
}
```

Note: the fixture names `onnxruntime_sys::OrtStatus` directly — `sys` is a private alias inside the crate and cannot be used from a fixture.

`onnxruntime/tests/ui.rs`:

```rust
#[test]
fn compile_fail_fixtures() {
    trybuild::TestCases::new().compile_fail("tests/ui/*.rs");
}
```

- [ ] **Step 2: Prove the fixture compiles against the baseline (RED)**

Check out Task 1's commit into a scratch worktree and confirm the fixture body **compiles** there. If it does not, the fixture is testing the wrong thing — fix the fixture, not the claim. Record the output.

- [ ] **Step 3: Implement**

```rust
/// Owns an `OrtStatus` and releases it on every path.
///
/// Private by construction: safe code cannot build one from an arbitrary
/// pointer. The previous `pub struct OrtStatusWrapper(*const sys::OrtStatus)`
/// plus its public `From` impls let entirely safe code hand ORT any integer,
/// which `GetErrorMessage` then dereferenced.
pub(crate) struct Status(NonNull<sys::OrtStatus>);

impl Status {
    /// # Safety
    /// `ptr` must be null, or an `OrtStatus` this process owns and has not released.
    pub(crate) unsafe fn from_raw(ptr: *mut sys::OrtStatus) -> Option<Self> {
        NonNull::new(ptr).map(Self)
    }

    pub(crate) fn into_error(self, op: &'static str) -> Error { /* read code + message, Drop releases */ }
}

impl Drop for Status {
    fn drop(&mut self) { /* ReleaseStatus - the crate previously had ZERO call sites */ }
}
```

Delete `OrtStatusWrapper` and both public `From` impls. Route all 21 `status_to_result` callers through `Status`.

- [ ] **Step 4: GREEN** — `cargo test --manifest-path onnxruntime\Cargo.toml --test ui` passes, meaning the fixture now fails to compile. Commit.

---

## Task 5: `Value` and `try_view` — close UB2 and UB4

**Files:** Create `onnxruntime/src/value.rs`; create `onnxruntime/tests/ui/view_outlives_value.rs`

- [ ] **Step 1: Write the compile-fail fixture**

```rust
//! A view into a tensor must not outlive the tensor.
//!
//! Before the fix this COMPILED: `OrtOwnedTensor` dereffed to an `ArrayView<'t, …>`
//! whose `'t` was unconstrained by any argument, so the view could be cloned out
//! and read after `ReleaseValue` ran in `drop`.
//!
//! NOTE: the escape is `Clone`, not `Copy` - `ArrayView<_, IxDyn>` is not `Copy`
//! because `IxDynImpl` is not. `let v = *tensor;` fails pre-fix for the WRONG
//! reason (E0277), which would make this a hollow gate.
fn main() {
    let value: onnxruntime::Value = todo!();
    let escaped = value.try_view::<f32>().unwrap().clone();
    drop(value);
    let _ = escaped[[0]];
}
```

- [ ] **Step 2: Prove it compiles against the baseline (RED)**, using the `Clone` form. Record the output.

- [ ] **Step 3: Implement `Value`**

```rust
/// A tensor owned by this process.
///
/// `Value` owns the buffer ORT reads from. This is not incidental:
/// `CreateTensorWithDataAsOrtValue` BORROWS the caller's memory - the C header
/// states "ReleaseValue won't release p_data" - so a `Value` that did not own
/// its buffer would be a use-after-free waiting for the caller to drop a `Vec`.
pub struct Value {
    ptr: NonNull<sys::OrtValue>,
    /// Kept alive for exactly as long as the `OrtValue` that borrows it.
    _buffer: Option<Box<dyn Any + Send>>,
}

impl Value {
    pub fn from_array<T: TensorElement, D: Dimension>(a: ArrayView<'_, T, D>) -> Result<Self>;
    pub fn element_type(&self) -> Result<ElementType>;
    pub fn shape(&self) -> Result<Vec<i64>>;

    /// Borrow the tensor's data as `T`.
    ///
    /// Two soundness properties, both structural:
    /// - the returned view borrows `&self`, so it cannot outlive this `Value`
    /// - `T` is checked against the runtime element type, so a mismatched
    ///   request is `Err`, not an out-of-bounds read
    pub fn try_view<T: TensorElement>(&self) -> Result<ArrayView<'_, T, IxDyn>>;
}
```

`try_view` must reject `ElementType::String` explicitly — `GetTensorMutableData` does **not** reject string tensors and would hand back a `std::string[]`.

It must also reject a negative dimension before computing a length: `GetTensorShapeElementCount` returns `usize::MAX` for those.

- [ ] **Step 4: Runtime test for UB4**

```rust
#[test]
fn requesting_the_wrong_element_type_is_an_error_not_an_oob_read() {
    let v = Value::from_array(ArrayView1::from(&[1.0f32, 2.0]).into_dyn()).unwrap();
    assert!(matches!(v.try_view::<f64>(), Err(Error::TypeMismatch { .. })));
    assert!(v.try_view::<f32>().is_ok());
}
```

`try_view::<f64>()` must keep **compiling** — a compile-fail test is impossible here in principle, which is why the instrument differs from UB2.

- [ ] **Step 5: GREEN, commit.**

---

## Task 6: `Session::run` and the RAII sweep

**Files:** Modify `onnxruntime/src/session.rs`; create `onnxruntime/src/outputs.rs`

- [ ] **Step 1:** Replace `run(&mut self, Vec<Array<T>>) -> Vec<OrtOwnedTensor<T>>` with:

```rust
impl Session {
    /// Run the model.
    ///
    /// Takes `&self`, not `&mut self`: `Run` does not mutate the session from
    /// Rust's point of view, and `&mut` forbade even sharing one behind an `Arc`.
    pub fn run<'a>(
        &'a self,
        inputs: impl IntoIterator<Item = (&'a str, &'a Value)>,
    ) -> Result<Outputs>;
}
```

Heterogeneous input falls out: each `Value` carries its own element type, so `i64` ids and `f32` images coexist. The old signature could not express that.

- [ ] **Step 2: RAII sweep — close leaks a, b, c, e**

- **a** (`session.rs:397-398`): input-name `CString`s are `into_raw()`d and reclaimed only at `:466-473`; the `?` at `:421` and `:441` skip it, and `:441` is the failed-inference path. Own a `Vec<CString>` and pass `as_ptr()` — never `into_raw`.
- **b, c** (`session.rs:644-665`): allocator-allocated names are copied to `String` and dropped. The crate has **zero `AllocatorFree` call sites**. Add an `AllocatedName` RAII guard.
- **e** (`session.rs:737`): `ReleaseTypeInfo` runs on the success path only, with 7 `?` above it. Guard it.

- [ ] **Step 3:** `unsafe impl Send for Session`, but **not `Sync`** — concurrent `Run` on one session could not be proven from the ORT headers. Adding `Sync` later is backwards-compatible; removing it is not.

- [ ] **Step 4:** Verify no leak remains:

```powershell
Select-String -Path onnxruntime\src\*.rs -Pattern 'into_raw' # expect: none in run()
Select-String -Path onnxruntime\src\*.rs -Pattern 'AllocatorFree|ReleaseStatus|ReleaseTypeInfo'
```

- [ ] **Step 5: Commit.**

---

## Task 7: Tier 1 end to end, then re-join the workspace

**Files:** Add `onnxruntime/tests/data/`; create `onnxruntime/tests/tier1.rs`; modify `Cargo.toml`, `onnxruntime/Cargo.toml`

- [ ] **Step 1: Vendor the fixtures**

Copy from the submodule into `onnxruntime/tests/data/`:
- `bert_toy_optimized.onnx` (257,362 B — 3 int64 inputs → 2 f32 outputs; the Tier-1 encoder shape)
- its matching `test_data_set_*` `.pb` input/output pair

Vendor rather than reference the submodule: Plan 1 deliberately made the default build submodule-free, and tests reaching into `third_party/` would undo that. Record the upstream path and ORT's MIT licence in a `README` beside them.

Filenames in `test_data_set_*` are **not** uniform (`input_0.pb` vs `test_data_0_input.pb`) — glob, do not template.

- [ ] **Step 2: The Tier-1 test — the goal of this plan**

```rust
/// Tier 1: heterogeneous typed I/O through a real encoder.
///
/// i64 token ids in, f32 embeddings out - the exact shape the previous API
/// could not express, because `run` took a single homogeneous `T` across all
/// inputs and outputs.
#[test]
fn bert_toy_encoder_runs_with_heterogeneous_io() {
    let env = Environment::builder().with_name("tier1").build().unwrap();
    let session = env.new_session_builder().unwrap()
        .with_model_from_file("tests/data/bert_toy_optimized.onnx").unwrap();

    let ids   = Value::from_array(/* i64 */).unwrap();
    let mask  = Value::from_array(/* i64 */).unwrap();
    let types = Value::from_array(/* i64 */).unwrap();

    let outputs = session.run([
        ("input_ids", &ids), ("input_mask", &mask), ("segment_ids", &types),
    ]).unwrap();

    let logits = outputs.get(/* real output name */).unwrap().try_view::<f32>().unwrap();
    // Compare against the upstream-authored .pb expected output within tolerance.
}
```

Read the real input/output names and shapes from the model rather than assuming the ones above; report what they actually are.

The oracle is **upstream's own `.pb` expected output** — not our own output, and not Python (which is not installed here, and whose import from the repo root succeeds spuriously via PEP 420 namespace packaging because a directory shares the name).

- [ ] **Step 3: Falsify it** — perturb one input value and confirm the comparison fails. A golden test that cannot fail is not evidence.

- [ ] **Step 4: Dependencies and lints**

Bump: `ndarray` 0.15→0.17, `thiserror` 1→2, `image` 0.23→0.25, `test-env-log`→`test-log` 0.2.21, `tracing-subscriber` 0.2→0.3.23 (clears RUSTSEC-2025-0055), `ureq` 2→3. Inherit `edition`/`rust-version`/`license`/`publish` from `[workspace.package]`. Add `[lints] workspace = true` — ~44 sites, almost all missing `// SAFETY:` comments, which is the point.

Leave the `model-fetching` feature gated off; all three probed model-zoo URLs 404. Record that in `docs/BACKLOG.md`.

- [ ] **Step 5: Re-join the workspace**

Root `Cargo.toml`: move `"onnxruntime"` from `exclude` to `members`.

- [ ] **Step 6: All five gates, from `cargo clean`**

Build, test, clippy, fmt, audit — all exit 0. A mtime touch yields `Checking`, not `Compiling`; only `cargo clean` proves a non-cached run.

- [ ] **Step 7: Commit.**

---

## Definition of Done

| Gate | Target |
|---|---|
| `onnxruntime` in `[workspace] members` | yes |
| `cargo build --workspace` | 0 |
| `cargo test --workspace` | 0 |
| `cargo clippy --workspace --all-targets` | 0 |
| `cargo fmt --all --check` | 0 |
| `cargo audit` | 0 |
| UB1–UB4 | closed, each with its stated instrument |
| Leaks a–e | closed |
| Tier 1 | i64 in / f32 out through a real encoder, checked against an upstream oracle |

All of these are machine results. Whether the crate is correct is the human's call.

Out of scope: IoBinding, f16/bf16, LLM decoding (Plan 3); execution providers (Plan 4); Linux/macOS.
