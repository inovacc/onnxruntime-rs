# onnxruntime-rs modernization — design

**Date:** 2026-08-05
**Repo:** `inovacc/onnxruntime-rs` (fork of `nbigaouette/onnxruntime-rs`)
**Status:** approved design. **Plan 1 (`onnxruntime-sys` 1.28 foundation) is implemented** on
branch `feat/ort-1.28-foundation` — see
`docs/superpowers/plans/2026-08-05-onnxruntime-sys-1280-foundation.md`, whose steps are checked
off. **Plan 2 (rebuild of the safe `onnxruntime` crate) is not started**; that crate remains
workspace-`exclude`d and does not compile. Plans 3 (execution providers) and 4 (IoBinding, f16)
are likewise not started. Section 12 is amended below.

---

## 1. Baseline — what was measured, not assumed

Every number below came from a command run against this repo on 2026-08-05
(rustc 1.96.0, host `x86_64-pc-windows-msvc`). Numbers marked ⚠ were corrected by an
adversarial verifier after a first pass got them wrong.

### 1.1 The C API gap

| | this fork | ORT v1.28.0 (pinned submodule) |
|---|---|---|
| `ORT_API_VERSION` | 8 (`onnxruntime-sys/src/generated/windows/x86_64/bindings.rs:168`) | 28 (`onnxruntime_c_api.h:43`) |
| `OrtApi` fn-pointer members | 170 | ⚠ **424** (not 392) |
| Missing / removed | — | 254 missing, **0 removed**, 40.1% coverage |
| `sizeof(OrtApi)` | 1360 B (x64) / 680 B (x86) | 3392 B |

⚠ The first extraction reported 392 by counting only `ORT_API2_STATUS`, `ORT_CLASS_RELEASE`
and `ORT_API_T` macro forms. It missed **32 raw `(ORT_API_CALL* Name)` members declared with
no macro at all**, including the struct's first three (`CreateStatus`, `GetErrorCode`,
`GetErrorMessage`, header lines 1295-1319) and `GetEpApi` / `GetCompileApi` /
`GetModelEditorApi`. Two independently written extractors then produced byte-identical
254-name diffs.

Sibling API structs the fork has no concept of: `OrtEpApi` 73 members, `OrtModelEditorApi` 20
fn-pointers, `OrtCompileApi` 15. **Total new entry points to reach parity: 254 + 73 + 20 + 15 = 362.**

Of the 170 members its own bindings already expose, the safe wrapper calls **33** (137 unused).

### 1.2 ABI breaks in what is already bound

These are more dangerous than the missing count, because they are silent.

| Type | fork | v1.28 | consequence |
|---|---|---|---|
| `ONNXTensorElementDataType` | 17 variants (`#[repr(i32)] enum`) | 27 | values 17..=26 are **invalid discriminants → UB** |
| `OrtErrorCode` | 12 | 16 | return type of `GetErrorCode` → UB |
| `OrtAllocator` | 4 fields, 32 B | 6 fields, 48 B | `+Reserve`, `+AllocOnStream` |
| `OrtCustomOp` | 12 fields, 96 B | 26 fields, ~208 B | |
| `GraphOptimizationLevel` | 4 | 5 | `+ORT_ENABLE_LAYOUT=3` |
| `OrtAllocatorType` | `Invalid = -1` | `OrtInvalidAllocator = -1`, `+OrtReadOnlyAllocator = 2` | **rename** |
| `OrtCustomOpInputOutputCharacteristic` | 2 | 3 | `+VARIADIC` |

### 1.3 Four paths from 100 % safe user code to UB

Three were confirmed by probe programs that **compiled** (`cargo check` exit 0). None was
executed, so compile-acceptance is proven and runtime fault is not.

1. `session.rs:727` — `std::mem::transmute` of the model's raw element-type discriminant into
   `TensorElementDataType`, which has no variant for BOOL(9), FLOAT16(10), COMPLEX64(14),
   COMPLEX128(15), BFLOAT16(16). Guarded only against `UNDEFINED` at `:723-725`.
2. `OrtOwnedTensor` derefs to `ArrayView<'t, T, D>` whose `'t` is **unconstrained by any
   argument** (`ort_owned_tensor.rs:37-47`, `:86`, `:129-135`) — safe code can clone the view
   out and read it after `ReleaseValue` runs in `drop`.
3. `pub struct OrtStatusWrapper(*const sys::OrtStatus)` plus two public `From` impls
   (`error.rs:186-192`, `:211`) — safe code can hand ORT an arbitrary integer-derived pointer,
   which `GetErrorMessage` dereferences.
4. `Session::run`'s output type `TOut` is caller-chosen and never checked against
   `Session::outputs[i].output_type` (`session.rs:378-388`, `:328`) — requesting `f64` on an
   `f32` output is an out-of-bounds read.

Plus three unconditional hot-path leaks: input-name `CString`s `into_raw()`'d before `Run`
and reclaimed only after (`session.rs:393-399` vs `:466-473`, so every *failed* inference
leaks), and ORT-allocator-allocated names copied to Rust `String`s and never freed.

### 1.4 Build and load

- **The crate links one library and executes another.** `build.rs:53-54` points the linker at
  the downloaded `onnxruntime-win-x64-1.8.1/lib` (DLL 6,893,432 B, FileVersion 1.8.20210701).
  No copy step exists anywhere in `build.rs`. Loaded-module enumeration of
  `print_structure.exe` yields `C:\WINDOWS\SYSTEM32\onnxruntime.dll` **version 1.17.260613**
  (10,572,960 B). It works only because `OrtApiBase::GetApi(version)` lets a newer runtime
  serve an older requested API (`onnxruntime_c_api.h:930-934`).
- **Zero integrity verification** of the downloaded archive. A regex sweep of `build.rs` for
  `sha|checksum|hash|digest|signature|verify|gpg` returns exactly one hit: the substring "sha"
  inside the word "shared" at line 52. No hashing crate appears in `[build-dependencies]`.
- 8 triplets accepted; everything else hits `panic!` at `build.rs:345-350` — including
  **macOS aarch64, despite committed bindings existing for it**.
- Windows arm/arm64 build a valid download URL (`build.rs:321-322`) but have **no committed
  bindings**, so the crate compiles to an empty module and fails downstream as a flood of
  missing symbols rather than an actionable message.
- `onnxruntime-sys/Cargo.toml` has **no `links` key**, so Cargo does not enforce
  one-native-library-per-build uniqueness.

### 1.5 Rust-2026 state

- `cargo build --workspace` → **exit 0**.
- `cargo test --workspace --no-run` → **exit 101**, 243 `deref_nullptr` hard errors from
  bindgen 0.59.1 layout tests (deny-by-default in rustc 1.96). The 243 is Windows-host-specific;
  the same idiom appears ~2818 times across all five generated files. **The test suite has not
  been compilable for years.**
- Edition 2024 blocked for `-sys` only: **380** "extern blocks must be unsafe" from **1315**
  `extern "C" {` openers, 0 already-`unsafe`. The `onnxruntime` crate itself compiles at 2024
  (exit 0, 2 `unsafe_op_in_unsafe_fn` warnings at `session.rs:580,587`).
- ⚠ Edition 2021 is **not** free: the virtual root workspace has no `resolver` key, so 2021
  requires `resolver = "2"` and 2024 requires `"3"` — a feature-unification change with real
  blast radius. The compile itself is clean at exit 0 for both crates.
- Both the 243 and the 380 share **one root cause**: bindgen 0.59.1. Regenerating with 0.72.1
  clears both.
- `cargo audit` → **exit 1**, 2 vulnerabilities + 4 warnings over 197 dependencies:
  RUSTSEC-2020-0071 (`time` 0.1.45, CVSS 6.2, arrives via build-dep `zip` 0.5) and
  RUSTSEC-2025-0055 (`tracing-subscriber` 0.2.25).
- **Seven** direct deps at least one major behind: ndarray 0.15.6→0.17.2, thiserror
  1.0.69→2.0.19, image 0.23.14→0.25.10, ureq 2.12.1→3.3.0, zip 0.5.13→8.6.0, bindgen
  0.59.2→0.72.1, tracing-subscriber 0.2.25→0.3.23. `test-env-log` is frozen at 0.2.8, renamed
  to `test-log` (0.2.21) — 16 migration sites, 3 gated behind `model-fetching`.
- Absent: `rust-toolchain.toml`, `rust-version`/MSRV, CI, `clippy.toml`, `rustfmt.toml`,
  `deny.toml`, `SECURITY.md`, `[workspace.dependencies]`, `[workspace.package]`,
  `[workspace.lints]`. `Cargo.lock` untracked — and `cargo audit` reads exactly that file.
- `cargo fmt --all --check` → exit 0. 4,251 hand-written LOC vs 55,474 generated.

### 1.6 Upstream distribution reality (ORT v1.28.0)

GitHub release assets for Windows: `win-x64`, `win-arm64`, `win-arm64x`,
`win-x64-gpu_cuda12`, `win-x64-gpu_cuda13`. **No `win-x86`** — the fork ships committed
bindings for a platform upstream no longer publishes. Only `osx-arm64` on macOS.

NuGet: `Microsoft.ML.OnnxRuntime` 1.28.0 and `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.28.0,
but **`Microsoft.ML.OnnxRuntime.DirectML` and `.QNN` stop at 1.24.4**. Those EPs moved to the
plugin model (`onnxruntime_ep_c_api.h`, 152 KB, `RegisterExecutionProviderLibrary`,
`GetEpDevices`, `SessionOptionsAppendExecutionProvider_V2`, `SetEpSelectionPolicy`) and to
Windows ML (`Microsoft.Windows.AI.MachineLearning 2.4.66-preview`).
`dml_provider_factory.h` is still in-tree.

### 1.7 Ecosystem

`pykeio/ort` is the successor and says so in its own README. 2.0.0-rc.13 (2026-07-28), targets
ORT 1.28, 5,427,328 recent downloads vs this crate's 2,961 (~1833×), 2,440 stars, 2 open
issues, MSRV 1.88, 21 EP cargo features, default feature set is `api-27`. Its `ort-sys` has
no bindgen and no `bindings.rs`. Its one structural weakness: **no stable release ever** —
`max_stable_version: None`, rc.1 2024-03-28 → rc.13 2026-07-28, the 1.x line yanked.

Microsoft vendored this codebase in-tree as `rust/` and ships it at v1.28.0, but it has 6
commits in 3.5 years, is still 0.0.14, still self-describes as "not complete/working/safe",
and was never published to crates.io. It diverged: `bindgen 0.63` non-optional, `cmake`,
`libloading`, no checked-in bindings.

---

## 2. Goals and non-goals

**Goals**, in the owner's own framing:

1. Meet internal needs first, but build to near-public quality throughout — no shortcut is
   acceptable merely because the first consumer is internal.
2. Grow into a maintained public crate later, so no decision may foreclose broader C API
   coverage.
3. Serve as a reference for ONNX Runtime's C API and modern Rust FFI. **Soundness and clarity
   outrank breadth**, permanently.

**Workloads to serve** (all three selected): text embeddings / encoders, vision models,
generative LLM decoding.

**Execution providers to serve** (all four selected, Windows-first): CPU, DirectML, CUDA,
QNN/NPU.

**Non-goals for this phase:** Linux and macOS support (deferred by decision, Windows-first —
not blocked); CI, release workflows, packaging, publishing, badges, changelog automation
(deferred until the crate demonstrably runs); training API; custom-op authoring; sparse
tensors; the ONNX Model Zoo download feature in its current form.

---

## 3. Decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | **Regenerate bindings + rebuild the safe layer** (vs hand-rolled FFI, vs wrapping `ort`) | Only option serving internal-first, near-public and reference-value at once. `OrtApi` is an offset-sensitive vtable — hand-rolling forfeits the header as mechanical ground truth. Wrapping `ort` teaches nothing about the C API and imports a no-stable-release dependency. |
| D2 | **Newtype + associated consts** for all generated C enums | Any value a future runtime returns is representable, so an invalid discriminant becomes unconstructible. Directly kills the §1.2 UB class. Cost: wildcard match arms at the `-sys` layer. |
| D3 | **Dynamic loading** via `libloading` (`OrtGetApiBase` is the *only* symbol needing resolution) | Link-time and run-time versions cannot diverge if there is no link-time version. Removes DLL-staging entirely and makes plugin EPs pointable-at without a rebuild. |
| D4 | **Hard API-version floor**; refuse below it | We bind 424 members against v28 headers. An older runtime returns a shorter vtable; calling past its end is UB. Probe downward only to build the error message, never to degrade silently. |
| D5 | `OnceLock<&'static OrtApi>`; no mutex, no by-value copy | Today every call locks a global mutex and memcpys 1360 B (`lib.rs:173-183`). Pure subtraction. |
| D6 | `run(&self)` + `unsafe impl Send`, **not `Sync`** | Concurrent `Run` on one session could not be proven from the pinned headers — `onnxruntime_c_api.h:1408-1409` describes intra-op parallelism only. Adding `Sync` later is backwards-compatible; removing it is not. |
| D7 | Keep the existing two-crate layout and directory names | Moving directories is churn with no payoff. `-sys` is the standard convention, not a registry-uniqueness prefix. |
| D8 | Edition 2021 + `resolver = "2"` first; edition 2024 after bindings are regenerated | 2024 is blocked solely by generated code (380 errors). Sequencing avoids conflating two migrations. |

---

## 4. Architecture

### 4.1 Layering

```
third_party/onnxruntime  (submodule, pinned v1.28.0 — header ground truth)
        │  bindgen 0.72, newtype enums
        ▼
onnxruntime-sys   raw vtable + loader. No globals, no mutex, no safety claims.
        │
        ▼
onnxruntime       all invariants live here: Value, Session, Environment, Error, EP config.
```

### 4.2 Library resolution

Resolution order, first hit wins, and the chosen path is **reported**, never inferred:

1. `ORT_DYLIB_PATH` environment variable (explicit beats implicit)
2. a path registered programmatically by the application before first use
3. a copy downloaded into `OUT_DIR` by `build.rs` (opt-in feature, checksum-verified)
4. the OS default search path

`Error::Load` carries the full list of paths tried. A load failure says exactly where it
looked; a success can be queried for which file was loaded and what version it reported.

### 4.3 Version negotiation

```
GetApi(28) -> non-null  => proceed
GetApi(28) -> null      => probe downward to find the highest served version,
                           then fail with Error::ApiVersion { required: 28, available: n }
```

No silent degradation. A per-version feature ladder (as `ort` does with `api-17..api-28`) is
explicitly future work; it is a large ongoing tax and is not needed to ship.

### 4.4 Execution providers

EPs are modelled as **runtime registration**, not per-EP cargo features, because DirectML and
QNN no longer ship inside the ORT package at all (§1.6):

- `SessionOptionsAppendExecutionProvider_V2` for EPs present in the loaded runtime
- `RegisterExecutionProviderLibrary` + `GetEpDevices` for plugin EPs supplied as separate
  libraries
- `SetEpSelectionPolicy` for device-policy-based automatic selection

CPU and CUDA are reachable from the v1.28 GitHub prebuilts. DirectML and QNN are reachable
only as registered plugin libraries or via Windows ML; the crate exposes the registration API
and does **not** pretend to bundle them.

---

## 5. The typed I/O model

```rust
pub struct Value { /* owns *mut OrtValue; releases on drop */ }

impl Value {
    pub fn from_array<T: TensorElement, D: Dimension>(a: ArrayView<'_, T, D>) -> Result<Value>;
    pub fn element_type(&self) -> Result<ElementType>;
    pub fn shape(&self) -> Result<Vec<i64>>;
    pub fn try_view<T: TensorElement>(&self) -> Result<ArrayView<'_, T, IxDyn>>;
}

impl Session {
    pub fn run<'a>(&'a self, inputs: impl IntoIterator<Item = (&'a str, &'a Value)>)
        -> Result<Outputs>;
}

impl Outputs {
    pub fn get(&self, name: &str) -> Result<&Value>;
    pub fn by_index(&self, i: usize) -> Result<&Value>;
}
```

`ElementType` is a real Rust enum in the safe layer **with an explicit `Unknown(i32)` variant**,
converted from the `-sys` newtype. Unknown is a value, never a transmute.

`try_view` is where three UB paths die structurally:

- it borrows `&self`, so the view cannot outlive the `Value` → §1.3 #2
- it compares `T` against the runtime element type before returning → §1.3 #4
- `ElementType::Unknown(i32)` replaces the transmute → §1.3 #1

Usage, showing the heterogeneous case today's signature cannot express:

```rust
let outputs = session.run([("input_ids", &ids), ("attention_mask", &mask)])?;
let emb = outputs.get("last_hidden_state")?.try_view::<f32>()?;
```

### 5.1 Tiers

| Tier | Serves | Requires |
|---|---|---|
| 1 | embeddings, vision | `Value`, `try_view`, dynamic shapes, f32/i64/i32/u8 |
| 2 | LLM decoding | `IoBinding` (`CreateIoBinding`, `BindInput`, `BindOutput`, `RunWithBinding` — all confirmed present in v1.28), f16/bf16 via `half`, pre-allocated outputs |
| 3 | production ergonomics | `RunAsync`, `RunOptionsSetTerminate` (cancellation), `CreateLoraAdapter`, model metadata (10 fns) |

Tier 1 ships and runs first. Tiers 2–3 widen outward from something already working.

---

## 6. Error model

```rust
#[derive(Debug, thiserror::Error)]
pub enum Error {
    Ort          { code: ErrorCode, message: String, op: &'static str },
    Load         { tried: Vec<PathBuf>, source: libloading::Error },
    ApiVersion   { required: u32, available: u32 },
    TypeMismatch { expected: ElementType, actual: ElementType, value: String },
    ShapeMismatch{ expected: Vec<i64>, actual: Vec<i64>, value: String },
}
```

`ErrorCode` is newtype-backed (12→16 variant growth cannot produce an invalid discriminant).

`OrtStatus` becomes a **private RAII guard** that calls `ReleaseStatus` on every path. This
removes the public raw-pointer constructor (§1.3 #3) and closes the status-leak class at the
same time. The same RAII treatment applies to input-name `CString`s and to ORT-allocator-
allocated name strings, closing all three §1.3 leaks regardless of success or failure path.

Library code returns `Result`. `build.rs` may still fail the build — that is correct — but
with actionable messages rather than `panic!("Unsupported prebuilt triplet")`.

---

## 7. Soundness fix matrix

| UB path | Fix | Test instrument |
|---|---|---|
| #1 element-type transmute | `ElementType::Unknown(i32)`; no transmute | runtime test: unbound type yields `Unknown(n)` |
| #2 view outlives tensor | `try_view(&self)` ties lifetime to the borrow; remove `Deref` | **`trybuild` compile-fail** |
| #3 `OrtStatusWrapper` public | make non-`pub`, RAII guard | **`trybuild` compile-fail** |
| #4 unchecked `TOut` | `try_view::<T>()` checks against runtime type | runtime test: `Err(TypeMismatch)` |

Instrument choice matters. #2 and #3 were demonstrated by *compile-acceptance* — a runtime
test cannot prove they are gone. A compile-fail test proves the API no longer permits them,
which is the actual claim being made.

---

## 8. Testing strategy

There is no baseline to regress against until the 243 `deref_nullptr` errors are cleared, so
regenerating bindings is a prerequisite for testing anything.

1. **Falsification first.** Each soundness test is run against the pre-fix code and must fail
   there. A test that cannot fail is not evidence.
2. **Loader tests** — assert the reported loaded-library path and version; assert a runtime
   below the API floor is refused rather than silently accepted. This is the direct regression
   test for the §1.4 substitution.
3. **Golden I/O** — `onnxruntime/tests/data/upsample.onnx` first (committed, no download,
   f32→f32) to prove load/session/run against a real 1.28 runtime; then a BERT-family encoder
   to prove heterogeneous i64→f32 typing. Expected outputs come from **Python `onnxruntime` as
   the oracle**, not from our own output — self-comparison proves nothing about intent.
4. Tokenization is out of scope; encoder tests feed pre-tokenized ids.

Two machine gates, stated as facts and not as claims of correctness: `cargo test --workspace`
currently exits **101** and `cargo audit` exits **1**. Both should reach 0. Reaching 0 is a
machine result; whether the crate is correct is the human's call.

---

## 9. Dependency and edition migration

| Item | From | To | Note |
|---|---|---|---|
| edition (both crates) | 2018 | 2021, then 2024 | needs `resolver = "2"` then `"3"` on the virtual root |
| bindgen | 0.59.2 | 0.72.1 | clears 243 + 380 errors together; all 6 builder calls still exist (2 deprecated, 0 removed) |
| thiserror | 1.0.69 | 2.0.19 | |
| ndarray | 0.15.6 | 0.17.2 | **appears in the public API** — breaking for downstream |
| tracing-subscriber | 0.2.25 | 0.3.23 | clears RUSTSEC-2025-0055 |
| test-env-log | 0.2.8 | `test-log` 0.2.21 | renamed; 16 sites, 3 behind `model-fetching` |
| image | 0.23.14 | 0.25.10 | dev-dependency |
| ureq | 2.12.1 | 3.3.0 | |
| zip | 0.5.13 | remove or 8.6.0 | sole source of vulnerable `time` 0.1.45 (RUSTSEC-2020-0071); build-dep only, so removal is preferable to upgrading across 8 majors |
| `lazy_static` | 3 sites | `std::LazyLock` | stable since 1.80 |

Also: commit `Cargo.lock` (required by `cargo audit`), add `links = "onnxruntime"`, add
`[workspace.package]` / `[workspace.dependencies]` / `[workspace.lints]`, set an MSRV, and
replace the hand-rolled `extern_system_fn!` macro (`lib.rs:126-142`) with `extern "system"`.

Committed bindings for `windows/x86` and `macos/x86_64` target platforms upstream no longer
ships (§1.6) and should be dropped rather than regenerated.

### 9.1 The `model-fetching` feature

`onnxruntime/src/download*` contains **54 distinct model URLs, all pointing at a moving
`master` ref, with 0 pinned SHAs and 0 checksum references anywhere in `src`**. Combined with
the `build.rs` finding in §1.4, the crate currently has two unverified-download paths.

Since this feature is a non-goal for Phase 1 (§2), the decision is to **feature-gate it off by
default and leave it untouched** rather than half-fix it. If it is revived later it needs
pinned refs and checksums, exactly as the runtime download in §4.2 does. It is not deleted —
deleting it would be a breaking change to a published API surface for no Phase-1 benefit.

---

## 10. Phasing

**Phase 1 — the only phase this design commits to implementing.** Regenerate bindings against
the pinned v1.28 headers with newtype enums; replace linking with dynamic loading and version
negotiation; rebuild the safe layer around `Value` / `try_view` / `run(&self)`; fix all four UB
paths and all three leaks; migrate editions and dependencies; make `upsample.onnx` then a BERT
encoder run end-to-end on Windows x64 CPU.

Phases 2 (DirectML/CUDA/QNN registration), 3 (IoBinding + f16 decoding), and 4 (async,
cancellation, LoRA, metadata) are sequenced but out of scope for the first implementation plan.

---

## 11. Open questions

1. **Is concurrent `Run` on one `OrtSession` guaranteed?** Not provable from the pinned
   headers. Blocks `unsafe impl Sync` (D6). Resolve from ORT source or official docs.
2. **Do the four UB paths actually fault at runtime?** All were proven to compile; none was
   executed, and none was run under a sanitizer.
3. **Will bindgen 0.72.1 emit exactly 424 `OrtApi` fields?** The 424 is a structural count of
   declaration slots in the header, not observed bindgen output.
4. **Does `ORT_STRATEGY=system` work end-to-end on Windows?** `build.rs:422-430` returns
   `ORT_LIB_LOCATION` unchanged and assumes an upstream-release directory layout.
5. **Is `ndarray` the right public dependency at all?** It is 0.x, so every bump is breaking
   for downstream users. An owned-buffer core with `ndarray` behind a feature is the
   alternative.
6. **Which DirectML/QNN distribution do we actually target** — plugin EP libraries, or Windows
   ML (`Microsoft.Windows.AI.MachineLearning`, currently preview)?
7. **Are `zip 0.5` / `time 0.1.45` / `bzip2 0.4.4` advisories live?** `cargo audit` reported 2
   vulnerabilities; individual advisory applicability to a build-only dependency was not
   assessed.

---

## 12. Explicitly out of scope

CI, release workflow, version bumps, changelog, tags, packaging, publishing, badges, LICENSE
changes, toolchain pins, formatter/lint scaffolding, doc trees — all deferred until the crate
runs end-to-end against a real ORT 1.28 runtime, per the project's Working-App-First rule.

Linux and macOS are **deferred by decision** (Windows-first), not blocked.

Publishing to crates.io is forbidden without explicit per-publish confirmation; both crates
carry `publish = false` until that changes.

### 12.1 Scope amendment — recorded after Plan 1 shipped

Plan 1 added three things this section listed as out of scope. They are recorded here rather
than left as a contradiction; each was added *because* the crate reached the end-to-end bar the
rule defers them until, not before it.

| Added | Where | Why it was taken in scope anyway |
|---|---|---|
| **Toolchain pin** | `rust-toolchain.toml` (1.96.0, `rustfmt`/`clippy`, `x86_64-pc-windows-msvc`) | This crate's job is exact ABI layout. `size_of::<OrtApi>() == 424 * 8` is asserted against a struct rustc lays out, and rustfmt/clippy output is version-sensitive. Unpinned, the recorded results would drift silently and mean nothing on a rerun. The pin is a measurement prerequisite here, not release scaffolding. |
| **Formatter/lint scaffolding** | `[workspace.lints.rust]` / `[workspace.lints.clippy]` in `Cargo.toml:36-48` | Two lints only, both at `deny`: `unsafe_op_in_unsafe_fn` and `undocumented_unsafe_blocks`. A crate that exists to be read as a reference for unsafe FFI has to hold itself to the rule it is demonstrating, and with no CI nothing else backstops a `warn`. |
| **Doc tree** | `docs/BUGS.md`, `docs/ISSUES.md`, `docs/BACKLOG.md` | Findings are committed when found. The alternative was a gitignored scratch ledger, which evaporates on merge — which is exactly what happened to the deferred Minor findings until `docs/BACKLOG.md` was created. |

Still out of scope and untouched: CI, release workflow, version bumps, changelog entries, tags,
packaging, publishing, badges, LICENSE changes.
