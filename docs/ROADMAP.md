# Roadmap

<!-- rev:002 (RFC 3339) 2026-08-06T22:21:12Z -->

Where this project is, what it deliberately does not do, what is asserted rather
than proven, and what comes next.

**As of `b7fd7db`, which is nine work items past the `v0.1.0` tag (`5691668`).**
This document was first written at that tag and has been reconciled forward since;
where it says "shipped", read "landed on `main` and passes its gates" — never
"verified correct". Counts quoted from [`docs/BACKLOG.md`](BACKLOG.md),
[`docs/BUGS.md`](BUGS.md) and [`docs/ISSUES.md`](ISSUES.md) are the state at
`b7fd7db`; those three ledgers move independently of this file, and they are the
authority — not this summary.

**Two breaking changes have landed since the tag**, so the next release is
`0.2.0` rather than a patch: `Session::run` now reports `UnknownFeedName` instead
of `UnknownInputName` (`6365e76`), and `OrtTensor` and its `pub` surface were
removed (`6099096`). Both are recorded in [`CHANGELOG.md`](../CHANGELOG.md) under
*Unreleased*. No version has been bumped and no tag created — that is the owner's
call.

## How to read this document

Every gate result quoted below is **a fact about a machine check and nothing
more**. `cargo build`, `cargo test`, `cargo clippy`, `cargo fmt` and `cargo audit`
returning 0 means those five commands returned 0. It does not mean the crate is
correct, that a feature works, or that anything here is finished. Most of the
tests were written by the same agents that wrote the code, so they check the
implementation against its own author's assumptions.

**Only the project owner declares that something works.** Where this document
says "shipped", read "landed on `main` and passes its gates" — never "verified
correct".

---

## 1. Shipped

Three plans have been executed end to end, in sequence, each on the foundation
the previous one laid. The plans themselves are point-in-time records and are
kept unedited under [`docs/superpowers/plans/`](superpowers/plans); the approved
design they all serve is
[`docs/superpowers/specs/2026-08-05-onnxruntime-rs-modernization-design.md`](superpowers/specs/2026-08-05-onnxruntime-rs-modernization-design.md).

### Plan 1 — `onnxruntime-sys` retargeted from ORT 1.8.1 to 1.28.0

Plan: [`2026-08-05-onnxruntime-sys-1280-foundation.md`](superpowers/plans/2026-08-05-onnxruntime-sys-1280-foundation.md).
Span: `2429a47` … `0eb227e` (2026-08-05).

| What | Commit |
|---|---|
| Approved design committed | `7547dec` |
| Plan 1 committed | `64b5003` |
| ORT v1.28.0 vendored as a submodule (headers only) | `2429a47` |
| Workspace scoped to `-sys` for the retarget | `3dc8d2b` |
| Bindings regenerated against v1.28.0 with **newtype enums** | `50040e4` |
| Free functions blocklisted wholesale — no link-time dependency left | `0e83299` |
| Dynamic loader with a hard C API version floor | `be17202` |
| The loader reports the file the OS mapped, not the name requested | `7ab0ffc` |
| An explicit `ORT_DYLIB_PATH` is authoritative, never a fallback | `a87bad0` |
| Raw-FFI session smoke test against a real 1.28 runtime | `f245031`, `9ad8913` |
| Edition 2021 → 2024, workspace tables, toolchain pin, `Cargo.lock` tracked | `b3e1802`, `e13cafd` |

What changed structurally: `ORT_API_VERSION` 8 → 28, `OrtApi` 170 → **424**
fn-pointer members, and every generated C enum became a newtype with associated
constants — so a value a future runtime returns outside the known set is a
representable value rather than an invalid discriminant. The crate links nothing:
`OrtGetApiBase` is the only symbol resolved by name, at run time, through
`libloading`.

### Plan 2 — the safe `onnxruntime` layer, rebuilt

Plan: [`2026-08-05-onnxruntime-safe-layer-rebuild.md`](superpowers/plans/2026-08-05-onnxruntime-safe-layer-rebuild.md).
Span: `a8568c3` … `b88100d` (2026-08-05 → 2026-08-06).

| What | Commit |
|---|---|
| Plan 2 committed | `a8568c3` |
| Compiles against the 1.28 newtype bindings | `1180c78` |
| Borrows the `OrtApi` table instead of copying 1360 B behind a mutex per call | `848cc12` |
| **UB1** element-type `transmute` → a total `ElementType` with `Unknown` | `53b3a16` |
| **UB3** public `From<*const OrtStatus>` → a private RAII `Status` | `6093f48` |
| **UB2/UB4** `Value` owns its buffer; `try_view` gates on the runtime element type | `ee2e291` |
| Heterogeneous `run(&self)` by name; the remaining leaks closed | `83dcd55` |
| **UB4** closed a second time: `TensorElement` became an `unsafe trait` | `653500b` |
| Real encoder end to end — `i64` in, `f32` out | `cc5e748` |
| Rejoined the workspace; dependencies bumped; deny-level unsafe lints adopted | `fdb755f` |
| Last unrouted `OrtStatus` checked; rank-0 model I/O accepted | `ad1283e` |

The four UB paths named in the design's §1.3 were each **demonstrated real before
being fixed**, not merely reasoned about — UB2's escape built and ran, reading
freed memory; UB4 read 384 bytes out of a 192-byte buffer. Three of the four
closures are pinned by `trybuild` compile-fail fixtures under
`onnxruntime/tests/ui/`, because what was wrong was what the API *permitted*, and
no runtime assertion can prove a construction is no longer expressible.

On leaks: the plan named five sites (a–e); the Plan 2 close-out records **nine**
closed in total, with leak *a* measured rather than argued — 2000 failed
inferences move the Rust heap 0 bytes, and reinstating `into_raw` moves 44,000
(`.superpowers/sdd/progress.md`). The user-visible list is in
[`CHANGELOG.md`](../CHANGELOG.md) under *Fixed*.

This closes **Tier 1** of the design's §5.1 ladder: embeddings/encoders and
vision, with dynamic shapes and the f32/i64/i32/u8 element types.

### Plan 3 — Tier 2, LLM decoding

Plan: [`2026-08-06-onnxruntime-tier2-decoding.md`](superpowers/plans/2026-08-06-onnxruntime-tier2-decoding.md).
Span: `40e1146` … `5691668` (2026-08-06).

| Task | What | Commit |
|---|---|---|
| T2-00 | Four contract questions measured **against the shipped DLL**, not inferred from headers | `811071f`, `7805b96`, `5dbaac0` |
| T2-01 | `F16` / `Bf16` element types (`#[repr(transparent)]` over `u16`) | `f44308e` |
| T2-01b | `f32` conversion both ways, exhaustive round trip + differential oracle | `8c86870`, `36772e0` |
| T2-02 | `RunOptions`, `run_with_options`, cancellation from a second thread | `808999d` |
| T2-03 | `Value::from_vec` (move-in, no copy) and `try_view_mut` | `1617728` |
| T2-04 | `OutputSlots` per-slot ownership; run into caller-owned buffers | `74d8ad6` |
| T2-05/06 | `IoBinding` + `BoundOutputs`, including a genuine aliased in-place KV cache | `3b28c11`, `3027508` |
| T2-07 | KV-cache decode-loop invariants on a real 12-layer decoder | `5cb662c` |
| — | Machine-specific `target-dir` removed from the tracked cargo config | `fcfd840` |
| — | One output-buffer check, one counting allocator (dedupe) | `a6bd57a` |
| — | Ignored-test evidence disclosed; ISS-007 and BL-022 recorded | `d9a35a3` |
| — | `release: 0.1.0`, tagged `v0.1.0` | `5691668` |

Two things about Tier 2 are worth stating plainly here rather than leaving in the
plan. First, the **f16/bf16 conversions were checked against an independent
oracle** (`half` 2.7.1, a dev-dependency used as an oracle only), exhaustively
over all 65 536 patterns in the widening direction — that is a genuinely strong
instrument, and it is the exception rather than the rule in this repository.
Second, **the load-bearing evidence for the `IoBinding` aliasing closure and for
all four T2-00 contract answers sits behind `#[ignore]`**, so the five gates in
[`README.md`](../README.md) do not execute it. `cargo test --workspace --
--ignored` is required. At the tag its result also had to be read test by test,
because the ignored suite had a known-flaky member; that member
(`sequential_environment_creation`) was fixed in `4f9e480` and
[`docs/BUGS.md`](BUGS.md) **BUG-004** is resolved, so the suite's exit code is
now worth reading. The `#[ignore]`s themselves are unchanged and deliberate.

### After the `v0.1.0` tag — nine items, no fourth plan

Nine further work items landed on `main` after the tag. They are not a fourth
plan — they are the backlog and bug ledgers being worked down. The table also
lists this document, which landed among them:

| What | Commit |
|---|---|
| This roadmap | `c7f043b` |
| **BL-004** — the MSRV floor 1.85 exercised for the first time, and it holds | `e31230d` |
| **BL-017** — a missing `Content-Length` returns an error instead of panicking | `b991c20` |
| **BUG-004** — the flaky environment test asserts the lifecycle, not an allocator coincidence | `4f9e480`, `6e54cf1` |
| **BUG-003** — `assert_not_null_pointer` reported the inverse of what happened | `be5c681`, `e67313a` |
| **BL-013** — the unconstructible `NonMatchingDimensions` errors deleted | `2283dff`, `648dd15` |
| `CreateCpuMemoryInfo` reported `GetDimensions`'s message | `d6a0328` |
| **BL-020** — `SynchronizeBoundInputs` / `SynchronizeBoundOutputs` wrapped | `b5a5ec3` |
| **BL-018** — overridable initializers exposed, so optional inputs can be fed | `6365e76`, `fa1c43d` |
| **BL-014** — string tensors through `Value`; `OrtTensor` retired; **BL-023** filed | `6099096`, `b7fd7db` |

Two of those are breaking (`6365e76`, `6099096`), which is what makes the next
release `0.2.0`. Two add capability a caller could not otherwise reach
(overridable initializers, string tensors) and are covered in §3 below for what
they do **not** prove.

The default gate at `b7fd7db` reports **211 passed / 12 ignored**, exit 0 (was
205 / 12 before `6099096`). That is a fact about a machine check and nothing more.

### Ledger state at `b7fd7db`

| Ledger | State |
|---|---|
| [`docs/BACKLOG.md`](BACKLOG.md) | 23 entries: **7 OPEN** (BL-001, -002, -003, -015, -016, -022, -023), **8 ACCEPTED** (BL-006 … BL-012, BL-021), **8 closed** (BL-004, -005, -013, -014, -017, -018, -019, -020) |
| [`docs/BUGS.md`](BUGS.md) | **0 OPEN** — all four resolved (BUG-001, -002, -003, -004) |
| [`docs/ISSUES.md`](ISSUES.md) | 6 accepted limitations (ISS-002 … ISS-007); ISS-001 retired. ISS-005 narrowed twice by the work above |

---

## 2. Deferred by decision — not blocked

Each of these is a choice the owner made. None is an obstacle, and none should be
reported as one.

### Linux and macOS — Windows first

`x86_64-pc-windows-msvc` is the only supported target; every other target hits a
`compile_error!`. Nothing in the design is Windows-specific *except* the
resolved-path lookup (`GetModuleFileNameW`); the POSIX equivalent (`dladdr`)
belongs with that platform work, along with `PathSource::Requested` becoming the
normal case rather than an unexercised branch
([`docs/BACKLOG.md`](BACKLOG.md) **BL-002**). Upstream ships `linux-x64`,
`linux-aarch64`, `linux-x64-gpu_cuda12`, `linux-x64-gpu_cuda13` and `osx-arm64`
prebuilts for 1.28.0, so the artifacts exist whenever the decision changes.

### The `model-fetching` feature

Off by default and left untouched. Every ONNX Model Zoo URL probed for this crate
returns **404** — the zoo reorganised and the hard-coded table did not follow
([`docs/BACKLOG.md`](BACKLOG.md) **BL-016**). Its integration tests are behind
`required-features`, so they never run in the default gates and could not pass if
they did.

A related defect lived inside the same feature: a response without
`Content-Length` panicked a function whose signature is `Result<PathBuf>`. That
one was **fixed** rather than deferred with the rest (`b991c20`, **BL-017**) —
it now returns `OrtDownloadError::ContentLengthError` — because a library that
kills the calling process is a different problem from a library that cannot reach
its data. Its four unit tests are behind the same feature flag, so they do not run
in the default gate either. The URL table itself stays deferred, because the right
fix is probably to delete it rather than to re-derive it.

### Device memory and `BindOutputToDevice`

`IoBinding` wraps **all twelve** `OrtIoBinding` members since `b5a5ec3` closed
BL-020 (it wrapped ten at the `v0.1.0` tag). `BindOutputToDevice`
is bound in `-sys` (`bindings.rs:2523`) and reachable from the safe layer, but
device memory is not usable end to end, because
`SessionBuilder::with_allocator` and `with_memory_type` are **silent no-ops**:
the fields are declared at `session.rs:68-69`, initialised at `:118-119`,
assigned at `:176` and `:184`, and never read anywhere. That was recorded as
Plan 3 decision **D4** — *file, don't fix* — because it belongs with the first
execution provider that needs it, not with a CPU-only Tier 2.

### Everything in the design's §12

CI, release workflows, version bumps, changelog automation, tags, packaging,
publishing, badges, LICENSE changes. Both crates carry `publish = false`, and
publishing to any registry requires explicit per-publish confirmation. Three
items originally in §12 were taken in scope anyway once the crate reached the
end-to-end bar; the amendment recording why is §12.1 of the design.

---

## 3. Unproven — stated as such

These are the places where the project asserts something it has not demonstrated.
They are not bugs and not open items; they are the honest boundary of what has
been shown.

**The decode fixtures have no numeric oracle.** No `test_data_set_*` exists
adjacent to any decoder fixture in-tree, so `tests/decode.rs` asserts *loop
invariants* — `present_N.shape[3] == past_N.shape[3] + new_tokens` across all 12
layers, that the loop accepts its own output as the next step's input, that an
empty past is accepted at step 0, and that step 8 fails with the fixture's
measured `Gather_31` error. **No decoder output value is compared against
anything.** A decode loop that produced numerically wrong logits with correct
shapes would pass this suite.

**`unsafe impl Send for Session` is asserted, not proven** (`session.rs:419`).
The argument at the declaration is that nothing in `onnxruntime_c_api.h`
forbids moving a session between threads; that is not the same as the header
sanctioning it. `Sync` was deliberately withheld for the mirror-image reason —
the header's "multiple threads might be used to run the model" (`:1408`) is about
ORT's own intra-op pool, not about two callers. Adding an auto trait later is
backwards compatible; removing one is not. The one place a thread-safety claim
*is* cited rather than inferred is `TerminateHandle`, because `header:1854`
explicitly sanctions calling terminate from another thread.

**Leaks b, c and e are structural only.** The fix is an RAII guard that calls
`AllocatorFree`; the proof is that the guard exists on every path. The ORT
allocator does not route through the Rust allocator, so the counting-allocator
instrument that measured leak *a* cannot see these, and there is no Miri across
this FFI boundary. What is shown is that the calls happen — not that nothing
leaks.

**Rank-0 support rests on one model.** One model, one op, one element type
(`ad1283e`). Scalars previously failed the whole session at
`with_model_from_file`; they now do not, on that one fixture.

**The Tier 1 encoder test has no golden file.** `bert_toy_optimized.onnx` ships
no upstream expected output, so what is asserted there is declared shapes, that
inference runs, and that outputs are finite and correctly shaped. The numeric
oracle comes from a *different* model (`test_voice_commands/`, compared value by
value against a `TensorProto` ONNX Runtime itself wrote, with a negative control).
Two tests, two jobs — a single test does not do both.

**`Value::try_view_mut` / `run_into` in-place feedback is EP-dependent** and was
measured on the CPU execution provider only. So was the `IoBinding` aliasing
result: it requires a `past_present_share_buffer` graph declaring input and
output at the same shape, and the C API nowhere sanctions the aliasing — ORT
1.28.0 *does* it, which is a measurement, not a guarantee
([`docs/ISSUES.md`](ISSUES.md) **ISS-006**).

**The `BindInput`/`BindOutput` failure workaround has never been observed
firing.** It is reasoned from upstream `IOBinding.cc`, not measured, because no
CPU-only configuration can produce the device-copy failure that triggers it
([`docs/BACKLOG.md`](BACKLOG.md) **BL-021**).

**`synchronize_inputs` / `synchronize_outputs` are wired, not demonstrated.**
They wrap `SynchronizeBoundInputs` / `SynchronizeBoundOutputs` (`b5a5ec3`), and
on the CPU execution provider — **the only one this crate can reach** — both are
no-ops: `SyncProviders` collects only providers `!= kCpuExecutionProvider`
(`IOBinding.cc:55`), so on a CPU-only graph the provider set is empty, the
`Sync()` loop never runs, and `Status::OK()` comes back having called nothing.
What
`the_synchronisation_barriers_are_wired_up_and_change_nothing_on_cpu` shows is
that the vtable slot is reachable, the binding pointer is accepted, the status is
routed rather than dropped, and the numbers around a run are bit-identical with
and without the calls. It shows **nothing whatsoever about synchronisation**.
Off-CPU behaviour is unverified by this crate, and `Ok(())` from either method is
not evidence that a device was synchronised. Both method docs say so at the
declaration.

**No string tensor has ever been run through a model.** `Value::from_strings` and
`Value::try_strings` (`6099096`) are covered by unit tests in `value.rs` only —
a round trip carrying non-ASCII, empty and multi-byte elements, the offset
arithmetic `GetStringTensorContent` requires, rank-0 and multidimensional shapes,
the interior-NUL refusal, and that `try_view::<T>()` still refuses
`ElementType::String` for every `T`. Three mutations were confirmed to turn that
suite red. What none of it does is feed a string tensor to `Session::run`: no
integration test under `onnxruntime/tests/` references either method, and no
fixture in-tree takes a string input. So what is shown is that the crate can
build and read the runtime's string representation correctly — not that a model
consuming one works end to end.

---

## 4. Next

Grouped by whether the item **adds a capability a caller cannot otherwise reach**
or is **hygiene**. All are in [`docs/BACKLOG.md`](BACKLOG.md); this section
orders them, it does not restate them.

### Adds capability

| Item | What a caller cannot do today |
|---|---|
| **BL-022** — owned values out of `BoundOutputs` | Move an `IoBinding` output forward into the next decode step without copying — which plain `Session::run` already allows. **Do not take the obvious fix.** `into_values()` is sound for runtime-allocated outputs and a use-after-free for outputs bound into a caller-supplied buffer, and the type does not currently distinguish them. BL-022 carries the full reasoning; read it before touching this. |

That table had four rows at the `v0.1.0` tag. Three have closed:

* **BL-018** — overridable initializers, `6365e76`. `Session::overridable_initializers`
  lists them and `Session::run` accepts a name from either feedable list. Breaking:
  `UnknownFeedName` replaced `UnknownInputName` on the `run` path.
* **BL-014** — string tensors through `Value`, `6099096`. `Value::from_strings` /
  `Value::try_strings`; `OrtTensor` deleted with it. Breaking. See §3 for the
  bound on what that coverage proves.
* **BL-020** — the two synchronisation barriers, `b5a5ec3`. Wrapped, and still a
  no-op on the only EP this crate can reach — the deferral's own objection was
  carried into the method documentation rather than answered. See §3 and §5.

Beyond the backlog, the design's **Tier 3** is still open: `RunAsync`,
`CreateLoraAdapter`, and the ten model-metadata functions. Cancellation, the
fourth Tier 3 item, landed early in Plan 3 (`808999d`).

### Hygiene

| Item | Cost |
|---|---|
| **BL-023** — `TypeToTensorElementDataType` outlived its only consumer | `OrtTensor` was the one thing that used it, and BL-014 deleted that. It is `pub` and carries no `#[allow(dead_code)]`, so nothing warns. Deleting it is a second public-API break and wants its own decision. |
| **BL-015** — the `ndarray` 0.17 versioning story | Decide before any release: bump to signal the break, or document the required `ndarray` version. Note the release in question is now `0.2.0`, which the two breaking changes above already force. |
| **BL-003** — `eprintln!` from library code | Needs a logging-facade decision, which is why it was deferred rather than patched. |
| **BL-001** — the loader keeps the *last* error, not the most specific | Unreachable today; becomes reachable the moment §4.2's additional resolution sources land. |
| **BL-002** — `PathSource::Requested` has no test seam | Belongs with the POSIX work (§2), where it becomes the normal case. |

Four hygiene rows closed after the tag: **BUG-003** (`be5c681` — and the variant
`PointerShouldBeNull` went with the fix, having no producer left), **BUG-004**
(`4f9e480` — 13 failures in 50 runs before, 200/200 after), **BL-013**
(`2283dff` — deleted, not given a producer), and **BL-004** (`e31230d` — the 1.85
floor compiled the full dependency graph clean). A fifth defect found in the same
sweep and not on this list, `CreateCpuMemoryInfo` carrying `GetDimensions`'s
message, was fixed in `d6a0328`.

---

## 5. Plan 4 — execution providers (scope, not a plan)

**This is the last unmet requirement from the original brief, and it cannot be
turned into a plan yet.** A decision is missing, and it is the owner's to make.

### The gap

The design's §2 names **four** execution providers, all four selected,
Windows-first: **CPU, DirectML, CUDA, QNN/NPU**. Only **CPU** is served — and
only implicitly, as ORT's default. The safe crate has no execution-provider API
of any kind: a search of `onnxruntime/src/` for `ExecutionProvider`, `EpDevice`,
`CUDA`, `DirectML` or `QNN` returns only prose in doc comments about the CPU EP.

### Distribution reality, re-verified

The facts below were first measured on 2026-08-05 and **re-measured on
2026-08-06T20:35:41Z** for this document (`.scripts/02-F_verify_ort_distribution.ps1`;
GitHub releases API + NuGet v3 flat-container index). They still hold, unchanged.

**GitHub — `microsoft/onnxruntime` release `v1.28.0`** (published 2026-07-25;
also the repository's `latest` release as of the re-check). Ten assets:

| Windows | Other |
|---|---|
| `onnxruntime-win-x64-1.28.0.zip` | `onnxruntime-linux-x64-1.28.0.tgz` |
| `onnxruntime-win-arm64-1.28.0.zip` | `onnxruntime-linux-aarch64-1.28.0.tgz` |
| `onnxruntime-win-arm64x-1.28.0.zip` | `onnxruntime-linux-x64-gpu_cuda12-1.28.0.tgz` |
| `onnxruntime-win-x64-gpu_cuda12-1.28.0.zip` | `onnxruntime-linux-x64-gpu_cuda13-1.28.0.tgz` |
| `onnxruntime-win-x64-gpu_cuda13-1.28.0.zip` | `onnxruntime-osx-arm64-1.28.0.tgz` |

**No DirectML asset. No QNN asset.** (Also no `win-x86` — noted in the design's
§1.6 and unchanged.)

**NuGet — newest published version per package**, as of 2026-08-06T20:35:41Z:

| Package | Newest | Versions |
|---|---|---|
| `Microsoft.ML.OnnxRuntime` | **1.28.0** | 70 |
| `Microsoft.ML.OnnxRuntime.Gpu` | **1.28.0** | 72 |
| `Microsoft.ML.OnnxRuntime.Gpu.Windows` | **1.28.0** | 34 |
| `Microsoft.ML.OnnxRuntime.DirectML` | **1.24.4** | 45 |
| `Microsoft.ML.OnnxRuntime.QNN` | **1.24.4** | 22 |
| `Microsoft.Windows.AI.MachineLearning` | **2.4.66-preview** | 15 |

`.DirectML`'s published tail is `1.21.1, 1.22.0, 1.22.1, 1.23.0, 1.24.1, 1.24.2,
1.24.3, 1.24.4`; `.QNN`'s is `1.23.0, 1.23.1, 1.23.2, 1.24.0, 1.24.1, 1.24.2,
1.24.3, 1.24.4`. Both stop four minor versions behind the runtime this crate
binds. `Microsoft.Windows.AI.MachineLearning` — Windows ML, the apparent new
vehicle — has **never published a non-preview 2.x**: its tail is `2.1.6, 2.1.70,
2.1.71, 2.1.74, 2.1.75-experimental, 2.2.12, 2.3.10-preview, 2.4.66-preview`.

**Package availability moves. Re-measure before acting on this table.**

### What is already in place

The `-sys` layer is not the obstacle. Every plugin-EP member ORT 1.23+ introduced
is bound, in `onnxruntime-sys/src/generated/windows/x86_64/bindings.rs`:

| Member | Line |
|---|---|
| `RegisterExecutionProviderLibrary` | 3662 |
| `UnregisterExecutionProviderLibrary` | 3670 |
| `GetEpDevices` | 3677 |
| `SessionOptionsAppendExecutionProvider_V2` | 3685 |
| `SessionOptionsSetEpSelectionPolicy` | 3697 |
| `SessionOptionsSetEpSelectionPolicyDelegate` | 3704 |
| `GetEpApi` → `*const OrtEpApi` | 3750 (struct at 6662) |
| `SessionOptionsAppendExecutionProvider` (string-named; the QNN door) | 3084 |
| `SessionOptionsAppendExecutionProvider_CUDA` / `_CUDA_V2` | 2624 / 2997 |
| `CreateCUDAProviderOptions` | 3004 |
| `BindOutputToDevice` | 2523 |
| `SynchronizeBoundInputs` / `SynchronizeBoundOutputs` | 2991 / 2994 |
| `OrtEpDevice`, `OrtExecutionProviderDevicePolicy` (7 policies) | 725, 927-946 |

One structural constraint to carry into any Plan 4 brief: **the DirectML
appender is not bound and cannot simply be added.** `OrtSessionOptionsAppendExecutionProvider_DML`
lives in `dml_provider_factory.h`, and `onnxruntime-sys/wrapper.h` — the single
translation unit bindgen parses — includes only `onnxruntime_c_api.h`. It is also
a **free function**, and `build.rs:87` blocklists free functions wholesale
(`.blocklist_function(".*")`) precisely so that no linkable extern survives;
`tests/bindings_shape.rs::bindings_declare_no_linkable_functions_or_statics`
fails the build if one reappears. Reaching DirectML through that door would
reintroduce the link-vs-load split this whole design exists to remove. The
vtable-based `SessionOptionsAppendExecutionProvider_V2` and the plugin
registration API do not have that problem.

### Prerequisites, independent of which vehicle is chosen

1. **`SessionBuilder::with_allocator` / `with_memory_type` must stop being silent
   no-ops** (§2 above; Plan 3 decision **D4**; [`docs/BACKLOG.md`](BACKLOG.md)
   BL-006 area). A caller cannot place a tensor on a device through an API that
   accepts the request and discards it.
2. **`SynchronizeBoundInputs` / `SynchronizeBoundOutputs` — wrapped, and that is
   the smaller half.** ([`docs/BACKLOG.md`](BACKLOG.md) **BL-020**, closed in
   `b5a5ec3`.) ORT documents them as necessary "for some providers, such as cuda,
   in case the system that allocated bound memory operated on a different
   stream". The safe API now exists — `IoBinding::synchronize_inputs` /
   `synchronize_outputs`, each routing its status into a dedicated error — so
   this prerequisite no longer blocks a Plan 4 brief.

   What has **not** happened, and cannot happen on CPU, is any demonstration that
   the barriers do the thing their names describe: on CPU both are no-ops, so the
   question "did the barrier do anything?" is still unanswerable here (§3). The
   first non-CPU EP is where that gets answered, and it should be answered
   deliberately rather than assumed from the fact that the calls return `Ok`.

### The decision that must be made first

**Which vehicle do DirectML and QNN come from?** Three options, with their
consequences. **This document deliberately does not pick one** — the choice turns
on requirements this roadmap does not have (which NPUs must be served, whether a
preview dependency is acceptable, and whether ORT 1.28-only features are load-
bearing for the first consumer).

#### Option A — pin the whole crate back to 1.24.4, so all four EPs coexist

*Consequence:* one runtime version serves CPU, CUDA, DirectML and QNN from
packages that all exist today, and EP selection can use the classic per-EP
appenders. The cost is that **the entire retarget's version premise moves**:
regenerated bindings, a different `ORT_API_VERSION` floor, a re-derived
`size_of::<OrtApi>()` assertion, a new runtime pin and SHA in
`scripts/fetch-ort-runtime.ps1`, and a re-run of every ABI-shape test. It also
gives up whatever 1.25–1.28 added, permanently or until DirectML/QNN catch up —
and there is no published signal that they will. Note that 1.24.4 is a **NuGet**
artifact: the GitHub release assets for the 1.24.x line would need checking
separately, since this crate loads a DLL, not a NuGet package.

#### Option B — stay on 1.28 for CPU/CUDA, reach DirectML and QNN through the plugin-EP API

*Consequence:* no version regression, and the design's §4.4 already anticipates
exactly this — EPs as **runtime registration**, not cargo features. The `-sys`
surface is complete (table above), so the work is safe-layer wrappers around
`RegisterExecutionProviderLibrary` / `GetEpDevices` /
`SessionOptionsAppendExecutionProvider_V2` / `SessionOptionsSetEpSelectionPolicy`,
plus the two prerequisites. The cost is that **the crate does not supply the EP
libraries** and must not pretend to: the user brings a DirectML or QNN plugin
library from somewhere, and "somewhere" is unresolved — a 1.24.4 NuGet payload
may or may not register cleanly against a 1.28 runtime, and that is a question to
**measure**, not to assume in either direction. This option's risk is
concentrated in one unmeasured compatibility claim.

#### Option C — wait for Windows ML to leave preview

*Consequence:* `Microsoft.Windows.AI.MachineLearning` appears to be where
Microsoft is moving DirectML and NPU execution, and it would likely make the
plugin registration story a supported path rather than an inferred one. The cost
is a dependency on someone else's release schedule, with **no non-preview 2.x
ever published** as of the re-check above. Choosing this means DirectML and QNN
stay unserved for an indefinite period — which is a legitimate choice, but it
should be recorded as a deferral with a re-check date, not left implicit.

### What Plan 4 would cover, once the decision exists

Not a plan — the shape a plan would take, so the decision can be judged against
it:

- CPU stays the default and stays exercised; nothing in EP work may regress it.
- A safe EP-registration API on `SessionBuilder`, modelled on the design's §4.4
  (runtime registration, not per-EP cargo features).
- Device enumeration through `GetEpDevices` / `OrtEpDevice`, and the seven-value
  `OrtExecutionProviderDevicePolicy` selection policy.
- The two prerequisites above, landed first.
- Honest failure modes: an EP library that is absent, that fails to register, or
  that registers and then refuses a graph must each be a distinguishable
  `Result`, never a silent fall-back to CPU. Silently substituting a different
  execution path is the same class of defect as the 1.8-linked / 1.17-loaded
  substitution that this project exists to have fixed.
- Every EP claim measured on real hardware, or recorded as unmeasured. A test
  that passes because the EP silently fell back to CPU is worse than no test.

---

## Further reading

- [`README.md`](../README.md) — setup, configuration, and the five gates (plus the required sixth)
- [`CHANGELOG.md`](../CHANGELOG.md) — the user-visible record of what changed
- [`docs/BUGS.md`](BUGS.md) — defects, kept after they are fixed
- [`docs/ISSUES.md`](ISSUES.md) — limitations accepted on purpose
- [`docs/BACKLOG.md`](BACKLOG.md) — deferred work and accepted trade-offs
- [`docs/superpowers/specs/`](superpowers/specs) — the approved design
- [`docs/superpowers/plans/`](superpowers/plans) — Plans 1, 2 and 3 as executed
