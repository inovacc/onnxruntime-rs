# Tier 2: LLM Decoding (Plan 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the LLM-decoding workload — f16/bf16 tensors, cancellable runs, reusable buffers, and `IoBinding` — on top of the completed Tier 1 safe layer.

**Architecture:** Tier 1's `Value`/`try_view`/`run` already executes a KV-cache loop end to end. Tier 2 removes the two things that block real use: no half-precision element types (which locks out 78 in-tree candidate tensors including every GQA fixture), and no way to reuse a buffer or cancel a run. `IoBinding` is added last, because plain `Run` already accepts pre-allocated outputs — `IoBinding`'s distinct value is device memory and cross-run persistence, not buffer reuse.

**Tech Stack:** Rust 1.96.0 edition 2024, `x86_64-pc-windows-msvc`, ONNX Runtime 1.28.0.

## Global Constraints

- Windows x86_64 only. Linux/macOS deferred by decision.
- `onnxruntime-sys` is complete. **Do not modify it.** All 12 IoBinding members are already bound (`bindings.rs:2493-2554`, `2991-2995`), as are all four `RunOptions` members (1903/1948/1951/2278). Tier 2 adds no bindings.
- **`TensorElement` is an `unsafe trait`.** Its contract: a contiguous buffer of `Self` must be exactly the byte representation the runtime uses for `ELEMENT_TYPE` — same size, same alignment, and **every** bit pattern the runtime can produce valid for `Self`. A wrong impl is UB, not a bug.
- Every `unsafe` block needs a `// SAFETY:` naming a real invariant. `unsafe_op_in_unsafe_fn` and `undocumented_unsafe_blocks` are **deny**.
- `Session` stays `Send` and **not** `Sync`. A sequential decode loop needs only repeated shared borrows; `run` already takes `&self`.
- **There is no numeric oracle for any decoder fixture in-tree** (0 `test_data_set_*` adjacent to any candidate). Tier 2 asserts loop invariants, never output values.
- Every shell command goes to `.scripts/{NN}-D_{verb}_{target}.ps1`. Batch letter **D**.
- Commit messages via single-quoted PowerShell here-string. No AI attribution. Do not push without explicit authorisation.

## Decisions already made

| # | Decision | Reason |
|---|---|---|
| D1 | **Local `#[repr(transparent)] struct F16(u16)` / `Bf16(u16)`**, not the `half` crate | Both are sound. `half` 2.7's unconditional `#[derive(FromBytes)]` is a compiler-checked proof — but only at `>= 2.7`; a loose `half = "2"` silently degrades it, and 2.4.1 gates the derive behind a feature. A newtype adds zero transitive dependencies and keeps another crate's repr out of this crate's soundness argument. A `half` interop feature is purely additive later. |
| D2 | `IoBinding` comes **last**, after buffer reuse via plain `Run` | Plain `Run` already accepts pre-allocated outputs (`onnxruntime_c_api.h:1418-1420`). Building `IoBinding` first would attribute a win to it that it does not provide. |
| D3 | Introduce a separate `BoundOutputs`, do not reuse `Outputs` | `Outputs` documents model order (`outputs.rs:22-24`); `GetBoundOutputValues` returns **bind** order (`header:2970`) and `GetBoundOutputNames` returns non-NUL-terminated strings plus a lengths array. Reusing `Outputs` would silently falsify its own invariant. |
| D4 | Leave `SessionBuilder::with_allocator` / `with_memory_type` alone | They are pre-existing silent no-ops (fields written at `session.rs:116-117/174/182`, never read). Real, but they belong with `BindOutputToDevice`, not here. File, don't fix. |

---

## Task T2-00: Measure the contracts before designing around them

Four contract questions are unresolved, and three of them gate later tasks. Answer them empirically **against the shipped DLL**, not from the vendored headers — the crate links `third_party/runtime/onnxruntime-win-x64-1.28.0`, which was never diffed against `third_party/onnxruntime` at `da9b5e3`.

**Files:** Create `onnxruntime/tests/contract_probes.rs` (may be `#[ignore]`d after it has served its purpose — say which you chose)

**ANSWERED — all four MEASURED against the shipped DLL** (commits `811071f`, `7805b96`; probes in `onnxruntime/tests/contract_probes.rs`, all `#[ignore]`d).

> **All four answers below are carried by `#[ignore]`d tests, and the default gate does not run them.**
>
> Every probe in `onnxruntime/tests/contract_probes.rs` is `#[ignore]`d, so `cargo test --workspace` — gate 2 of the five in `README.md` — executes **none** of them. A green five-gate run is not evidence for any of Q1–Q4. The command that is:
>
> ```powershell
> cargo test --workspace -- --ignored
> ```
>
> Specifically, what rests on an `#[ignore]`d test rather than on the default suite:
>
> | Claim | Carried by |
> |---|---|
> | Q1 — exact-shape output reuse holds and is strictly exact (two rejection sites) | `contract_probes.rs`, `#[ignore]`d |
> | Q2 — a failing `Run` leaves the caller's `OrtValue` alone, zero `Free` calls | `contract_probes.rs`, `#[ignore]`d — **T2-04's whole design rests on this** |
> | Q3 — aliasing works; genuine in-place KV cache on a share-buffer graph | `contract_probes.rs` (probe) and `tests/io_binding.rs::an_in_place_kv_cache_through_one_binding` (the shipped-API form, and the sole evidence for `ISS-006`'s aliasing closure), both `#[ignore]`d |
> | Q4 — the fixture's ceiling is 8 decode steps | `contract_probes.rs`, `#[ignore]`d; the *shipped* form of this one, `tests/decode.rs::eight_steps_is_this_fixtures_ceiling`, is **not** ignored and does run in the default gate |
>
> The `#[ignore]`s are correct — these probes need the `third_party/onnxruntime` submodule, and `tests/data/README.md` establishes that the default `cargo test` must never need it. Six later tasks were nonetheless *designed around* these four answers, so the answers are load-bearing while sitting outside the gate that gets run. Hence the extra required step in `README.md`'s gates section.
>
> **Compounding factor:** `docs/BUGS.md` **BUG-004** records the ignored suite itself as flaky (`sequential_environment_creation` asserts an allocator coincidence), and says in as many words that the ignored suite "cannot be trusted as a gate signal until this is fixed". The suite carrying this evidence is the suite with the known-flaky member, so a red `-- --ignored` run has to be read test by test rather than by exit code.

- [x] **Q1 — exact-shape output reuse holds, and is strictly exact.** A correctly-shaped slot is written into in place, sentinels gone. Every other shape is rejected and never silently resized — including a same-element-count `[2,13]`. **Correction to this plan: there are TWO rejection sites, not one.** Static dims fail *pre-execution*; only dynamic dims reach the `execution_frame.cc:191-209` message originally cited here.
- [x] **Q2 — a failing `Run` leaves the caller's `OrtValue` completely alone.** Measured across three failure classes: the slot is unchanged and there are **zero** `Free` calls through a caller-supplied `OrtAllocator`, with a control proving that counter does fire. **T2-04 is unblocked and keeps its planned shape** — the double free it fixes is the crate's, not ORT's. *Not covered:* OOM, EP failure, and termination — re-measure the terminate path in T2-02.
- [x] **Q3 — aliasing WORKS; it is not unproven.** On `dmmha_self_attn.onnx` (`past_present_share_buffer=1`), one buffer serves as a genuine in-place KV cache through both plain `Run` and `IoBinding`: sentinels 256→192→128→64, exactly one position row written per step, no copy. Bounded — CPU EP only, requires a share-buffer graph, undocumented upstream.
- [x] **Q4 — the ceiling is 8 steps.** Step 8 fails in `Gather_31`: `idx=8 must be within the inclusive range [-8,7]`. Measured with a 4096 loop bound, and confirmed independently by parsing the model: `Gather_31` indexes initializer `wpe.weight_resize FLOAT [8,4]`. **This plan previously called that explanation "fabricated and refuted" on a verifier's say-so. That was wrong** — the original claim was substantially correct, and only the *stopping condition* (a hardcoded `1..=7`) had been misattributed. What the 8-row table means semantically remains unasserted.

**Acceptance:** each answer is a recorded observation with its command and output, labelled measured-from-DLL or inferred-from-source. An unanswerable question recorded as unanswered is a valid result.

---

## Task T2-01: f16 and bf16 element types

**Files:** Modify `onnxruntime/src/lib.rs`; modify `onnxruntime/src/value.rs:300-312`; modify `onnxruntime/src/tensor/ort_tensor.rs:65-77,192`; create `onnxruntime/tests/ui/f16_niche_wrapper.rs`

This is the **UB surface** of Tier 2. Treat it at the highest review tier.

- [ ] **Step 1: Write the failing tests first**

```rust
#[test]
fn f16_is_two_bytes_with_alignment_two() {
    assert_eq!(core::mem::size_of::<F16>(), 2);
    assert_eq!(core::mem::align_of::<F16>(), 2);
}

/// The unsafe TensorElement contract requires EVERY bit pattern the runtime can
/// produce to be valid for the Rust type. ORT's Float16Impl is a bare `uint16_t`
/// with a total, validation-free `FromBits` (onnxruntime_float16.h:83, :372;
/// onnxruntime_cxx_api.h:307), so all 65 536 patterns are producible.
#[test]
fn every_bit_pattern_round_trips() {
    for bits in 0u16..=u16::MAX {
        assert_eq!(F16::from_bits(bits).to_bits(), bits);
    }
}
```

Plus a round trip through the real API: `from_array` → `try_view` → `to_bits`, including all-ones and signalling-NaN patterns.

- [ ] **Step 2: Run them, record RED.**

- [ ] **Step 3: Implement**

```rust
/// IEEE 754 binary16 storage, byte-identical to ONNX Runtime's `Float16_t`.
///
/// This is deliberately a local newtype rather than `half::f16`. Both are sound,
/// but `half`'s compiler-checked every-bit-pattern proof (its unconditional
/// `#[derive(FromBytes)]`) holds only at >= 2.7 — at 2.4.1 the derive sits behind
/// a feature, so a loose `half = "2"` would silently weaken this crate's soundness
/// argument to "from_bits is safe". A newtype adds no transitive dependency and
/// keeps another crate's repr out of our unsafe reasoning.
///
/// No arithmetic is provided: ONNX Runtime does the maths. This is storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    pub const fn from_bits(bits: u16) -> Self { Self(bits) }
    pub const fn to_bits(self) -> u16 { self.0 }
}
```

`Bf16` identically. Then, **hand-written** (the `impl_tensor_element!` macro's SAFETY comment discharges its obligation on "is a Rust primitive", which these are not):

```rust
// SAFETY: F16 is #[repr(transparent)] over u16, so it has size 2 and alignment 2,
// matching ORT's Float16_t — which is a struct holding exactly one `uint16_t val`
// (onnxruntime_float16.h:83) with a total, validation-free FromBits
// (onnxruntime_cxx_api.h:307) and a static_assert on its size (:407).
// Every one of the 65 536 bit patterns is therefore both producible by the runtime
// and a valid F16, because F16 imposes no niche and no invariant beyond u16's.
unsafe impl TensorElement for F16 {
    const ELEMENT_TYPE: ElementType = ElementType::Float16;
}
```

- [ ] **Step 4: Widen both capability gates**

A sound `unsafe impl` is **not sufficient**. `Value::from_array` has an independent ten-arm match (`value.rs:300-312`, `other => Err(UnsupportedElementType)` at `:311`), mirrored at `ort_tensor.rs:65-77` and `:192`. Both must admit the new types, and the now-false prose at `lib.rs:587-591` must be corrected.

**No test currently pins the rejection** (0 `UnsupportedElementType` hits under `onnxruntime/tests`). Add one for a type that is still genuinely unsupported, so the gate is proven to still reject.

- [ ] **Step 5: Compile-fail fixture** — a niche-carrying wrapper (e.g. `#[repr(transparent)] struct Bad(NonZeroU16)`) must not be usable where a valid all-patterns type is required. Falsify: confirm it fails for the right reason, not an incidental one.

- [ ] **Step 6: GREEN, commit.**

---

## Task T2-02: `RunOptions` and cancellation

**Files:** Create `onnxruntime/src/run_options.rs`; modify `onnxruntime/src/session.rs:615`

Purely additive. The crate's only current use of `RunOptions` is a null literal at `session.rs:615`.

- [ ] RAII create/release, `set_tag`, `terminate`, `unset_terminate`.
- [ ] `Session::run_with_options(&self, inputs, &RunOptions) -> Result<Outputs>`.
- [ ] **Interior mutability is required and is not optional:** `Run` takes the options as `const*` (`header:1424`) while `SetTerminate` takes `_Inout_*` (`:1860`).
- [ ] **`header:1854` explicitly sanctions calling terminate "from another thread"** — this is the citation `Session`'s `Sync` lacks, and it is what makes a `TerminateHandle` defensible where `unsafe impl Sync for Session` is not. Do not extend it into a claim about `Session`.
- [ ] **Falsify:** a run terminated from a second thread returns `Err`; the *same* `RunOptions` after `unset_terminate` then runs to completion (`header:1864` documents exactly this reuse).

---

## Task T2-03: `Value::from_vec` and `try_view_mut`

**Files:** Modify `onnxruntime/src/value.rs`

- [ ] `Value::from_vec<T: TensorElement>(Vec<T>, shape) -> Result<Value>` — move-in, no copy. Today every `Value` copies out of an `ArrayView`.
- [ ] `try_view_mut(&mut self) -> Result<ArrayViewMut<'_, T, IxDyn>>` reusing the five existing checks (`value.rs:463-568`) — element type, string rejection, negative dims, `isize::MAX`, alignment. `&mut self` gives exclusive access for free.
- [ ] **Do not add a lifetime parameter to `Value`.** It would break `outputs.rs:53`, `session.rs:577/578` and ~15 test call sites — a change, not an addition.
- [ ] **Falsify:** mutate through `try_view_mut`, re-run, observe changed output. Document that in-place feedback is EP-dependent: same-device `BindInput` short-circuits to a refcount bump (`utils.cc:212-217`) while cross-device copies (`:219-233`).

---

## Task T2-04: `OutputSlots` ownership rework

**Files:** Modify `onnxruntime/src/session.rs:749-795`

**Gated on T2-00 Q2.** If ORT replaces or releases a caller's non-null slot on failure, pre-allocated outputs through plain `Run` are not viable and this task changes shape — read the T2-00 result first.

- [ ] `OutputSlots` currently hardcodes null slots (`:753`) and its `Drop` releases **every** non-null slot (`:783`). Hand it a caller-owned output and that is a double free.
- [ ] Introduce a borrowed/caller-owned slot mode so `Drop` releases only what it owns.
- [ ] **Falsify:** a test that pre-allocates an output and drops both — under the old code this double-frees. Prove the new code does not, and prove the test detects the old behaviour.

---

## Task T2-05: `IoBinding<'s>`

**Files:** Create `onnxruntime/src/io_binding.rs`

- [ ] `IoBinding<'s>` borrowed from `&'s Session`. `IOBinding` holds a raw `const SessionState&` with no refcount (`IOBinding.h:101`), so it **must not outlive its session** — enforce with the lifetime.
- [ ] **`bind_input` must retain the `Value`.** `BindInput` same-device short-circuits to `target_mlvalue = source_mlvalue` (`utils.cc:212-217`) — a refcount bump on the `OrtValue`, *not* on the Rust `Box<Vec<T>>` behind it, because `ReleaseValue` never frees `p_data` (`header:1894`). A `bind_input(&mut self, name, &Value)` that does not keep the `Value` alive is **unsound**.
- [ ] `&mut self` on the run method: `RunWithBinding` writes into the binding's `outputs_` through a non-const `GetOutputs()` (`inference_session.cc:3931-3932`), so `*const OrtIoBinding` misrepresents the mutation. `Send`, **not** `Sync` — and state plainly that this is a conservative inference, not a cited guarantee.
- [ ] **Falsify:** a compile-fail fixture proving a bound `Value` cannot be dropped while bound, and another proving an `IoBinding` cannot outlive its `Session`.

---

## Task T2-06: `BoundOutputs` and `run_with_binding`

**Files:** Modify `onnxruntime/src/io_binding.rs`

- [ ] **At least one output must be bound**, or `RunWithBinding` fails `ORT_INVALID_ARGUMENT` ("At least one output should be requested", `inference_session.cc:3098-3100`). Plain `Run` cannot hit this.
- [ ] **Two-level free:** release each `OrtValue`, *then* free the array with the same allocator (`header:2973-2975`). Getting this wrong is a leak or a double free.
- [ ] **Zero-output path allocates nothing and sets nullptr** (`onnxruntime_c_api.cc:1341-1345`) — early-return like the C++ wrapper (`onnxruntime_cxx_inline.h:450-454`); do not call `AllocatorFree(nullptr)`.
- [ ] `BoundOutputs` is **bind order**, not model order — that is why it is not `Outputs` (D3). `GetBoundOutputNames` returns non-NUL-terminated strings plus a lengths array; slice by length, do not `CStr`.
- [ ] **Falsify:** a zero-bound-output run returns `Err`; a 1000-iteration loop shows no growth.

---

## Task T2-07: KV-cache decode integration test

**Files:** Create `onnxruntime/tests/decode.rs`; vendor `gpt2_past.onnx`

- [ ] Vendor `test/python/transformers/test_data/models/gpt2_past.onnx` (182,687 B, opset 11, 12 layers, no external data) into `onnxruntime/tests/data/`, with provenance and the MIT notice, per the existing fixture README convention.
- [ ] **Assert invariants only. There is no numeric oracle** — no `test_data_set_*` exists adjacent to any decoder fixture in-tree.
  - `present_N.shape[3] == past_N.shape[3] + new_tokens`, across all 12 layers
  - the loop accepts its own output as next-step input
  - an empty past (`seq_len == 0`) is accepted at step 0
- [ ] **The fixture is capped at 8 decode steps** (T2-00 Q4, measured): step 8 fails in `Gather_31` with `idx=8 must be within the inclusive range [-8,7]`, because `Gather_31` indexes an 8-row initializer. Bound the test at 7 steps and **assert the 8th fails with that error** — a cap that is tested is a documented limit; a cap that is merely avoided looks like a passing test that stopped early.
- [ ] **Falsify:** perturb the feedback wiring; the shape assertion must fail.
- [ ] Add a second test on `gpt2_past_mask_one_layer.onnx` for mask/position growth. **Do not use the whisper `*_with_past` models** — they are static-shape single-step and are correctly rejected on step 2 by `validate_inputs` (`session.rs:705-725`).

---

## Definition of Done

| Gate | Target |
|---|---|
| `cargo build --workspace` | 0 |
| `cargo test --workspace` | 0 |
| `cargo clippy --workspace --all-targets` | 0 |
| `cargo fmt --all --check` | 0 |
| `cargo audit` | 0 |
| f16/bf16 | usable end to end, with the all-patterns property tested |
| Cancellation | proven from a second thread |
| KV decode | loop invariants asserted on a real 12-layer model |

All machine results. Whether the crate is correct is the human's call.

Out of scope: device memory and `BindOutputToDevice` (needs the `with_allocator`/`with_memory_type` no-ops fixed first — D4); execution providers (Plan 4); Linux/macOS.
