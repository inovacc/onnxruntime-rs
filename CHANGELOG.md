# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**The next release is `0.2.0`, not a patch.** Two breaking changes have landed
since `v0.1.0` and are listed first. No version has been bumped and no tag has
been created — `Cargo.toml` still reads `0.1.0` in both crates, and choosing when
to release is the project owner's call, not this file's.

### Changed — BREAKING

- **`Session::run` reports `UnknownFeedName`, not `UnknownInputName`,** for a fed
  name the model does not declare (`6365e76`). The new variant carries **both**
  feedable lists — `inputs` *and* `overridable_initializers` — because both are
  legitimate targets of a feed and naming only one would send a caller looking in
  the wrong place. `UnknownInputName` is **not** removed and **not**
  unconstructible: `IoBinding::bind_input` still raises it, where the declared
  input list genuinely is the whole set of acceptable names. A caller matching on
  `UnknownInputName` around `run` must add an arm.
- **`OrtTensor` and the `tensor::ort_tensor` module are removed** (`6099096`).
  The type survived only because it was the one path that could build a string
  tensor; `Value::from_strings` / `Value::try_strings` now cover that, so its
  purpose ended and it went with it. `OrtError` gained four variants
  (`GetStringTensorDataLength`, `GetStringTensorContent`, `StringTensorOffsets`,
  `StringTensorNotUtf8`) and lost `NonMatchingDimensions` — with the whole
  `NonMatchingDimensionsError` enum (`2283dff`) — and `PointerShouldBeNull`
  (`be5c681`), each of which had no producer left. `OrtError` is
  `#[non_exhaustive]`, so a caller matching on it already carries a wildcard arm.

### Added

- **Overridable initializers can be fed** (`6365e76`). `Session::overridable_initializers`
  lists the initializers a model declares as override-at-run-time (the
  `SessionGetOverridableInitializer*` triple, which this crate never called), and
  `Session::run` accepts a name from either list while still demanding every
  *required* input. A model exporting a tunable can now have it tuned. New errors:
  `DuplicateInitializerOverride`, `InitializerShapeMismatch`.
- **String tensors through `Value`** (`6099096`). `Value::from_strings(&[S], shape)`
  builds one (`CreateTensorAsOrtValue` + `FillStringTensor`); `Value::try_strings()`
  reads one back as owned `Vec<String>` (`GetStringTensorDataLength` +
  `GetStringTensorContent`). `try_view::<T>()` still refuses `ElementType::String`
  for every `T` — a string tensor's storage is an array of C++ `std::string`, which
  has no sound Rust view — so the read copies, which is what the C API itself
  offers. **All coverage is unit-level: no string tensor has ever been run through
  a model.**
- **`IoBinding::synchronize_inputs` / `synchronize_outputs`** (`b5a5ec3`), wrapping
  the last two of the twelve `OrtIoBinding` members. **Both are no-ops on the CPU
  execution provider, which is the only one this crate can reach.** The tests show
  the vtable slot is reached and the status is routed into
  `OrtError::SynchronizeBoundInputs` / `SynchronizeBoundOutputs` rather than
  dropped; they show *nothing* about synchronisation, and off-CPU behaviour is
  unverified by this crate. `Ok(())` here is not evidence that any device was
  synchronised.

### Fixed

- `assert_not_null_pointer` reported `PointerShouldBeNull` — the inverse of the
  condition it checks — so a null `OrtSession` was reported as "Session pointer
  should be null" (`be5c681`, `docs/BUGS.md` BUG-003). Message only; ten call
  sites read backwards.
- `OrtError::CreateCpuMemoryInfo` carried `GetDimensions`'s message, so a failed
  `CreateCpuMemoryInfo` reported a shape problem (`d6a0328`). Message only.
- The `model-fetching` downloader returned `OrtDownloadError::ContentLengthError`
  instead of panicking when a response carries no parseable `Content-Length`
  (`b991c20`, `docs/BACKLOG.md` BL-017) — a chunked response used to take down the
  calling process from a function whose signature is `Result<PathBuf>`. The
  feature remains off by default and unexercisable end to end (BL-016).
- `sequential_environment_creation` asserted that two `OrtEnv` allocations differ,
  which is a bet against the allocator reusing a block it just freed; it failed
  13 times in 50 runs. It now asserts the environment lifecycle the test is named
  for, and passed 200/200 after the fix (`4f9e480`, BUG-004). The test is still
  `#[ignore]`d.

### Verified

- The declared MSRV floor `rust-version = "1.85"` was exercised for the first
  time — `cargo +1.85.0 check --workspace --all-targets` exited 0 against a
  cleaned build tree (`e31230d`, BL-004). Under `resolver = "3"` the floor steers
  dependency resolution, so it was not cosmetic.

## [0.1.0] - 2026-08-06

Target ONNX Runtime is now **1.28** (was 1.8.1), the `-sys` crate loads the
runtime at *run time* instead of linking it, and the safe `onnxruntime` crate was
rebuilt on top of that foundation. The public API changed in ways that will not
compile against the previous release; the breaking items are listed first.

### Changed — BREAKING

- **`Session::run` has a new signature.** It was
  `run<TIn, TOut, D>(&mut self, Vec<Array<TIn, D>>) -> Result<Vec<OrtOwnedTensor<TOut, _>>>`:
  one element type for *every* input and one for every output, so a model taking
  `i64` token ids and returning `f32` logits was not merely awkward to express,
  it was inexpressible. It is now
  `run<'i>(&self, impl IntoIterator<Item = (&'i str, &'i Value)>) -> Result<Outputs>`
  — inputs are matched **by name** against the model's own declarations, and each
  `Value` carries its own element type, so heterogeneous models work. Taking
  `&self` rather than `&mut self` also lets a caller name an input as
  `session.inputs[0].name.as_str()` inside the `run` call itself.
- **`OrtOwnedTensor` is removed.** Outputs are `Value`s, read with
  `Value::try_view::<T>()`, which returns an `ndarray::ArrayView` borrowed from
  the `Value`. `OrtOwnedTensor` dereferenced to a view whose lifetime was not
  tied to the tensor, so safe code could clone the view out, drop the tensor and
  read freed memory; `tests/ui/view_outlives_value.rs` is a compile-fail test
  pinning that the same program no longer builds.
- **`TensorElementDataType` is renamed `ElementType`**, is `#[non_exhaustive]`,
  and its conversion from the C enumerator is *total*: an element type this build
  does not know becomes `ElementType::Unknown` rather than an invalid
  discriminant. `TensorElement` (the Rust-type-to-ONNX-type mapping used by
  `Value`) is an **`unsafe trait`** — a wrong `ELEMENT_TYPE` is a buffer overrun
  in `try_view`, not a wrong label, so implementing it out of crate now requires
  `unsafe impl` and the obligations in its `# Safety` section.
- **`ndarray` 0.15 → 0.17.** `ndarray` is part of this crate's public API (it is
  re-exported, and `Value::from_array` / `Value::try_view` traffic in its types),
  so a downstream crate pinned to 0.15 cannot pass its arrays here any more. See
  `docs/BACKLOG.md` BL-015.

### Added

- `Value`, an owning tensor with a checked, borrow-bounded reader
  (`Value::try_view`), plus `Value::element_type` and `Value::shape` read from
  the live tensor rather than remembered from construction.
- `Outputs`, the result of `Session::run`, which releases every `OrtValue` the
  runtime allocated — including on a *failed* inference, which the C API's
  `_Inout_updates_all_` annotation permits to have written some of them.
- Compile-fail (`trybuild`) fixtures under `onnxruntime/tests/ui/` for the
  properties no runtime assertion can prove: that a view cannot outlive its
  tensor, that safe code cannot reach the `OrtStatus` funnel, and that
  `TensorElement` cannot be implemented safely.
- Rank-0 (scalar) model inputs and outputs are supported. They previously failed
  the whole session at `with_model_from_file`.

Tier 2 (LLM decoding) shipped in the same release and was not recorded here at
the time. The per-task record with commits is `docs/ROADMAP.md` §1, Plan 3; the
user-visible surface it added is:

- `F16` and `Bf16`, `#[repr(transparent)]` newtypes over `u16`, with exact
  widening to `f32` (`impl From`) and `from_f32_round_ties_to_even` narrowing (a
  named constructor, because it loses information). No arithmetic and no
  `PartialOrd` — `PartialEq` compares bit patterns, not IEEE values.
- `RunOptions` and `Session::run_with_options`, including cancellation of an
  in-flight run from another thread through `TerminateHandle`.
- `Value::from_vec` (moves a `Vec` in without copying) and `Value::try_view_mut`.
- `Session::run_into` and `OutputSlots`: run into caller-owned output buffers,
  with per-slot ownership so a failed run still releases what the runtime wrote.
- `IoBinding` and `BoundOutputs`, wrapping ten of the twelve `OrtIoBinding`
  members, including a genuine aliased in-place KV cache through
  `bind_input_output` on a `past_present_share_buffer` graph. That aliasing
  result was measured on the **CPU** execution provider only and is nowhere
  sanctioned by the C API — see `docs/ISSUES.md` ISS-006 for the three conditions
  that bound it.

### Fixed

- Every `OrtStatus` the runtime returns is now released. The crate had **zero**
  `ReleaseStatus` call sites, so every error it ever reported leaked its status
  object.
- Input and output names allocated by the ORT allocator are freed. The crate had
  **zero** `AllocatorFree` call sites, leaking one buffer per input and per
  output of every session opened.
- `OrtTypeInfo` from `SessionGet{Input,Output}TypeInfo` is released on every
  path, including the error paths.
- A failed inference no longer leaks one `CString` per input name, and no longer
  leaks the output `OrtValue`s the runtime may have written.
- `SessionBuilder::with_optimization_level` checks the status
  `SetSessionGraphOptimizationLevel` returns. It was discarded, so a failure
  leaked the status *and* was reported to the caller as `Ok`.
- A negative dimension other than `-1` reported by a model is treated as dynamic
  instead of being cast into a large positive `u32` and enforced as if the model
  had declared it.

## [0.0.14] - 2021-08-01

### Changed

- Update to OnnxRuntime v1.8.1

## [0.0.13] - 2021-08-01

### Changed

- Update to OnnxRuntime v1.7.0

## [0.0.12] - 2021-04-11

### Added

- Add `String` datatype ([#58](https://github.com/nbigaouette/onnxruntime-rs/pull/58))
- Initial support for Apple M1 ([#74](https://github.com/nbigaouette/onnxruntime-rs/pull/74))

### Changed

- Fix Windows i686 compilation ([#70](https://github.com/nbigaouette/onnxruntime-rs/pull/70))
- Upgrade dependencies ([#75](https://github.com/nbigaouette/onnxruntime-rs/pull/75))

## [0.0.11] - 2021-02-22

### Changed

- Prevent session from being built a temporary environment resulting in segfault ([#46](https://github.com/nbigaouette/onnxruntime-rs/pull/46))
- Update onnxruntime to 1.6.0 ([#59](https://github.com/nbigaouette/onnxruntime-rs/pull/59))

### Added

- Run CI on more platforms ([#34](https://github.com/nbigaouette/onnxruntime-rs/pull/34))
- Re-export `ndarray` for better ergonomics ([#45](https://github.com/nbigaouette/onnxruntime-rs/pull/45))
- Add `with_model_from_memory()` to load a model from memory ([#36](https://github.com/nbigaouette/onnxruntime-rs/pull/36))

## [0.0.10] - 2020-10-28

### Changed

- Update ONNX Runtime to 1.5.2 from 1.4.0 ([#30](https://github.com/nbigaouette/onnxruntime-rs/pull/30))
- Refactor feature flags and how bindings are generated ([#31](https://github.com/nbigaouette/onnxruntime-rs/pull/31))
- Refactor build script for better cross-platform support, including Windows support ([#33](https://github.com/nbigaouette/onnxruntime-rs/pull/33))

## [0.0.9] - 2020-10-13

### Added

- Added a changelog ([#26](https://github.com/nbigaouette/onnxruntime-rs/pull/26))
- Integrate Runtime's logging with rust's `tracing` logging ([#21](https://github.com/nbigaouette/onnxruntime-rs/pull/21))
- Update `ureq` used to download pre-trained models, fixing download problem ([algesten/ureq#179](https://github.com/algesten/ureq/issues/179)).
- Properly support inputs with dynamic dimensions ([#23](https://github.com/nbigaouette/onnxruntime-rs/pull/23))

## [0.0.8] - 2020-08-26

### Added

- Use ONNX Runtime 1.4.0

## [0.0.7] - 2020-08-26

### Added

- Use `tracing` crate instead of `log` ([#19](https://github.com/nbigaouette/onnxruntime-rs/pull/19))
- Add integration tests ([#17](https://github.com/nbigaouette/onnxruntime-rs/pull/17))
- Add possibility to download most pre-trained models available from [ONNX Zoo](https://github.com/onnx/models) ([#16](https://github.com/nbigaouette/onnxruntime-rs/pull/16))

## [0.0.6] - 2020-08-14

### Added

- Add feature to download pre-trained pre-trained models available from [ONNX Zoo](https://github.com/onnx/models) ([#15](https://github.com/nbigaouette/onnxruntime-rs/pull/15))
- Add coded coverage measurement ([#13](https://github.com/nbigaouette/onnxruntime-rs/pull/13))
- API renames and cleanups

## [0.0.5] - 2020-08-9

### Added

- Initial working version

[Unreleased]: https://github.com/inovacc/onnxruntime-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/inovacc/onnxruntime-rs/compare/v0.0.14...v0.1.0
[0.0.12]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.11...v0.0.12
[0.0.11]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.8...v0.0.9
[0.0.8]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.4...v0.0.5
