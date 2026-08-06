# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.12...HEAD
[0.0.12]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.11...v0.0.12
[0.0.11]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.8...v0.0.9
[0.0.8]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/nbigaouette/onnxruntime-rs/compare/v0.0.4...v0.0.5
