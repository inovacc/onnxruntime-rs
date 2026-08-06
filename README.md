# onnxruntime-rs

<!-- rev:011 (RFC 3339) 2026-08-06T22:52:40Z -->

Rust bindings to [Microsoft's ONNX Runtime](https://github.com/microsoft/onnxruntime)
C API, targeting **ONNX Runtime 1.28.0**.

A fork of [`nbigaouette/onnxruntime-rs`](https://github.com/nbigaouette/onnxruntime-rs),
which targeted ONNX Runtime 1.8. This fork is not published to any registry; both
crates carry `publish = false`.

## Layout

| Path | State |
|---|---|
| [`onnxruntime-sys`](onnxruntime-sys) | Low-level bindings to the C API. Retargeted to 1.28.0. |
| [`onnxruntime`](onnxruntime) | High-level safe API, rebuilt on the 1.28 bindings. |

Both are workspace members, and both are covered by `[workspace.lints]` — the two
deny-level unsafe-discipline lints (`unsafe_op_in_unsafe_fn`,
`clippy::undocumented_unsafe_blocks`) apply to the whole workspace.

`onnxruntime` was `exclude`d from the workspace for the duration of the
retarget, because it was written against ONNX Runtime 1.8 semantics and did not
survive the binding regeneration. It rejoined once it was rebuilt.

## Supported targets

**`x86_64-pc-windows-msvc` only.** Every other target hits a `compile_error!` in
`onnxruntime-sys/src/generated/bindings.rs` with a message saying so.

Linux and macOS are **deferred by decision** — this project finishes Windows
first — not blocked. Nothing in the design is Windows-specific except the
resolved-path lookup (`GetModuleFileNameW`); the POSIX equivalent (`dladdr`)
belongs with that platform work.

## What the high-level API covers

Enough to feed a session, including the parts a naïve wrapper leaves out. Each
bound below is stated because it is true, not as a disclaimer.

**Feeding a model.** `Session::run` accepts a name from *either* feedable list —
the model's declared inputs, and the initializers it declares as
override-at-run-time. `Session::overridable_initializers` lists the second kind
(the `SessionGetOverridableInitializer*` triple, which this crate never called
before). A model that exports a tunable can now have it tuned; before this, a
genuinely optional model input could not be fed at all. Every *required* input is
still demanded.

**String tensors.** `Value::from_strings(&[S], shape)` builds one and
`Value::try_strings()` reads one back as owned `Vec<String>`. `try_view::<T>()`
still refuses `ElementType::String` for every `T` — a string tensor's storage is
an array of C++ `std::string`, which has no sound Rust view — so the read copies,
which is what the C API itself offers. This replaced `OrtTensor`, which existed
only because it was the one path that could build a string tensor; it and the
`tensor::ort_tensor` module are **gone**.
**Coverage is unit-level only: no string tensor has ever been run through a
model in this repository.**

**`IoBinding`,** over all twelve `OrtIoBinding` members — bind once, rewrite the
buffers in place per step, and alias one tensor as both an input and an output of
the same run. The last two members are `IoBinding::synchronize_inputs` /
`synchronize_outputs`, wrapping `SynchronizeBoundInputs` /
`SynchronizeBoundOutputs`. **Both are no-ops on the CPU execution provider,
which is the only EP this crate supports.** Their tests show the vtable slot is
reached and a failure is routed into `OrtError::SynchronizeBoundInputs` /
`SynchronizeBoundOutputs` rather than dropped; they show **nothing** about
synchronisation, and off-CPU behaviour is **unverified by this crate**. `Ok(())`
here is not evidence that any device was synchronised.

### Breaking since `v0.1.0`

`Session::run` reports **`OrtError::UnknownFeedName`**, not `UnknownInputName`,
for a fed name the model does not declare. The new variant carries **both**
feedable lists — `inputs` *and* `overridable_initializers` — because both are
legitimate targets of a feed and naming only one sends a caller looking in the
wrong place. `UnknownInputName` is **not** removed: `IoBinding::bind_input` still
raises it, where the declared input list genuinely is the whole set of acceptable
names. **A caller matching on `UnknownInputName` around `run` must add an arm.**

The full list, including the `OrtTensor` removal and the `OrtError` variants that
came and went with it, is in the [Changelog](CHANGELOG.md). No version has been
bumped and no tag created; both crates still read `0.1.0`.

## How the runtime is obtained

Nothing is linked, and nothing is downloaded at build time.

`onnxruntime-sys/build.rs` does exactly one thing: optionally regenerate bindings
from the headers in the pinned `third_party/onnxruntime` submodule (tag
`v1.28.0`). It emits no `cargo:rustc-link-lib` and no `cargo:rustc-link-search`.
The default build does not even read a header — it includes the bindings already
committed under `src/generated/`.

The shared library is resolved and opened at **run time** by
`onnxruntime-sys/src/loader.rs`:

- `OrtGetApiBase` is the only symbol ever looked up by name, through `libloading`.
- Every other entry point — 424 of them — arrives as a function-pointer field on
  the `OrtApi` vtable that call returns.
- The loader enforces a hard **C API version floor**. A runtime serving below
  `ORT_API_VERSION` (28) is refused, with a message naming the resolved file and
  both versions.
- Whichever candidate wins, the loader asks the OS which file actually backs the
  mapped image and reports *that*, not the string it was handed.

This is a response to a specific defect in the pre-fork code: the crate linked
ONNX Runtime 1.8.1 at build time while the process executed whatever
`onnxruntime.dll` was on the system `PATH` (in practice 1.17), and model
introspection printed correct-looking numbers throughout, because the calls it
made sit at low vtable offsets that had not moved. With no link-time dependency,
the linked version and the loaded version cannot disagree — there is no linked
version. The version floor is what rules out loading a runtime older than the
headers these bindings were generated from.

## Configuration

**`ORT_DYLIB_PATH` is the only knob.** There is no `ORT_STRATEGY`, no
`ORT_LIB_LOCATION`, and no `ORT_USE_CUDA`; those were build-script strategies and
the build script no longer chooses anything.

| Value | Behaviour |
|---|---|
| set and **non-empty** | That path is authoritative. It is the only candidate tried, and if it will not load, the loader fails *naming that path* — it does not fall through to the OS search path. |
| unset, or set but **empty** | Treated as "not configured". The loader hands the bare platform name (`onnxruntime.dll`) to the OS loader search path, and whatever that turns up must still clear the version floor. |

`Runtime::load_from` gives the authoritative behaviour programmatically, without
touching the environment.

Being authoritative is the point: naming a file and then silently loading a
different one is the exact failure this crate exists to prevent. Note the
consequence for the bare-name path — it inherits the Windows DLL search order,
so a DLL planted next to the executable wins. That limitation is recorded in
[`docs/ISSUES.md`](docs/ISSUES.md) (ISS-002); setting `ORT_DYLIB_PATH` is the
mitigation.

The repo's [`.cargo/config.toml`](.cargo/config.toml) sets `ORT_DYLIB_PATH` for
`cargo` invocations so the tests need no per-shell setup. It uses Cargo's default
`force = false`, so a value already present in your shell wins.

## Setup

### 1. Clone with the submodule

```powershell
git clone --recurse-submodules https://github.com/inovacc/onnxruntime-rs
# or, in an existing clone:
git submodule update --init third_party/onnxruntime
```

The submodule is pinned to tag `v1.28.0` solely to supply the C API headers
that binding generation (the optional `generate-bindings` feature) reads from
`third_party/onnxruntime/include/onnxruntime/core/session/`. **Nothing builds
ONNX Runtime from source** — the default build does not even need this step.

**This is not a small download.** `.gitmodules` sets `shallow = true`, which
does help — measured at **~1.3 GB and ~2 minutes**, versus **~2.1 GB and
~2.4 minutes** without it (a real ~38% size / ~19% time reduction) — but it is
**not** a true depth-1 clone: because the submodule pins a specific commit
rather than a branch or tag tip, GitHub's server still transfers a large slice
of history for that commit rather than truncating to one. So still expect a
multi-gigabyte, multi-minute step on a typical connection, because only ~24%
of what gets checked out (`include/`) is ever read, and the file count checked
out is essentially unchanged either way (~10,650 files) — `shallow` shrinks
the git history transferred, not the working tree. If that size and time comes
as a surprise, that surprise is the entire reason this paragraph exists.

**Windows note:** `microsoft/onnxruntime` contains paths deep enough to exceed
Windows' 260-character `MAX_PATH` limit (e.g. under `csharp/` and
`onnxruntime/contrib_ops/cuda/...`). If your clone path is already long, the
submodule checkout can fail on some of those files and leave `git status`
showing the submodule as modified/dirty. Before initialising, run:

```powershell
git config --global core.longpaths true
```

If you already hit this (a dirty submodule after the command above), **do not
try to recover it — neither obvious fix works.** Measured directly on this
project (`.superpowers/sdd/fresh-clone-verification-final.md`, 2026-08-06)
with `core.longpaths` and the Windows `LongPathsEnabled` registry key both
already active: re-running `git submodule update --init
third_party/onnxruntime` left the same **626 files** missing as before it
ran, and `git submodule deinit -f third_party/onnxruntime` followed by a
re-init (a full re-clone of the submodule) also left **626 files** missing.
Both are measured no-ops against this failure; `core.longpaths` and
`LongPathsEnabled` reduce how many files go missing but do not eliminate it
(see [`docs/ISSUES.md`](docs/ISSUES.md), ISS-004, for the 531-vs-626 data).

**This does not affect `cargo build` or `cargo test` either way, and that is
what makes the correct response "ignore it," not "attempt recovery."** The
build only reads the shallow `include/.../session/` header paths, which are
never among the long ones that fail; the affected files live under
directories this crate never opens. See [`docs/ISSUES.md`](docs/ISSUES.md)
(ISS-004).

A *separate* long-path defect used to break the sixth gate below on a deep
clone: the `#[ignore]`d probes built submodule fixture paths they never
canonicalized, so ONNX Runtime reported "File doesn't exist" for files that
were present and intact. That is fixed — see [`docs/BUGS.md`](docs/BUGS.md)
BUG-005 — and it is not ISS-004, which remains open.

### 2. Fetch a runtime

```powershell
pwsh -NoProfile -File scripts/fetch-ort-runtime.ps1
```

[`scripts/fetch-ort-runtime.ps1`](scripts/fetch-ort-runtime.ps1) downloads the
official ONNX Runtime 1.28.0 Windows x64 release, verifies its SHA-256 against a
pin in the script, and unpacks it under `third_party/runtime/` — which is
gitignored, because a release archive does not belong in this repository.

`.cargo/config.toml` points `ORT_DYLIB_PATH` at the DLL it unpacks. If you would
rather use a runtime you already have, skip this step and set `ORT_DYLIB_PATH`
yourself; it must serve C API v28 or newer.

### 3. Build and test

```powershell
cargo build --workspace
cargo test --workspace
```

The tests **fail loudly rather than skip** when no runtime is present. That is
deliberate: a test that quietly passes without having loaded anything reports
success it did not earn. If `ORT_DYLIB_PATH` names a file that is not there, the
failure says which file.

### `onnxruntime-sys`

- `tests/bindings_shape.rs` — ABI-shape assertions on the generated bindings
  (`ORT_API_VERSION`, `size_of::<OrtApi>()`, newtype enums, and that no linkable
  function or static was emitted). Needs no runtime.
- `tests/loader.rs` — resolution policy and reporting against a real 1.28
  library: which file was loaded, that the report is the OS's answer and not an
  echo of the request, and that a downlevel runtime is refused.
- `tests/session_smoke.rs` — creates an environment and a session against
  `onnxruntime/tests/data/upsample.onnx`, runs it, and compares all 48 output
  values against the nearest-neighbour 2× upsample the operator is defined to
  perform.

### `onnxruntime`

- unit tests in `src/` — element-type totality, `Value` ownership and the
  `try_view` type gate, environment and memory-info lifecycles, and **string
  tensors** (`Value::from_strings` / `Value::try_strings`: round trip including
  non-ASCII, empty and multi-byte elements, the offset arithmetic
  `GetStringTensorContent` requires, and that `try_view::<T>()` still refuses
  `ElementType::String` for every `T`). String coverage is **unit-level only** —
  no string tensor is run through a model anywhere in this repository.
- `tests/overridable_initializers.rs` — a model's optional, override-at-run-time
  initializers are listed by `Session::overridable_initializers` and accepted by
  `Session::run`. The test that decides it runs the same graph twice and requires
  the results to *differ*: default `add_output = 11.0`, overridden `= 110.0`,
  with an untouched control output at `7.0` both times.
- `tests/io_binding.rs` — `IoBinding` over all twelve `OrtIoBinding` members,
  including the two synchronisation barriers `synchronize_inputs` /
  `synchronize_outputs`. **Those two are no-ops on the CPU execution provider,
  the only one this crate can reach**, so their test shows the call is wired and
  the status routed, and shows nothing at all about synchronisation
  (`docs/ROADMAP.md` §3).
- `tests/ui.rs` — **compile-fail** fixtures. Some of the defects fixed here were
  defects of what the API *permitted*; no runtime assertion can prove a
  construction is no longer expressible, only a failed compile can.
- `tests/run_failure.rs` — a per-thread counting allocator, proving a *failed*
  inference returns every Rust byte it took. Each measurement is paired with a
  control that leaks deliberately, so the instrument is shown able to fail.
- `tests/tier1.rs` — two different models, doing two different jobs:
  - **the encoder end to end**, on `bert_toy_optimized.onnx`: three `i64` token-id
    inputs in, `f32` logits out — the heterogeneous shape the pre-rebuild
    `run<TIn, TOut>` signature could not express at all. This model has **no
    upstream expected output**, so nothing here is compared against a golden
    file; what is asserted is the model's declared shapes, that inference runs,
    and that the outputs are finite and correctly shaped.
  - **the numeric oracle**, on `test_voice_commands/`: a different model, which
    *does* ship upstream-authored test data. Its output is compared value by
    value against `output_0.pb`, a `TensorProto` ONNX Runtime itself wrote, with
    a negative control that perturbs one input and requires the comparison to
    fail.

  Fixture provenance, licence, and why the oracle could not come from the encoder:
  [`onnxruntime/tests/data/README.md`](onnxruntime/tests/data/README.md).

These are machine results, not a claim that the crate is correct.

## Regenerating bindings

Bindings are committed under `onnxruntime-sys/src/generated/`, so `bindgen` is
not a dependency of an ordinary build.

```powershell
rustup component add rustfmt
cargo build -p onnxruntime-sys --features generate-bindings
```

This reads the pinned submodule headers and rewrites
`src/generated/<target_os>/<target_arch>/bindings.rs`. It requires libclang for
`bindgen`. Enum style is **newtype**, not Rust `enum`: a value outside the known
set is a legal thing for a future runtime to return and an invalid discriminant
is undefined behaviour. Free functions are blocklisted wholesale — reintroducing
one would reintroduce the link-time dependency this design removes, and
`tests/bindings_shape.rs` fails the build if any appear.

## Toolchain

[`rust-toolchain.toml`](rust-toolchain.toml) pins 1.96.0 with `rustfmt` and
`clippy`. The workspace declares `rust-version = "1.85"` as its MSRV (edition
2024's floor) and `resolver = "3"`.

## Gates

These five commands are expected to pass clean on this branch. There is no CI
here, by standing project decision, so nothing runs them for you — a
newcomer who only follows "Setup" above will build and test but never learn
that `clippy`, `fmt` and `audit` are expected to pass too. If you change
something, run all five — and the sixth below, which is required rather than
optional; a failure is a regression to chase down, not pre-existing noise.

```powershell
cargo build --workspace                 # -> 0
cargo test --workspace                  # -> 0
cargo clippy --workspace --all-targets  # -> 0  (unsafe_op_in_unsafe_fn and
                                         #        clippy::undocumented_unsafe_blocks
                                         #        are deny)
cargo fmt --all --check                 # -> 0
cargo audit                             # -> 0
```

### And a sixth, required before trusting Tier 2

```powershell
cargo test --workspace -- --ignored     # needs the submodule; see below
```

This is **not** optional extra coverage. Several of the crate's load-bearing
claims are carried by `#[ignore]`d tests and by nothing else, so gate 2 above
passing says nothing about them:

- `tests/io_binding.rs::an_in_place_kv_cache_through_one_binding` is the **sole**
  evidence that `docs/ISSUES.md` **ISS-006**'s aliasing half is closed — one
  buffer serving as both `past_k` and `present_k`, written in place.
- `tests/contract_probes.rs` — **eight** `#[ignore]`d test functions: seven
  probes spanning the four contract questions (`Q1`/`Q1b`, `Q2`/`Q2d`,
  `Q3`/`Q3c`, `Q4`), plus `counting_allocator_sees_a_release`, the instrument
  control that shows the free-counter those answers rest on can report a release
  at all. These are the measured answers six Plan 3 tasks were designed *around*,
  including the one (`Q2`) that `Session::run_into`'s whole ownership design
  rests on.

They are `#[ignore]`d because they read fixtures from the
`third_party/onnxruntime` submodule, and the default `cargo test` must never
need it (`onnxruntime/tests/data/README.md`). That is the right call; the point
is that the evidence lives *outside* the five gates, so a green five is not a
green Tier 2.

This run's exit code is worth reading again. It was not, until recently:
`docs/BUGS.md` **BUG-004** recorded the ignored suite as **flaky**, because
`sequential_environment_creation` asserted that two `OrtEnv` allocations differ —
a bet against the allocator reusing a block it had just freed, which failed 13
times in 50 runs. That assertion was deleted and replaced with the environment
lifecycle the test is named for (`4f9e480`); BUG-004 is resolved and the test
passed 200 consecutive runs afterwards. A red `-- --ignored` run is therefore
worth investigating rather than re-running.

Two things to read accurately, not just the exit codes:

- **`cargo audit` exits non-zero only for `type = "vulnerability"`.**
  `unmaintained`, `unsound` and `notice` advisories are informational and do
  **not** affect the exit code, so "`cargo audit` exits 0" is not the same
  claim as "there are no advisories" — a reader checking dependency health
  has to read the advisory *list*, not the exit code. This branch had exactly
  that situation: a `paste` `unmaintained` advisory (RUSTSEC-2024-0436) sat in
  the dependency graph while `cargo audit` still read 0, until the dependency
  that dragged it in (`image`'s default AVIF/OpenEXR features, pulled in via
  `ravif`/`exr`) was trimmed.
- **`clippy::undocumented_unsafe_blocks` is a clippy `restriction` lint**, so
  `deny`ing it in `[workspace.lints]` is only enforced when someone actually
  runs `cargo clippy` — `cargo build` does not invoke clippy at all.
  `unsafe_op_in_unsafe_fn` is a rustc lint and does fire on plain `cargo
  build`. Since there is no CI here, the clippy half of this gate is a
  convention that has to be run by hand, not something enforced
  automatically on every change.

None of this is a claim that a clean run of these five means the crate is
correct — they are machine results, not a substitute for review.

## Further reading

- [`docs/ROADMAP.md`](docs/ROADMAP.md) — what shipped, what is deferred by
  decision, what is asserted rather than proven, and the scope of the remaining
  execution-provider work
- [`docs/BUGS.md`](docs/BUGS.md) — defects, kept after they are fixed
- [`docs/ISSUES.md`](docs/ISSUES.md) — limitations accepted on purpose
- [`docs/BACKLOG.md`](docs/BACKLOG.md) — deferred work
- [`docs/superpowers/specs/`](docs/superpowers/specs) and
  [`docs/superpowers/plans/`](docs/superpowers/plans) — the design and the
  implementation plan behind the 1.28 retarget
- [Changelog](CHANGELOG.md)

## Conduct

The [Rust Code of Conduct](https://www.rust-lang.org/conduct.html) shall be respected.

## License

This project is licensed under either of

* Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or
  http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or
  http://opensource.org/licenses/MIT)

at your option.
