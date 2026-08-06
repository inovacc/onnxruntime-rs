# Backlog

<!-- rev:014 (RFC 3339) 2026-08-06T22:21:12Z -->

Deferred work and accepted trade-offs surfaced by review. **Defects** that should
simply be fixed belong in `docs/BUGS.md`; **limitations** accepted on purpose or
imposed by the platform belong in `docs/ISSUES.md`.

This file exists because these findings were previously recorded only in a
gitignored scratch ledger (`.superpowers/sdd/progress.md`), which would have
evaporated on merge. A finding is committed when it is found.

Entries BL-001 to BL-012 came out of the whole-branch review of
`feat/ort-1.28-foundation` (Plan 1, the `onnxruntime-sys` ORT 1.28 foundation)
and carry that review's triage: **fix in Plan 2**, or **accepted and recorded**.
BL-013 onwards were found during Plan 2 itself and are grouped separately below,
because "fix in Plan 2" stopped being a meaningful destination once Plan 2
closed.

---

## Fix in Plan 2

### BL-001 — `load_first_available` keeps only the *last* error, so a better diagnosis can be lost

**Status:** OPEN — deferred; unreachable today
**Area:** `onnxruntime-sys/src/loader.rs` (`load_first_available`)
**Found:** Task 3 review; re-raised at the whole-branch review

The loop retains `last: Option<LoadError>` and overwrites it on every implicit
candidate that fails. A specific `MissingSymbol` or `NullApiBase` raised by an
earlier implicit candidate is therefore overwritten by a later `Dlopen` and the
final `match` reports `NotFound` — contradicting the comment on that arm, which
promises that "a library loaded but was not ORT" beats "not found".

It cannot happen today: `candidates()` produces exactly one implicit candidate
(the bare platform name), and an explicit candidate returns immediately on any
failure. It becomes reachable the moment the design spec's §4.2 additional
resolution sources land, because there will then be more than one implicit
candidate in the list.

**Fix:** rank the retained error by specificity instead of keeping the most
recent one.

**Done in this pass:** the misleading comment was corrected in place, so the code
now states the limitation rather than implying the opposite. Only the comment
changed; the selection logic is untouched.

---

### BL-002 — `PathSource::Requested` has never executed and has no test seam

**Status:** OPEN — deferred to the POSIX platform work
**Area:** `onnxruntime-sys/src/loader.rs` (`resolve_loaded_path`)
**Found:** Task 3 review

On Windows, `PathSource::Requested` is only produced when `GetModuleFileNameW`
fails on a module that just loaded successfully — a path no test has reached and
for which there is no seam (unlike the version floor, which got
`load_with_api_version`). So the branch is unexercised code.

It becomes live rather than exotic when POSIX support arrives, because
non-Windows `resolve_loaded_path` returns `PathSource::Requested`
unconditionally until `dladdr` is wired up.

**Blast radius:** reporting only. A `Requested` path degrades the diagnosis
("this is the name we asked for, not the file the OS mapped"); it never changes
which library is loaded or whether the version floor applies.

**Fix:** add a seam alongside the `dladdr` work, so the branch is exercised where
it is actually the normal case.

---

### BL-003 — `eprintln!` from library code

**Status:** OPEN — deferred deliberately
**Area:** `onnxruntime-sys/src/loader.rs:245-257`
**Found:** Task 3 review

The one warning the loader emits — "loaded X but could not ask Windows which file
it mapped" — goes to stderr with `eprintln!`. A library writing to the process's
stderr is not something a caller can redirect, filter, or capture.

It sits on the same can't-happen path as BL-002, so nothing observes it today.

**Why deferred rather than fixed:** replacing it means choosing a logging facade
(`log`, `tracing`, a callback), and that choice prejudges a design decision that
belongs to the safe crate rebuilt in Plan 2 — not to a `-sys` crate whose only
consumer so far is its own test suite.

---

### BL-004 — `rust-version = "1.85"` is declared but never exercised

**Status:** RESOLVED in `e31230d` (*docs: resolve BL-004, MSRV 1.85 floor
exercised and holds*) — the declared floor was exercised and holds
**Area:** `Cargo.toml:19` (`[workspace.package]`)
**Found:** Task 5 self-review
**Closed:** the command below, run against a clean build

The workspace claims an MSRV of 1.85 (edition 2024's floor) while
`rust-toolchain.toml` pins 1.96.0. Nothing had ever compiled this crate with
1.85, so the claim was untested.

Under `resolver = "3"` this is not merely cosmetic: the resolver is
MSRV-aware and uses `rust-version` when selecting dependency versions, so a
wrong floor changes what gets resolved, not just what the manifest asserts.

**How it was settled:** `rustup toolchain list` already had `1.85.0`
installed. `cargo clean` removed 39,791 files / 19.2 GiB first, so the
following was a non-cached compile, not a fresh-crate-only check against
already-built dependencies:

```
cargo +1.85.0 check --workspace --all-targets
```

exited `0`. The build compiled the full dependency graph under 1.85.0
(`ndarray v0.17.2`, `ureq v3.3.0`, `trybuild`, `image`, `test-log`, etc. all
show `Compiling`/`Checking`, none `Fresh`) and produced only the three
pre-existing dead-code warnings already present on `main`
(`download.rs:43` `ModelUrl` unused, `session.rs:374` `env` field unread,
`tensor/ort_tensor.rs:32` `memory_info` field unread) — no MSRV-specific
diagnostic. `rust-toolchain.toml` (1.96.0) is unchanged; it stays the pinned
development/test toolchain, and 1.85 is confirmed as a real, exercised floor
rather than an asserted one.

That warning list is a **point-in-time record of what that command printed**, at
`e31230d`. The third of the three no longer exists: `tensor/ort_tensor.rs` was
deleted later the same day by BL-014 (`6099096`). The measurement is not
re-stated here, because re-running it is one command and quoting a number that
was not measured would be worse than a dated one.

---

### BL-005 — the excluded `onnxruntime` safe crate does not compile, and its manifest has no `publish` key

**Status:** RESOLVED by Plan 2 — both facts closed
**Area:** `onnxruntime/`
**Found:** Task 5 review
**Closed:** Plan 2 final review pass

Two separate facts about the same crate:

1. `cargo check -p onnxruntime` fails with **25** errors of the
   `E0425` / `E0605` / `E0004` families. All are ORT-1.8-shape: identifiers the
   1.28 bindings no longer emit, casts that newtype enums no longer permit, and
   non-exhaustive matches that newtype enums now require. This is expected — the
   crate is `exclude`d from the workspace precisely because it targets 1.8
   semantics.
2. `onnxruntime/Cargo.toml` carries no `publish = false`. Because the crate is
   workspace-`exclude`d it inherits **nothing** from `[workspace.package]`, so
   the project-wide "never publish" default is not actually expressed there.

**How each was closed:**

1. The crate is a workspace **member** again and compiles. It is built and
   tested by every gate in this project — `cargo check --workspace
   --all-targets`, `cargo test --workspace`, `cargo clippy --workspace
   --all-targets`. Fact 1 stopped being true when Plan 2 rebuilt the safe layer
   on the 1.28 `-sys` foundation.
2. `onnxruntime/Cargo.toml:22` now reads `publish.workspace = true`, which
   inherits the workspace's `publish = false`. Because the crate is a member
   rather than `exclude`d, inheritance works and the project-wide "never
   publish" default is expressed for the one crate a user would actually
   publish.

Both facts are gone, so the entry is closed rather than carried. Kept (not
deleted) so that a reader arriving from a Plan 1 review note lands on the
resolution instead of on a live-looking item.

---

### BL-013 — `OrtError::NonMatchingDimensions` and `NonMatchingDimensionsError` are now unconstructible

**Status:** RESOLVED in `2283dff` (*refactor(onnxruntime)!: drop the unconstructible NonMatchingDimensions errors*) — deleted
**Area:** `onnxruntime/src/error.rs`
**Found:** Plan 2 Task 6 (`Session::run` and the RAII sweep)

`Session::run`'s positional `validate_input_shapes` was the only producer of
`OrtError::NonMatchingDimensions`, and therefore the only producer of the whole
`NonMatchingDimensionsError` enum (both its `InputsCount` and `InputsLength`
variants). Task 6 replaced that check with the by-name `validate_inputs`, which
reports `UnknownInputName` / `MissingInput` / `DuplicateInput` /
`InputShapeMismatch` instead — errors that can name *which* input is wrong,
which the positional versions could not.

The old variant and its enum are still `pub` and still exported. Nothing
constructs them, and nothing can: the constructor was private.

**Why not deleted in Task 6:** removing a public error variant and a public enum
is an API decision with a wider blast radius than the task owned, and both types
are `#[non_exhaustive]`, so a caller matching on them already has a wildcard arm
and is not broken by their continued presence.

**Fix:** delete `OrtError::NonMatchingDimensions` and the
`NonMatchingDimensionsError` enum, or give them a producer. Cheapest done
alongside the Task 7 dependency/lint pass, which already touches this manifest.

### Resolution — deleted

**The decision was "delete", not "give them a producer."** Nothing is about to
produce them, and that was checked rather than assumed: `git grep` finds no
reference to either type outside `third_party/` (the vendored ORT-1.8-era tree,
where the old positional check still lives) and this file. The nearest live
backlog item that touches input validation, **BL-018** (overridable
initializers), needs errors that name an initializer — not the positional
input-count and input-length shapes these two carry, which are precisely what
Task 6 replaced *because* they cannot say which input is wrong.

Both `OrtError::NonMatchingDimensions` and the whole `NonMatchingDimensionsError`
enum are gone. A comment stands where the variant sat, so a reader arriving from
an ORT-1.8-era example lands on the reason instead of on a missing name.

**Blast radius.** A public variant and a public enum left the API, so the fix
commit is marked `!`. The break is small by construction: both types were
`#[non_exhaustive]`, so any caller matching on them already carries a wildcard
arm, and the crate is `publish = false`, so no published version ever exposed
them. No behaviour changed — nothing could construct them, so no code path could
observe the difference. `cargo check --workspace --all-targets` is clean, which
is the whole of the compile-time evidence available for a variant with no
producer.

**A sibling closed at the same time.** `OrtError::PointerShouldBeNull` became
unconstructible under the BUG-003 fix (`be5c681`) — same defect class, same
reasoning — and was deleted in that commit rather than added to this backlog.

---

### BL-014 — `OrtTensor` survives only for string tensors, which `Value` cannot build

**Status:** RESOLVED in `6099096` — `Value` builds and reads string tensors; `OrtTensor` deleted
**Area:** `onnxruntime/src/value.rs` (`onnxruntime/src/tensor/ort_tensor.rs`, deleted)
**Found:** Plan 2 Task 6

Task 6 deleted `OrtOwnedTensor` (the output half of the old tensor pair) because
`Session::run` now returns `Value`s. The input half, `OrtTensor`, is no longer
used by anything in the crate except its own six unit tests, and
`OrtTensor::from_array` carries an `#[allow(dead_code)]` to say so.

It was kept rather than deleted for one concrete reason: it is the only path in
the crate that can build a **string** tensor —
`CreateTensorAsOrtValue` + `FillStringTensor` — and `Value::from_array` rejects
`ElementType::String` outright, because a Rust `&[String]` is not the
`std::string[]` the runtime wants. Deleting `OrtTensor` would delete the crate's
only coverage of that path.

**Fix:** give `Value` a string-tensor constructor (`Value::from_strings`, or a
`from_array` specialisation), move the two string tests onto it, then delete
`OrtTensor` and the `#[allow(dead_code)]` with it.

### Resolution — `Value::from_strings` / `Value::try_strings`, and the type is gone

**The purpose ended, so the type went with it.** `Value` now covers both
directions:

* `Value::from_strings(&[S], shape)` — `CreateTensorAsOrtValue` +
  `FillStringTensor` (`bindings.rs:1954`, `:1990`).
* `Value::try_strings() -> Vec<String>` — `GetStringTensorDataLength` +
  `GetStringTensorContent` (`bindings.rs:1998`, `:2002`).

**How a string `Value` fits the ownership model.** `Value` was built around a
Rust buffer the runtime *borrows* (`CreateTensorWithDataAsOrtValue`, "`ReleaseValue`
won't release `p_data`"), which is what `_buffer: Some(..)` records. A string
tensor has no such buffer: `CreateTensorAsOrtValue` asks the runtime's allocator
for the storage and `FillStringTensor` **copies** into it. So a string `Value`
carries `_buffer: None` — structurally identical to an inference output, and true
for the same reason: the bytes are the runtime's.

That is not a special case bolted on; it is the model answering the question
correctly on its own. Both rules that consult `owns_its_buffer()` —
`try_view_mut` (`OrtError::RuntimeOwnedBuffer`) and `Session::run_into`
(`OrtError::RuntimeOwnedOutputBuffer`) — refuse a string tensor without either
having been extended to name strings, and neither precondition was relaxed
(T2-03, T2-04, ISS-006 untouched).

**The soundness property is unchanged.** `try_view::<T>()` still returns
`Err(UnsupportedElementType(String))` for a string tensor, for every `T` —
`GetTensorMutableData` documents string tensors as unsupported and does *not*
enforce it (the guard is commented out in the runtime), so it would hand back a
`std::string[]`. `try_strings` returns **owned** `String`s precisely because a
view into that has no sound Rust spelling; `GetStringTensorContent` copies, which
is what the C API itself offers. `TensorElement` gained no string impl and must
not.

**Reading is offset arithmetic, which is why the fixture is what it is.**
`GetStringTensorContent` concatenates every string into one buffer with no
separators and no NUL terminators, reporting each one's *start* offset — the
header's own example is `{ "This" "is" "a" "test" }` → `"Thisisatest"` with
offsets `{ 0, 4, 6, 7 }`, "the length of the last string is just
`s_len - offsets[last]`". So the round-trip test carries `"héllo"`, `""`,
`"日本語"`, `"x"`, `"  padded  "`, `"🦀"` and asserts the runtime's own byte
count (30) rather than only what came back: an empty string exists in the result
*only* as two equal offsets, and a non-ASCII one contributes its UTF-8 byte
length, not its character count (which would be 20).

**Falsified by mutation**, each run with the source mtime stamped forward so no
cached build could answer:

| mutation | result |
|---|---|
| drop the per-element end offset (`end = total`) | 5 red, exit 101 — `["héllo日本語x  padded  🦀", "日本語x…", …]` |
| treat a zero-length run as no element (`if end == start { continue }`) | 5 red, exit 101 — the empty element vanishes in every position |
| write one byte per `char` instead of UTF-8 | 3 red, exit 101 — runtime reports 20 bytes where 30 are expected |

Evidence: `.scripts/04-J_falsify_m1_offsets.out.txt`,
`.scripts/05-J_falsify_m2_empty.out.txt`,
`.scripts/06-J_falsify_m3_nonascii.out.txt`.

**Blast radius.** `onnxruntime::tensor::OrtTensor` and the `tensor::ort_tensor`
module left the public API, so the commit is marked `!`. Nothing in the crate
referenced them — `git grep` finds no live use outside the deleted file itself,
`docs/`, and `third_party/` — and the crate is `publish = false`, so no released
version ever exposed the type. Four `OrtError` variants were added to the
`#[non_exhaustive]` enum: `GetStringTensorDataLength`, `GetStringTensorContent`,
`StringTensorOffsets`, `StringTensorNotUtf8`.

The rank-3 coverage the deleted `OrtTensor` tests carried was not dropped with
them: `from_array_builds_a_rank_three_tensor` and
`from_strings_builds_a_multidimensional_string_tensor` replace it. Gate moved
from 205 passed / 12 ignored to **211 passed / 12 ignored** (−6 `OrtTensor`
tests, +10 unit tests, +2 doctests), all 12 ignored still passing under
`--ignored`.

**One thing deliberately left standing.** The public trait
`TypeToTensorElementDataType` (and `Utf8Data` under it) was `OrtTensor`'s
element-type mapping and now has no in-crate consumer either — only its own unit
tests in `lib.rs`. It is `pub`, so nothing warns about it, and retiring a second
public trait is a separate decision from this one. Recorded here rather than
folded in silently; see **BL-023**.

---

### BL-015 — `ndarray` 0.15 → 0.17 is a breaking change for downstream, shipped under a patch version

**Status:** OPEN — deliberate, and deliberately not hidden
**Area:** `onnxruntime/Cargo.toml`, `onnxruntime/src/lib.rs:163`
**Found:** Plan 2 Task 7 (the dependency pass)

`ndarray` is in this crate's **public API**, not merely an implementation
detail:

* `pub use ndarray;` re-exports the whole crate (`src/lib.rs:163`);
* `Value::from_array` takes an `ndarray::ArrayView`;
* `Value::try_view` returns an `ndarray::ArrayView`;
* `NdArrayTensor` is implemented for `ndarray::ArrayBase`.

Two different major versions of `ndarray` are two different sets of types to
rustc. A downstream crate pinned to `ndarray` 0.15 therefore **cannot** pass its
arrays to this crate after the bump — it gets `expected ArrayView<…>, found
ArrayView<…>`, the mismatched-crate-version error. That is a breaking change,
and the crate's version (`0.0.14`) does not communicate it.

The bump was still made: 0.15 is three minor versions behind and holding it back
would pin every downstream to an old `ndarray` too. What is *not* acceptable is
letting it pass silently, hence this entry and the note in the manifest.

**Fix:** decide the versioning story before any release — either bump this
crate's version to signal the break, or document the required `ndarray` version
in the README's compatibility table.

---

### BL-016 — `model-fetching` is unexercisable: every probed model-zoo URL 404s

**Status:** OPEN — feature left gated off
**Area:** `onnxruntime/src/download/`, `onnxruntime/tests/integration_tests.rs`
**Found:** Plan 2 Task 7

The `model-fetching` feature downloads pre-trained models from the ONNX Model
Zoo. All three URLs probed for this crate return **404**: the zoo reorganised its
layout and the hard-coded URLs under `src/download/vision/` and
`src/download/language/` point at paths that no longer exist.

Consequences:

* `tests/integration_tests.rs` is `required-features = ["model-fetching"]`, so it
  never runs in the default gates — and could not pass if it did.
* The feature *compiles* (it is checked with
  `cargo clippy --workspace --all-targets --features onnxruntime/model-fetching`,
  which exits 0), so the code is not rotting silently; it simply cannot reach
  its data.

The feature is therefore left **off**, which is also its default. Turning it on
would trade a working default build for a broken one.

**Fix:** re-derive the URLs from the current model zoo, or replace the
downloader with a documented "bring your own model file" path and delete the
`AvailableOnnxModel` tree. The second is probably right: a hard-coded URL table
inside a library is a maintenance liability that has already failed once.

---

### BL-017 — a missing `Content-Length` panics the downloader

**Status:** RESOLVED in `b991c20` (*fix(download): return an error instead of
panicking on a missing Content-Length*) — returns
`OrtDownloadError::ContentLengthError` instead of panicking
**Area:** `onnxruntime/src/download.rs`, `onnxruntime/tests/integration_tests.rs`
**Found:** Plan 2 Task 7
**Closed:** header parsing extracted to `parse_content_length` and unit-tested; see below

The downloader read `Content-Length` and panicked if it was absent or
unparseable. Under ureq 2 that was `assert!(resp.has("Content-Length"))`
followed by `.unwrap()`; the ureq 3 port kept the same failure shape with an
`.expect()`, because `has()` no longer exists.

A server that answers with chunked transfer encoding — which is legal, and which
`Content-Length` is not required for — took down the calling process, in a
function whose signature is `Result<PathBuf>` and which therefore looked like it
reported its failures.

**How it was fixed:** the header lookup/parse was extracted out of
`AvailableOnnxModel::download_to` into a standalone
`fn parse_content_length(&ureq::http::HeaderMap) -> Result<usize, OrtDownloadError>`,
which returns `OrtDownloadError::ContentLengthError` — an existing variant the
crate already declared for exactly this purpose but never constructed — instead
of calling `.expect(...)`. No new error mechanism was invented; the crate's own
context-carrying error enum was used as-is. `download_to` now does
`let len = parse_content_length(resp.headers())?;`.

**Falsification:** four unit tests in `onnxruntime::download::tests`
(`cfg(all(test, feature = "model-fetching"))`, since the header type comes from
`ureq`, which is only present under that feature) build a fake `ureq::http::HeaderMap`
directly — no network server — covering: header absent, header present but not
a number, header present but negative (`"-1"`, which looks numeric but does not
parse as `usize`), and header present and well-formed. Before asserting the
fix, the extraction was temporarily reverted in place to the old `.expect(...)`
panic shape and the three negative-case tests were confirmed to **panic**
(`thread '...' panicked at onnxruntime\src\download.rs:74:10: the model-zoo
response must carry a parseable Content-Length`), proving the tests actually
catch the regression rather than passing vacuously. The extraction was then
restored and the same four tests re-run green.

Per `docs/BACKLOG.md` BL-016, `model-fetching` cannot be exercised end to end
(every model-zoo URL 404s) and is off by default, so this fix and its tests do
not run in the default `cargo test --workspace` gate. They were built and run
with `cargo test -p onnxruntime --features model-fetching --lib download::tests`,
and `cargo check`/`cargo clippy --workspace --all-targets --features
onnxruntime/model-fetching` both exit `0` with no new warnings, confirming the
feature-gated code compiles cleanly.

---

### BL-018 — overridable initializers are unreachable, so genuinely optional model inputs cannot be fed

**Status:** RESOLVED in `6365e76` (*feat(session)!: expose overridable
initializers so optional inputs can be fed*)
**Area:** `onnxruntime/src/session.rs` (the `dangerous` module, `Session::run`)
**Found:** Plan 2 final review pass
**Closed:** the fix below, falsified three ways

ONNX Runtime splits a graph's feedable tensors in two. `SessionGetInputCount` /
`SessionGetInputName` report the **required** inputs; `SessionGetOverridableInitializerCount`
/ `SessionGetOverridableInitializerName` /
`SessionGetOverridableInitializerTypeInfo` report the initializers a caller *may*
override at run time — weights, biases, thresholds and anything else the exporter
baked into the model with a default value.

This crate never calls the second family. Consequences:

* `Session::inputs` lists only the required inputs, so an overridable
  initializer is invisible to a caller reading the session.
* `Session::run` validates supplied names against `self.inputs` and returns
  `OrtError::UnknownInputName` for anything else, so an overridable initializer
  cannot be fed even by a caller who knows its name.

The C API accepts both kinds in `Run`'s `input_names` array; the restriction is
this crate's alone. So a model that exposes a tunable — a very common export
shape — cannot have it tuned through this API at all. That is a missing
capability, not an accepted limitation, which is why it is here and not in
`docs/ISSUES.md` (`ISS-005` records the user-visible half and points here).

**Fix:** read the overridable-initializer triple in the same `dangerous` sweep
that reads the inputs, expose them as a separate `Session::overridable_initializers`
field (separate, because they are optional and required inputs are not), and let
`validate_inputs` accept a name from either list while still demanding every
*required* input.

### Resolution — implemented as written above

The fix followed that sketch exactly, so only what it did not say is recorded
here.

**The introspection path was extended, not paralleled.**
`SessionGetOverridableInitializerName` and
`SessionGetOverridableInitializerTypeInfo` have signatures *identical* to their
input counterparts, so `extract_overridable_initializer` reuses
`extract_io_name` and `extract_io` verbatim and inherits their release guards —
`AllocatedName` freeing the allocator's buffer, `TypeInfo` releasing the
`OrtTypeInfo` on every `?` — rather than restating them. A second copy of those
guards would have been a second place for the release to be got wrong.

**Only the count needed a function of its own, and that is the trap.**
`extract_io_count` rejects a count of zero with `"No nodes in model"` — a
defensible reading for inputs and outputs, and simply wrong here, because most
models expose no overridable initializer at all. Sharing it would have made
**every ordinary model fail to load**: a regression far larger than the feature.
This was not reasoned about and left; it was falsified — routing the count
through `extract_io_count` makes
`a_model_with_no_overridable_initializers_loads_and_reports_none` fail with
`InOutCount(Msg("No nodes in model"))`.

**Initializer-named errors, as the BL-013 note asked for.**
`UnknownFeedName { name, inputs, overridable_initializers }`,
`DuplicateInitializerOverride { name }` and
`InitializerShapeMismatch { name, actual, expected }`. `UnknownFeedName` carries
**both** lists because both are feedable; naming only the inputs would have been
true and useless, since the name a caller needs is in the other one.
`InitializerShapeMismatch` is separate from `InputShapeMismatch` because telling
a caller their *input* `optional_input` is the wrong shape, when the model
declares no such input, points at the wrong list.

**Blast radius.** `Session::run` / `run_with_options` now report
`UnknownFeedName` where they used to report `UnknownInputName`, so the fix
commit is marked `!`. `UnknownInputName` is **not** deleted and **not**
unconstructible — `IoBinding::bind_input` still raises it, and there the input
list genuinely is the whole set of acceptable names. That distinction is
documented at both variants.

**What was deliberately left undone.** `IoBinding` still accepts declared inputs
only. Whether ONNX Runtime's `BindInput` would accept an overridable initializer
was **not measured**, and adding the capability on the strength of an assumption
— in the file BL-021 asks not to be disturbed — was not worth it here. So the
two entry points now differ in what they accept, which is stated in
`bind_input`'s errors and in `UnknownInputName`'s documentation rather than left
for a reader to discover.

**Falsification.** The one test that decides the item is
`overriding_the_initializer_changes_the_output`: the same graph, the same
required inputs, run twice, and the results must **differ**. Fixture
`tests/data/optional_inputs_ir4.onnx` (433 bytes, vendored byte-identical from
the submodule at `da9b5e3`; upstream named its graph `ModelWithOptionalInputs`),
`add_output = required_input + optional_input`, initializer default `1.0`:

| run | `optional_input` | `add_output` | `identity_output` (control) |
|---|---|---|---|
| default | not fed | `11.0` | `7.0` |
| overridden | `100.0` | `110.0` | `7.0` |

The default value is pinned *behaviourally* (`10 + 1 == 11`), so the test cannot
drift away from the fixture. Making `run_inner` drop initializer feeds after
validation — "accepted the name, returned `Ok`, kept the default" — turns that
test red with `left: 11.0, right: 110.0`, and forcing the initializer count to
zero (the pre-fix state) turns six of the nine tests red. Both mutations were
run and reverted.

The fixture choice was itself a decision: **56 of the submodule's 874 models**
declare an overridable initializer, and upstream's obvious-looking
`overridable_initializer.onnx` was rejected because every node in it is
`Identity` — the output *is* the fed value, so "the override worked" and "the
value was echoed" would be the same observation and a broken override could pass.

---

### BL-019 — `F16`/`Bf16` carry bits but not numbers: no `f32` conversion, so a FLOAT16 result cannot be read as a number

**Status:** CLOSED in Plan 3 T2-01b — conversion added, exhaustively and
differentially tested
**Area:** `onnxruntime/src/lib.rs` (`F16`, `Bf16`)
**Found:** Plan 3 T2-01 self-review

T2-01 made FLOAT16 and BFLOAT16 *movable* — `Value::from_array` accepts them and
`Value::try_view::<F16>()` hands the buffer back — but the newtypes were storage
only. Their entire API was `from_bits`/`to_bits`. There was no `From<f32>`, no
`ToFloat`, no arithmetic and no ordering, so the first thing a caller does with a
FLOAT16 output — look at the numbers — was something they had to implement
themselves, including subnormals, both infinities and the NaN encodings.

**What closed it (T2-01b), following fix option 1 above:**

| Added | Direction | Exact? | Spelling |
|---|---|---|---|
| `F16::to_f32`, `impl From<F16> for f32` | widen | yes, all 65 536 | plain `From` |
| `F16::from_f32_round_ties_to_even` | narrow | **no** | named constructor |
| `Bf16::to_f32`, `impl From<Bf16> for f32` | widen | yes, all 65 536 | plain `From` |
| `Bf16::from_f32_round_ties_to_even` | narrow | **no** | named constructor |

The asymmetric spelling is the point: widening cannot lose anything, narrowing
loses a great deal, and `From` reads at the call site as "the same value in
another type". No new runtime dependency — the implementation is arithmetic on
`u16`/`u32` bit patterns.

Rounding is IEEE `roundTiesToEven`, which is also what ORT itself does:
`Float16Impl::ToUint16Impl` biases by `0xfff` and adds `mant_odd`
(`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_float16.h:277`-`:286`),
and the bfloat16 half is term-for-term ORT's `U32 += (upper_bits & 1) +
kRoundToNearest` (`:509`, constant at `:368`).

Evidence, in descending order of strength:

1. **Exhaustive round trip.** All 65 536 `F16` patterns (and all 65 536 `Bf16`)
   widen to `f32` and narrow back **bit-exactly** — a self-checking property,
   not a chosen assertion, since widening is provably lossless. Covers both
   zeros, all 1 022 subnormals, both infinities and all 2 046 NaNs.
2. **Differential test against `half` 2.7.1**, a dev-dependency *oracle only*
   (see the comment in `onnxruntime/Cargo.toml`) — an implementation this crate
   did not write. Exhaustive over all 65 536 patterns for widening; the
   structured set (every binary16 and bfloat16 grid point, every exact midpoint
   between neighbours, the named boundaries) plus a 1 000 000-pattern LCG sweep
   of the whole `u32` space for narrowing.
3. **Hand-written tables** for the values derivable from the format itself, and
   four falsification mutations (subnormal renormalisation, ties-to-even in both
   types, the NaN-to-infinity guard), each confirmed to turn the suite red.

The differential test found a real three-way divergence in NaN payload
propagation, which IEEE 754-2019 §6.2.3 leaves implementation-defined:

| | widening | narrowing |
|---|---|---|
| this crate | payload kept verbatim | payload kept; quiet bit forced only if it would otherwise read as infinity |
| `half` 2.7.1 | quiet bit forced | payload kept, quiet bit always forced |
| ORT | payload kept for `Float16` (`:300`-`:310`); `Bfloat16` returns bare `quiet_NaN()` (`:517`-`:518`) | every NaN collapsed to `0x7E00` (`:266`) / `0x7FC1` (`:486`) |

This crate keeps the bits, consistent with `F16` being documented as a storage
type, and because it is what makes the exhaustive round trip exact rather than
exact-for-63 490-of-65 536. Pinned by
`float16_tests::the_one_place_this_crate_deliberately_differs_from_half`.

Fix option 2 (an optional `half` interop feature exposing `From<F16> for
half::f16`) was **not** taken and is not needed for this item; it remains
available and purely additive. Note for whoever picks it up: `half`'s
every-bit-pattern proof is its unconditional `#[derive(FromBytes)]`, which exists
only at `>= 2.7`, so an interop feature would need `half = "2.7"` rather than
`half = "2"`. The dev-dependency added here has no such floor because it is used
as a numeric oracle, not as a soundness argument.

This was never a soundness question. `F16` and `Bf16` were sound as they stood;
this was usability.

---

### BL-020 — `SynchronizeBoundInputs` / `SynchronizeBoundOutputs` are bound in `-sys` but not wrapped

**Status:** RESOLVED in `b5a5ec3` (*feat(io-binding): wrap
SynchronizeBoundInputs/SynchronizeBoundOutputs*) — wrapped, with the deferral's
own objection carried into the documentation rather than answered
**Area:** `onnxruntime/src/io_binding.rs`; bound at
`onnxruntime-sys/src/generated/windows/x86_64/bindings.rs:2991-2995`
**Found:** Plan 3 T2-05/T2-06 self-review
**Closed:** the fix below

`IoBinding` wraps ten of the twelve `OrtIoBinding` members. The two it does not
are the synchronisation barriers, which ONNX Runtime documents as "necessary for
some providers, such as cuda, in case the system that allocated bound memory
operated on a different stream" and as "provider specific and could be a no-op"
(`bindings.rs:2990`). On the CPU execution provider — the only one this crate can
reach, and the only one anything here has been measured against — `SyncProviders`
skips every CPU node (`IOBinding.cc:50-69`), so both calls do nothing.

Wrapping them now would add public API that no test in this repository can
exercise for effect. They belong with the first execution provider that needs
them, which is also the first point at which "did the barrier do anything?" is a
question that can be answered rather than asserted.

### Resolution — wrapped, and the deferral's objection is still true

`IoBinding::synchronize_inputs` / `synchronize_outputs`, each routing its
`OrtStatus` into a dedicated `OrtError::SynchronizeBoundInputs` /
`SynchronizeBoundOutputs`. Named per call, following this module's settled
convention and for the reason `RunWithBinding` is distinct from `Run`: the two
barriers are separate C calls over separate node-info maps
(`IOBinding.cc:71-79`) and one can fail while the other does not.

**The paragraph above was not refuted, and nothing here pretends it was.** No
test in this repository can exercise these calls *for effect*, and the ones
added do not try to. What changed is the judgement about what to do with that
fact: the calls are wired, and the limitation is written into the method
documentation where a caller reads it, instead of being kept out of the API
where only this file records it. `bind_input` already carries the same shape of
statement about `utils.cc:212-217` ("This crate has measured CPU only"), so the
precedent for shipping an honestly-bounded capability was already set here.

**What the test shows, and what it cannot.**
`the_synchronisation_barriers_are_wired_up_and_change_nothing_on_cpu` shows the
vtable slot is reachable in the loaded 1.28.0 runtime, the binding pointer is
accepted, the status is routed rather than dropped, the calls work before any
binding exists and are not one-shot, and the numbers around a run are
bit-identical to a run without them. It shows **nothing whatsoever about
synchronisation**: `SyncProviders` collects only providers that are
`!= kCpuExecutionProvider` (`IOBinding.cc:55`), so on a CPU-only graph the
provider set is empty, the `Sync()` loop (`:60-67`) never runs, and
`Status::OK()` comes back having called nothing. Off-CPU behaviour is
**unverified by this crate** — that sentence is in both method docs, in the test
doc and in the commit message, because a green run here is exactly the kind of
evidence that gets mistaken for more than it is.

The test doc also names two defects it structurally **cannot** catch: an
implementation that swapped the two vtable slots (both no-ops, no observable
difference on CPU), and one that returned `Ok(())` without calling anything —
which is why the falsification below was run rather than relied on being
unnecessary.

**Falsification.** `synchronize_inputs` was made to return `Err` before reaching
the runtime; the test failed with
`SynchronizeBoundInputs(Msg("falsification mutant"))` at exit 101. Reverted, and
the tree checked clean of the mutant afterwards.

---

### BL-021 — a failed `BindInput`/`BindOutput` leaves ONNX Runtime's name→index map inconsistent, so this crate clears the whole side

**Status:** ACCEPTED — worked around; the workaround is observable and documented
**Area:** `onnxruntime/src/io_binding.rs` (`bind_input`, `bind_output`,
`bind_input_output`, `bind_output_to_device`); upstream
`onnxruntime/core/session/IOBinding.cc:14-42`, `:90-104`
**Found:** Plan 3 T2-05 design

`IOBinding::BindInput` inserts into `mapped_feed_names_` **before** it can fail:

```cpp
auto it = mapped_feed_names_.emplace(name, feed_names_.size());   // :15
...
ORT_RETURN_IF_ERROR(utils::CopyOneInputAcrossDevices(...));       // :33  <- can return
add_or_replace(new_mlvalue);                                      // :34
```

If the copy fails, the map holds `name -> feed_names_.size()` while `feeds_`
never grew. A **later** successful bind of the same name then takes the
`it.second == false` branch and writes `feeds_[index]` at an index one past the
end. The `ORT_ENFORCE` at `:39` that would have caught the divergence is never
reached on the failing path.

This crate does not rely on that not happening. Every bind that the runtime
rejects is followed by `ClearBoundInputs` / `ClearBoundOutputs`, which reset the
name vector, the value vector and the map together (`:44-48`, `:106-111`), and
the corresponding retained `Value`s are released. The cost is that an unrelated
binding of the same kind is discarded along with the failed one; that is stated
in `bind_input`'s and `bind_output`'s `# Errors` sections, and it is observable —
`input(name)` returns `None` afterwards.

The realistic cause of a rejected bind, a name the graph does not declare, cannot
reach the runtime at all: names are checked against the session's own input and
output lists first and reported as `UnknownInputName` / `UndeclaredOutput`
(`tests/io_binding.rs::a_name_the_model_does_not_declare_is_refused`). What is
left is device-copy failure, which no CPU-only configuration can produce, so the
clearing path has **not** been observed firing. That is worth saying plainly:
the workaround is reasoned from the upstream source, not measured.

Not filed as a bug against this crate, because the crate's behaviour is correct;
it is filed here so that a future reader knows why the clearing exists and does
not "simplify" it away.

---

### BL-022 — `BoundOutputs` cannot yield owned `Value`s, so an `IoBinding` decode loop copies

**Status:** OPEN — deferred; **the obvious fix is not blanket-sound**, see below
**Area:** `onnxruntime/src/io_binding.rs` (`BoundOutputs`)
**Found:** Plan 3 final review

`BoundOutputs` hands out `&Value` and nothing else: `get`, `iter`, `Index` and
`IntoIterator for &BoundOutputs` all borrow. There is no `into_values()`, no
`remove(name)`, no owned form at all. `Outputs` — the plain `Session::run`
result — *does* let a caller take ownership (`decode.rs` feeds one run's
`present_N` straight back in as the next step's `past_N`, moving them).

So a decode loop written on `IoBinding` has to **copy** each output it wants to
carry forward, where the same loop on `Session::run` moves it. That is the
capability gap, and it is real: the type built specifically for persistent
decode bindings is the one that cannot hand a tensor forward.

#### Why the obvious fix is not blanket-sound

The obvious fix is `fn into_values(self) -> Vec<Value>`, moving the `Value`s out.
It is sound for *some* of the entries and unsound for others, and the type does
not currently distinguish them:

* For an output bound with **`bind_output_to_device`**, the runtime allocated the
  tensor. The `OrtValue` `GetBoundOutputValues` returns owns its own storage,
  and handing it out as a `Value` is exactly what `Session::run` already does
  with an inference output. Sound.
* For an output bound with **`bind_output`** or **`bind_input_output`**, the
  runtime wrote into a buffer *this crate* supplied — the `Box<Vec<T>>` inside
  the `Value` that `IoBinding::retained` owns. The returned `OrtValue` points
  **into that buffer** and does not own it
  (`CreateTensorWithDataAsOrtValue` only borrows: "`ReleaseValue` won't release
  `p_data`", `onnxruntime_c_api.h:1894`). A `Value` handed out from there would
  be a pointer into memory owned by the binding, and it would outlive that
  memory the moment the binding is dropped, `clear_outputs()` is called, or the
  same name is rebound — **use-after-free, from entirely safe code**.

Today the `'b` borrow on `BoundOutputs<'b>` is what prevents that, and it
prevents it uniformly by preventing *everything*. That is why the borrow is
there, and why removing it wholesale is not a simplification.

A real fix has to distinguish the two cases. Sketches, none implemented:

* Track per bound-output name which of the two kinds it is (the binding already
  knows — `retained` holds a tensor for one kind and not the other), and offer
  `take(name) -> Result<Value>` that succeeds only for the runtime-allocated
  kind and returns a named error for the other.
* Or offer `into_owned()` that *copies* explicitly, so the copy is at least
  visible at the call site instead of being written out by hand at every one.

**This reasoning exists nowhere else in the tree**, which is the main reason for
this entry: a future task told only "make `BoundOutputs` yield owned values"
would write `into_values()`, watch the whole suite pass — nothing currently
binds an output *and* drops the binding while holding a result — and ship a
use-after-free.

These are decisions, not defects. They are written down so the next reviewer to
notice one lands on the decision instead of re-opening it.

---

### BL-023 — `TypeToTensorElementDataType` outlived its only consumer, exactly as `OrtTensor` did

**Status:** OPEN — public, so nothing warns; a separate decision from BL-014
**Area:** `onnxruntime/src/lib.rs` (`TypeToTensorElementDataType`, `Utf8Data`)
**Found:** BL-014 (`6099096`)

`TypeToTensorElementDataType` is the *wider* of the crate's two element-type
mappings: unlike the `unsafe trait TensorElement` it also covers Rust's string
types, and its `try_utf8_bytes` exists so that a `String`/`&str` element could be
handed to `FillStringTensor`. It had exactly one consumer — `OrtTensor` — and
BL-014 deleted that.

What is left is the same situation BL-014 described one type earlier: a public
item kept alive by nothing but its own unit tests
(`element_type_tests`, `float16_tests` in `lib.rs`). It differs from `OrtTensor`
in one way that matters — it is `pub` and carries no `#[allow(dead_code)]`, so
the compiler is silent about it and there is no warning nagging anyone to act.

It is **not** deleted here on purpose. `Value::from_strings` does not use it:
strings arrive as `&[S] where S: AsRef<str>`, which is a stronger and simpler
bound than "a type that might be able to yield UTF-8 bytes", and the ONNX type is
`ElementType::String` by construction rather than by asking a trait. So the trait
is now a mapping with no mapper. Removing it is a second public-API break and
deserves its own decision rather than being folded into BL-014's.

**Fix (when taken):** delete `TypeToTensorElementDataType`, `Utf8Data` and their
impls, keeping `TensorElement` as the single element-type mapping; move whatever
of `element_type_tests` still asserts something about `ElementType` onto
`TensorElement`. Mark the commit `!`.

---

### BL-006 — `links = "onnxruntime"` names a native library the crate no longer links

**Status:** ACCEPTED — see `docs/ISSUES.md` **ISS-003** for the full record

Kept deliberately for the *other* guarantee Cargo attaches to `links`: at most
one package in a dependency graph may claim a given native library. ONNX
Runtime's `Env` is process-global, so two independently-vendored copies of these
bindings in one binary is a bug, and `links` is the only mechanism that turns it
into a build error rather than a runtime surprise. Flagged by two independent
reviewers; the criticism is correct on its own terms and the key was kept anyway
as an explicit human decision.

---

### BL-007 — `candidates()` appends the bare name after an explicit candidate, which is unreachable

**Status:** ACCEPTED — no user-visible consequence
**Area:** `onnxruntime-sys/src/loader.rs` (`candidates`)

When `ORT_DYLIB_PATH` is set and non-empty, the returned list still has the bare
platform name after it — but since explicit failures became fatal, that second
entry can never be tried. The list therefore no longer means "what will be
tried"; it means "what is known about, in priority order".

Kept because the ordering rule (explicit beats implicit) is what the function
exists to express, and it stays correct when further sources are added. The only
place the difference is observable is `LoadError::NotFound { tried }`, which
lists candidates and is not reachable from the explicit path.

---

### BL-008 — the smoke tests exercise ORT's process-global `Env` concurrently, and map a second ORT image

**Status:** ACCEPTED — supported by ORT; recorded as the first place to look if the gate goes intermittent
**Area:** `onnxruntime-sys/tests/session_smoke.rs`, `onnxruntime-sys/tests/loader.rs:226-285`

Two things happen at once under libtest's thread pool:

1. Both smoke tests create and release an `OrtEnv` concurrently. ORT refcounts
   the environment internally, so this is supported rather than a race.
2. `tests/loader.rs::a_bare_library_name_reports_the_file_the_os_resolved` copies
   the runtime to `ort_bare_name_probe.dll` beside the test binary and loads it,
   so a **second ONNX Runtime image** is mapped into the same process. The
   distinct filename is deliberate — Windows resolves a path-less name against
   already-loaded modules by base name, so reusing `onnxruntime.dll` would let a
   sibling test's mapped runtime answer and the OS search under test would never
   run.

If the test gate ever goes intermittent, **look at the second mapped image
first** — ahead of `CreateEnv`. Two ORT images in one process is the more unusual
condition of the two.

Side effect worth knowing: it leaves a ~10 MB copy of the DLL in
`target/debug/deps` on every run.

---

### BL-009 — ~90 lines of session setup duplicated between the two smoke tests

**Status:** ACCEPTED — a decision, not an oversight
**Area:** `onnxruntime-sys/tests/session_smoke.rs`

The environment / session-options / session / allocator sequence is written out
twice. A reviewer explicitly recommended *not* factoring it out: for a
proof-of-life gate, each test should read as one linear C-API sequence a human
can check against the ONNX Runtime documentation, with no helper whose own
correctness would itself need proving.

Recorded so the duplication is legible as a choice. If the file grows a third
test, revisit.

---

### BL-010 — the "a 1.17 runtime cannot reach the deep vtable" discrimination is unfalsifiable here

**Status:** ACCEPTED — already stated honestly in the module doc
**Area:** `onnxruntime-sys/tests/session_smoke.rs` (module documentation)

The second smoke test reaches far down a 424-entry vtable
(`CreateTensorWithDataAsOrtValue`, `Run`, `GetTensorMutableData`, shape arrays)
that metadata-only calls never touch. It is tempting to say that is what would
have caught the historical 1.17 substitution — but it cannot be shown here,
because the loader's version floor refuses 1.17 inside `sys::runtime()` before
either test body runs.

The module doc says exactly this and claims only what is shown. No change is
wanted; the entry exists so the claim is not quietly re-inflated later.

---

### BL-011 — falsification runs live in gitignored `.scripts/`

**Status:** ACCEPTED — partially mitigated
**Area:** `.scripts/` (gitignored), `onnxruntime-sys/src/loader.rs` unit tests

Every falsification performed on this branch — bogus `ORT_DYLIB_PATH` → 101,
System32 ORT 1.17.1 → 101, one perturbed input value → 101, version gate forced
to 1.29 → 101, both discipline lints proven to fail the build — was run from
`.scripts/`, which is gitignored. Nothing committed re-runs them, so a regression
in those behaviours would not fail a future `cargo test`.

Mitigation, in committed form: the unit tests in `onnxruntime-sys/src/loader.rs`
cover the load-policy behaviours (the version floor via `load_with_api_version`,
bare-name resolution via `kernel32.dll`, explicit-is-fatal), and
`tests/loader.rs` covers the end-to-end reporting property.

Note the scope of the exception introduced by this review pass:
`scripts/fetch-ort-runtime.ps1` (no dot) is **tracked**, because it is a
prerequisite for running the suite at all. `.scripts/` stays ignored, because
those are genuine per-run audit artifacts.

---

### BL-012 — an empty `ORT_DYLIB_PATH` is treated as "not configured"

**Status:** ACCEPTED — conventional behaviour; the false claim about it was corrected
**Area:** `onnxruntime-sys/src/loader.rs:546-551`, `.cargo/config.toml`

`candidates()` skips `ORT_DYLIB_PATH` when it is set but empty, so the bare-name
candidate runs and the OS search path is consulted. That is the one remaining
"the variable is set, and the OS search still happens" case.

Treating an empty value as unset is the conventional reading and is kept.

What was wrong was the *description*: `.cargo/config.toml` asserted that setting
`ORT_DYLIB_PATH` "at all" makes the path final and that it never falls through to
the OS search path. Because Cargo's `force = false` will not override an
empty-but-present shell variable, that config file's own mechanism could produce
the case its comment said could not happen. The comment now matches
`src/loader.rs:12-13` ("if set and non-empty"). No logic changed.
