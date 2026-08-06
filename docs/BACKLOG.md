# Backlog

<!-- rev:002 (RFC 3339) 2026-08-06T04:31:55Z -->

Deferred work and accepted trade-offs surfaced by review. **Defects** that should
simply be fixed belong in `docs/BUGS.md`; **limitations** accepted on purpose or
imposed by the platform belong in `docs/ISSUES.md`.

This file exists because these findings were previously recorded only in a
gitignored scratch ledger (`.superpowers/sdd/progress.md`), which would have
evaporated on merge. A finding is committed when it is found.

Every entry below came out of the whole-branch review of
`feat/ort-1.28-foundation` (Plan 1, the `onnxruntime-sys` ORT 1.28 foundation)
and carries that review's triage: **fix in Plan 2**, or **accepted and
recorded**.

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

**Status:** OPEN — one command settles it
**Area:** `Cargo.toml:19` (`[workspace.package]`)
**Found:** Task 5 self-review

The workspace claims an MSRV of 1.85 (edition 2024's floor) while
`rust-toolchain.toml` pins 1.96.0. Nothing has ever compiled this crate with
1.85, so the claim is untested.

Under `resolver = "3"` this is not merely cosmetic: the resolver is
MSRV-aware and uses `rust-version` when selecting dependency versions, so a
wrong floor changes what gets resolved, not just what the manifest asserts.

**Fix:** run `cargo +1.85 check --workspace` and either keep the field because it
passes, raise it to the version that does, or drop the field entirely.

---

### BL-005 — the excluded `onnxruntime` safe crate does not compile, and its manifest has no `publish` key

**Status:** OPEN — owned by Plan 2
**Area:** `onnxruntime/`
**Found:** Task 5 review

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

**Fix:** both belong to the Plan 2 rebuild. Fact 2 is a one-line addition and
should not wait for fact 1 if the crate is touched for any other reason.

---

### BL-013 — `OrtError::NonMatchingDimensions` and `NonMatchingDimensionsError` are now unconstructible

**Status:** OPEN — public surface with no producer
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

---

### BL-014 — `OrtTensor` survives only for string tensors, which `Value` cannot build

**Status:** OPEN — transitional type kept on purpose
**Area:** `onnxruntime/src/tensor/ort_tensor.rs`, `onnxruntime/src/value.rs`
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

---

## Accepted and recorded

These are decisions, not defects. They are written down so the next reviewer to
notice one lands on the decision instead of re-opening it.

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
