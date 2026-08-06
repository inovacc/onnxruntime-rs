# Bugs

<!-- rev:010 (RFC 3339) 2026-08-06T23:02:10Z -->

Known **defects** — behaviour that is wrong and should be fixed. Constraints
accepted on purpose, or imposed by the platform, belong in `docs/ISSUES.md`.

Records are kept after they are fixed rather than deleted: a finding is
committed when it is found, and the fix is part of the record.

---

## BUG-001 — `Runtime::path()` reported the *requested* name, not the resolved file, when the OS search path won

**Status:** RESOLVED in `7ab0ffc` (*fix(sys): report the library file the OS mapped, not the name requested*)
**Area:** `onnxruntime-sys/src/loader.rs`
**Found:** Task 3 (dynamic loader), while observing the `ORT_DYLIB_PATH`-points-at-nothing path
**Resolved:** Task 3 fix pass 1
**Filed as:** originally recorded as ISS-001 in `docs/ISSUES.md`; moved here in fix pass 2 because it was a defect, not a limitation

### What happened

The loader tries candidates in order: `ORT_DYLIB_PATH`, then the platform's bare
library name (`onnxruntime.dll` on Windows). It recorded the candidate string it
handed to the OS as `Runtime::path()`.

When the first candidate won, that string is a full path and `path()` named the
exact file — which is the behaviour the design requires.

When the **bare name** won, the OS loader performed its own search and could load
a file from anywhere on the search path. `path()` then reported only
`"onnxruntime.dll"`, and a `LoadError` raised against that candidate said
`onnxruntime.dll serves ONNX Runtime C API v17, ...` without saying *which*
`onnxruntime.dll`.

This was observed for real on the development machine: with `ORT_DYLIB_PATH` set
to a nonexistent file, the bare-name fallback resolved to
`C:\WINDOWS\system32\onnxruntime.dll` (ONNX Runtime 1.17.1) — precisely the DLL
whose silent substitution this crate's dynamic-loading design exists to prevent.

The project's stated invariant is that the loader reports exactly which file it
loaded. On that path it did not, which is why this is a defect rather than an
accepted limitation.

### Why it was never a correctness problem

The **API-version floor caught it.** The 1.17.1 runtime was refused, loudly, with
the version it does serve:

```
onnxruntime.dll serves ONNX Runtime C API v17, but this build requires v28.
Install an ONNX Runtime that serves C API v28 or newer.
```

So the wrong runtime could not be *executed*. What was missing was only the last
mile of diagnosis: the message told you the version, not the file path.

### Why it was deferred when found

Recovering the resolved path requires asking the OS which file it picked —
`GetModuleFileNameW` on the module handle, on Windows. That needs either a new
dependency (`windows-sys`) or a hand-written `extern "system"` block, and a way
to reach `libloading`'s raw handle. Both were worth doing deliberately rather
than as a side effect of the loader task.

### Workaround (while it was open)

Set `ORT_DYLIB_PATH` explicitly. It is the first candidate, and when it is used
`path()` is exact.

---

### Resolution

Fixed as sketched, with one deliberate widening: the resolution happens for
**every** load, not only for the bare-name candidate, and it happens *before* any
error is raised. A relative `ORT_DYLIB_PATH`, a symlink, or a `..` in the path is
just as capable of hiding which file is executing as a bare name is, and the
messages that matter most are the failures.

What changed in `onnxruntime-sys/src/loader.rs`:

- `resolve_loaded_path` runs immediately after `Library::new` succeeds. On
  Windows it takes the `HMODULE` out of `libloading::os::windows::Library` and
  calls `GetModuleFileNameW`, growing the buffer on truncation (the API returns
  `nSize` and sets `ERROR_INSUFFICIENT_BUFFER` instead of reporting the size it
  needs, so a single fixed buffer would silently return half a path).
  `GetModuleFileNameW` is declared in a hand-written `extern "system"` block —
  it is a kernel32 symbol, not an ONNX Runtime one, so no `windows-sys`
  dependency was added and the "one ORT symbol by name" invariant is untouched.
- `Runtime::path()` and `LoadError::{MissingSymbol, NullApiBase, ApiVersion}`
  now carry that resolved file. `LoadError::Dlopen` still carries the requested
  string, because nothing was mapped and the request is the whole fact.
- If the OS query fails, the load still succeeds with the requested name —
  knowing less beats not loading — but the fallback is **visible**, not silent:
  `Runtime::path_source()` returns `PathSource::Requested` instead of
  `PathSource::Os`, `Debug` prints it, and a warning goes to stderr.
- Non-Windows resolution is deferred by decision (Windows first). Those targets
  report `PathSource::Requested`, which is honest rather than misleading.

The observation that opened this bug now reads:

```
C:\WINDOWS\SYSTEM32\onnxruntime.dll serves ONNX Runtime C API v17, but this
build requires v28. Install an ONNX Runtime that serves C API v28 or newer.
```

instead of naming only `onnxruntime.dll`.

Covered by two tests, each proven able to fail against the pre-fix behaviour:

- `loader::tests::a_bare_name_resolves_to_the_file_the_os_mapped` — the
  mechanism, using `kernel32.dll`, so it needs no ONNX Runtime at all.
- `tests/loader.rs::a_bare_library_name_reports_the_file_the_os_resolved` — the
  end-to-end property through `Runtime::path()`, staging a copy of the runtime
  next to the test binary so bare-name resolution is deterministic rather than
  at the mercy of what a given machine has installed.

### Follow-up left open

Reaching this observation now requires deliberately clearing `ORT_DYLIB_PATH`:
since fix pass 2, an explicitly named library that fails to load is fatal and the
bare-name fallback is not tried at all. See ISS-002 in `docs/ISSUES.md` for the
search-order limitation that remains on the bare-name path itself.

---

## BUG-002 — `documentation` in `onnxruntime-sys/Cargo.toml` points at a different crate

**Status:** RESOLVED in fix pass 1 (Task 5 review)
**Area:** `onnxruntime-sys/Cargo.toml`
**Found:** Task 5 (edition and dependency migration), self-review
**Resolved:** Task 5 fix pass 1 — the `documentation` line was deleted

### What is wrong

The manifest carries:

```toml
documentation = "https://docs.rs/onnxruntime-sys"
```

That URL serves the **upstream published** `onnxruntime-sys` — version 0.0.14
against ONNX Runtime 1.8, with the linked-not-loaded design this fork exists to
replace. It is not documentation for this code.

The field is also unreachable from this crate's own side: `publish = false`, so
this crate is never uploaded and never gets a docs.rs page of its own. So the
link cannot become correct by waiting; it is a pointer at someone else's crate
that happens to share a name.

Nothing breaks — the field is metadata that only a reader of the manifest or a
registry front-end consumes, and there is no registry here. The defect is that a
reader following it is sent to a description of different software.

### Why it was not just fixed

Two reasons, both about who gets to decide:

1. The Task 5 brief specified this `[package]` block field-for-field, including
   this line. Silently deviating from a brief on a field that asserts crate
   *identity* is the wrong default even when the deviation looks obviously right.
2. The right replacement is a decision, not a lookup: drop the field, point it at
   the repository, or point it at a docs location this project intends to publish
   later. `authors` has the same shape of question — it still names only the
   original upstream author, which is correct attribution for a fork but says
   nothing about who maintains it now.

### Fix when decided

Either delete the `documentation` line, or set it to whatever location this
project will actually serve its docs from. One line either way.

### Resolution

The `documentation` line was deleted from `onnxruntime-sys/Cargo.toml`. The
crate is `publish = false`, so the field served nothing, and deleting needs no
decision about crate identity — unlike `authors`, which stays open (see above:
it still names only the original upstream author, a separate question about
current-maintainer attribution, not about a broken link). `homepage` is
unaffected and continues to point at the real `inovacc` repository.

---

## BUG-003 — `assert_not_null_pointer` reports the opposite of what happened

**Status:** RESOLVED in `be5c681` (*fix(onnxruntime): assert_not_null_pointer reported the inverse of what happened*)
**Area:** `onnxruntime/src/error.rs` (`assert_not_null_pointer`)
**Found:** Plan 2 Task 6 (`Session::run` and the RAII sweep), while deleting its
sibling `assert_null_pointer`

### What is wrong

```rust
pub(crate) fn assert_not_null_pointer<T>(ptr: *const T, name: &str) -> Result<()> {
    (!ptr.is_null())
        .then(|| ())
        .ok_or_else(|| OrtError::PointerShouldBeNull(name.to_owned()))
}
```

The function asserts that a pointer is **not** null, and on failure returns
`OrtError::PointerShouldBeNull` — "`{0}` pointer should be null". The correct
variant, `PointerShouldNotBeNull`, exists two lines away in the same enum and is
what the message should be.

So a session that fails because ONNX Runtime handed back a null `OrtSession`
reports "Session pointer should be null", which is the reverse of the truth and
sends a reader looking for a bug in the opposite place.

### Blast radius

Message only. The assertion still fires on exactly the right condition, and the
call is still an early return with the right control flow. Nothing computes a
different answer. Nine call sites are affected (`session.rs` ×6, `memory.rs` ×1,
`tensor/ort_tensor.rs` ×3 — the count is of `assert_not_null_pointer` calls, all
of which route through this one expression).

### Why it was not fixed in Task 6

Task 6's scope is `Session::run`, `outputs.rs`, and the RAII sweep. This
expression is reached from `memory.rs` and `tensor/ort_tensor.rs` as well, both
outside that scope, and the task's guardrails are explicit about not widening.
Recorded here rather than fixed silently.

### Fix

One line: `PointerShouldBeNull` → `PointerShouldNotBeNull`. After it,
`PointerShouldBeNull` has no constructor left anywhere in the crate — decide
then whether the variant stays as public API or goes.

---

### Resolution

The one line was changed, and three things were done around it.

**The variant went.** `PointerShouldBeNull` is deleted. This expression was its
only constructor, and its honest sibling `assert_null_pointer` — the function
that could have produced it truthfully — was already removed in Plan 2 Task 6.
Keeping it would have left a `pub` variant a caller can match on and never
reach, which is exactly the defect `docs/BACKLOG.md` BL-013 records for
`NonMatchingDimensions`. `OrtError` is `#[non_exhaustive]` and the crate is
`publish = false`, so the removal is a smaller break than it looks.

**The shape changed.** The body is now an `if` rather than
`(!ptr.is_null()).then(|| ()).ok_or_else(...)`. With the predicate and the error
name on separate lines of one expression, the two can disagree while neither
line looks wrong on its own — which is how this survived review.

**The branch is now exercised.** `error::assert_tests` adds two tests. The one
that matters enters the failing path and compares the *rendered string*, not
just the variant, because the string is what a reader sees:

```
assert_eq!(err.to_string(), "Session pointer should not be null");
```

Falsified by reintroducing the old variant and the inverted arm — the exact
pre-fix code — which turns it red with
`expected PointerShouldNotBeNull("Session"), got PointerShouldBeNull("Session")`
(`.scripts/12-G_falsify.out.txt`, mutation F1).

That the branch had **no test at all** is as much the finding as the message
was. A wrong string on a path nothing enters costs nothing until it is entered
for real, at which point it costs a debugging session — so "which diagnostics
has anything ever actually seen?" is worth asking of the rest of the crate too.

### Was the same inversion anywhere else?

**No — this was the only one.** Swept every refusal in the safe crate that
reports on a pointer or a predicate:

* every other null refusal already names the null path correctly —
  `NonNull::new(...).ok_or_else(PointerShouldNotBeNull)` in `value.rs` (×5),
  `session.rs` (×3), `io_binding.rs` (×3, two of them explicit `is_null()`
  branches) and `run_options.rs` (×2);
* the two remaining `bool::then(...).ok_or...` predicates both match their
  errors: `(num_nodes != 0) → InOutCount("No nodes in model")`
  (`session.rs:1668`) and `(type_sys != …UNDEFINED) → UndefinedTensorElementType`
  (`session.rs:1828`).

**One nearby finding, not fixed here and not an inversion.**
`OrtError::CreateCpuMemoryInfo` carries `#[error("Failed to get dimensions: {0}")]`
(`error.rs:70-72`) — a copy of the message on `GetDimensions` two variants above
it. It is misdescription rather than contradiction: a caller told "failed to get
dimensions" when `CreateCpuMemoryInfo` failed looks in the wrong place, but not
in the *opposite* place. It is recorded here rather than as its own entry
because this pass was scoped to three named items; it wants a variant-by-variant
audit of the `#[error]` strings, which is a separate piece of work.

**That nearby finding was fixed shortly afterwards, in `d6a0328`** (*fix(onnxruntime):
CreateCpuMemoryInfo reported GetDimensions's message*). The variant now reads
`#[error("Failed to create CPU memory information: {0}")]` (`error.rs:80-81`).
Only the string was ever wrong — the variant, its one construction site
(`MemoryInfo::new`) and every path to it were correct, so no behaviour changed.
It is recorded here rather than as its own `BUG-` entry because it is the same
defect class this bug is about, found by the same sweep, and a reader arriving at
the paragraph above should not be left thinking it is still outstanding. The
variant-by-variant audit of the remaining `#[error]` strings is still **not**
done.

Two corrections to this entry's own text, for the record: the blast-radius
paragraph says "Nine call sites" and then lists ten (`session.rs` ×6 +
`memory.rs` ×1 + `tensor/ort_tensor.rs` ×3). Ten is right. Note that
`tensor/ort_tensor.rs` no longer exists — `6099096` deleted it when `Value` took
over string tensors (`docs/BACKLOG.md` BL-014) — so the ten-call-site count
describes the tree as it stood when this was fixed, not as it stands now.

---

## BUG-004 — `sequential_environment_creation` asserts an allocator coincidence and is flaky

**Status:** RESOLVED in `4f9e480` (*fix(onnxruntime): assert the environment lifecycle, not an allocator coincidence*)
**Area:** `onnxruntime/src/environment.rs:332-352`
**Found:** Plan 3 Task T2-03 (`Value::from_vec` / `try_view_mut`), in the first
`cargo test --workspace -- --ignored` after a `cargo clean` rebuild

### What is wrong

```rust
let mut prev_env_ptr = G_ENV.env_ptr();
for i in 0..10 {
    let env = Environment::builder()...build().unwrap();
    let next_env_ptr = G_ENV.env_ptr();
    assert_ne!(next_env_ptr, prev_env_ptr);   // environment.rs:347
    ...
}
```

Each `Environment` is dropped at the end of its iteration, so the next
`CreateEnv` is free to receive the address the previous one just released. The
assertion is therefore not a property of the code under test — it is a bet that
the allocator will *not* reuse a block it has just freed, which is the thing
allocators are designed to do.

### Evidence

Observed once, failing at `environment.rs:347`
(`.scripts/01-E_ignored_and_audit.out.txt`). On the same working tree it then
passed six consecutive runs — three isolated, three through
`cargo test --workspace -- --ignored` — and it passed twice on `HEAD` with the
working tree stashed, which is what establishes it is not a regression from
T2-03 (`.scripts/02-E_baseline_ignored_on_head.out.txt`,
`.scripts/03-E_recheck_ignored_on_worktree.out.txt`).

### Blast radius

Test-suite reliability only; the test is `#[ignore]`d, so the default
`cargo test` never runs it. Nothing in the library depends on two `OrtEnv`
pointers differing. The cost is that the *ignored* suite cannot be trusted as a
gate signal until this is fixed — a red run here means nothing until someone
re-runs it.

### Why it was not fixed here

T2-03's scope is `onnxruntime/src/value.rs`; `environment.rs` is outside it and
the task's guardrails are explicit about not widening. Recorded rather than
fixed silently.

### Fix

Assert the property the test is actually about — that each iteration produces a
live, non-null environment carrying the name it was built with — and drop the
pointer-inequality bet. Holding all ten environments alive at once would also
make the pointers genuinely distinct, if distinctness is the intended claim.

---

### Resolution

The first half of that fix was taken. **The second half is wrong, and the
correction is the part of this entry worth reading**: holding all ten
environments alive does not make the pointers distinct, it makes them *identical*.
`Environment` is a process-wide singleton — a `build()` while another
`Environment` is alive takes the "already initialized, reusing it" branch of
`Environment::new` and hands back the **same** pointer, which is exactly what
`concurrent_environment_creations` pins. So no arrangement of this test can
assert address inequality and be right; the assertion was deleted rather than
repaired.

#### How flaky it really was

The entry above recorded one observed failure and six subsequent passes, which
understates it. Running the test binary 50 times in a row on the development
machine (`.scripts/09-G_measure_flake_before.out.txt`) failed **13 times — a 26%
failure rate**, every one of them at `environment.rs:347` with the same address
printed on both sides of the `assert_ne!`. A test that red-lights a quarter of
the time is not a rare flake; it is a signal that trains a reader to re-run
rather than look.

After the fix, **200 consecutive runs pass**
(`.scripts/11-G_measure_flake_after.out.txt`).

#### What it asserts now

Per iteration, the two halves of the create/destroy cycle:

1. **before the build** — the singleton pointer is null and the `Arc` is
   unreferenced, so the previous iteration's `Drop` really released it;
2. **after the build** — non-null and referenced, and the returned `Environment`
   reads the same pointer the singleton holds;
3. **the name is this iteration's name.** This is the one with teeth. Only the
   branch of `Environment::new` that actually calls `CreateEnvWithCustomLogger`
   records the name; the reuse branch leaves the previous name in place and
   merely warns. A `build()` that silently reused iteration *i-1*'s environment
   would therefore report iteration *i-1*'s name here — which is the failure the
   deleted `assert_ne!` was reaching for, spelled as something the code
   guarantees instead of something the allocator happens to do.

Plus, after the loop, that the tenth `Drop` left the singleton clear.

#### Falsification

Two mutations, each confirmed to turn the test red before being reverted
(`.scripts/12-G_falsify.out.txt`):

* deleting `environment_guard.env_ptr = AtomicPtr::new(...)` from
  `Environment::drop` → *"iteration 1: the previous iteration's Drop did not
  clear the singleton"*;
* deleting `environment_guard.name = name` from the create branch of
  `Environment::new` → *"iteration 0: this build reused an earlier environment
  instead of creating one"*, `left: "uninitialized"`.

Neither is reachable by the allocator, which is the point: both failures are
about what this code does.

#### Still `#[ignore]`d

Deliberately, and unchanged: the bare `#[ignore]` gained a reason string but the
test stays out of the default gate. It is a lifecycle probe over ten
create/destroy cycles of a process-global object, and `env_is_initialized`
already gates one cycle of the same property in the default suite. The test
counts are therefore unchanged at 12 ignored — what changed is that the ignored
suite's signal is now worth reading.

---

## BUG-005 — the ignored probes built submodule fixture paths they never canonicalized, so a deep clone made present files unopenable

**Status:** RESOLVED in `464972e` (*fix(tests): canonicalize submodule fixture paths so MAX_PATH stops hiding present files*)
**Area:** `onnxruntime/tests/contract_probes.rs::submodule_model`,
`onnxruntime/tests/io_binding.rs::an_in_place_kv_cache_through_one_binding`
**Found:** fresh-clone verification of v0.1.0
(`.superpowers/sdd/fresh-clone-verification-v010.md` §3), which cloned into a
deep-but-legal scratchpad path and got `cargo test --workspace -- --ignored`
= exit **101**, 11 passed / 1 failed.

**This is not ISS-004, and ISS-004 stays open.** ISS-004 is about files that
never reach disk during `git submodule update --init`. This is the opposite
case: the file is on disk, intact, at a path shorter than `MAX_PATH`, and the
crate still cannot open it.

### What was wrong

```rust
Path::new(env!("CARGO_MANIFEST_DIR"))
    .join("../third_party/onnxruntime")   // contract_probes.rs:749
    .join(relative)
```

Two independent defects compound here, and only the second one actually bites:

1. **The `..` is never resolved.** `Path::join` is string concatenation, so the
   `\onnxruntime\..` round-trip is carried in the value all the way to the C
   API — 15 characters of pure detour. `io_binding.rs` built the same detour a
   different way (`.join("..").join("third_party")...`).
2. **Nothing canonicalizes.** The path reaches `CreateSession` as a plain
   UTF-16 string (`session.rs:222-253`; the raw probes do the same through
   `RawSession::open`), and ONNX Runtime opens it under Win32's ordinary rules,
   where 260 characters is a hard refusal.

What makes it a *hiding* bug rather than a merely long-path bug is that Rust
disagrees with the C API about whether the file exists. `std::fs` rewrites long
paths into the `\\?\` verbatim form before every syscall, so `Path::exists`
answers **true** — every one of these probes asserts `model.exists()` first, and
that assertion passed — and then ONNX Runtime reports:

```text
Load model from ...\onnxruntime\../third_party/onnxruntime\onnxruntime/test/
python/transformers/test_data/models/gpt2_past.onnx failed. File doesn't exist
```

for a file that measurably does.

### Blast radius — worse than the one failing test it was found by

The verification saw **one** casualty, `q4_gpt2_past_step_ceiling`, because its
relative path is the longest. The mechanism is a function of clone depth, so a
slightly deeper clone takes more of the suite with it. Reproduced at a
180-character workspace root (§ Reproduction below): **three** ignored tests
fail, and one of them is
`io_binding.rs::an_in_place_kv_cache_through_one_binding` — which
`README.md` and `docs/ISSUES.md` both name as the **sole** evidence that
ISS-006's aliasing half is closed.

That is what makes this more than a test-hygiene defect. `BUG-004` established
that the `#[ignore]`d suite carries evidence the five standing gates do not:
all four T2-00 contract answers, and ISS-006's aliasing closure. A failure mode
that silently scales with where the repo was cloned puts that evidence back to
"read it test by test", which is the state BUG-004 was fixed to leave behind.

### Reproduction, before the fix

`.scripts/01-M_build_deep_repro_tree.ps1` builds a **real** workspace copy — no
junctions or symlinks anywhere on the path, so nothing can resolve back to the
short development location — rooted at a 180-character directory, carrying the
two submodule fixtures the probes read. At that root:

| fixture | raw path | canonical path |
|---|---|---|
| `gpt2_past.onnx` | **288** chars | 273 chars |
| `dmmha_self_attn.onnx` | **266** chars | 251 chars |

`.scripts/02-M_repro_pathlen_before_fix.ps1`, unmodified sources, exit **101**
in both test binaries:

```text
test q3c_past_present_share_buffer_in_place ... FAILED
test q4_gpt2_past_step_ceiling ... FAILED
test an_in_place_kv_cache_through_one_binding ... FAILED
```

every one of them `code 3 ... File doesn't exist`, naming a path that
`Path::exists` had just returned true for.

### Fix

Take the workspace root from the manifest directory's `.parent()` instead of
appending `..`, then `std::fs::canonicalize` the whole path, falling back to the
un-canonicalized value when canonicalization fails — which is exactly the
"submodule not checked out" case every caller already reports by hand, and those
messages should keep naming a path a human can act on.

The fallback is the only branch that can still produce a long raw path, and it
is only reachable when the file is absent, i.e. when nothing was going to open
it anyway.

### Why `canonicalize` and not just dropping the `..`

Because dropping the `..` alone would not have fixed it. Measured directly
(`.scripts/05-M_measure_canonical_form.ps1`, a standalone `rustc` probe rather
than a claim from memory): for `gpt2_past.onnx` at the reproduction root,

```text
raw       len= 288 exists=true  ...\onnxruntime\../third_party/onnxruntime\...
canonical len= 277 verbatim=true \\?\C:\Users\...\third_party\onnxruntime\...
```

Lexical normalisation gets the path to 273 characters — **still over 260**. What
actually lifts the ceiling is that `std::fs::canonicalize` returns the `\\?\`
verbatim form on Windows, and ONNX Runtime accepts it: the whole ignored suite
passes at a location where the *canonical* path is still 13 characters past
`MAX_PATH`. So the fix raises the limit rather than squeezing under it, which is
also why the test was not simply relocated somewhere shallower.

### Result after the fix

Same tree, same 180-character root, same fixtures, only the path construction
changed (`.scripts/04-M_verify_deep_after_fix.ps1`, sources re-synced with
SHA-256 verified and mtimes stamped **forward** so a preserved timestamp could
not fake a cached pass):

```text
deep workspace:  cargo test --workspace -- --ignored  ->  exit 0, 12 passed
```

and at the ordinary `D:\onnxruntime-rs` location
(`.scripts/03-M_verify_local_after_fix.ps1`) likewise exit 0, 12 passed. The
local run is what establishes the `\\?\` form is not itself a regression: it is
the path ONNX Runtime now receives for these three probes at *every* clone
depth, short ones included.

### Follow-up left open, not fixed here

`Session::with_model_from_file` has the same shape — it checks
`model_filepath.exists()` through `std::fs` (which tolerates long paths) and
then hands the caller's unmodified path to `CreateSession` (which does not).
Any caller with a model more than 259 characters deep meets the identical
"File doesn't exist" for a file that exists. That is a **library** behaviour
question, not a test-path one: canonicalizing inside the public API would
change the paths that appear in `OrtError::FileDoesNotExists` and in every
session error message, and that is a deliberate API decision rather than a
correction to make in passing. Recorded here rather than fixed silently.
