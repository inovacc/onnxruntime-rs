# Bugs

<!-- rev:006 (RFC 3339) 2026-08-06T20:55:10Z -->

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

**Status:** OPEN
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
