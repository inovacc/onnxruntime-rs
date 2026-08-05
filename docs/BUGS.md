# Bugs

<!-- rev:001 (RFC 3339) 2026-08-05T19:05:05Z -->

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
