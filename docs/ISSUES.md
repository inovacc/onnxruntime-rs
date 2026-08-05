# Issues

<!-- rev:001 (RFC 3339) 2026-08-05T18:12:55Z -->

Known **limitations** — constraints accepted on purpose or imposed by the
platform. Defects that should simply be fixed belong in `docs/BUGS.md`.

---

## ISS-001 — `Runtime::path()` reports the *requested* name, not the resolved file, when the OS search path wins

**Status:** open, accepted for now
**Area:** `onnxruntime-sys/src/loader.rs`
**Found:** Task 3 (dynamic loader), while observing the `ORT_DYLIB_PATH`-points-at-nothing path

### What happens

The loader tries candidates in order: `ORT_DYLIB_PATH`, then the platform's bare
library name (`onnxruntime.dll` on Windows). It records the candidate string it
handed to the OS as `Runtime::path()`.

When the first candidate wins, that string is a full path and `path()` names the
exact file — which is the behaviour the design requires.

When the **bare name** wins, the OS loader performs its own search and may load a
file from anywhere on the search path. `path()` then reports only
`"onnxruntime.dll"`, and a `LoadError` raised against that candidate says
`onnxruntime.dll serves ONNX Runtime C API v17, ...` without saying *which*
`onnxruntime.dll`.

This was observed for real on the development machine: with `ORT_DYLIB_PATH` set
to a nonexistent file, the bare-name fallback resolved to
`C:\WINDOWS\system32\onnxruntime.dll` (ONNX Runtime 1.17.1) — precisely the DLL
whose silent substitution this crate's dynamic-loading design exists to prevent.

### Why it is not (yet) a correctness problem

The **API-version floor caught it.** The 1.17.1 runtime was refused, loudly, with
the version it does serve:

```
onnxruntime.dll serves ONNX Runtime C API v17, but this build requires v28.
Install an ONNX Runtime that serves C API v28 or newer.
```

So the wrong runtime cannot be *executed*. What is missing is only the last mile
of diagnosis: the message tells you the version, not the file path.

### Why it is deferred

Recovering the resolved path requires asking the OS which file it picked —
`GetModuleFileNameW` on the module handle, on Windows. That needs either a new
dependency (`windows-sys`) or a hand-written `extern "system"` block, and a way
to reach `libloading`'s raw handle. Both are worth doing deliberately rather than
as a side effect of the loader task.

### Fix sketch

After a successful `Library::new`, convert to `libloading::os::windows::Library`
to obtain the `HMODULE`, call `GetModuleFileNameW`, and store the returned path
as `Runtime::path()` instead of the candidate string. The candidate string stays
in `LoadError::NotFound { tried }`, where "what we asked for" is the useful fact.

### Workaround

Set `ORT_DYLIB_PATH` explicitly. It is the first candidate, and when it is used
`path()` is exact.
