# Issues

<!-- rev:003 (RFC 3339) 2026-08-05T19:05:05Z -->

Known **limitations** — constraints accepted on purpose or imposed by the
platform. Defects that should simply be fixed belong in `docs/BUGS.md`.

---

## ISS-001 — *(moved)*

Formerly *"`Runtime::path()` reports the requested name, not the resolved file,
when the OS search path wins"*. That was a **defect**, not a limitation: the
project's invariant is that the loader reports exactly which file it loaded, and
on the bare-name path it did not. Filed in the wrong ledger, and moved in fix
pass 2 to `docs/BUGS.md` as **BUG-001** (resolved in `7ab0ffc`), with its full
record intact.

The number is retired rather than reused, so that anything still referring to
ISS-001 lands here and is redirected.

---

## ISS-002 — the bare-name fallback inherits the Windows DLL search order, so a planted DLL beside the executable wins

**Status:** OPEN — accepted, intended default
**Area:** `onnxruntime-sys/src/loader.rs` (the bare-name candidate in `candidates()`)
**Found:** Task 3 fix pass 2 review
**Applies to:** Windows (the equivalent exists on other platforms via `RPATH`/`LD_LIBRARY_PATH`; those are deferred by decision — Windows first)

### What it is

When `ORT_DYLIB_PATH` is not set, the loader's second and last candidate is the
bare platform name — `onnxruntime.dll` on Windows — handed straight to the OS
loader. Resolution is then entirely the operating system's, and the standard
Windows search order puts **the directory of the running executable ahead of
`System32`**. An attacker (or an accident) that places an `onnxruntime.dll` next
to the binary wins the search, and the process loads that file.

The C API version floor does **not** defend against this. The floor rejects a
runtime that is too *old*; it says nothing about a runtime that is hostile,
patched, or merely wrong while still serving C API v28 or newer. A current,
malicious DLL clears the floor exactly as a legitimate one does.

### Why it is accepted rather than fixed

Deferring to the OS search path *is* the point of the bare-name candidate: it is
what lets a normal installation work with no configuration, and it is how every
other consumer of ONNX Runtime on Windows behaves. Replacing it with a hard-coded
absolute location would break the ordinary case to defend a threat model in which
the attacker can already write into the application's own directory — at which
point the executable itself is writable too, and the DLL is not the weak link.

This is therefore a property of the deployment, not a bug in the loader.

### Mitigation

**Set `ORT_DYLIB_PATH` explicitly.** Since fix pass 2 it is authoritative: if it
is set and non-empty, the named file is the only candidate tried, and if it will
not load the loader fails naming that path rather than falling back to an OS
search. Naming a file and then silently loading a different one is the exact
failure this crate exists to prevent, so an explicit request that cannot be
honoured is an error, not an invitation to guess.

`Runtime::load_from` gives the same guarantee programmatically, and
`Runtime::path()` always reports the file the OS says it mapped (BUG-001), so a
substitution that does happen is at least visible in logs rather than silent.

Beyond this crate, the usual Windows-side defences apply and are the deployer's
call, not the library's: ship the runtime in a directory only administrators can
write to, sign the DLL and verify it, or link the application with
`/DEPENDENTLOADFLAG` / call `SetDefaultDllDirectories` to narrow the search order
process-wide.
