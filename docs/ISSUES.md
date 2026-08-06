# Issues

<!-- rev:015 (RFC 3339) 2026-08-06T22:21:12Z -->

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

---

## ISS-003 — `links = "onnxruntime"` names a library this crate never links

**Status:** OPEN — accepted by explicit decision, not an oversight
**Area:** `onnxruntime-sys/Cargo.toml`
**Recorded:** Task 5 (edition and dependency migration)

### What it is

The manifest declares `links = "onnxruntime"`. Cargo's documented meaning for
that key is "this package links to the native library *onnxruntime*", and this
package does not: `build.rs` emits no `cargo:rustc-link-lib` and no
`cargo:rustc-link-search`, and the runtime is opened at run time by
`src/loader.rs` through a single by-name `libloading` lookup of `OrtGetApiBase`.
Removing the whole link-time dependency is the point of the design, and
`tests/bindings_shape.rs::bindings_declare_no_linkable_functions_or_statics`
fails the build if it ever comes back.

So the key is, on its face, a claim that is not true.

### Why it is kept anyway

`links` carries a second guarantee that has nothing to do with linking: **Cargo
refuses to build a dependency graph containing two packages that declare the same
`links` value.** That is the only mechanism Cargo offers to enforce it.

This crate needs exactly that. ONNX Runtime's `Env` is process-global, and two
independently-vendored copies of these bindings inside one binary is a bug —
one that would otherwise surface as a confusing runtime failure rather than as a
build error naming both offenders. `links` turns it into the build error.

### Status of the disagreement

Two reviewers have flagged the key as misleading, and the criticism is correct on
its own terms. It was nevertheless kept as a deliberate human decision: the
one-crate-per-graph enforcement is worth more than the tidiness of the key's
nominal meaning. `onnxruntime-sys/Cargo.toml` carries a comment saying so at the
declaration itself.

This entry exists so the next reviewer to notice it lands on the decision rather
than re-opening it. If it is ever revisited, the thing to replace it with is
another way to make a duplicated `OrtApi` vtable a **build**-time failure — not
simply deleting the key.

---

## ISS-004 — on Windows, `git submodule update --init` can leave `third_party/onnxruntime` dirty due to `MAX_PATH`

**Status:** OPEN — accepted, platform limitation
**Area:** `third_party/onnxruntime` (submodule checkout), Windows only
**Found:** Fresh-clone reproducibility verification, 2026-08-05
(`.superpowers/sdd/fresh-clone-verification.md`)

### What it is

`microsoft/onnxruntime` (the upstream repo pinned as this project's submodule,
solely for its C API headers) contains file paths deep enough to exceed
Windows' 260-character `MAX_PATH` limit — for example under `csharp/` and
`onnxruntime/contrib_ops/cuda/.../cross_attention/`. When the clone's base
path is already moderately long, `git submodule update --init
third_party/onnxruntime` (the command this project's own README documents)
can fail to check out some of those files, leaving `git status` reporting the
submodule as modified/dirty immediately after setup.

Measured directly on this project's only supported target: a clone under an
unusually deep scratch path (133 characters of base path before even reaching
`third_party/onnxruntime/`) left **531 files** unable to check out, reproduced
as `unable to create file ...: No such file or directory` on a direct `git
checkout` of one of them. `git config core.longpaths` being `true` is
necessary but not sufficient — the OS-level long-path opt-in governs whether
`CreateFile` succeeds past 260 characters, and that scratch path was
unusually deep, so a normal-length clone path would likely see fewer or zero
failures for *that specific set* of files. But `microsoft/onnxruntime`'s own
internal paths are independently deep enough (some over 120 characters before
any base path at all) that a moderately long username or nested project
directory can still trip this for some contributors — a real, reproducible
hazard on this project's one supported platform, not a hypothetical.

### Why it is accepted rather than fixed

The submodule exists only to supply headers `build.rs` reads from
`include/onnxruntime/core/session/` — shallow paths that are never among the
ones that fail. The files that do fail to check out (deep paths under
`csharp/`, CUDA kernels, mobile project files, etc.) are never read by this
crate. Making the entire upstream tree check out cleanly on Windows is not
this project's problem to solve; it is `microsoft/onnxruntime`'s own path
layout, which this project has no control over.

### Mitigation

Enabling Windows long-path support **reduces but does not eliminate** the
dirty checkout — it is not a fix, and should not be read as one.

```powershell
git config --global core.longpaths true
```

`core.longpaths` also needs the OS-level `LongPathsEnabled` registry setting
(`HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem`) to have any effect past
260 characters. A second, independent fresh-clone verification
(`.superpowers/sdd/fresh-clone-verification-plan2.md`, 2026-08-06) had **both**
settings already active before the submodule was ever initialised —
`core.longpaths` was already `true` and `LongPathsEnabled` was already `1` —
and the submodule was still left dirty: **626 files** unchecked-out, *more*
than the 531 this entry's own first measurement cites above. The likely
reason (not confirmed, offered as a hypothesis) is that `LongPathsEnabled`
only extends the Win32 `MAX_PATH` limit for applications whose manifest
declares `longPathAware`, and Git for Windows' own checkout machinery may not
consistently benefit from the registry setting the way that might suggest.

If the submodule is already dirty, **re-running either documented recovery
step does not fix it.** A third, independent fresh-clone verification
(`.superpowers/sdd/fresh-clone-verification-final.md`, 2026-08-06) measured
both attempts directly, on the same machine, with both `core.longpaths` and
`LongPathsEnabled` already active: re-running `git submodule update --init
third_party/onnxruntime` left the inner `git status --short` reporting
**626 files** missing — unchanged from the count immediately after the first
init — and `git submodule deinit -f third_party/onnxruntime` followed by a
re-init (a full re-clone of the submodule, 10.5 s) also left **626 files**
missing, with identical `could not open directory` warnings both times.
Neither documented recovery step is a fix; both are measured no-ops.
`.gitmodules` also sets `shallow = true`, which reduces total transfer but
does not by itself change which paths are long.

**Build and tests are unaffected either way, mitigation applied or not, and
regardless of whether recovery was attempted.** `cargo build` and
`cargo test` (both `-p onnxruntime-sys` and `--workspace`) only ever read the
shallow `include/onnxruntime/core/session/` header paths, which check out
successfully regardless of this issue — confirmed across all three
verification runs (20/20 tests passed on the first, 72 passed / 0 failed / 2
ignored on the second, and Gate 2 green again on the third) against a
submodule left dirty by this exact failure. **A dirty `git status` on
`third_party/onnxruntime` after setup is therefore expected on Windows and is
not, by itself, a sign of a broken checkout — the correct response is to
ignore it, not to attempt recovery; neither documented recovery step clears
it (see above).**

---

## ISS-005 — accepted limitations of the safe `onnxruntime` crate (Plan 2)

**Status:** OPEN — accepted; each remaining item is a deliberate decision,
recorded here so it is not re-litigated. **Two of the entries below have been
narrowed or closed by later work** — string tensors by BL-014 (`6099096`) and
overridable initializers by BL-018 (`6365e76`) — which is what you would expect,
since those two were the only ones described as missing capability rather than as
a decision
**Area:** `onnxruntime/` (the safe layer)
**Recorded:** Plan 2 final review pass; reconciled after `6099096` / `6365e76`

ISS-001 to ISS-004 are all `onnxruntime-sys` limitations. Plan 2 rebuilt the
safe crate and made its own set of decisions; those were argued in source
comments and in task reports, but not in this ledger. They are collected here.

### `Session` is `Send` but **not** `Sync`

One thread at a time may own a `Session`; two threads may not call `run(&self)`
on the same one. `Sync` would be a promise that concurrent `Run` on a single
`OrtSession` is safe, and the C API does not say that anywhere — the header's
"Multiple threads might be used to run the model based on the options in the
::OrtSession" (`onnxruntime_c_api.h:1408`) is about ORT's *own* intra-op pool,
not about two callers. An unproven `Sync` is not a small risk: it is a claim
safe code would be entitled to build on.

**Consequence for callers:** `Arc<Session>` is neither `Send` nor `Sync`, so it
cannot cross a thread. Give each thread its own `Session` (they may share one
`Environment`), or serialise access behind a `Mutex`.

Adding an auto trait later is backwards compatible; removing one is not — so it
stays off until something in the headers justifies it. The `unsafe impl Send`
in `session.rs` carries the full argument at the declaration.

### `bool` tensors are read as `u8`, and are not writable as `bool`

`TensorElement` is deliberately not implemented for `bool`. A Rust `bool` has
exactly two valid bit patterns; producing one from any other byte is *immediate*
undefined behaviour, and nothing in the C API promises an ONNX `BOOL` tensor's
buffer contains only `0` and `1` — the guarantee would have to hold for every
execution provider, every custom op and every model file the runtime will load.
`try_view::<u8>()` reads such a tensor faithfully and the caller decides what a
stray `2` means. **This is not a candidate for a later relaxation.**

### The FP8/FP4 formats, the sub-byte packed ints, the complex types and `String` cannot be moved

These are representable as `ElementType` values, so a model that uses them can
be *inspected* — `Session::inputs`, `Session::outputs` and `Value::element_type`
all report them. What the crate cannot do is move their data: there is no Rust
primitive with the matching representation and no newtype for them here, so no
`TensorElement` impl exists. `Value::from_array` returns
`OrtError::UnsupportedElementType`, and `Value::try_view` cannot be called for
them at all. Milder than the `bool` case: a future release could add newtype
element types, as Plan 3 T2-01 did for the two 16-bit float types below.

Note that a newtype alone would not be enough. `Value::from_array` carries an
independent *capability* match over `ElementType`, and it refuses anything this
crate has no code path for however sound the `TensorElement` impl is — pinned by
`value::tests::from_array_still_rejects_an_element_type_the_crate_has_no_path_for`,
which builds a genuinely sound impl for `FLOAT8E4M3FN` and watches it be refused.

### `Float16` and `Bfloat16` convert to and from `f32`, but have no arithmetic

Since Plan 3 T2-01 these two *can* be moved, through the `#[repr(transparent)]`
newtypes `F16` and `Bf16` (over `u16`, which is exactly what ONNX Runtime's
`Float16_t`/`BFloat16_t` are), and since T2-01b they can also be *read as
numbers*: `f32::from(F16)` / `F16::to_f32` widen exactly, and
`F16::from_f32_round_ties_to_even` narrows with IEEE `roundTiesToEven`. Both
`Bf16` equivalents exist. That closed `docs/BACKLOG.md` **BL-019**.

What remains deliberately absent is *arithmetic*: no `Add`, no `Mul`, no
`PartialOrd`. ONNX Runtime does the maths, and a half-precision numeric
implementation here would be a second unverified surface that nothing in this
crate needs. A caller who wants to compute in half precision converts to `f32`,
computes there, and converts back — paying the rounding once per direction and
seeing it at every call site, because the narrowing direction is a named
constructor rather than a `From`.

Two consequences worth knowing:

* `PartialEq` on `F16`/`Bf16` compares **bit patterns, not IEEE values**. Two
  NaNs with the same payload are equal and `+0.0` differs from `-0.0` — the right
  comparison for a storage type and the wrong one for a number. Compare
  `f32::from(a)` with `f32::from(b)` when IEEE semantics are wanted.
* NaN **payloads are carried through conversion verbatim**, where ONNX Runtime's
  own conversion collapses them to a canonical quiet NaN. IEEE 754-2019 §6.2.3
  leaves this to the implementation; the divergence is recorded in full under
  BL-019 and pinned by
  `float16_tests::the_one_place_this_crate_deliberately_differs_from_half`.

### String tensors are read as owned `String`s, never as a view

**Narrowed by BL-014.** String tensors *can* now be built and read through
`Value` — `Value::from_strings` (`CreateTensorAsOrtValue` + `FillStringTensor`)
and `Value::try_strings` (`GetStringTensorDataLength` +
`GetStringTensorContent`). What remains is the shape of the read, and it is a
permanent consequence of the storage rather than a gap:

* A string tensor's storage is an array of C++ `std::string` objects. There is
  no Rust type with that layout, so `Value::try_view::<T>()` refuses
  `ElementType::String` for every `T` — `GetTensorMutableData` documents string
  tensors as unsupported and then does **not** enforce it (the guard is
  commented out in the runtime), so the refusal has to happen in Rust.
* `try_strings` therefore returns `Vec<String>` — **owned, copied** data. That
  is what the C API itself offers: `GetStringTensorContent` copies into a buffer
  the caller supplies. A borrowed view is not a missing feature; it has no sound
  spelling.
* `TensorElement` is deliberately not implemented for any string type, and must
  not be. Its contract is about byte layout, which no string type can satisfy
  here.

Consequently a string tensor is never mutable in place (`try_view_mut` refuses
it) and can never be supplied to `Session::run_into` as a pre-allocated output
buffer — not by a rule written for strings, but because its storage belongs to
the runtime's allocator, which both restrictions already exclude.

**Bounding what the string support has been shown to do.** All of its coverage is
**unit-level**, in `value.rs`: the round trip, the offset arithmetic
`GetStringTensorContent` requires, rank-0 and multidimensional shapes, the
interior-NUL refusal, and the `try_view` refusal — three mutations confirmed able
to turn that suite red. **No string tensor has ever been fed to `Session::run`**:
no test under `onnxruntime/tests/` references `from_strings` or `try_strings`,
and no in-tree fixture takes a string input. So the crate is shown to build and
read the runtime's string representation correctly; a model consuming one is
untested here. That is a gap in evidence, not a known defect, and it is recorded
in `docs/ROADMAP.md` §3 alongside the project's other unproven assertions.

### ~~Overridable initializers are unreachable~~ — **no longer true**

**Closed by `6365e76` (`docs/BACKLOG.md` BL-018).** This section recorded that
the crate never called `SessionGetOverridableInitializerCount` or its `Name` /
`TypeInfo` siblings, so a model's optional, override-at-run-time initializers
were neither listed by `Session::inputs` nor accepted by `Session::run`. It said
so explicitly as *"a missing capability rather than a decision"*, which is why it
was always going to leave this ledger rather than stay in it.

It is kept, struck through, rather than deleted, so that a reader arriving from an
older reference to ISS-005 lands on the closure instead of on a live-looking
limitation.

What is true now: `Session::overridable_initializers` lists them (separately from
`Session::inputs`, because they are optional and required inputs are not), and
`Session::run` accepts a name from **either** list while still demanding every
required input. The one behavioural consequence a caller must know is a
**breaking** one — `run` and `run_with_options` now report
`OrtError::UnknownFeedName`, which carries both feedable lists, where they used
to report `UnknownInputName`.

**One real limitation survives from it, narrowed to `IoBinding`.**
`IoBinding::bind_input` still accepts **declared inputs only**, and still reports
`UnknownInputName` for anything else. Whether ONNX Runtime's `BindInput` would
accept an overridable initializer was **not measured**, so the capability was not
added on an assumption. The two entry points therefore differ in what they
accept: `Session::run` takes either kind, `IoBinding::bind_input` takes inputs.
That is stated at `bind_input`'s `# Errors` and at `UnknownInputName`'s own
documentation.

---

## ISS-006 — accepted limitations of pre-allocated outputs (`Session::run_into`, Plan 3 / T2-04)

**Status:** OPEN — accepted for `run_into`. The **aliasing** half is no longer a
capability gap in the crate: T2-05/T2-06 made it expressible through
`IoBinding::bind_input_output`, and it stays listed here because `run_into`
itself is unchanged
**Area:** `onnxruntime/src/session.rs` (`run_into`, `run_into_with_options`,
`validate_preallocated_outputs`)
**Recorded:** T2-04; aliasing half closed in T2-05/T2-06

### An earlier inference *output* may not be supplied as an output buffer

`run_into` refuses a `Value` whose buffer the runtime allocated, with
`OrtError::RuntimeOwnedOutputBuffer`. Only a buffer built by `Value::from_vec`
or `Value::from_array` is accepted.

This is `Value::try_view_mut`'s restriction asked from the other side, and for
the same reason: nothing in the C API says two `OrtValue`s never share one
buffer, and an operator registered with an alias (ORT's `Identity` is) can make
an output tensor *be* its input's buffer — which for an output produced from an
initializer would mean the next run writing into the session's own weights.
`try_view_mut` refuses to let Rust write there; `run_into` refuses to ask the
runtime to.

**ONNX Runtime itself accepts it.** That was measured, not assumed: with the
check removed, the same call returns `Ok`
(`.scripts/113-D_falsify_F4_no_ownership_rule.out.txt`). The refusal is this
crate's conservatism, not the runtime's rule. Nothing is lost by it — a
`from_vec` buffer serves the reuse case exactly — and relaxing it later is a
backwards-compatible change while adding it later would not be.

### One `Value` cannot be both an input and an output of the same call — **through `run_into`**

`run_into` takes inputs as `&Value` and outputs as `&mut Value`, so the borrow
checker refuses to let one `Value` be both. ONNX Runtime **does** accept that
aliasing — T2-00's Q3 measured a genuine in-place KV cache through plain `Run`
on a `past_present_share_buffer` graph — so through this entry point it is a
capability the runtime has and the API does not expose.

It is accepted **for `run_into`** because the alternative is a shared-borrow API
in which a live `try_view` could coexist with the runtime writing through the
same pointer, and because the C API nowhere sanctions the aliasing that would
justify the risk. That reasoning is unchanged, and `run_into`'s signature is
unchanged.

**The capability itself is no longer missing from the crate.** T2-04 recorded
that "an in-place cache therefore needs a shape this crate does not yet have; it
is a question for the `IoBinding` tasks". T2-05/T2-06 built that shape:

```rust
binding.bind_input_output("past_k", "present_k", cache)?;
```

`IoBinding::bind_input_output` takes the tensor **by value**, so the binding owns
it and no second Rust reference to the buffer exists for the runtime's write to
race — the exact hazard the `run_into` refusal exists to prevent, removed by
ownership rather than by loosening a borrow. `run(&mut self)` keeps a
`BoundOutputs` from an earlier run from being alive across a later one.

Measured, not asserted: `tests/io_binding.rs::an_in_place_kv_cache_through_one_binding`
drives three decode steps on `dmmha_self_attn.onnx` (`past_present_share_buffer=1`)
with one buffer serving as `past_k` and `present_k`, and the sentinel count falls
`256 -> 192 -> 128 -> 64` — exactly `num_heads (2) x head_size (32) = 64` cells per
step, one position row, in place, with no second buffer and no copy. The buffer
address is re-checked every step. It is `#[ignore]`d only because the fixture
lives in the `third_party/` submodule, which the default `cargo test` must not
need.

#### The evidence for that closure is `#[ignore]`d, and the default gate does not run it

`an_in_place_kv_cache_through_one_binding` is the **sole** test behind every
sentence above — the in-place write, the `256 -> 192 -> 128 -> 64` count, the
stable buffer address, and therefore the claim that the aliasing half of this
entry is closed at all. It carries a `#[ignore]` attribute, so
`cargo test --workspace` — the second of the five gates in `README.md` — **does
not execute it**. A green five-gate run says nothing whatsoever about this
closure.

Running it is a separate, required command:

```powershell
cargo test --workspace -- --ignored
```

The `#[ignore]` is the right call (the default suite must not need the
`third_party/onnxruntime` submodule), and so is resting the closure on a real
measurement rather than on the headers. Neither decision is being revisited.
What was missing is this paragraph: nothing said that the load-bearing evidence
sits outside the gate that gets run.

**A compounding factor that has since been removed.** `docs/BUGS.md` **BUG-004**
recorded the *ignored suite itself* as flaky — `sequential_environment_creation`
asserted an allocator coincidence, and measurement later put it at 13 failures in
50 runs — so the one suite carrying this entry's evidence was also the one suite
with a known-flaky member, and a red run had to be read test by test rather than
by exit code. **BUG-004 is resolved** (`4f9e480`): the assertion was deleted, not
repaired, because no arrangement of that test can assert address inequality and
be right, and 200 consecutive runs passed afterwards. The `-- --ignored` suite's
exit code is now worth reading.

What has **not** changed is the first half of this note: the evidence for this
entry's closure still lives outside the five gates, so a green five-gate run
still says nothing about it. Running the sixth command is still required.

The three conditions T2-00 attached to that result still bound it and must not be
dropped when it is quoted: the graph has to declare the input and the output at
the **same** shape (a plain growing cache does not qualify), it was measured on
the **CPU** execution provider only, and the **C API nowhere sanctions the
aliasing** — ONNX Runtime 1.28.0 does it, which is a measurement and not a
guarantee.

### Exact shape is a runtime check, in two places

There is no compile-time form of it and there cannot be: a model's output shape
is data read out of the graph file at load time, and a dynamic dimension has no
extent until a particular run's inputs fix it. So `run_into` checks rank,
concrete dimensions and element type *before* the run (`OutputShapeMismatch`,
`OutputTypeMismatch`), and a dynamic-dimension mismatch is reported by the
runtime mid-run as `OrtError::Run`. Both are covered by
`tests/preallocated_outputs.rs`.

Since the Plan 3 final review, `IoBinding::bind_output` and
`IoBinding::bind_input_output` apply **the same** check, through the same
function (`session::check_preallocated_output`), at bind time rather than at run
time. What is checked is the model's *declaration*, which is fixed when the
graph file is loaded, so bind time is as valid a moment for it as run time is.
A dynamic dimension is still left to the runtime on both paths.

---

## ISS-007 — build output is redirected per machine, never through the repository

**Status:** OPEN — accepted; the repository deliberately carries no `target-dir`
**Area:** `.cargo/config.toml`
**Recorded:** Plan 3 final review (finding C1)

### What was rejected, and why it is worth writing down

Commit `c8de72e` added a tracked, absolute, machine-specific target directory:

```toml
[build]
target-dir = "C:/temp/onnx/target"
```

Its own comment already conceded the machine-specificity and called the effect
on another machine "surprising rather than broken". That understated it, and the
part it missed is the reusable lesson:

**On Linux and macOS, `C:/temp/onnx/target` is not an absolute path — it is a
relative one.** There is no drive-letter concept in a POSIX path, so `C:` is an
ordinary directory name. Cargo therefore resolves it against the workspace root
and creates a directory literally called `C:` **inside the checkout**, holding
the whole build tree. No entry in `.gitignore` covers it: the file ignores
`/target/`, `target/` and a handful of named paths, none of which match `C:`. A
contributor on either of those platforms would get an untracked multi-gigabyte
directory offered up by `git status` and, if they were not paying attention,
committable.

The same reasoning applies to any absolute path in a tracked `.cargo/config.toml`
— a Windows-shaped one silently degrades to a relative path off-Windows, and a
POSIX-shaped one (`/var/tmp/...`) does the reverse on Windows by resolving
against the current drive.

### What to do instead

Redirect build output where it stays personal:

* `CARGO_TARGET_DIR` in the shell environment, or
* `[build] target-dir` in the **user-level** `~/.cargo/config.toml`
  (`%USERPROFILE%\.cargo\config.toml` on Windows).

Both are outside version control. Note the trade the user-level file makes: it
applies to *every* cargo invocation that user makes, in every project, which is
a wider footprint than the per-repository setting it replaces. A repository that
really does need its own target directory can still set one — it just has to be
a **relative** path, which means the same thing on every platform.
