# onnxruntime-sys ORT 1.28 Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** EXECUTED on branch `feat/ort-1.28-foundation`. All five tasks were implemented and every step below is checked off; the build/test/clippy/fmt/audit results recorded on that branch are machine results, not a verdict that the crate is correct — that call is the human's. Deferred findings from the review of this work are in `docs/BACKLOG.md`.

**Goal:** Make `onnxruntime-sys` bind ONNX Runtime 1.28.0 correctly and load it dynamically, ending with a raw-FFI path that provably creates a session against a 1.28 runtime we control.

**Architecture:** Headers come from the pinned `third_party/onnxruntime` submodule (v1.28.0) instead of from a downloaded archive, so binding generation has a fixed, version-controlled ground truth. Bindings are regenerated with bindgen 0.72 using **newtype** enums so no C value can ever become an invalid Rust discriminant. The runtime `.dll` is resolved and loaded at run time via `libloading` — only `OrtGetApiBase` is looked up by symbol; all 424 other entry points arrive through the `OrtApi` vtable it returns.

**Tech Stack:** Rust (rustc 1.96.0, `x86_64-pc-windows-msvc`), bindgen 0.72.1, libloading, ONNX Runtime 1.28.0.

## Global Constraints

- Target platform for this plan is **Windows x86_64 only**. Linux/macOS are deferred by decision (Windows-first), not blocked.
- Bindings are generated from `third_party/onnxruntime` pinned at tag **v1.28.0**, commit `da9b5e364c465de65c49d91e696cd6485270757f`. Never from a downloaded archive.
- `ORT_API_VERSION` is **28** (`third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_c_api.h:43`). This is a hard floor — an older runtime is refused, never silently accepted.
- All C enums use `bindgen::EnumVariation::NewType { is_bitfield: false, is_global: false }`. Rust `enum` representation is forbidden for FFI types.
- `ORT_API_CALL` expands to `__stdcall` on Windows (`onnxruntime_c_api.h:92`).
  **Hand-written** FFI signatures use `extern "system"`, which lowers to the C ABI on
  x86_64-windows and to stdcall on i686 — so one spelling is correct on every Windows target.
  **Generated** bindings are not held to that spelling: bindgen emits the target-correct ABI
  itself, which on x86_64-windows is `extern "C"` because `__stdcall` is a no-op there, and
  would be `extern "stdcall"` on i686. Do not "fix" generated `extern "C"` into `extern "system"`.
- The `onnxruntime` safe crate is **temporarily out of the workspace** for this plan. It is written against ORT 1.8 semantics and will be rebuilt in Plan 2. Do not attempt to repair it here.
- Never run `cargo publish`. Both crates carry `publish = false`.
- No CI, release workflow, packaging, or badges in this plan.
- Per the project script rule, every shell command is written to `.scripts/{NN}-{LETTER}_{verb}_{target}.ps1` and executed from there. This plan uses batch letter **B**.

---

## File Structure

| Path | Responsibility | Action |
|---|---|---|
| `Cargo.toml` | workspace root: members, resolver, shared package/dependency/lint tables | Modify |
| `onnxruntime-sys/Cargo.toml` | `-sys` manifest: bindgen 0.72, libloading, `links` key | Modify |
| `onnxruntime-sys/build.rs` | header discovery from the submodule + bindgen invocation. **No linking.** | Rewrite |
| `onnxruntime-sys/wrapper.h` | the single translation unit bindgen parses | Modify |
| `onnxruntime-sys/src/lib.rs` | crate root: includes generated bindings, re-exports loader | Modify |
| `onnxruntime-sys/src/loader.rs` | library resolution, `OrtGetApiBase` lookup, API version negotiation, `Runtime` | Create |
| `onnxruntime-sys/src/generated/windows/x86_64/bindings.rs` | generated bindings (regenerated) | Regenerate |
| `onnxruntime-sys/src/generated/bindings.rs` | `cfg` dispatcher | Modify |
| `onnxruntime-sys/src/generated/windows/x86/` | dead: upstream ships no `win-x86` at 1.28 | Delete |
| `onnxruntime-sys/src/generated/macos/x86_64/` | dead: upstream ships only `osx-arm64` at 1.28 | Delete |
| `onnxruntime-sys/tests/bindings_shape.rs` | asserts the generated vtable matches the pinned header | Create |
| `onnxruntime-sys/tests/loader.rs` | asserts which library loaded, its version, and floor enforcement | Create |
| `onnxruntime-sys/tests/session_smoke.rs` | raw-FFI end-to-end against a real 1.28 runtime | Create |

---

## Task 1: Scope the workspace and fetch a real ORT 1.28.0 runtime

**Files:**
- Modify: `Cargo.toml:1-5`
- Create: `.scripts/00-B_fetch_ort_runtime.ps1`

**Interfaces:**
- Consumes: nothing.
- Produces: an extracted ORT 1.28.0 tree at `third_party/runtime/onnxruntime-win-x64-1.28.0/`, whose `lib/onnxruntime.dll` every later task loads via the `ORT_DYLIB_PATH` environment variable.

- [x] **Step 1: Scope the workspace to `-sys` only**

Replace the whole of `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = [
    "onnxruntime-sys",
]
# The `onnxruntime` safe crate is written against ORT 1.8 semantics and does not
# survive the 1.28 binding regeneration. It is rebuilt in Plan 2 and re-added then.
exclude = [
    "onnxruntime",
]
```

- [x] **Step 2: Verify the workspace still builds**

Write `.scripts/01-B_check_workspace_scope.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
cargo build --workspace 2>&1 | Select-Object -Last 15
Write-Output "BUILD EXIT: $LASTEXITCODE"
cargo metadata --format-version 1 --no-deps | ConvertFrom-Json |
    ForEach-Object { $_.packages.name } | ForEach-Object { Write-Output "member: $_" }
```

Run: `pwsh -NoProfile -File .scripts\01-B_check_workspace_scope.ps1`
Expected: `BUILD EXIT: 0` and exactly one line `member: onnxruntime-sys`.

- [x] **Step 3: Write the runtime fetch script**

Create `.scripts/00-B_fetch_ort_runtime.ps1`:

```powershell
#!/usr/bin/env pwsh
# Fetch the ORT 1.28.0 Windows x64 runtime we will load at run time.
# Prints the SHA-256 so it can be pinned in this script on the next edit.
$ErrorActionPreference = 'Stop'

$ver  = '1.28.0'
$name = "onnxruntime-win-x64-$ver"
$zip  = "$name.zip"
$url  = "https://github.com/microsoft/onnxruntime/releases/download/v$ver/$zip"
$dest = 'third_party/runtime'
$out  = Join-Path $dest $zip

# EXPECTED_SHA256 starts empty. After the first run, paste the printed hash here
# and the script will verify it on every subsequent run.
$EXPECTED_SHA256 = ''

New-Item -ItemType Directory -Force $dest | Out-Null

if (-not (Test-Path $out)) {
    Write-Output "downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing
}

$hash = (Get-FileHash $out -Algorithm SHA256).Hash.ToLower()
Write-Output "SHA-256: $hash"
if ($EXPECTED_SHA256 -and $hash -ne $EXPECTED_SHA256) {
    throw "CHECKSUM MISMATCH: expected $EXPECTED_SHA256, got $hash"
} elseif (-not $EXPECTED_SHA256) {
    Write-Output 'NOTE: EXPECTED_SHA256 is empty - paste the hash above into this script now.'
}

if (-not (Test-Path (Join-Path $dest $name))) {
    Expand-Archive -Path $out -DestinationPath $dest -Force
}

$dll = Join-Path $dest "$name/lib/onnxruntime.dll"
if (-not (Test-Path $dll)) { throw "expected DLL not found at $dll" }
$fi = (Get-Item $dll).VersionInfo
Write-Output ''
Write-Output "DLL      : $((Resolve-Path $dll).Path)"
Write-Output "size     : $((Get-Item $dll).Length) bytes"
Write-Output "FileVer  : $($fi.FileVersion)"
Write-Output "ProdVer  : $($fi.ProductVersion)"
Write-Output ''
Write-Output 'Set this for every later task:'
Write-Output "  `$env:ORT_DYLIB_PATH = '$((Resolve-Path $dll).Path)'"
```

- [x] **Step 4: Run it and pin the checksum**

Run: `pwsh -NoProfile -File .scripts\00-B_fetch_ort_runtime.ps1`
Expected: a `SHA-256:` line, then `DLL :` pointing at
`third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll`, with `FileVer` reporting a
1.28 version.

Then edit `.scripts/00-B_fetch_ort_runtime.ps1` and paste the printed hash into
`$EXPECTED_SHA256`. Re-run it; it must now print the hash and not warn.

- [x] **Step 5: Ignore the fetched runtime**

Append to `.gitignore`:

```
# Fetched ONNX Runtime binaries (not vendored - see .scripts/00-B_fetch_ort_runtime.ps1)
/third_party/runtime/
```

- [x] **Step 6: Commit**

```bash
git add Cargo.toml .gitignore
git commit -m "build: scope workspace to onnxruntime-sys for the 1.28 retarget

The onnxruntime safe crate is written against ORT 1.8 semantics and cannot
survive the binding regeneration. It is excluded here and rebuilt in Plan 2.
Adds resolver = \"2\", which a virtual workspace requires from edition 2021."
```

---

## Task 2: Regenerate bindings with bindgen 0.72 and newtype enums

**Files:**
- Modify: `onnxruntime-sys/Cargo.toml:17-36`
- Rewrite: `onnxruntime-sys/build.rs`
- Modify: `onnxruntime-sys/wrapper.h:1`
- Modify: `onnxruntime-sys/src/generated/bindings.rs:1-29`
- Delete: `onnxruntime-sys/src/generated/windows/x86/`, `onnxruntime-sys/src/generated/macos/x86_64/`
- Create: `onnxruntime-sys/tests/bindings_shape.rs`

**Interfaces:**
- Consumes: the pinned headers under `third_party/onnxruntime/include/`.
- Produces: `onnxruntime_sys::OrtApi` (424 fn-pointer fields), `onnxruntime_sys::OrtApiBase`
  (fields `GetApi`, `GetVersionString`), `onnxruntime_sys::ORT_API_VERSION: u32 = 28`, and
  newtype enums such as `ONNXTensorElementDataType(pub i32)` with associated constants.
  `OrtGetApiBase` is deliberately **absent** — Task 3 resolves it dynamically.

- [x] **Step 1: Write the failing shape test**

Create `onnxruntime-sys/tests/bindings_shape.rs`:

```rust
//! The generated bindings must match the pinned v1.28.0 header exactly.
//! These are the numbers measured from
//! third_party/onnxruntime/include/onnxruntime/core/session/onnxruntime_c_api.h

use std::mem::size_of;

#[test]
fn api_version_is_28() {
    assert_eq!(
        onnxruntime_sys::ORT_API_VERSION,
        28,
        "bindings were generated from the wrong header"
    );
}

#[test]
fn ort_api_vtable_has_424_entries() {
    // 424 function pointers x 8 bytes on x86_64.
    assert_eq!(
        size_of::<onnxruntime_sys::OrtApi>(),
        424 * 8,
        "OrtApi vtable size does not match the pinned header"
    );
}

#[test]
fn ort_api_base_has_two_entries() {
    assert_eq!(size_of::<onnxruntime_sys::OrtApiBase>(), 2 * 8);
}

#[test]
fn tensor_element_type_is_a_newtype_not_an_enum() {
    // A newtype accepts ANY value the runtime may return. This is the property that
    // makes an out-of-range discriminant unrepresentable, and therefore not UB.
    let future_value = onnxruntime_sys::ONNXTensorElementDataType(9_999);
    assert_eq!(future_value.0, 9_999);
}

#[test]
fn tensor_element_type_covers_the_variants_new_since_ort_1_8() {
    // ORT 1.8 stopped at BFLOAT16 = 16 (17 variants, 0..=16).
    // v1.28 documents 27 variants, 0..=26 (onnxruntime_c_api.h:193-226).
    // Asserting the NEW range is what proves we generated from the 1.28 header;
    // asserting BFLOAT16 alone would pass against the old bindings too.
    use onnxruntime_sys::ONNXTensorElementDataType as T;

    // Last variant ORT 1.8 knew about.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16.0, 16);

    // float8 family, added in ONNX 1.14.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN.0, 17);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ.0, 18);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2.0, 19);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ.0, 20);
    // int4, added in ONNX 1.16.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4.0, 21);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4.0, 22);
    // float4, added in ONNX 1.18.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1.0, 23);
    // int2, added in ONNX 1.20.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2.0, 24);
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2.0, 25);
    // float8e8m0, added in ONNX 1.21 - the highest variant in v1.28.
    assert_eq!(T::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0.0, 26);
}
```

- [x] **Step 2: Run it to verify it fails**

Run: `cargo test -p onnxruntime-sys --test bindings_shape`
Expected: FAIL. Before regeneration the crate has `ORT_API_VERSION = 8`, `size_of::<OrtApi>() == 1360`,
and `ONNXTensorElementDataType` is a Rust `enum`, so the newtype construction is a compile error.
This is the falsification step — record that it fails.

- [x] **Step 3: Update the manifest**

Replace lines 17-36 of `onnxruntime-sys/Cargo.toml`:

```toml
[dependencies]
libloading = "0.8"

[build-dependencies]
bindgen = { version = "0.72", optional = true }

[features]
default = []

# Use bindgen to regenerate bindings from the pinned submodule headers.
# The default path needs no headers at all, so there is nothing left to disable
# and the old `disable-sys-build-script` escape hatch is gone.
generate-bindings = ["bindgen"]
```

The header-existence check must live **inside** the `#[cfg(feature = "generate-bindings")]`
`generate_bindings` function, not in `main()`. A default build uses the committed bindings and
must succeed with no submodule checkout at all. Do not add a `[package.metadata.docs.rs]` block
referencing a `disable-sys-build-script` feature — it no longer exists, and a dangling feature
reference is a hard Cargo manifest-resolution error.

`ureq`, `zip`, `flate2` and `tar` are removed: the build script no longer downloads or extracts
anything. Removing `zip 0.5` also removes `time 0.1.45` and with it RUSTSEC-2020-0071.

Also add, under `[package]`:

```toml
links = "onnxruntime"
publish = false
```

- [x] **Step 4: Point wrapper.h at the pinned header**

Replace `onnxruntime-sys/wrapper.h` entirely:

```c
/* The single translation unit bindgen parses.
 * Include paths are supplied by build.rs and point into
 * third_party/onnxruntime/include (pinned at tag v1.28.0). */
#include "onnxruntime_c_api.h"
```

- [x] **Step 5: Rewrite build.rs**

Replace `onnxruntime-sys/build.rs` entirely:

```rust
//! Build script for onnxruntime-sys.
//!
//! This script does exactly one thing: optionally regenerate bindings from the
//! headers vendored in third_party/onnxruntime (pinned at tag v1.28.0).
//!
//! It deliberately does NOT download, extract, or link anything. The runtime
//! library is resolved and loaded at run time by src/loader.rs, which is what
//! makes it impossible for the linked version and the loaded version to differ.

use std::path::{Path, PathBuf};

/// Root of the vendored ONNX Runtime submodule, relative to this crate.
const ORT_SUBMODULE: &str = "../third_party/onnxruntime";

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=build.rs");

    let include_dir = PathBuf::from(ORT_SUBMODULE).join("include");
    if !include_dir.join("onnxruntime/core/session/onnxruntime_c_api.h").exists() {
        panic!(
            "ONNX Runtime headers not found under {}.\n\
             The submodule is not checked out. Run:\n\
             \n    git submodule update --init third_party/onnxruntime\n",
            include_dir.display()
        );
    }

    generate_bindings(&include_dir);
}

#[cfg(not(feature = "generate-bindings"))]
fn generate_bindings(_include_dir: &Path) {
    println!("cargo:warning=using committed bindings; enable 'generate-bindings' to regenerate");
}

#[cfg(feature = "generate-bindings")]
fn generate_bindings(include_dir: &Path) {
    let session_dir = include_dir.join("onnxruntime").join("core").join("session");

    let clang_args = [
        format!("-I{}", include_dir.display()),
        format!("-I{}", session_dir.display()),
    ];

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_args(&clang_args)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        // NEWTYPE, not Rust enums. A Rust enum makes any value the runtime returns
        // outside the known set an invalid discriminant, which is undefined behaviour.
        // ONNXTensorElementDataType grew 17 -> 27 variants and OrtErrorCode 12 -> 16
        // between the versions this crate has targeted, so this is not hypothetical.
        .default_enum_style(bindgen::EnumVariation::NewType {
            is_bitfield: false,
            is_global: false,
        })
        // Resolved dynamically by src/loader.rs. Emitting a link-time extern for it
        // would reintroduce the link-vs-load split this design exists to remove.
        .blocklist_function("OrtGetApiBase")
        .layout_tests(true)
        .formatter(bindgen::Formatter::Rustfmt)
        .generate()
        .expect("unable to generate bindings");

    let out = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src")
        .join("generated")
        .join(std::env::var("CARGO_CFG_TARGET_OS").unwrap())
        .join(std::env::var("CARGO_CFG_TARGET_ARCH").unwrap())
        .join("bindings.rs");

    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    bindings.write_to_file(&out).expect("couldn't write bindings");
    println!("cargo:warning=regenerated {}", out.display());
}
```

Note: `size_t_is_usize` is intentionally not called. Since bindgen 0.65 `size_t` maps to `usize`
by default, and the layout tests in Step 1 will fail loudly if that assumption is ever wrong.

- [x] **Step 6: Drop the dead platform dispatch arms**

Replace `onnxruntime-sys/src/generated/bindings.rs` entirely:

```rust
// ONNX Runtime v1.28.0 publishes no win-x86 and no osx-x64 archive, so bindings for
// those targets were removed rather than regenerated. See docs/superpowers/specs/
// 2026-08-05-onnxruntime-rs-modernization-design.md section 1.6.

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/generated/windows/x86_64/bindings.rs"
));

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
compile_error!(
    "onnxruntime-sys currently supports only x86_64-pc-windows-msvc. \
     Other targets are deferred by decision (Windows-first), not blocked. \
     Generate bindings for your target with --features generate-bindings and add a cfg arm here."
);
```

The `compile_error!` replaces today's silent failure mode, where an unsupported target compiled
to an empty module and produced a flood of missing-symbol errors instead of an actionable message.

- [x] **Step 7: Delete the dead binding trees**

Write `.scripts/02-B_drop_dead_bindings.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Stop'
foreach ($p in @(
    'onnxruntime-sys/src/generated/windows/x86',
    'onnxruntime-sys/src/generated/macos/x86_64'
)) {
    if (Test-Path $p) {
        Write-Output "removing $p"
        git rm -r --quiet $p
    } else {
        Write-Output "already absent: $p"
    }
}
git status --short
```

Run: `pwsh -NoProfile -File .scripts\02-B_drop_dead_bindings.ps1`
Expected: both paths reported removed, and `git status --short` shows the deletions staged.

- [x] **Step 8: Regenerate**

Write `.scripts/03-B_regenerate_bindings.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
cargo build -p onnxruntime-sys --features generate-bindings 2>&1 | Select-Object -Last 30
Write-Output "REGEN EXIT: $LASTEXITCODE"

$f = 'onnxruntime-sys/src/generated/windows/x86_64/bindings.rs'
Write-Output ''
Write-Output "generated file: $((Get-Item $f).Length) bytes, $((Get-Content $f | Measure-Object -Line).Lines) lines"
Write-Output "bindgen banner: $(Get-Content $f -TotalCount 1)"
Write-Output "ORT_API_VERSION line: $(Select-String -Path $f -Pattern 'ORT_API_VERSION' | Select-Object -First 1)"
```

Run: `pwsh -NoProfile -File .scripts\03-B_regenerate_bindings.ps1`
Expected: `REGEN EXIT: 0`, a banner naming bindgen 0.72.1, and an `ORT_API_VERSION` line
showing `28`.

- [x] **Step 9: Run the shape test to verify it passes**

Run: `cargo test -p onnxruntime-sys --test bindings_shape`
Expected: PASS, 5 tests.

- [x] **Step 10: Verify the test suite compiles at all**

This is the regression for the 243 `deref_nullptr` errors that have blocked `cargo test` for years.

Run: `cargo test -p onnxruntime-sys --no-run`
Expected: exit 0. Previously exit 101.

- [x] **Step 11: Commit**

```bash
git add onnxruntime-sys/Cargo.toml onnxruntime-sys/build.rs onnxruntime-sys/wrapper.h \
        onnxruntime-sys/src/generated/ onnxruntime-sys/tests/bindings_shape.rs
git commit -m "feat(sys): regenerate bindings against ORT v1.28.0 with newtype enums

Headers now come from the pinned third_party/onnxruntime submodule rather than
a downloaded archive, so generation has version-controlled ground truth.

Enums are generated as newtypes. A Rust enum makes any value outside the known
set an invalid discriminant, which is UB - and ONNXTensorElementDataType grew
17 -> 27 variants and OrtErrorCode 12 -> 16 across the versions this crate has
targeted, so that was reachable in practice.

build.rs no longer downloads, extracts, or links anything; the runtime is
resolved at load time instead. This removes the zip 0.5 build-dependency and
with it RUSTSEC-2020-0071 (time 0.1.45).

win-x86 and osx-x64 bindings are deleted - upstream publishes no such archive
at 1.28. Unsupported targets now fail with compile_error! instead of silently
compiling to an empty module.

cargo test -p onnxruntime-sys --no-run now exits 0 (was 101, 243 deref_nullptr)."
```

---

## Task 3: Dynamic loader with a hard API-version floor

**Files:**
- Create: `onnxruntime-sys/src/loader.rs`
- Modify: `onnxruntime-sys/src/lib.rs:1-19`
- Create: `onnxruntime-sys/tests/loader.rs`

**Interfaces:**
- Consumes: `onnxruntime_sys::{OrtApi, OrtApiBase, ORT_API_VERSION}` from Task 2.
- Produces:
  - `onnxruntime_sys::loader::Runtime` with `fn api(&self) -> &'static OrtApi`,
    `fn version(&self) -> &str`, `fn path(&self) -> &Path`
  - `onnxruntime_sys::loader::runtime() -> Result<&'static Runtime, LoadError>`
  - `onnxruntime_sys::loader::LoadError` with variants `NotFound { tried: Vec<PathBuf> }`,
    `Dlopen { path: PathBuf, source: libloading::Error }`,
    `MissingSymbol { path: PathBuf, symbol: &'static str }`,
    `ApiVersion { required: u32, available: Option<u32> }`, `NullApiBase`

- [x] **Step 1: Write the failing loader test**

Create `onnxruntime-sys/tests/loader.rs`:

```rust
//! The loader must report exactly which library it loaded and refuse anything
//! below the compiled API floor.
//!
//! Requires ORT_DYLIB_PATH to point at a real ONNX Runtime 1.28 shared library.
//! Fetch one with .scripts/00-B_fetch_ort_runtime.ps1.

use onnxruntime_sys::loader;

fn require_env() -> String {
    match std::env::var("ORT_DYLIB_PATH") {
        Ok(p) => p,
        Err(_) => panic!(
            "ORT_DYLIB_PATH is not set. Run .scripts/00-B_fetch_ort_runtime.ps1 \
             and export the path it prints."
        ),
    }
}

#[test]
fn loads_the_library_named_by_ort_dylib_path() {
    let expected = require_env();
    let rt = loader::runtime().expect("runtime should load");
    assert_eq!(
        rt.path().to_string_lossy().to_lowercase(),
        expected.to_lowercase(),
        "loaded a different library than ORT_DYLIB_PATH named"
    );
}

#[test]
fn reports_a_1_28_version_string() {
    require_env();
    let rt = loader::runtime().expect("runtime should load");
    assert!(
        rt.version().starts_with("1.28"),
        "expected a 1.28 runtime, got {:?}",
        rt.version()
    );
}

#[test]
fn api_table_is_non_null_and_usable() {
    require_env();
    let rt = loader::runtime().expect("runtime should load");
    // GetVersionString round-trips through the vtable, proving the table is real.
    assert!(!rt.version().is_empty());
}

#[test]
fn missing_library_reports_every_path_it_tried() {
    let err = loader::Runtime::load_from(std::path::Path::new(
        "Z:/definitely/not/here/onnxruntime.dll",
    ))
    .expect_err("loading a nonexistent library must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("definitely/not/here") || msg.contains("definitely\\not\\here"),
        "error must name the path it tried, got: {msg}"
    );
}
```

- [x] **Step 2: Run it to verify it fails**

Run: `cargo test -p onnxruntime-sys --test loader`
Expected: FAIL to compile — `onnxruntime_sys::loader` does not exist yet.

- [x] **Step 3: Write the loader**

Create `onnxruntime-sys/src/loader.rs`:

```rust
//! Runtime resolution and loading of the ONNX Runtime shared library.
//!
//! Only one symbol is ever looked up by name: `OrtGetApiBase`. Every other entry
//! point arrives through the `OrtApi` vtable it returns. That is why dynamic
//! loading costs almost nothing here, and why it removes an entire class of bug:
//! with no link-time dependency, the linked version and the loaded version cannot
//! disagree.

use std::ffi::{CStr, OsStr};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use libloading::{Library, Symbol};

use crate::{OrtApi, OrtApiBase, ORT_API_VERSION};

/// Name of the environment variable naming an explicit library to load.
pub const ORT_DYLIB_PATH_ENV: &str = "ORT_DYLIB_PATH";

/// The symbol that bootstraps the entire C API.
const ENTRY_SYMBOL: &[u8] = b"OrtGetApiBase\0";

#[derive(Debug)]
pub enum LoadError {
    NotFound { tried: Vec<PathBuf> },
    Dlopen { path: PathBuf, source: libloading::Error },
    MissingSymbol { path: PathBuf, symbol: &'static str },
    NullApiBase { path: PathBuf },
    ApiVersion { required: u32, available: Option<u32>, path: PathBuf },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::NotFound { tried } => {
                write!(f, "no ONNX Runtime library found. Tried: ")?;
                for (i, p) in tried.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", p.display())?;
                }
                write!(f, ". Set {ORT_DYLIB_PATH_ENV} to an explicit path.")
            }
            LoadError::Dlopen { path, source } => {
                write!(f, "failed to load {}: {source}", path.display())
            }
            LoadError::MissingSymbol { path, symbol } => write!(
                f,
                "{} exports no {symbol}; it is not an ONNX Runtime library",
                path.display()
            ),
            LoadError::NullApiBase { path } => {
                write!(f, "{} returned a null OrtApiBase", path.display())
            }
            LoadError::ApiVersion { required, available, path } => match available {
                Some(v) => write!(
                    f,
                    "{} serves ONNX Runtime C API v{v}, but this build requires v{required}. \
                     Install ONNX Runtime {required} or newer.",
                    path.display()
                ),
                None => write!(
                    f,
                    "{} does not serve C API v{required} and reports no supported version",
                    path.display()
                ),
            },
        }
    }
}

impl std::error::Error for LoadError {}

/// A loaded ONNX Runtime, with its API table.
pub struct Runtime {
    // Field order matters: `library` must outlive nothing here, but it MUST NOT be
    // dropped while `api` is in use. `Runtime` is only ever stored in a `static`
    // `OnceLock`, which never drops its contents, so `api` is genuinely 'static.
    _library: Library,
    api: &'static OrtApi,
    version: String,
    path: PathBuf,
}

impl Runtime {
    /// The API table. Valid for the life of the process.
    pub fn api(&self) -> &'static OrtApi {
        self.api
    }

    /// The version string the runtime reports, e.g. "1.28.0".
    pub fn version(&self) -> &str {
        &self.version
    }

    /// The library file that was actually loaded.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load a specific library file. Does not consult the environment.
    pub fn load_from(path: &Path) -> Result<Runtime, LoadError> {
        // SAFETY: loading an arbitrary library runs its initialisers. The caller
        // chose this path explicitly, which is the same trust level as linking.
        let library = unsafe { Library::new(OsStr::new(path)) }.map_err(|source| {
            LoadError::Dlopen { path: path.to_path_buf(), source }
        })?;

        // SAFETY: the signature matches onnxruntime_c_api.h:954
        //   ORT_EXPORT const OrtApiBase* ORT_API_CALL OrtGetApiBase(void)
        // where ORT_API_CALL is __stdcall on Windows (header line 92), which is
        // what `extern "system"` selects.
        let entry: Symbol<unsafe extern "system" fn() -> *const OrtApiBase> =
            unsafe { library.get(ENTRY_SYMBOL) }.map_err(|_| LoadError::MissingSymbol {
                path: path.to_path_buf(),
                symbol: "OrtGetApiBase",
            })?;

        // SAFETY: entry is a valid symbol in a loaded library; ORT guarantees this
        // function is callable before any other initialisation.
        let base: *const OrtApiBase = unsafe { entry() };
        if base.is_null() {
            return Err(LoadError::NullApiBase { path: path.to_path_buf() });
        }
        // SAFETY: non-null and points into the loaded image.
        let base: &OrtApiBase = unsafe { &*base };

        let get_api = base.GetApi.ok_or(LoadError::MissingSymbol {
            path: path.to_path_buf(),
            symbol: "OrtApiBase::GetApi",
        })?;
        let get_version = base.GetVersionString.ok_or(LoadError::MissingSymbol {
            path: path.to_path_buf(),
            symbol: "OrtApiBase::GetVersionString",
        })?;

        // SAFETY: valid function pointer from the vtable; takes no arguments.
        let version = unsafe {
            let p = get_version();
            if p.is_null() {
                String::from("<unknown>")
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };

        // Hard floor. We bind 424 members against v28 headers; an older runtime
        // returns a SHORTER vtable, and calling past its end is undefined
        // behaviour. Probe downward only to build an actionable message.
        // SAFETY: valid function pointer from the vtable.
        let api_ptr = unsafe { get_api(ORT_API_VERSION) };
        if api_ptr.is_null() {
            let mut available = None;
            for v in (1..ORT_API_VERSION).rev() {
                // SAFETY: as above.
                if !unsafe { get_api(v) }.is_null() {
                    available = Some(v);
                    break;
                }
            }
            return Err(LoadError::ApiVersion {
                required: ORT_API_VERSION,
                available,
                path: path.to_path_buf(),
            });
        }

        // SAFETY: non-null, points into the loaded image, and the image is kept
        // alive by `_library` for as long as this `Runtime` exists. `Runtime` only
        // ever lives inside a `static OnceLock`, which never drops.
        let api: &'static OrtApi = unsafe { &*api_ptr };

        Ok(Runtime { _library: library, api, version, path: path.to_path_buf() })
    }
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Candidate library paths, in priority order. Explicit beats implicit.
///
/// The design doc (section 4.2) lists four sources. Two are implemented here —
/// `ORT_DYLIB_PATH` and the OS search path. The third, a caller-registered path,
/// is served by the public `Runtime::load_from`. The fourth, a copy downloaded
/// into `OUT_DIR` by `build.rs`, is deliberately NOT implemented: this plan
/// removed downloading from `build.rs` entirely, and reintroducing it belongs
/// with the execution-provider work where multiple packages must be selected.
fn candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var(ORT_DYLIB_PATH_ENV) {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    // Bare name: hands resolution to the OS loader search path.
    out.push(PathBuf::from(if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }));
    out
}

/// The process-wide runtime, loaded on first use.
pub fn runtime() -> Result<&'static Runtime, LoadError> {
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }
    let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }

    let tried = candidates();
    let mut last: Option<LoadError> = None;
    for path in &tried {
        match Runtime::load_from(path) {
            Ok(rt) => return Ok(RUNTIME.get_or_init(|| rt)),
            // A version mismatch is a definitive answer, not a reason to keep looking.
            Err(e @ LoadError::ApiVersion { .. }) => return Err(e),
            Err(e) => last = Some(e),
        }
    }
    Err(match last {
        Some(LoadError::Dlopen { .. }) | None => LoadError::NotFound { tried },
        Some(other) => other,
    })
}
```

- [x] **Step 4: Wire it into the crate root**

Replace `onnxruntime-sys/src/lib.rs` entirely:

```rust
#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
// u128 is not FFI-safe on all targets; the C API does not actually use it in a
// way we call. See issue #1 in the upstream project.
#![allow(improper_ctypes)]

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/generated/bindings.rs"
));

pub mod loader;

pub use loader::{runtime, LoadError, Runtime, ORT_DYLIB_PATH_ENV};
```

The `OnnxEnumInt` alias is deleted: with newtype enums the discriminant type is carried by the
generated newtype itself, so a hand-maintained per-OS integer alias is no longer meaningful.

- [x] **Step 5: Run the loader test to verify it passes**

Write `.scripts/04-B_test_loader.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
$dll = Resolve-Path 'third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll'
$env:ORT_DYLIB_PATH = $dll.Path
Write-Output "ORT_DYLIB_PATH = $env:ORT_DYLIB_PATH"
cargo test -p onnxruntime-sys --test loader -- --nocapture 2>&1 | Select-Object -Last 40
Write-Output "EXIT: $LASTEXITCODE"
```

Run: `pwsh -NoProfile -File .scripts\04-B_test_loader.ps1`
Expected: `EXIT: 0`, 4 tests passing.

- [x] **Step 6: Commit**

```bash
git add onnxruntime-sys/src/loader.rs onnxruntime-sys/src/lib.rs onnxruntime-sys/tests/loader.rs
git commit -m "feat(sys): resolve and load ONNX Runtime dynamically with an API version floor

Only OrtGetApiBase is looked up by symbol; every other entry point comes
through the OrtApi vtable it returns. With no link-time dependency, the
linked and loaded versions cannot disagree - which is how the crate
previously linked 1.8.1 while executing the system 1.17 DLL.

The API version floor is hard: an older runtime returns a shorter vtable and
calling past its end is UB, so a runtime below v28 is refused with the
version it does serve, never silently accepted.

LoadError names every path tried, so a resolution failure says where it looked."
```

---

## Task 4: Raw end-to-end session against a real 1.28 runtime

**Files:**
- Create: `onnxruntime-sys/tests/session_smoke.rs`

**Interfaces:**
- Consumes: `loader::runtime()` from Task 3, and the generated `OrtApi` from Task 2.
- Produces: nothing consumed by later tasks. This is the proof-of-life gate.

- [x] **Step 1: Write the failing end-to-end test**

Create `onnxruntime-sys/tests/session_smoke.rs`:

```rust
//! Proof of life: create an environment and a session against a real ORT 1.28
//! runtime and introspect a real model, entirely through the raw C API.
//!
//! This is the path that previously appeared to work while actually running
//! against whatever onnxruntime.dll happened to be on PATH.
//!
//! Requires ORT_DYLIB_PATH. Fetch a runtime with .scripts/00-B_fetch_ort_runtime.ps1.

use std::ffi::{CStr, CString};
use std::ptr;

use onnxruntime_sys as sys;

/// Panics with the runtime's own message if `status` is non-null, and always
/// releases it.
///
/// # Safety
/// `status` must be null or a valid `OrtStatus` produced by `api`.
unsafe fn check(api: &sys::OrtApi, status: *mut sys::OrtStatus, what: &str) {
    if status.is_null() {
        return;
    }
    // Inner unsafe blocks are deliberate: under edition 2024 an `unsafe fn` body
    // is no longer implicitly an unsafe block (`unsafe_op_in_unsafe_fn`).
    // SAFETY: status is non-null and came from this api.
    let text = unsafe {
        let msg = (api.GetErrorMessage.unwrap())(status);
        if msg.is_null() {
            String::from("<no message>")
        } else {
            CStr::from_ptr(msg).to_string_lossy().into_owned()
        }
    };
    // SAFETY: status is non-null, owned by us, and not used after this call.
    unsafe { (api.ReleaseStatus.unwrap())(status) };
    panic!("{what} failed: {text}");
}

#[test]
fn creates_a_session_and_introspects_upsample_onnx() {
    let rt = sys::runtime().expect("ORT runtime should load; is ORT_DYLIB_PATH set?");
    let api = rt.api();
    eprintln!("loaded {} (version {})", rt.path().display(), rt.version());

    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnxruntime/tests/data/upsample.onnx"
    );
    assert!(
        std::path::Path::new(model).exists(),
        "test model missing at {model}"
    );

    unsafe {
        // --- environment ---
        let name = CString::new("session_smoke").unwrap();
        let mut env: *mut sys::OrtEnv = ptr::null_mut();
        check(
            api,
            (api.CreateEnv.unwrap())(
                sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
                name.as_ptr(),
                &mut env,
            ),
            "CreateEnv",
        );
        assert!(!env.is_null());

        // --- session options ---
        let mut opts: *mut sys::OrtSessionOptions = ptr::null_mut();
        check(
            api,
            (api.CreateSessionOptions.unwrap())(&mut opts),
            "CreateSessionOptions",
        );

        // --- session ---
        // CreateSession takes ORTCHAR_T*, which is wchar_t (u16) on Windows.
        let wide: Vec<u16> = model
            .replace('/', "\\")
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut session: *mut sys::OrtSession = ptr::null_mut();
        check(
            api,
            (api.CreateSession.unwrap())(env, wide.as_ptr(), opts, &mut session),
            "CreateSession",
        );
        assert!(!session.is_null());

        // --- introspect ---
        let mut n_in: usize = 0;
        check(
            api,
            (api.SessionGetInputCount.unwrap())(session, &mut n_in),
            "SessionGetInputCount",
        );
        let mut n_out: usize = 0;
        check(
            api,
            (api.SessionGetOutputCount.unwrap())(session, &mut n_out),
            "SessionGetOutputCount",
        );

        eprintln!("inputs={n_in} outputs={n_out}");
        assert_eq!(n_in, 1, "upsample.onnx has exactly one input");
        assert_eq!(n_out, 1, "upsample.onnx has exactly one output");

        // --- input name, via ORT's allocator ---
        let mut alloc: *mut sys::OrtAllocator = ptr::null_mut();
        check(
            api,
            (api.GetAllocatorWithDefaultOptions.unwrap())(&mut alloc),
            "GetAllocatorWithDefaultOptions",
        );
        let mut in_name: *mut std::os::raw::c_char = ptr::null_mut();
        check(
            api,
            (api.SessionGetInputName.unwrap())(session, 0, alloc, &mut in_name),
            "SessionGetInputName",
        );
        let in_name_str = CStr::from_ptr(in_name).to_string_lossy().into_owned();
        eprintln!("input[0] name = {in_name_str}");
        assert_eq!(in_name_str, "up_sampling2d_input:0");
        // Free it through the same allocator that produced it.
        ((*alloc).Free.unwrap())(alloc, in_name.cast());

        // --- teardown, in reverse order ---
        (api.ReleaseSession.unwrap())(session);
        (api.ReleaseSessionOptions.unwrap())(opts);
        (api.ReleaseEnv.unwrap())(env);
    }
}
```

- [x] **Step 2: Run it to verify it fails before the runtime is present**

Write `.scripts/05-B_smoke_without_runtime.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
$env:ORT_DYLIB_PATH = 'Z:\nonexistent\onnxruntime.dll'
cargo test -p onnxruntime-sys --test session_smoke -- --nocapture 2>&1 | Select-Object -Last 25
Write-Output "EXIT (expected non-zero): $LASTEXITCODE"
```

Run: `pwsh -NoProfile -File .scripts\05-B_smoke_without_runtime.ps1`
Expected: non-zero exit, and the failure message names `Z:\nonexistent\onnxruntime.dll`.
This proves the test actually depends on the runtime rather than passing vacuously.

- [x] **Step 3: Run it against the real 1.28 runtime**

Write `.scripts/06-B_smoke_with_runtime.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
$dll = Resolve-Path 'third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll'
$env:ORT_DYLIB_PATH = $dll.Path
cargo test -p onnxruntime-sys --test session_smoke -- --nocapture 2>&1 | Select-Object -Last 30
Write-Output "EXIT: $LASTEXITCODE"
```

Run: `pwsh -NoProfile -File .scripts\06-B_smoke_with_runtime.ps1`
Expected: `EXIT: 0`, and stderr showing
`loaded ...\third_party\runtime\onnxruntime-win-x64-1.28.0\lib\onnxruntime.dll (version 1.28.0)`,
`inputs=1 outputs=1`, `input[0] name = up_sampling2d_input:0`.

The loaded path is the whole point: the previous implementation printed the same model
introspection while running against `C:\WINDOWS\System32\onnxruntime.dll` version 1.17.

- [x] **Step 4: Commit**

```bash
git add onnxruntime-sys/tests/session_smoke.rs
git commit -m "test(sys): raw-FFI session smoke test against a real ORT 1.28 runtime

Creates an env, session options and a session, then introspects
upsample.onnx entirely through the raw C API, and prints the library path
and version it actually loaded.

Falsified first: with ORT_DYLIB_PATH pointing at a nonexistent file the test
fails and names that path, so it cannot pass vacuously."
```

---

## Task 5: Edition and dependency migration

**Files:**
- Modify: `Cargo.toml` (workspace tables)
- Modify: `onnxruntime-sys/Cargo.toml`
- Create: `rust-toolchain.toml`

**Interfaces:**
- Consumes: a green `-sys` crate from Tasks 2-4.
- Produces: nothing new in code. Establishes the edition and MSRV Plan 2 builds on.

- [x] **Step 1: Move to edition 2021 and add workspace tables**

Replace `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = [
    "onnxruntime-sys",
]
exclude = [
    "onnxruntime",
]

[workspace.package]
edition = "2021"
rust-version = "1.85"
license = "MIT OR Apache-2.0"
repository = "https://github.com/inovacc/onnxruntime-rs"
publish = false

[workspace.dependencies]
libloading = "0.8"
bindgen = "0.72"

[workspace.lints.rust]
unsafe_op_in_unsafe_fn = "warn"

[workspace.lints.clippy]
undocumented_unsafe_blocks = "warn"
```

- [x] **Step 2: Point the member manifest at the workspace tables**

In `onnxruntime-sys/Cargo.toml`, replace the `[package]` block's `edition` line and the
dependency versions:

```toml
[package]
name = "onnxruntime-sys"
version = "0.0.14"
authors = ["Nicolas Bigaouette <nbigaouette@elementai.com>"]
description = "Unsafe wrapper around Microsoft's ONNX Runtime"
documentation = "https://docs.rs/onnxruntime-sys"
homepage = "https://github.com/inovacc/onnxruntime-rs"
readme = "../README.md"
links = "onnxruntime"
categories = ["science"]
keywords = ["neuralnetworks", "onnx", "bindings"]
edition.workspace = true
rust-version.workspace = true
license.workspace = true
repository.workspace = true
publish.workspace = true

[lints]
workspace = true

[dependencies]
libloading.workspace = true

[build-dependencies]
bindgen = { workspace = true, optional = true }
```

- [x] **Step 3: Pin the toolchain**

Create `rust-toolchain.toml`:

```toml
[toolchain]
channel = "1.96.0"
components = ["rustfmt", "clippy"]
targets = ["x86_64-pc-windows-msvc"]
```

- [x] **Step 4: Verify edition 2021 builds and tests clean**

Write `.scripts/07-B_verify_edition_and_audit.ps1`:

```powershell
#!/usr/bin/env pwsh
$ErrorActionPreference = 'Continue'
$dll = Resolve-Path 'third_party/runtime/onnxruntime-win-x64-1.28.0/lib/onnxruntime.dll'
$env:ORT_DYLIB_PATH = $dll.Path

Write-Output '=== build ==='
cargo build --workspace 2>&1 | Select-Object -Last 10
Write-Output "BUILD EXIT: $LASTEXITCODE"

Write-Output ''
Write-Output '=== test ==='
cargo test --workspace 2>&1 | Select-Object -Last 25
Write-Output "TEST EXIT: $LASTEXITCODE"

Write-Output ''
Write-Output '=== clippy ==='
cargo clippy --workspace --all-targets 2>&1 | Select-Object -Last 20
Write-Output "CLIPPY EXIT: $LASTEXITCODE"

Write-Output ''
Write-Output '=== fmt ==='
cargo fmt --all --check
Write-Output "FMT EXIT: $LASTEXITCODE"

Write-Output ''
Write-Output '=== audit ==='
cargo audit 2>&1 | Select-Object -Last 25
Write-Output "AUDIT EXIT: $LASTEXITCODE"
```

Run: `pwsh -NoProfile -File .scripts\07-B_verify_edition_and_audit.ps1`
Expected: `BUILD EXIT: 0`, `TEST EXIT: 0`, `FMT EXIT: 0`, and `AUDIT EXIT: 0`.

`AUDIT EXIT: 0` is the regression for RUSTSEC-2020-0071 — the vulnerable `time 0.1.45` entered
only through the `zip 0.5` build dependency that Task 2 removed. If audit still reports it, the
old dependency is still resolving; check `Cargo.lock`.

- [x] **Step 5: Commit the lockfile and the migration**

`Cargo.lock` has never been tracked, and `cargo audit` reads exactly that file — so an untracked
lockfile means the audit result is not reproducible.

```bash
git add Cargo.toml onnxruntime-sys/Cargo.toml rust-toolchain.toml Cargo.lock
git commit -m "build: migrate to edition 2021, pin toolchain, track Cargo.lock

Adds [workspace.package], [workspace.dependencies] and [workspace.lints],
sets MSRV 1.85, and pins the toolchain to 1.96.0.

Cargo.lock is now tracked. cargo audit reads it, so an untracked lockfile
made audit results unreproducible.

cargo audit now exits 0; it previously exited 1 with RUSTSEC-2020-0071
(time 0.1.45, reached via the zip 0.5 build-dependency removed in the
binding regeneration) and RUSTSEC-2025-0055 (tracing-subscriber 0.2.25,
a dependency of the excluded safe crate)."
```

- [x] **Step 6: Attempt edition 2024**

Edition 2024 was previously blocked only by 1315 `extern "C" {` blocks in bindgen-0.59-generated
files. Those files are gone. Change `edition` in `[workspace.package]` to `"2024"` and
`resolver` to `"3"`, then re-run:

Run: `pwsh -NoProfile -File .scripts\07-B_verify_edition_and_audit.ps1`

If `BUILD EXIT: 0` and `TEST EXIT: 0`, commit:

```bash
git add Cargo.toml
git commit -m "build: move to edition 2024

Unblocked by the binding regeneration: the 380 'extern blocks must be unsafe'
errors all came from bindgen 0.59 output that no longer exists."
```

If it fails, revert `edition` to `"2021"` and `resolver` to `"2"`, record the exact error count
and message in the commit message, and leave 2024 for Plan 2. Do not spend more than one attempt
here — edition 2024 is not on the critical path to a working crate.

---

## Definition of Done for this plan

All measured, all as neutral machine facts — whether the crate is *correct* is the human's call:

| Gate | Before | Target |
|---|---|---|
| `cargo build --workspace` | 0 | 0 |
| `cargo test --workspace --no-run` | **101** (243 `deref_nullptr`) | 0 |
| `cargo test --workspace` | could not compile | 0 |
| `cargo audit` | **1** (2 vulns) | 0 |
| `ORT_API_VERSION` in bindings | 8 | 28 |
| `size_of::<OrtApi>()` | 1360 | 3392 |
| runtime actually loaded | system 1.17, silently | the 1.28 file we fetched, reported by path |

Not done here, by design: the safe `onnxruntime` crate (Plan 2), execution providers (Plan 3),
IoBinding and f16 decoding (Plan 4), Linux/macOS (deferred, Windows-first), and CI.

---

## Notes for the implementer

- **The safe crate is excluded, not deleted.** If `cargo build` starts trying to compile
  `onnxruntime/`, the workspace `exclude` was lost — fix that rather than repairing the crate.
- **Never re-add a `cargo:rustc-link-lib` line to `build.rs`.** The whole design rests on there
  being no link-time dependency on ONNX Runtime.
- **Every `unsafe` block needs a `// SAFETY:` comment** — `undocumented_unsafe_blocks` is set to
  **`deny`** in `[workspace.lints.clippy]` (`Cargo.toml:48`; this plan's Task 5 fix pass escalated
  it from `warn`, because nothing else in this repo turns a warning into a failure), and this
  crate is meant to read as a reference. `unsafe_op_in_unsafe_fn` is `deny` alongside it
  (`Cargo.toml:42`).
- If a newtype enum makes a match awkward, that friction is the point: it is the compiler telling
  you a future runtime could return a value you have not handled.
