#!/usr/bin/env pwsh
#
# PREREQUISITE, not an audit artifact.
#
# This script is tracked in git on purpose. It is the only documented way to
# populate `third_party/runtime/`, which is gitignored (a ~300 MB release zip
# does not belong in this repository), and `.cargo/config.toml` points
# `ORT_DYLIB_PATH` at the file it unpacks. Without it a fresh clone cannot run
# the test suite: the loader tests fail loudly rather than skip, by design, and
# they would fail naming a script nobody could read.
#
# The rest of `.scripts/` is genuinely ephemeral -- per-run command-audit
# artifacts -- and stays gitignored. This one is a build input, so it lives in
# the tracked `scripts/` directory instead.
#
# Usage, from anywhere:
#
#     pwsh -NoProfile -File scripts/fetch-ort-runtime.ps1
#
# Downloads the official ONNX Runtime 1.28.0 Windows x64 release from GitHub,
# verifies its SHA-256 against the pin below, unpacks it under
# `third_party/runtime/`, and prints the resolved DLL path and its file version.
# A checksum mismatch is fatal: it means the bytes are not the ones this pin was
# taken against, and no further step should trust them.
#
# Windows x86_64 is the only supported target today. Linux and macOS are
# deferred by decision (Windows first), not blocked.

$ErrorActionPreference = 'Stop'

# Anchor every path to the repository root -- the parent of this script's
# directory -- so the script works from any working directory rather than only
# from the repo root.
$repoRoot = Split-Path -Parent $PSScriptRoot

$ver  = '1.28.0'
$name = "onnxruntime-win-x64-$ver"
$zip  = "$name.zip"
$url  = "https://github.com/microsoft/onnxruntime/releases/download/v$ver/$zip"
$dest = Join-Path $repoRoot 'third_party/runtime'
$out  = Join-Path $dest $zip

# Pinned SHA-256 of the release zip above, recorded when it was first fetched.
# Every subsequent run is verified against it.
$EXPECTED_SHA256 = 'abef733dacbe2f571547a7150b479b5cb9cc0df22f96c24983a42cadb1b4f8bc'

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
Write-Output 'The repo .cargo/config.toml already points ORT_DYLIB_PATH at this file,'
Write-Output 'so `cargo test -p onnxruntime-sys` needs no further setup. To load a'
Write-Output 'DIFFERENT runtime instead, set the variable in your shell -- Cargo does not'
Write-Output 'override a variable that is already set:'
Write-Output ''
Write-Output "  `$env:ORT_DYLIB_PATH = '$((Resolve-Path $dll).Path)'"
