// ONNX Runtime v1.28.0 publishes no win-x86 and no osx-x64 archive, so bindings for
// those targets were removed rather than regenerated. See docs/superpowers/specs/
// 2026-08-05-onnxruntime-rs-modernization-design.md section 1.6.
//
// linux/x86_64 and macos/aarch64 were also deleted even though upstream v1.28.0
// does publish both a linux-x64 archive and an osx-arm64 archive (so section 1.6
// does not justify removing either one): both were unreachable behind the
// compile_error! dispatcher below and stale at the ORT 1.8.1 shape, so keeping
// them around could only mislead a reader into thinking they were live,
// supported bindings.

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
