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
