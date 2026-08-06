//! A caller-supplied `OrtAllocator` that counts every block it hands out and
//! every block it takes back.
//!
//! `#[cfg(test)]` only. It is not API; it is the crate's measuring instrument.
//!
//! # Why it exists
//!
//! Several properties of this crate are invisible from outside it and invisible
//! to a `#[global_allocator]` counter as well, because the memory involved never
//! reaches Rust's allocator at all:
//!
//! * the arrays `GetBoundOutputNames` and `GetBoundOutputValues` allocate are
//!   allocated by an `OrtAllocator`, so only an `OrtAllocator` can see them
//!   freed (`io_binding::tests`);
//! * "did this `Drop` release an `OrtValue` it does not own?" is not observable
//!   through the public API at all -- a released `OrtValue` still compares equal
//!   to itself. Building the tensor through an allocator whose `Free` counts
//!   turns that question into an integer (`session::tests`).
//!
//! # Why it lives here and not in each test module
//!
//! It used to be copied into three places -- `session.rs`'s tests,
//! `io_binding.rs`'s tests, and `tests/contract_probes.rs` -- as three
//! near-identical ~90-line blocks of `unsafe extern "C"` code. Two of those were
//! in-crate and are now this one module. Three independently drifting copies of
//! an instrument whose entire job is to be trustworthy is one copy too many: a
//! fix to one (an alignment bug, a missed `Reserve`) would silently leave the
//! others wrong, and a test measuring with a wrong instrument reports a green
//! that means nothing.
//!
//! **`tests/contract_probes.rs` keeps its own copy, and that is not an
//! oversight.** It is an integration test: it links against the crate as an
//! external consumer would, so it can only reach `pub` items. This module is
//! `pub(crate)` and `#[cfg(test)]`, so it is unreachable from there, and making
//! it reachable would mean exporting a test instrument as public API. The copy
//! stays; if this file changes in a way that matters, that copy has to be
//! updated by hand.

use std::{
    alloc::Layout,
    ffi::c_void,
    sync::atomic::{AtomicUsize, Ordering},
};

use onnxruntime_sys as sys;

use crate::memory::MemoryInfo;

/// Bytes reserved ahead of every block so `Free` can rebuild the `Layout`.
///
/// 64 rather than `size_of::<usize>()` so the pointer handed to ONNX Runtime
/// keeps 64-byte alignment, which is what its own CPU allocator provides.
const HEADER: usize = 64;

/// # Safety
///
/// The returned pointer must be freed only by [`header_free`].
unsafe fn header_alloc(size: usize) -> *mut c_void {
    let Ok(layout) = Layout::from_size_align(size + HEADER, HEADER) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout` has a non-zero size, because `HEADER` is 64.
    let base = unsafe { std::alloc::alloc(layout) };
    if base.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `base` points at `size + HEADER` writable bytes aligned to 64, so
    // the first `size_of::<usize>()` of them are a valid place for the length
    // and `base + HEADER` is in bounds.
    unsafe {
        base.cast::<usize>().write(size);
        base.add(HEADER).cast::<c_void>()
    }
}

/// # Safety
///
/// `p` must be null, or a pointer [`header_alloc`] returned that has not been
/// freed.
unsafe fn header_free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    // SAFETY: by this function's contract `p` came from `header_alloc`, so
    // `p - HEADER` is the start of that allocation and the size it wrote is
    // still there.
    unsafe {
        let base = p.cast::<u8>().sub(HEADER);
        let size = base.cast::<usize>().read();
        let layout = Layout::from_size_align(size + HEADER, HEADER)
            .expect("the layout that allocated this block is representable");
        std::alloc::dealloc(base, layout);
    }
}

/// A caller-supplied `OrtAllocator` that counts what is done with it.
///
/// `#[repr(C)]` with `base` first is load-bearing: ONNX Runtime is handed
/// `&mut base` and passes it back as `this_`, so casting `this_` to
/// `*const CountingAllocator` is only valid because the two share an address.
#[repr(C)]
pub(crate) struct CountingAllocator {
    base: sys::OrtAllocator,
    allocs: AtomicUsize,
    frees: AtomicUsize,
    info: *const sys::OrtMemoryInfo,
}

unsafe extern "C" fn ca_alloc(this_: *mut sys::OrtAllocator, size: usize) -> *mut c_void {
    // SAFETY: ONNX Runtime only ever passes back the pointer it was given, which
    // is `&mut CountingAllocator::base`; `base` is the first field of a
    // `#[repr(C)]` struct, so that address is the struct's address. The struct
    // outlives every block allocated through it, which is what the C API
    // requires of a caller-supplied allocator.
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.allocs.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the result is only ever released through `ca_free`, which calls
    // `header_free`.
    unsafe { header_alloc(size) }
}

unsafe extern "C" fn ca_free(this_: *mut sys::OrtAllocator, p: *mut c_void) {
    // SAFETY: as in `ca_alloc`.
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.frees.fetch_add(1, Ordering::SeqCst);
    // SAFETY: ONNX Runtime passes back a pointer this allocator returned from
    // `ca_alloc`, i.e. from `header_alloc`, and does so once per block.
    unsafe { header_free(p) };
}

unsafe extern "C" fn ca_info(this_: *const sys::OrtAllocator) -> *const sys::OrtMemoryInfo {
    // SAFETY: as in `ca_alloc`.
    let me = unsafe { &*this_.cast::<CountingAllocator>() };
    me.info
}

impl CountingAllocator {
    /// Boxed so the address handed to ONNX Runtime does not move.
    pub(crate) fn boxed(memory_info: &MemoryInfo) -> Box<Self> {
        Box::new(CountingAllocator {
            base: sys::OrtAllocator {
                version: sys::ORT_API_VERSION,
                Alloc: Some(ca_alloc),
                Free: Some(ca_free),
                Info: Some(ca_info),
                // Same signature as `Alloc`; ONNX Runtime falls back to `Alloc`
                // when this is null, so pointing both at one function keeps the
                // counters describing one pool.
                Reserve: Some(ca_alloc),
                GetStats: None,
                AllocOnStream: None,
                Shrink: None,
            },
            allocs: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
            info: memory_info.ptr,
        })
    }

    /// The `OrtAllocator` view ONNX Runtime is handed.
    pub(crate) fn as_ort(&mut self) -> *mut sys::OrtAllocator {
        &raw mut self.base
    }

    /// How many blocks this allocator has handed out.
    pub(crate) fn allocs(&self) -> usize {
        self.allocs.load(Ordering::SeqCst)
    }

    /// How many blocks have been handed back.
    pub(crate) fn frees(&self) -> usize {
        self.frees.load(Ordering::SeqCst)
    }
}
