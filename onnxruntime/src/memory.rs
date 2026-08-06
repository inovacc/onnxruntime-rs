use tracing::debug;

use onnxruntime_sys as sys;

use tracing::error;

use crate::{
    AllocatorType, MemType, api,
    error::{OrtError, Result, assert_not_null_pointer, status_to_result},
};

#[derive(Debug)]
pub(crate) struct MemoryInfo {
    pub ptr: *mut sys::OrtMemoryInfo,
}

impl MemoryInfo {
    #[tracing::instrument]
    pub fn new(allocator: AllocatorType, memory_type: MemType) -> Result<Self> {
        debug!("Creating new memory info.");
        let mut memory_info_ptr: *mut sys::OrtMemoryInfo = std::ptr::null_mut();
        // SAFETY: both arguments are C enumerators passed by value, so there is
        // no pointer for the runtime to follow into this process except
        // `memory_info_ptr` -- a local this frame owns, borrowed uniquely for
        // the call, which `CreateCpuMemoryInfo` only writes to.
        let status = unsafe {
            api()?.CreateCpuMemoryInfo.unwrap()(
                allocator.into(),
                memory_type.into(),
                &mut memory_info_ptr,
            )
        };
        // SAFETY: `status` is the value `CreateCpuMemoryInfo` just returned, so it
        // is null or an `OrtStatus` this process owns and has not released, and
        // it is not used again after ownership transfers here.
        unsafe { status_to_result(status) }.map_err(OrtError::CreateCpuMemoryInfo)?;
        assert_not_null_pointer(memory_info_ptr, "MemoryInfo")?;

        Ok(Self {
            ptr: memory_info_ptr,
        })
    }
}

impl Drop for MemoryInfo {
    #[tracing::instrument]
    fn drop(&mut self) {
        if self.ptr.is_null() {
            error!("MemoryInfo pointer is null, not dropping.");
        } else {
            debug!("Dropping the memory information.");
            // `drop` cannot return an error; reaching here means the memory
            // info was created, so the library already loaded.
            match api() {
                // SAFETY: `self.ptr` is the `OrtMemoryInfo` this `MemoryInfo`
                // owns. `new` returned only after establishing it non-null, the
                // branch above re-checks that, `MemoryInfo` is not `Clone` so no
                // second owner exists, and `drop` runs exactly once -- so this
                // releases it exactly once. The field is nulled immediately
                // after, so even a second `drop` would take the other branch.
                Ok(api) => unsafe { api.ReleaseMemoryInfo.unwrap()(self.ptr) },
                Err(e) => error!(
                    "Cannot reach the ONNX Runtime API to release the memory info: {}",
                    e
                ),
            }
        }

        self.ptr = std::ptr::null_mut();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_log::test;

    #[test]
    fn memory_info_constructor_destructor() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        std::mem::drop(memory_info);
    }
}
