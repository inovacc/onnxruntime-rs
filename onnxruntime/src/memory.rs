use tracing::debug;

use onnxruntime_sys as sys;

use tracing::error;

use crate::{
    api,
    error::{assert_not_null_pointer, status_to_result, OrtError, Result},
    AllocatorType, MemType,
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
    use test_env_log::test;

    #[test]
    fn memory_info_constructor_destructor() {
        let memory_info = MemoryInfo::new(AllocatorType::Arena, MemType::Default).unwrap();
        std::mem::drop(memory_info);
    }
}
