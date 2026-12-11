//! CPU reference buffer implementation backed by host memory.

use std::sync::{
    RwLock, RwLockReadGuard, RwLockWriteGuard,
    atomic::{AtomicU64, Ordering},
};

use gpu_compute::{
    buffer::{BufferDesc, BufferHandle, DeviceBuffer},
    error::DeviceError,
};

const ERR_LOCK_POISONED: &str = "cpu buffer rwlock poisoned";
const ERR_OFFSET_OVERFLOW: &str = "buffer offset calculation overflowed";

static NEXT_BUFFER_HANDLE: AtomicU64 = AtomicU64::new(1);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static PEAK_ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns the current and peak buffer memory usage tracked by [`CpuBuffer`].
#[must_use]
pub fn current_memory_usage() -> gpu_compute::caps::MemoryUsage {
    gpu_compute::caps::MemoryUsage {
        allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        peak_allocated_bytes: PEAK_ALLOCATED_BYTES.load(Ordering::Relaxed),
        available_bytes: None,
    }
}

/// An in-memory CPU buffer backed by an `RwLock<Vec<u8>>`.
#[derive(Debug)]
pub struct CpuBuffer {
    handle: BufferHandle,
    desc: BufferDesc,
    data: RwLock<Vec<u8>>,
}

impl Drop for CpuBuffer {
    fn drop(&mut self) {
        ALLOCATED_BYTES.fetch_sub(self.desc.size_bytes, Ordering::Relaxed);
    }
}

impl CpuBuffer {
    /// Allocates a new zero-initialized CPU buffer according to the given description.
    #[must_use]
    pub fn new(desc: &BufferDesc) -> Self {
        let handle = BufferHandle(NEXT_BUFFER_HANDLE.fetch_add(1, Ordering::Relaxed));
        let prev = ALLOCATED_BYTES.fetch_add(desc.size_bytes, Ordering::Relaxed);
        let new_total = prev.saturating_add(desc.size_bytes);
        PEAK_ALLOCATED_BYTES.fetch_max(new_total, Ordering::Relaxed);
        let size = match usize::try_from(desc.size_bytes) {
            Ok(s) => s,
            Err(err) => {
                tracing::error!("Buffer size overflow in CpuBuffer::new: {err}");
                0
            }
        };
        Self {
            handle,
            desc: desc.clone(),
            data: RwLock::new(vec![0u8; size]),
        }
    }

    /// Acquires shared read access to the underlying byte storage.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the lock is poisoned.
    pub fn read_lock(&self) -> Result<RwLockReadGuard<'_, Vec<u8>>, DeviceError> {
        self.data.read().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_LOCK_POISONED}: {e}"),
        })
    }

    /// Acquires exclusive write access to the underlying byte storage.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the lock is poisoned.
    pub fn write_lock(&self) -> Result<RwLockWriteGuard<'_, Vec<u8>>, DeviceError> {
        self.data.write().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_LOCK_POISONED}: {e}"),
        })
    }

    /// Returns the buffer allocation description.
    #[must_use]
    pub const fn desc(&self) -> &BufferDesc {
        &self.desc
    }
}

impl DeviceBuffer for CpuBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.desc.size_bytes
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let buf_len = self.size_bytes();
        let data_len = data.len() as u64;

        let end = offset
            .checked_add(data_len)
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_OFFSET_OVERFLOW.to_owned(),
            })?;

        if end > buf_len {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: data_len,
                buffer_size: buf_len,
            });
        }

        let start_usize = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: format!("{e}"),
        })?;
        let end_usize = usize::try_from(end).map_err(|e| DeviceError::Backend {
            message: format!("{e}"),
        })?;

        let mut guard = self.write_lock()?;
        let slice = guard
            .get_mut(start_usize..end_usize)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: data_len,
                buffer_size: buf_len,
            })?;
        slice.copy_from_slice(data);
        drop(guard);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let buf_len = self.size_bytes();
        let out_len = out.len() as u64;

        let end = offset
            .checked_add(out_len)
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_OFFSET_OVERFLOW.to_owned(),
            })?;

        if end > buf_len {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: out_len,
                buffer_size: buf_len,
            });
        }

        let start_usize = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: format!("{e}"),
        })?;
        let end_usize = usize::try_from(end).map_err(|e| DeviceError::Backend {
            message: format!("{e}"),
        })?;

        let guard = self.read_lock()?;
        let slice = guard
            .get(start_usize..end_usize)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: out_len,
                buffer_size: buf_len,
            })?;
        out.copy_from_slice(slice);
        drop(guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_buffer_read_write_bounds() {
        let desc = BufferDesc::storage(16);
        let buf = CpuBuffer::new(&desc);
        assert_eq!(buf.size_bytes(), 16);
        assert_ne!(buf.handle(), BufferHandle(0));

        let data = [1u8, 2, 3, 4];
        buf.write_bytes(4, &data).unwrap();

        let mut read = [0u8; 4];
        buf.read_bytes(4, &mut read).unwrap();
        assert_eq!(read, data);

        let oob = buf.write_bytes(14, &data);
        assert!(matches!(oob, Err(DeviceError::OutOfBounds { .. })));

        let oob_read = buf.read_bytes(14, &mut read);
        assert!(matches!(oob_read, Err(DeviceError::OutOfBounds { .. })));
    }
}
