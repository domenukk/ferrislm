//! Sparse preallocation of download and bundle blobs (`L148.C.1`,
//! `docs/design/llama_cpp_parity.md` §6.4).
//!
//! [`std::fs::File::set_len`] leaves the unwritten range unallocated on ext4, XFS, btrfs and APFS,
//! but NTFS zero-fills the whole range unless the file carries the sparse attribute, so a resumable
//! pull of a `20 GB` checkpoint would write every byte twice on Windows. [`mark_sparse`] sets that
//! attribute through `FSCTL_SET_SPARSE` on Windows and, on every other platform, validates the
//! handle and reports that lazy allocation needs no attribute. Callers invoke it once, right after
//! creating the file and before the first `set_len`.

use std::{fs::File, path::Path};

use crate::error::HubError;

/// Outcome of [`mark_sparse`], so call sites can log whether an attribute was set or the platform
/// allocates lazily without one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseMark {
    /// `FSCTL_SET_SPARSE` was issued and the filesystem accepted it.
    Applied,
    /// The platform's filesystems leave `set_len` ranges unallocated; there is no attribute to set.
    NotNeeded,
}

/// Marks `file` (opened at `path`) as sparse before it is preallocated with `set_len`.
///
/// # Errors
/// Returns [`HubError::Io`] when the handle is not a regular file, or, on Windows, when
/// `FSCTL_SET_SPARSE` is rejected (for example on FAT32 or `ReFS` volumes without sparse support).
pub fn mark_sparse(file: &File, path: &Path) -> Result<SparseMark, HubError> {
    let metadata = file.metadata().map_err(|source| HubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(HubError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                NOT_A_REGULAR_FILE_MESSAGE,
            ),
        });
    }
    platform::set_sparse_attribute(file).map_err(|source| HubError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Error text used when a directory or device handle is passed instead of a regular file.
const NOT_A_REGULAR_FILE_MESSAGE: &str = "sparse preallocation requires a regular file handle";

#[cfg(windows)]
mod platform {
    use std::{fs::File, os::windows::io::AsRawHandle, ptr};

    use windows_sys::Win32::{
        Foundation::HANDLE,
        System::{IO::DeviceIoControl, Ioctl::FSCTL_SET_SPARSE},
    };

    use super::SparseMark;

    /// `DeviceIoControl` returns zero on failure; the OS error is then in `GetLastError`.
    const DEVICE_IO_CONTROL_FAILED: i32 = 0;

    pub(super) fn set_sparse_attribute(file: &File) -> std::io::Result<SparseMark> {
        let mut bytes_returned: u32 = 0;
        // SAFETY: `file` owns a valid open handle for the duration of the call. `FSCTL_SET_SPARSE`
        // takes no input buffer when enabling the attribute and produces no output, so null buffers
        // with zero lengths are the documented calling convention; `bytes_returned` is a live
        // out-pointer and no OVERLAPPED structure is supplied.
        let status = unsafe {
            DeviceIoControl(
                file.as_raw_handle() as HANDLE,
                FSCTL_SET_SPARSE,
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
                &raw mut bytes_returned,
                ptr::null_mut(),
            )
        };
        if status == DEVICE_IO_CONTROL_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(SparseMark::Applied)
    }
}

#[cfg(not(windows))]
mod platform {
    use std::fs::File;

    use super::SparseMark;

    /// ext4, XFS, btrfs and APFS allocate `set_len` ranges lazily; `sync_all` is not required and no
    /// attribute exists, so the only work is confirming the handle is usable for the preallocation.
    pub(super) fn set_sparse_attribute(file: &File) -> std::io::Result<SparseMark> {
        let _metadata = file.metadata()?;
        Ok(SparseMark::NotNeeded)
    }
}
