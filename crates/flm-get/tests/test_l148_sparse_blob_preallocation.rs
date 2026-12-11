//! `L148.C.1` — sparse preallocation of download and bundle blobs.
//!
//! On every platform `mark_sparse` must accept a regular file and reject a directory handle. On
//! Linux/macOS the preallocated range must stay unallocated without any attribute (the property the
//! Windows branch restores with `FSCTL_SET_SPARSE`); on Windows the allocated size after
//! `set_len(PREALLOC_BYTES)` must stay below `MAX_ALLOCATED_BYTES`.
// verification-level: V1
#![cfg(test)]

use std::fs::OpenOptions;

use flm_get::{
    error::HubError,
    sparse::{SparseMark, mark_sparse},
};

/// Logical size the blob is preallocated to (1 GiB).
const PREALLOC_BYTES: u64 = 1 << 30;
/// Upper bound on physically allocated bytes after a sparse preallocation (1 MiB).
const MAX_ALLOCATED_BYTES: u64 = 1 << 20;
/// File name of the blob under test.
const BLOB_NAME: &str = "blob.part";

#[cfg(unix)]
fn allocated_bytes(file: &std::fs::File) -> std::io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    /// POSIX `st_blocks` counts 512-byte units regardless of the filesystem block size.
    const ST_BLOCKS_UNIT_BYTES: u64 = 512;
    file.metadata()
        .map(|metadata| metadata.blocks() * ST_BLOCKS_UNIT_BYTES)
}

#[cfg(windows)]
fn allocated_bytes(file: &std::fs::File) -> std::io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;

    use windows_sys::Win32::Storage::FileSystem::{GetCompressedFileSizeW, INVALID_FILE_SIZE};

    let path = final_path_of(file)?;
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut high: u32 = 0;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call and `high` is a live
    // out-pointer for the upper 32 bits of the allocated size.
    let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &raw mut high) };
    if low == INVALID_FILE_SIZE {
        return Err(std::io::Error::last_os_error());
    }
    Ok((u64::from(high) << 32) | u64::from(low))
}

#[cfg(windows)]
fn final_path_of(file: &std::fs::File) -> std::io::Result<std::path::PathBuf> {
    use std::os::windows::{ffi::OsStringExt, io::AsRawHandle};

    use windows_sys::Win32::Storage::FileSystem::{
        FILE_NAME_NORMALIZED, GetFinalPathNameByHandleW,
    };

    /// Enough for any `\\?\` path this test creates under the temp directory.
    const PATH_CAPACITY: u32 = 1024;
    let mut buf = vec![0u16; PATH_CAPACITY as usize];
    // SAFETY: `file` is an open handle; `buf` is a writable UTF-16 buffer of `PATH_CAPACITY` units.
    let len = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle().cast(),
            buf.as_mut_ptr(),
            PATH_CAPACITY,
            FILE_NAME_NORMALIZED,
        )
    };
    if len == 0 || len >= PATH_CAPACITY {
        return Err(std::io::Error::last_os_error());
    }
    Ok(std::path::PathBuf::from(std::ffi::OsString::from_wide(
        &buf[..len as usize],
    )))
}

#[test]
fn test_mark_sparse_keeps_preallocated_blob_unallocated() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(BLOB_NAME);
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .expect("create blob");

    let mark = mark_sparse(&file, &path).expect("mark_sparse on a regular file");
    let expected_mark = if cfg!(windows) {
        SparseMark::Applied
    } else {
        SparseMark::NotNeeded
    };
    assert_eq!(mark, expected_mark);

    file.set_len(PREALLOC_BYTES).expect("set_len");
    assert_eq!(file.metadata().expect("metadata").len(), PREALLOC_BYTES);
    let allocated = allocated_bytes(&file).expect("allocated size");
    assert!(
        allocated < MAX_ALLOCATED_BYTES,
        "sparse preallocation allocated {allocated} bytes (limit {MAX_ALLOCATED_BYTES})"
    );
}

#[cfg(windows)]
fn open_directory_handle(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    /// `FILE_FLAG_BACKUP_SEMANTICS` from Win32 `FileSystem` allows opening directory handles.
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

#[cfg(not(windows))]
fn open_directory_handle(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    std::fs::File::open(path)
}

#[test]
fn test_mark_sparse_rejects_directory_handle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let handle = open_directory_handle(dir.path()).expect("open directory handle");
    let err = mark_sparse(&handle, dir.path()).expect_err("directory handle must be rejected");
    match err {
        HubError::Io { path, source } => {
            assert_eq!(path, dir.path());
            assert_eq!(source.kind(), std::io::ErrorKind::InvalidInput);
        }
        other => panic!("expected HubError::Io, got {other:?}"),
    }
}
