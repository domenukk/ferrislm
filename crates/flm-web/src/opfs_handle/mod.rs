//! Cross-platform synchronous OPFS access handle abstraction.

#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use std::sync::atomic::AtomicU64;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicUsize;
use std::{
    fmt::Debug,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

mod fs_ops;
pub use fs_ops::{
    exists_opfs_file, list_opfs_files_with_prefix, open_opfs_file, open_opfs_file_sync,
    query_opfs_file_size, remove_opfs_file, rename_opfs_file,
};
#[cfg(target_arch = "wasm32")]
use web_sys::{FileSystemReadWriteOptions, FileSystemSyncAccessHandle};

use crate::error::{Result, WebError};

#[cfg(target_arch = "wasm32")]
static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(target_arch = "wasm32")]
const MAX_JS_SAFE_INTEGER_F64: f64 = 9_007_199_254_740_991.0;

#[cfg(not(target_arch = "wasm32"))]
static LIVE_MOCK_SYNC_HANDLES: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "wasm32")]
thread_local! {
    static SYNC_HANDLES: RefCell<BTreeMap<u64, FileSystemSyncAccessHandle>> = const { RefCell::new(BTreeMap::new()) };
}

/// Number of currently open (unclosed) `FileSystemSyncAccessHandle` instances in this worker.
#[must_use]
pub fn active_opfs_sync_handle_count() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        SYNC_HANDLES.with(|handles| handles.borrow().len())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        LIVE_MOCK_SYNC_HANDLES.load(Ordering::Acquire)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn register_open_mock_handle() -> Arc<AtomicBool> {
    LIVE_MOCK_SYNC_HANDLES.fetch_add(1, Ordering::AcqRel);
    Arc::new(AtomicBool::new(false))
}

/// In-memory OPFS mock registry for native builds and unit tests (`L67.5.3`).
///
/// This module is never compiled into a wasm32 release build, and it is never consulted on
/// wasm32 at all: [`open_opfs_file`] and [`query_opfs_file_size`] reach the real origin private
/// file system there, so a mock can never shadow real OPFS in a browser.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub mod mock_registry {
    use std::{
        collections::BTreeMap,
        sync::{Arc, LazyLock, RwLock},
    };

    use crate::error::{Result, WebError};

    /// In-memory storage type for test OPFS mocks.
    pub type MockStorage = Arc<RwLock<Vec<u8>>>;

    /// Registry mapping file names to mock storage instances.
    pub type MockFileRegistry = RwLock<BTreeMap<String, MockStorage>>;

    static MOCK_FILES: LazyLock<MockFileRegistry> = LazyLock::new(|| RwLock::new(BTreeMap::new()));

    /// Register mock file data for testing environments.
    pub fn register_mock_file(file_name: &str, data: Vec<u8>) {
        match MOCK_FILES.write() {
            Ok(mut guard) => {
                let replaced = guard.insert(file_name.to_owned(), Arc::new(RwLock::new(data)));
                if replaced.is_some() {
                    tracing::debug!(file = %file_name, "Replaced existing mock file");
                }
            }
            Err(err) => {
                tracing::warn!(%err, "failed to lock mock OPFS registry for register");
            }
        }
    }

    static MOCK_TEST_MUTEX: LazyLock<futures::lock::Mutex<()>> =
        LazyLock::new(|| futures::lock::Mutex::new(()));

    /// Acquire the global mock test lock to prevent concurrent tests from clobbering mock files.
    pub fn lock_mock_test() -> futures::lock::MutexGuard<'static, ()> {
        futures::executor::block_on(MOCK_TEST_MUTEX.lock())
    }

    /// Clear all mock files registered in the test environment.
    pub fn clear_mock_files() {
        match MOCK_FILES.write() {
            Ok(mut guard) => guard.clear(),
            Err(err) => tracing::warn!(%err, "failed to lock mock OPFS registry for clear"),
        }
    }

    /// Return the mock storage registered under `file_name`, if any.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the registry lock is poisoned.
    pub fn lookup(file_name: &str) -> Result<Option<MockStorage>> {
        let guard = MOCK_FILES.read().map_err(|err| {
            WebError::Opfs(format!("Mock OPFS registry read lock poisoned: {err}"))
        })?;
        Ok(guard.get(file_name).cloned())
    }

    /// Register an empty mock file under `file_name` and return its storage.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the registry lock is poisoned.
    pub fn create_empty(file_name: &str) -> Result<MockStorage> {
        let storage: MockStorage = Arc::new(RwLock::new(Vec::new()));
        let previous = MOCK_FILES
            .write()
            .map_err(|err| {
                WebError::Opfs(format!("Mock OPFS registry write lock poisoned: {err}"))
            })?
            .insert(file_name.to_owned(), Arc::clone(&storage));
        debug_assert!(previous.is_none(), "INVARIANT: file key did not exist");
        Ok(storage)
    }

    /// Atomically rename a mock file from `from_name` to `to_name`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the registry lock is poisoned or `from_name` does not exist.
    pub fn rename(from_name: &str, to_name: &str) -> Result<()> {
        let replaced = {
            let mut guard = MOCK_FILES.write().map_err(|err| {
                WebError::Opfs(format!("Mock OPFS registry write lock poisoned: {err}"))
            })?;
            let Some(storage) = guard.remove(from_name) else {
                return Err(WebError::Opfs(format!(
                    "Mock OPFS source file '{from_name}' not found for rename"
                )));
            };
            guard.insert(to_name.to_owned(), storage)
        };
        if replaced.is_some() {
            tracing::debug!(from = %from_name, to = %to_name, "Replaced existing mock file on rename");
        }
        Ok(())
    }

    /// Remove a mock file from the registry.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the registry lock is poisoned.
    pub fn remove(file_name: &str) -> Result<()> {
        let removed = MOCK_FILES
            .write()
            .map_err(|err| {
                WebError::Opfs(format!("Mock OPFS registry write lock poisoned: {err}"))
            })?
            .remove(file_name);
        tracing::trace!(file = %file_name, had_file = removed.is_some(), "Removed mock file");
        Ok(())
    }

    /// List all mock files whose names start with `prefix`, returning `(file_name, size_bytes)`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the registry lock is poisoned.
    pub fn list_with_prefix(prefix: &str) -> Result<Vec<(String, u64)>> {
        let entries: Vec<(String, MockStorage)> = {
            let guard = MOCK_FILES.read().map_err(|err| {
                WebError::Opfs(format!("Mock OPFS registry read lock poisoned: {err}"))
            })?;
            guard
                .iter()
                .filter(|(k, _)| k.starts_with(prefix))
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect()
        };
        let mut out = Vec::with_capacity(entries.len());
        for (name, storage) in entries {
            let len = storage
                .read()
                .map_err(|err| WebError::Opfs(format!("Mock OPFS file read lock poisoned: {err}")))?
                .len();
            let len_u64 = u64::try_from(len)
                .map_err(|err| WebError::Opfs(format!("Mock file size overflow: {err}")))?;
            out.push((name, len_u64));
        }
        Ok(out)
    }
}

#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::MockFileRegistry;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::MockStorage;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::clear_mock_files;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::list_with_prefix as list_mock_files_with_prefix;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::lock_mock_test;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::register_mock_file;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::remove as remove_mock_file;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mock_registry::rename as rename_mock_file;

fn with_mock_storage_read<R>(
    storage: &RwLock<Vec<u8>>,
    f: impl FnOnce(&[u8]) -> Result<R>,
) -> Result<R> {
    let guard = storage
        .read()
        .map_err(|e| WebError::Opfs(format!("Mock OPFS read lock poisoned: {e}")))?;
    f(&guard)
}

fn with_mock_storage_write<R>(
    storage: &RwLock<Vec<u8>>,
    f: impl FnOnce(&mut Vec<u8>) -> Result<R>,
) -> Result<R> {
    let mut guard = storage
        .write()
        .map_err(|e| WebError::Opfs(format!("Mock OPFS write lock poisoned: {e}")))?;
    f(&mut guard)
}

/// Sparse chunk for mock OPFS testing with 64-bit offsets.
#[derive(Debug, Clone)]
struct SparseMockChunk {
    offset: u64,
    data: Vec<u8>,
}

/// Sparse mock storage supporting virtual 64-bit sizes > 4 GiB without high RAM usage.
#[derive(Debug, Clone)]
struct SparseMockStorage {
    virtual_size: u64,
    chunks: Vec<SparseMockChunk>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
struct WasmOpfsHandleOwner(u64);

#[cfg(target_arch = "wasm32")]
impl Drop for WasmOpfsHandleOwner {
    fn drop(&mut self) {
        SYNC_HANDLES.with(|handles| {
            if let Some(handle) = handles.borrow_mut().remove(&self.0) {
                handle.close();
            }
        });
    }
}

const ERR_OPFS_HANDLE_CLOSED: &str = "OPFS sync access handle is closed";

/// Cross-platform synchronous access handle for OPFS file streaming.
#[derive(Debug, Clone)]
pub struct OpfsSyncHandle {
    #[cfg(target_arch = "wasm32")]
    handle_owner: Option<Arc<WasmOpfsHandleOwner>>,
    closed: Arc<AtomicBool>,
    storage: Option<Arc<RwLock<Vec<u8>>>>,
    sparse_storage: Option<Arc<RwLock<SparseMockStorage>>>,
}

impl OpfsSyncHandle {
    /// Returns `true` if [`Self::close`] has been invoked on this handle (or all owners dropped).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn ensure_open(&self) -> Result<()> {
        if self.is_closed() {
            return Err(WebError::Opfs(ERR_OPFS_HANDLE_CLOSED.to_owned()));
        }
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    fn handle_id(&self) -> Option<u64> {
        self.handle_owner.as_ref().map(|o| o.0)
    }

    #[cfg(target_arch = "wasm32")]
    /// Register a `web_sys::FileSystemSyncAccessHandle` and return an `OpfsSyncHandle`.
    #[must_use]
    pub fn from_web_handle(inner: FileSystemSyncAccessHandle) -> Self {
        let handle_id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
        SYNC_HANDLES.with(|handles| {
            let prev = handles.borrow_mut().insert(handle_id, inner);
            debug_assert!(prev.is_none(), "INVARIANT: handle_id was globally unique");
        });
        Self {
            handle_owner: Some(Arc::new(WasmOpfsHandleOwner(handle_id))),
            closed: Arc::new(AtomicBool::new(false)),
            storage: None,
            sparse_storage: None,
        }
    }

    /// Construct an in-memory test OPFS handle with the given initial capacity.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub fn new_mock(initial_bytes: Vec<u8>) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let closed = register_open_mock_handle();
        #[cfg(target_arch = "wasm32")]
        let closed = Arc::new(AtomicBool::new(false));
        Self {
            #[cfg(target_arch = "wasm32")]
            handle_owner: None,
            closed,
            storage: Some(Arc::new(RwLock::new(initial_bytes))),
            sparse_storage: None,
        }
    }

    /// Construct an in-memory test OPFS handle with a 64-bit virtual file size and sparse chunks.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub fn new_mock_sparse(virtual_size: u64, chunks: Vec<(u64, Vec<u8>)>) -> Self {
        let sparse_chunks = chunks
            .into_iter()
            .map(|(offset, data)| SparseMockChunk { offset, data })
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        let closed = register_open_mock_handle();
        #[cfg(target_arch = "wasm32")]
        let closed = Arc::new(AtomicBool::new(false));
        Self {
            #[cfg(target_arch = "wasm32")]
            handle_owner: None,
            closed,
            storage: None,
            sparse_storage: Some(Arc::new(RwLock::new(SparseMockStorage {
                virtual_size,
                chunks: sparse_chunks,
            }))),
        }
    }

    /// Read bytes synchronously at `offset` into `buf`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] on access handle or bounds error.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize> {
        self.ensure_open()?;
        #[cfg(target_arch = "wasm32")]
        if let Some(handle_id) = self.handle_id() {
            const MAX_JS_SAFE_INTEGER_U64: u64 = (1_u64 << 53) - 1;
            if offset > MAX_JS_SAFE_INTEGER_U64 {
                return Err(WebError::Opfs(format!(
                    "OPFS read offset {offset} exceeds IEEE-754 safe integer limit ({MAX_JS_SAFE_INTEGER_U64})"
                )));
            }
            return SYNC_HANDLES.with(|handles| {
                let borrowed = handles.borrow();
                let handle = borrowed
                    .get(&handle_id)
                    .ok_or_else(|| WebError::Opfs("Handle not found in registry".to_owned()))?;
                // NOLINT: JS offset in FileSystemReadWriteOptions is double float
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "validated offset <= 2^53 - 1 so f64 representation is exact"
                )]
                let at_f64 = offset as f64;
                let opts = FileSystemReadWriteOptions::new();
                opts.set_at(at_f64);
                let bytes_read_f64 = handle
                    .read_with_u8_array_and_options(buf, &opts)
                    .map_err(|e| WebError::Opfs(format!("OPFS read error: {e:?}")))?;
                let max_expected_f64 = match u32::try_from(buf.len()) {
                    Ok(len) => f64::from(len),
                    Err(err) => {
                        return Err(WebError::Opfs(format!(
                            "OPFS read buffer length {} exceeds u32::MAX: {err}",
                            buf.len()
                        )));
                    }
                };
                if !bytes_read_f64.is_finite()
                    || bytes_read_f64 < 0.0
                    || bytes_read_f64 > max_expected_f64
                {
                    return Err(WebError::Opfs(format!(
                        "OPFS read returned out-of-bounds count {bytes_read_f64} at offset {offset} (buf len {})",
                        buf.len()
                    )));
                }
                // NOLINT: read count is a positive integer
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "validated 0.0 <= bytes_read_f64 <= buf.len()"
                )]
                Ok(bytes_read_f64 as usize)
            });
        }

        if let Some(sparse) = &self.sparse_storage {
            let available = {
                let guard = sparse
                    .read()
                    .map_err(|err| WebError::Opfs(format!("Sparse mock lock error: {err}")))?;
                if offset >= guard.virtual_size {
                    return Ok(0);
                }
                let matching_chunk = guard.chunks.iter().find(|chunk| {
                    let chunk_len = chunk.data.len() as u64;
                    offset >= chunk.offset && offset < chunk.offset.saturating_add(chunk_len)
                });
                if let Some(chunk) = matching_chunk {
                    let intra_offset = offset.saturating_sub(chunk.offset);
                    let intra_usize = usize::try_from(intra_offset).map_err(|err| {
                        WebError::Opfs(format!("Intra offset exceeds usize: {err}"))
                    })?;
                    let available = chunk.data.len().saturating_sub(intra_usize);
                    let to_copy = buf.len().min(available);
                    let end_idx = intra_usize.saturating_add(to_copy);
                    let slice = chunk
                        .data
                        .get(intra_usize..end_idx)
                        .ok_or_else(|| WebError::Opfs("Sparse mock slice error".to_owned()))?;
                    let dest = buf
                        .get_mut(..to_copy)
                        .ok_or_else(|| WebError::Opfs("Destination slice error".to_owned()))?;
                    dest.copy_from_slice(slice);
                    return Ok(to_copy);
                }
                guard.virtual_size.saturating_sub(offset)
            };
            let buf_len_u64 = u64::try_from(buf.len())
                .map_err(|err| WebError::Opfs(format!("Buffer length exceeds u64: {err}")))?;
            let to_read_u64 = buf_len_u64.min(available);
            let to_read_usize = usize::try_from(to_read_u64)
                .map_err(|err| WebError::Opfs(format!("Read size exceeds usize: {err}")))?;
            if let Some(dest) = buf.get_mut(..to_read_usize) {
                dest.fill(0);
            }
            return Ok(to_read_usize);
        }

        let Some(storage) = &self.storage else {
            return Err(WebError::Opfs("Handle is uninitialized".to_owned()));
        };

        let offset_usize = usize::try_from(offset)
            .map_err(|err| WebError::Opfs(format!("Offset exceeds usize: {err}")))?;

        with_mock_storage_read(storage, |bytes| {
            if offset_usize >= bytes.len() {
                return Ok(0);
            }
            let available = bytes.len().saturating_sub(offset_usize);
            let count = buf.len().min(available);
            let end_idx = offset_usize.saturating_add(count);
            let slice = bytes
                .get(offset_usize..end_idx)
                .ok_or_else(|| WebError::Opfs("Mock OPFS slice error".to_owned()))?;
            let dest = buf
                .get_mut(..count)
                .ok_or_else(|| WebError::Opfs("Destination slice error".to_owned()))?;
            dest.copy_from_slice(slice);
            Ok(count)
        })
    }

    /// Write bytes synchronously at `offset` from `buf`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] on access handle error.
    pub fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize> {
        self.ensure_open()?;
        #[cfg(target_arch = "wasm32")]
        if let Some(handle_id) = self.handle_id() {
            const MAX_JS_SAFE_INTEGER_U64: u64 = (1_u64 << 53) - 1;
            if offset > MAX_JS_SAFE_INTEGER_U64 {
                return Err(WebError::Opfs(format!(
                    "OPFS write offset {offset} exceeds IEEE-754 safe integer limit ({MAX_JS_SAFE_INTEGER_U64})"
                )));
            }
            return SYNC_HANDLES.with(|handles| {
                let borrowed = handles.borrow();
                let handle = borrowed
                    .get(&handle_id)
                    .ok_or_else(|| WebError::Opfs("Handle not found in registry".to_owned()))?;
                // NOLINT: JS offset in FileSystemReadWriteOptions is double float
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "JS offset in FileSystemReadWriteOptions is double float"
                )]
                let at_f64 = offset as f64;
                let opts = FileSystemReadWriteOptions::new();
                opts.set_at(at_f64);
                let bytes_written_f64 = handle
                    .write_with_u8_array_and_options(buf, &opts)
                    .map_err(|e| WebError::Opfs(format!("OPFS write error: {e:?}")))?;
                // NOLINT: buf.len() fits in f64 mantissa (< 2^53) on wasm32
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "buf.len() on wasm32 is <= u32::MAX which is exact in f64"
                )]
                let max_expected_f64 = buf.len() as f64;
                if !bytes_written_f64.is_finite()
                    || bytes_written_f64 < 0.0
                    || bytes_written_f64 > max_expected_f64
                {
                    return Err(WebError::Opfs(format!(
                        "OPFS storage quota exceeded or write failed at offset {offset} (requested {} B, browser returned {bytes_written_f64})",
                        buf.len()
                    )));
                }
                // NOLINT: validated 0.0 <= bytes_written_f64 <= buf.len()
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "validated 0.0 <= bytes_written_f64 <= buf.len()"
                )]
                Ok(bytes_written_f64 as usize)
            });
        }

        let Some(storage) = &self.storage else {
            return Err(WebError::Opfs("Handle is uninitialized".to_owned()));
        };

        let offset_usize = usize::try_from(offset)
            .map_err(|err| WebError::Opfs(format!("Offset exceeds usize: {err}")))?;

        let needed_len = offset_usize
            .checked_add(buf.len())
            .ok_or_else(|| WebError::Opfs("Write range overflow".to_owned()))?;

        with_mock_storage_write(storage, |vec| {
            if vec.len() < needed_len {
                vec.resize(needed_len, 0);
            }
            let dest = vec
                .get_mut(offset_usize..needed_len)
                .ok_or_else(|| WebError::Opfs("Mock OPFS write slice error".to_owned()))?;
            dest.copy_from_slice(buf);
            Ok(buf.len())
        })
    }

    /// Write all bytes from `buf` to the handle at `offset`, continuing on short writes until complete.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if writing fails or zero bytes are written before completion.
    pub fn write_all_at(&self, mut offset: u64, mut buf: &[u8]) -> Result<()> {
        while !buf.is_empty() {
            let written = self.write_at(offset, buf)?;
            if written == 0 {
                return Err(WebError::Opfs(
                    "Zero bytes written to OPFS sync access handle (short write / disk full)"
                        .to_owned(),
                ));
            }
            let written_u64 = u64::try_from(written)
                .map_err(|err| WebError::Opfs(format!("Written byte count exceeds u64: {err}")))?;
            offset = offset
                .checked_add(written_u64)
                .ok_or_else(|| WebError::Opfs("Offset overflow during write_all_at".to_owned()))?;
            buf = buf
                .get(written..)
                .ok_or_else(|| WebError::Opfs("Buffer slicing error in write_all_at".to_owned()))?;
        }
        Ok(())
    }

    /// Return the total file size in bytes.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if size retrieval fails.
    pub fn get_size(&self) -> Result<u64> {
        self.ensure_open()?;
        #[cfg(target_arch = "wasm32")]
        if let Some(handle_id) = self.handle_id() {
            return SYNC_HANDLES.with(|handles| {
                let borrowed = handles.borrow();
                let handle = borrowed
                    .get(&handle_id)
                    .ok_or_else(|| WebError::Opfs("Handle not found in registry".to_owned()))?;
                let size_f64 = handle
                    .get_size()
                    .map_err(|e| WebError::Opfs(format!("OPFS get_size error: {e:?}")))?;
                if !size_f64.is_finite() || size_f64 < 0.0 || size_f64 > MAX_JS_SAFE_INTEGER_F64 {
                    return Err(WebError::Opfs(format!(
                        "OPFS get_size returned invalid byte length {size_f64}"
                    )));
                }
                // NOLINT: size is a positive integer
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "validated 0.0 <= size_f64 <= 2^53 - 1"
                )]
                Ok(size_f64 as u64)
            });
        }

        if let Some(sparse) = &self.sparse_storage {
            let guard = sparse
                .read()
                .map_err(|err| WebError::Opfs(format!("Sparse mock lock error: {err}")))?;
            return Ok(guard.virtual_size);
        }

        let Some(storage) = &self.storage else {
            return Err(WebError::Opfs("Handle is uninitialized".to_owned()));
        };

        let len = storage
            .read()
            .map_err(|e| WebError::Opfs(format!("Mock OPFS lock error: {e}")))?
            .len();
        u64::try_from(len).map_err(|err| WebError::Opfs(format!("File length exceeds u64: {err}")))
    }

    /// Truncate or resize the file to `size` bytes.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] on truncation failure.
    pub fn truncate(&self, size: u64) -> Result<()> {
        self.ensure_open()?;
        #[cfg(target_arch = "wasm32")]
        if let Some(handle_id) = self.handle_id() {
            const MAX_JS_SAFE_INTEGER_U64: u64 = (1_u64 << 53) - 1;
            if size > MAX_JS_SAFE_INTEGER_U64 {
                return Err(WebError::Opfs(format!(
                    "OPFS truncate size {size} exceeds IEEE-754 safe integer limit ({MAX_JS_SAFE_INTEGER_U64})"
                )));
            }
            return SYNC_HANDLES.with(|handles| {
                let borrowed = handles.borrow();
                let handle = borrowed
                    .get(&handle_id)
                    .ok_or_else(|| WebError::Opfs("Handle not found in registry".to_owned()))?;
                // NOLINT: JS size parameter is double float
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "JS size parameter is double float"
                )]
                let size_f64 = size as f64;
                handle
                    .truncate_with_f64(size_f64)
                    .map_err(|e| WebError::Opfs(format!("OPFS truncate error: {e:?}")))
            });
        }

        if let Some(sparse) = &self.sparse_storage {
            let mut guard = sparse
                .write()
                .map_err(|err| WebError::Opfs(format!("Sparse mock lock error: {err}")))?;
            guard.virtual_size = size;
            drop(guard);
            return Ok(());
        }

        let Some(storage) = &self.storage else {
            return Err(WebError::Opfs("Handle is uninitialized".to_owned()));
        };

        let size_usize = usize::try_from(size)
            .map_err(|err| WebError::Opfs(format!("Size exceeds usize: {err}")))?;
        with_mock_storage_write(storage, |vec| {
            vec.resize(size_usize, 0);
            Ok(())
        })?;
        Ok(())
    }

    /// Flush any pending writes to disk.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if flushing fails.
    pub fn flush(&self) -> Result<()> {
        self.ensure_open()?;
        #[cfg(target_arch = "wasm32")]
        if let Some(handle_id) = self.handle_id() {
            return SYNC_HANDLES.with(|handles| {
                let borrowed = handles.borrow();
                let handle = borrowed
                    .get(&handle_id)
                    .ok_or_else(|| WebError::Opfs("Handle not found in registry".to_owned()))?;
                handle
                    .flush()
                    .map_err(|e| WebError::Opfs(format!("OPFS flush error: {e:?}")))
            });
        }

        if let Some(storage) = &self.storage {
            let guard = storage
                .read()
                .map_err(|e| WebError::Opfs(format!("Mock OPFS lock error: {e}")))?;
            tracing::trace!(len = guard.len(), "Mock OPFS handle flushed");
        }
        Ok(())
    }

    /// Close the access handle releasing any locks.
    pub fn close(&self) {
        let was_closed = self.closed.swap(true, Ordering::AcqRel);
        #[cfg(not(target_arch = "wasm32"))]
        if !was_closed
            && let Err(prev) =
                LIVE_MOCK_SYNC_HANDLES.try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    Some(v.saturating_sub(1))
                })
        {
            tracing::trace!(prev, "LIVE_MOCK_SYNC_HANDLES fetch_update missed");
        }
        #[cfg(target_arch = "wasm32")]
        if !was_closed && let Some(handle_id) = self.handle_id() {
            SYNC_HANDLES.with(|handles| {
                if let Some(handle) = handles.borrow_mut().remove(&handle_id) {
                    handle.close();
                }
            });
        }

        if let Some(storage) = &self.storage {
            match storage.write() {
                Ok(mut guard) => guard.shrink_to_fit(),
                Err(err) => tracing::warn!(%err, "failed to lock storage on close"),
            }
        }
    }
}

impl Drop for OpfsSyncHandle {
    fn drop(&mut self) {
        if Arc::strong_count(&self.closed) <= 1 && !self.is_closed() {
            self.close();
        }
    }
}
