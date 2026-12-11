//! `OpfsSource` implementing [`ByteSource`] for OPFS sync access handles.

use std::{
    fmt::Debug,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_common::{Error, Result};
use flm_safetensors::{Advice, ByteSource};

use crate::{
    opfs_handle::OpfsSyncHandle,
    storage::{OpfsHandleMultiplexer, OpfsIoPriority, shared_worker_opfs_multiplexer},
};

/// A shard within a virtual 64-bit address space backed by an OPFS synchronous access handle
/// and optional [`OpfsHandleMultiplexer`] priority/LRU lease routing (`L181.C`).
#[derive(Debug, Clone)]
pub struct OpfsShard {
    file_name: String,
    virtual_offset: u64,
    length: u64,
    handle: Arc<OpfsSyncHandle>,
    multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
}

impl OpfsShard {
    /// Create a new `OpfsShard` at the given 64-bit `virtual_offset`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if querying file size fails or if `virtual_offset + length` overflows `u64`.
    pub fn new(
        file_name: impl Into<String>,
        virtual_offset: u64,
        handle: OpfsSyncHandle,
    ) -> Result<Self> {
        let length = handle
            .get_size()
            .map_err(|e| Error::Tensor(format!("Failed to get OPFS shard size: {e}")))?;
        if virtual_offset.checked_add(length).is_none() {
            return Err(Error::Tensor(
                "Virtual offset plus shard length overflowed u64".to_owned(),
            ));
        }
        Ok(Self {
            file_name: file_name.into(),
            virtual_offset,
            length,
            handle: Arc::new(handle),
            multiplexer: None,
        })
    }

    /// Return the file name of this shard in OPFS.
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Return the 64-bit starting virtual offset of this shard.
    #[must_use]
    pub const fn virtual_offset(&self) -> u64 {
        self.virtual_offset
    }

    /// Return the byte length of this shard.
    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    /// Return the underlying sync access handle for this shard.
    #[must_use]
    pub const fn handle(&self) -> &Arc<OpfsSyncHandle> {
        &self.handle
    }
}

/// RAII lease keeping a streamed or lazy `QuantBuffer::ZeroCopy` OPFS shard pinned for the exact
/// lifetime of the [`OpfsSource`] views retained by an [`flm_engine::Engine`] (`L181.C`).
#[derive(Debug)]
pub(crate) struct RetainedShardPin {
    multiplexer: Arc<OpfsHandleMultiplexer>,
    file_name: String,
    armed: AtomicBool,
}

impl RetainedShardPin {
    #[must_use]
    pub(crate) fn new(multiplexer: Arc<OpfsHandleMultiplexer>, file_name: String) -> Arc<Self> {
        Arc::new(Self {
            multiplexer,
            file_name,
            armed: AtomicBool::new(false),
        })
    }

    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }
}

impl Drop for RetainedShardPin {
    fn drop(&mut self) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        self.multiplexer.unpin_file(&self.file_name);
        if let Err(err) = self.multiplexer.evict_lru_to_budget() {
            tracing::debug!(
                file = %self.file_name,
                error = %err,
                "Failed trimming OPFS multiplexer after streamed shard source drop"
            );
        }
    }
}

fn read_from_multiplexer_exact(
    mux: &OpfsHandleMultiplexer,
    file_name: &str,
    start_offset: u64,
    buf: &mut [u8],
) -> Result<()> {
    let bytes_read = mux
        .read_expert_chunked(file_name, OpfsIoPriority::CriticalRepair, start_offset, buf)
        .map_err(|err| {
            Error::Tensor(format!(
                "Multiplexed OPFS read failure on '{file_name}' at {start_offset}: {err}"
            ))
        })?;
    if bytes_read != buf.len() {
        return Err(Error::Tensor(format!(
            "Unexpected EOF reading OPFS shard '{file_name}': read {bytes_read} of {}",
            buf.len()
        )));
    }
    Ok(())
}

fn read_from_handle_exact(
    handle: &OpfsSyncHandle,
    start_offset: u64,
    buf: &mut [u8],
) -> Result<()> {
    let mut read_done = 0usize;
    while read_done < buf.len() {
        let done_u64 = u64::try_from(read_done)
            .map_err(|err| Error::Tensor(format!("Read offset conversion error: {err}")))?;
        let cur_offset = start_offset
            .checked_add(done_u64)
            .ok_or_else(|| Error::Tensor("Handle read offset overflowed u64".to_owned()))?;
        let remaining = buf
            .get_mut(read_done..)
            .ok_or_else(|| Error::Tensor("Buffer slice error".to_owned()))?;
        let bytes_read = handle
            .read_at(cur_offset, remaining)
            .map_err(|e| Error::Tensor(format!("OPFS read failure at {cur_offset}: {e}")))?;
        if bytes_read == 0 {
            return Err(Error::Tensor(format!(
                "Unexpected EOF reading OPFS handle: read {read_done} of {}",
                buf.len()
            )));
        }
        read_done = read_done
            .checked_add(bytes_read)
            .ok_or_else(|| Error::Tensor("Read byte counter overflowed usize".to_owned()))?;
    }
    Ok(())
}

/// Type alias for [`OpfsSource`] implementing [`flm_safetensors::ByteSource`] (`L66.4`).
pub type OpfsByteSource = OpfsSource;

/// Sharded OPFS byte source alias over [`OpfsByteSource`] (`L67.3.1`).
pub type ShardedOpfsSource = flm_safetensors::ShardedSource<OpfsByteSource>;

/// Read-only [`ByteSource`] backed by one or more OPFS synchronous access handles in a 64-bit virtual address space.
#[derive(Debug, Clone)]
pub struct OpfsSource {
    file_name: String,
    handle: Arc<OpfsSyncHandle>,
    total_bytes: u64,
    shards: Vec<OpfsShard>,
    retained_pin: Option<Arc<RetainedShardPin>>,
}

impl OpfsSource {
    /// Open an existing OPFS file by name through the worker's shared [`OpfsHandleMultiplexer`] (`L181.C`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if the file does not exist or cannot be opened.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open(file_name: &str) -> Result<Self> {
        Self::open_with_multiplexer(file_name, shared_worker_opfs_multiplexer()).await
    }

    /// Open an existing OPFS file through an explicit [`OpfsHandleMultiplexer`], enforcing handle
    /// deduplication, platform handle budgets, deterministic LRU eviction, and `P0` priority reads (`L181.C`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if the file does not exist or cannot be opened.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open_with_multiplexer(
        file_name: &str,
        multiplexer: Arc<OpfsHandleMultiplexer>,
    ) -> Result<Self> {
        let handle_arc = multiplexer
            .open_shared_handle(file_name, false)
            .await
            .map_err(|err| {
                Error::Tensor(format!("Failed to open OPFS file '{file_name}': {err}"))
            })?;
        let total_bytes = handle_arc.get_size().map_err(|err| {
            Error::Tensor(format!("Failed to get OPFS file size '{file_name}': {err}"))
        })?;
        let owned_name = file_name.to_owned();
        let shard = OpfsShard {
            file_name: owned_name.clone(),
            virtual_offset: 0,
            length: total_bytes,
            handle: Arc::clone(&handle_arc),
            multiplexer: Some(multiplexer),
        };
        Ok(Self {
            file_name: owned_name,
            handle: handle_arc,
            total_bytes,
            shards: vec![shard],
            retained_pin: None,
        })
    }

    /// Create a new single-file `OpfsSource` from an opened sync access handle.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if querying file size fails.
    pub fn new(file_name: impl Into<String>, handle: OpfsSyncHandle) -> Result<Self> {
        let name_str = file_name.into();
        let total_bytes = handle
            .get_size()
            .map_err(|e| Error::Tensor(format!("Failed to get OPFS file size: {e}")))?;
        let handle_arc = Arc::new(handle);
        let shard = OpfsShard {
            file_name: name_str.clone(),
            virtual_offset: 0,
            length: total_bytes,
            handle: Arc::clone(&handle_arc),
            multiplexer: None,
        };

        Ok(Self {
            file_name: name_str,
            handle: handle_arc,
            total_bytes,
            shards: vec![shard],
            retained_pin: None,
        })
    }

    /// Create a new single-file `OpfsSource` with an explicit 64-bit virtual total length.
    ///
    /// Allows virtualized address spaces `> 4 GiB` without allocating multi-gigabyte files.
    #[must_use]
    pub fn new_with_virtual_len(
        file_name: impl Into<String>,
        handle: OpfsSyncHandle,
        virtual_len: u64,
    ) -> Self {
        let name_str = file_name.into();
        let handle_arc = Arc::new(handle);
        let shard = OpfsShard {
            file_name: name_str.clone(),
            virtual_offset: 0,
            length: virtual_len,
            handle: Arc::clone(&handle_arc),
            multiplexer: None,
        };

        Self {
            file_name: name_str,
            handle: handle_arc,
            total_bytes: virtual_len,
            shards: vec![shard],
            retained_pin: None,
        }
    }

    /// Create a sharded `OpfsSource` mapping multiple `OpfsSource` shards into a 64-bit virtual address space.
    ///
    /// Virtual offsets may exceed 4 GiB (`u32::MAX`) on 32-bit `wasm32-unknown-unknown` targets.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `virtual_shards` is empty, if any shard range overflows `u64`,
    /// or if shard virtual ranges overlap or are unsorted.
    pub fn from_virtual_shards(
        archive_name: impl Into<String>,
        virtual_shards: Vec<(u64, Self)>,
    ) -> Result<Self> {
        if virtual_shards.is_empty() {
            return Err(Error::Tensor(
                "Cannot construct sharded OpfsSource from empty shard list".to_owned(),
            ));
        }

        let mut collected_shards = Vec::with_capacity(virtual_shards.len());
        let mut prev_end = 0u64;

        for (idx, (virtual_offset, src)) in virtual_shards.into_iter().enumerate() {
            if idx > 0 && virtual_offset < prev_end {
                return Err(Error::Tensor(format!(
                    "Sharded OpfsSource virtual offset {virtual_offset} overlaps previous shard end {prev_end}"
                )));
            }
            let shard_len = src.total_bytes();
            let shard_end = virtual_offset.checked_add(shard_len).ok_or_else(|| {
                Error::Tensor(format!(
                    "Virtual offset {virtual_offset} plus length {shard_len} overflowed u64"
                ))
            })?;
            collected_shards.push(OpfsShard {
                file_name: src.file_name,
                virtual_offset,
                length: shard_len,
                handle: src.handle,
                multiplexer: src
                    .shards
                    .first()
                    .and_then(|first| first.multiplexer.clone()),
            });
            prev_end = shard_end;
        }

        let first_shard = collected_shards
            .first()
            .ok_or_else(|| Error::Tensor("Shard collection unexpectedly empty".to_owned()))?;
        let primary_handle = Arc::clone(&first_shard.handle);
        Ok(Self {
            file_name: archive_name.into(),
            handle: primary_handle,
            total_bytes: prev_end,
            shards: collected_shards,
            retained_pin: None,
        })
    }

    /// Return the file name or virtual archive name of this source in OPFS.
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Access the primary underlying sync handle.
    #[must_use]
    pub const fn handle(&self) -> &Arc<OpfsSyncHandle> {
        &self.handle
    }

    pub(crate) fn attach_retained_pin(&mut self, pin: Arc<RetainedShardPin>) {
        self.retained_pin = Some(pin);
    }

    /// Return the slice of virtual shards backing this source.
    #[must_use]
    pub fn shards(&self) -> &[OpfsShard] {
        &self.shards
    }

    /// Return the total virtual length in bytes as a 64-bit unsigned integer.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Read exact bytes at a 64-bit virtual `offset` into `buf` without 32-bit `usize` truncation.
    ///
    /// # Errors
    /// Returns `Error::Tensor` on out-of-bounds offset, unmapped virtual gap, or read failure.
    pub fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let buf_len_u64 = u64::try_from(buf.len())
            .map_err(|err| Error::Tensor(format!("Buffer length conversion error: {err}")))?;
        let end_offset = offset
            .checked_add(buf_len_u64)
            .ok_or_else(|| Error::Tensor("Offset plus buffer length overflowed u64".to_owned()))?;
        if end_offset > self.total_bytes {
            return Err(Error::Tensor(format!(
                "Read range {offset}..{end_offset} out of bounds for OPFS source of length {}",
                self.total_bytes
            )));
        }
        if buf.is_empty() {
            return Ok(());
        }

        let mut read_total = 0usize;
        while read_total < buf.len() {
            let read_total_u64 = u64::try_from(read_total)
                .map_err(|err| Error::Tensor(format!("Read offset conversion error: {err}")))?;
            let cur_virtual_offset = offset.checked_add(read_total_u64).ok_or_else(|| {
                Error::Tensor("Virtual offset calculation overflowed u64".to_owned())
            })?;

            let shard = self
                .shards
                .iter()
                .find(|s| {
                    let Some(s_end) = s.virtual_offset.checked_add(s.length) else {
                        return false;
                    };
                    cur_virtual_offset >= s.virtual_offset && cur_virtual_offset < s_end
                })
                .ok_or_else(|| {
                    Error::Tensor(format!(
                        "Virtual offset {cur_virtual_offset} falls in unmapped gap in OPFS source '{}'",
                        self.file_name
                    ))
                })?;

            let intra_shard_offset = cur_virtual_offset
                .checked_sub(shard.virtual_offset)
                .ok_or_else(|| Error::Tensor("Intra-shard offset underflow".to_owned()))?;
            let available_in_shard = shard
                .length
                .checked_sub(intra_shard_offset)
                .ok_or_else(|| Error::Tensor("Available shard bytes underflow".to_owned()))?;
            let remaining_in_buf_u64 = u64::try_from(buf.len().saturating_sub(read_total))
                .map_err(|err| {
                    Error::Tensor(format!("Remaining length conversion error: {err}"))
                })?;
            let chunk_target_u64 = remaining_in_buf_u64.min(available_in_shard);
            let chunk_target_usize = usize::try_from(chunk_target_u64).map_err(|err| {
                Error::Tensor(format!("Chunk target usize conversion error: {err}"))
            })?;

            let dest_end = read_total
                .checked_add(chunk_target_usize)
                .ok_or_else(|| Error::Tensor("Buffer slice end overflow".to_owned()))?;
            let dest_slice = buf
                .get_mut(read_total..dest_end)
                .ok_or_else(|| Error::Tensor("Buffer slicing range error".to_owned()))?;

            if let Some(mux) = &shard.multiplexer {
                read_from_multiplexer_exact(mux, &shard.file_name, intra_shard_offset, dest_slice)?;
            } else {
                read_from_handle_exact(&shard.handle, intra_shard_offset, dest_slice)?;
            }
            read_total = dest_end;
        }
        Ok(())
    }
}

impl ByteSource for OpfsSource {
    fn len(&self) -> u64 {
        self.total_bytes
    }

    fn len_u64(&self) -> u64 {
        self.total_bytes
    }

    fn as_slice(&self) -> Option<&[u8]> {
        // OPFS weights are streamed on demand and not globally memory-mapped
        None
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.read_exact_at_u64(offset, buf)
    }

    fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        Self::read_exact_at_u64(self, offset, buf)
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
        // OPFS does not support OS madvise hints
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {
        // Browser OPFS has no host page cache to warm
    }
}

/// Maximum exact integer representable in an IEEE-754 double (`f64`) for `Blob.slice(start, end)` (`2^53 - 1`).
pub const MAX_BLOB_SLICE_SAFE_OFFSET_U64: u64 = 9_007_199_254_740_991;

/// Trait abstracting 64-bit byte-range reads from a local `File` / `Blob` handle (`Blob.slice(start_f64, end_f64)`).
pub trait BlobSliceReader: Send + Sync + Debug {
    /// Total length of the underlying `Blob` / `File` in bytes.
    fn size_bytes(&self) -> u64;

    /// Read exact bytes for the slice `[offset_f64, end_f64)` into `buf` without writing to OPFS.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the byte range is out of bounds or reading fails.
    fn read_slice_f64(
        &self,
        offset: u64,
        offset_f64: f64,
        end_f64: f64,
        buf: &mut [u8],
    ) -> Result<()>;
}

/// Zero-import local disk [`ByteSource`] (`L44.5`) backed by browser `File` / `Blob` handles
/// from `<input type="file">` or drag-and-drop events.
///
/// Streams 64-bit byte ranges (`Blob.slice(offset_f64, offset_f64 + len)` + `FileReaderSync.readAsArrayBuffer`)
/// directly without copying multi-gigabyte checkpoints into OPFS (`opfs_bytes_written == 0`).
#[derive(Debug, Clone)]
pub struct BlobSliceSource {
    file_name: String,
    total_bytes: u64,
    shards: Vec<(u64, u64, Arc<dyn BlobSliceReader>)>,
}

impl BlobSliceSource {
    /// Construct a single-file `BlobSliceSource` from a 64-bit [`BlobSliceReader`].
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `total_bytes` exceeds [`MAX_BLOB_SLICE_SAFE_OFFSET_U64`].
    pub fn from_reader(
        file_name: impl Into<String>,
        reader: Arc<dyn BlobSliceReader>,
    ) -> Result<Self> {
        let total_bytes = reader.size_bytes();
        if total_bytes > MAX_BLOB_SLICE_SAFE_OFFSET_U64 {
            return Err(Error::Tensor(format!(
                "Blob size {total_bytes} exceeds IEEE-754 f64 exact integer limit {MAX_BLOB_SLICE_SAFE_OFFSET_U64}"
            )));
        }
        Ok(Self {
            file_name: file_name.into(),
            total_bytes,
            shards: vec![(0, total_bytes, reader)],
        })
    }

    #[cfg(target_arch = "wasm32")]
    /// Construct a `BlobSliceSource` directly from a browser `web_sys::Blob` (`<input type="file">` or drag-and-drop).
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the blob size is invalid or exceeds [`MAX_BLOB_SLICE_SAFE_OFFSET_U64`].
    pub fn from_web_blob(file_name: impl Into<String>, blob: web_sys::Blob) -> Result<Self> {
        let raw_size = blob.size();
        if !raw_size.is_finite() || raw_size < 0.0 {
            return Err(Error::Tensor(format!("Invalid Blob size: {raw_size}")));
        }
        // NOLINT: raw_size is checked finite and >= 0.0
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Blob size in bytes is a non-negative integer f64"
        )]
        let byte_len = raw_size as u64;
        let reader = WasmBlobReader::register(blob, byte_len);
        Self::from_reader(file_name, Arc::new(reader))
    }

    #[cfg(target_arch = "wasm32")]
    /// Construct a `BlobSliceSource` directly from a browser `web_sys::File`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the file size is invalid or exceeds [`MAX_BLOB_SLICE_SAFE_OFFSET_U64`].
    pub fn from_web_file(file: web_sys::File) -> Result<Self> {
        let name = file.name();
        let blob: web_sys::Blob = file.into();
        Self::from_web_blob(name, blob)
    }

    /// Construct a multi-shard `BlobSliceSource` spanning a 64-bit virtual address space (`>= 4 GiB`).
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `virtual_shards` is empty, unsorted, overlapping, or overflows `u64`.
    pub fn from_virtual_shards(
        archive_name: impl Into<String>,
        virtual_shards: Vec<(u64, Self)>,
    ) -> Result<Self> {
        if virtual_shards.is_empty() {
            return Err(Error::Tensor(
                "Cannot construct sharded BlobSliceSource from empty shard list".to_owned(),
            ));
        }
        let mut collected = Vec::with_capacity(virtual_shards.len());
        let mut prev_end = 0u64;
        for (idx, (virtual_offset, src)) in virtual_shards.into_iter().enumerate() {
            if idx > 0 && virtual_offset < prev_end {
                return Err(Error::Tensor(format!(
                    "BlobSliceSource shard virtual offset {virtual_offset} overlaps previous end {prev_end}"
                )));
            }
            for (local_base, len, reader) in src.shards {
                let abs_base = virtual_offset.checked_add(local_base).ok_or_else(|| {
                    Error::Tensor("Virtual offset addition overflowed u64".to_owned())
                })?;
                let abs_end = abs_base
                    .checked_add(len)
                    .ok_or_else(|| Error::Tensor("Shard end offset overflowed u64".to_owned()))?;
                collected.push((abs_base, len, reader));
                prev_end = abs_end;
            }
        }
        Ok(Self {
            file_name: archive_name.into(),
            total_bytes: prev_end,
            shards: collected,
        })
    }

    /// Return the local file or archive name.
    #[must_use]
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Return the total 64-bit virtual length in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of bytes written to OPFS by this source (always `0` for zero-import `BlobSliceSource`).
    #[must_use]
    pub const fn opfs_bytes_written(&self) -> u64 {
        0
    }

    /// Convert a 64-bit `(offset, len)` range into validated IEEE-754 `f64` `(start_f64, end_f64)` coordinates
    /// for `Blob.slice(start, end)`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the range overflows `u64` or exceeds [`MAX_BLOB_SLICE_SAFE_OFFSET_U64`].
    pub fn to_f64_slice_bounds(offset: u64, len: usize) -> Result<(f64, f64)> {
        let len_u64 = u64::try_from(len)
            .map_err(|err| Error::Tensor(format!("Slice length conversion failed: {err}")))?;
        let end = offset
            .checked_add(len_u64)
            .ok_or_else(|| Error::Tensor("Blob slice end offset overflowed u64".to_owned()))?;
        if end > MAX_BLOB_SLICE_SAFE_OFFSET_U64 {
            return Err(Error::Tensor(format!(
                "Blob slice end {end} exceeds IEEE-754 safe integer limit {MAX_BLOB_SLICE_SAFE_OFFSET_U64}"
            )));
        }
        // NOLINT: end <= 2^53 - 1 guarantees lossless u64 -> f64 conversion
        #[expect(
            clippy::cast_precision_loss,
            reason = "Bounds check against MAX_BLOB_SLICE_SAFE_OFFSET_U64 (2^53 - 1) guarantees exact f64 representation"
        )]
        Ok((offset as f64, end as f64))
    }

    /// Read exact bytes at a 64-bit `offset` into `buf` using `Blob.slice(start_f64, end_f64)`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` on out-of-bounds offset or slice reader failure.
    pub fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let buf_len_u64 = u64::try_from(buf.len())
            .map_err(|err| Error::Tensor(format!("Buffer length conversion error: {err}")))?;
        let end_offset = offset
            .checked_add(buf_len_u64)
            .ok_or_else(|| Error::Tensor("Offset plus buffer length overflowed u64".to_owned()))?;
        if end_offset > self.total_bytes {
            return Err(Error::Tensor(format!(
                "BlobSliceSource read {offset}..{end_offset} out of bounds for length {}",
                self.total_bytes
            )));
        }
        if buf.is_empty() {
            return Ok(());
        }

        let mut read_total = 0usize;
        while read_total < buf.len() {
            let done_u64 = u64::try_from(read_total)
                .map_err(|err| Error::Tensor(format!("Read offset conversion error: {err}")))?;
            let cur_virtual = offset
                .checked_add(done_u64)
                .ok_or_else(|| Error::Tensor("Virtual offset overflowed u64".to_owned()))?;
            let (shard_base, shard_len, reader) = self
                .shards
                .iter()
                .find(|(base, len, _)| {
                    let Some(end) = base.checked_add(*len) else {
                        return false;
                    };
                    cur_virtual >= *base && cur_virtual < end
                })
                .ok_or_else(|| {
                    Error::Tensor(format!(
                        "Virtual offset {cur_virtual} unmapped in BlobSliceSource '{}'",
                        self.file_name
                    ))
                })?;

            let local_offset = cur_virtual.saturating_sub(*shard_base);
            let available = shard_len.saturating_sub(local_offset);
            let rem_u64 = u64::try_from(buf.len().saturating_sub(read_total))
                .map_err(|err| Error::Tensor(format!("Remaining len conversion error: {err}")))?;
            let chunk_u64 = rem_u64.min(available);
            let chunk_usize = usize::try_from(chunk_u64)
                .map_err(|err| Error::Tensor(format!("Chunk usize conversion error: {err}")))?;
            let (start_f64, end_f64) = Self::to_f64_slice_bounds(local_offset, chunk_usize)?;
            let dest = buf
                .get_mut(read_total..read_total + chunk_usize)
                .ok_or_else(|| Error::Tensor("Destination slice out of bounds".to_owned()))?;
            reader.read_slice_f64(local_offset, start_f64, end_f64, dest)?;
            read_total = read_total.saturating_add(chunk_usize);
        }
        Ok(())
    }
}

impl ByteSource for BlobSliceSource {
    fn len(&self) -> u64 {
        self.total_bytes
    }

    fn len_u64(&self) -> u64 {
        self.total_bytes
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.read_exact_at_u64(offset, buf)
    }

    fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        Self::read_exact_at_u64(self, offset, buf)
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {}
}

#[cfg(target_arch = "wasm32")]
static NEXT_BLOB_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(target_arch = "wasm32")]
thread_local! {
    static WASM_BLOBS: std::cell::RefCell<std::collections::BTreeMap<u64, web_sys::Blob>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
struct WasmBlobReader {
    blob_id: u64,
    size_u64: u64,
}

#[cfg(target_arch = "wasm32")]
impl WasmBlobReader {
    fn register(blob: web_sys::Blob, size_u64: u64) -> Self {
        let blob_id = NEXT_BLOB_ID.fetch_add(1, Ordering::Relaxed);
        WASM_BLOBS.with(|map| {
            let prev = map.borrow_mut().insert(blob_id, blob);
            debug_assert!(prev.is_none());
        });
        Self { blob_id, size_u64 }
    }
}

#[cfg(target_arch = "wasm32")]
impl BlobSliceReader for WasmBlobReader {
    fn size_bytes(&self) -> u64 {
        self.size_u64
    }

    fn read_slice_f64(
        &self,
        _offset: u64,
        offset_f64: f64,
        end_f64: f64,
        buf: &mut [u8],
    ) -> Result<()> {
        use wasm_bindgen::JsCast;

        let sliced_blob = WASM_BLOBS.with(|map| {
            let borrowed = map.borrow();
            let blob = borrowed.get(&self.blob_id).ok_or_else(|| {
                Error::Tensor(format!("WasmBlobReader blob_id {} not found", self.blob_id))
            })?;
            blob.slice_with_f64_and_f64(offset_f64, end_f64)
                .map_err(|e| {
                    Error::Tensor(format!("Blob.slice({offset_f64}, {end_f64}) failed: {e:?}"))
                })
        })?;

        let global = js_sys::global();
        let reader_ctor =
            js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("FileReaderSync"))
                .map_err(|e| {
                    Error::Tensor(format!(
                        "Failed to lookup FileReaderSync constructor: {e:?}"
                    ))
                })?;
        let reader_fn: js_sys::Function = reader_ctor.dyn_into().map_err(|err| {
            Error::Tensor(format!(
                "FileReaderSync is not available in current scope: {err:?}"
            ))
        })?;
        let reader_instance = js_sys::Reflect::construct(&reader_fn, &js_sys::Array::new())
            .map_err(|e| Error::Tensor(format!("new FileReaderSync() failed: {e:?}")))?;
        let read_fn_val = js_sys::Reflect::get(
            &reader_instance,
            &wasm_bindgen::JsValue::from_str("readAsArrayBuffer"),
        )
        .map_err(|e| Error::Tensor(format!("Failed to lookup readAsArrayBuffer: {e:?}")))?;
        let read_fn: js_sys::Function = read_fn_val.dyn_into().map_err(|err| {
            Error::Tensor(format!("readAsArrayBuffer is not a function: {err:?}"))
        })?;
        let ab_val = read_fn.call1(&reader_instance, &sliced_blob).map_err(|e| {
            Error::Tensor(format!("FileReaderSync.readAsArrayBuffer failed: {e:?}"))
        })?;
        let u8_view = js_sys::Uint8Array::new(&ab_val);
        if (u8_view.length() as usize) != buf.len() {
            return Err(Error::Tensor(format!(
                "FileReaderSync slice length {} does not match requested buffer length {}",
                u8_view.length(),
                buf.len()
            )));
        }
        u8_view.copy_to(buf);
        Ok(())
    }
}

#[cfg(test)]
mod blob_slice_tests {
    use super::*;
    use crate::opfs_handle::{clear_mock_files, lock_mock_test, query_opfs_file_size};

    #[derive(Debug)]
    struct SparseVirtualFileBlob {
        size: u64,
        high_offset: u64,
        high_payload: Vec<u8>,
    }

    impl BlobSliceReader for SparseVirtualFileBlob {
        fn size_bytes(&self) -> u64 {
            self.size
        }

        fn read_slice_f64(
            &self,
            offset: u64,
            offset_f64: f64,
            end_f64: f64,
            buf: &mut [u8],
        ) -> Result<()> {
            let (expected_start, expected_end) =
                BlobSliceSource::to_f64_slice_bounds(offset, buf.len())?;
            assert_eq!(offset_f64.to_bits(), expected_start.to_bits());
            assert_eq!(end_f64.to_bits(), expected_end.to_bits());

            let payload_end = self.high_offset + (self.high_payload.len() as u64);
            for (i, dst) in buf.iter_mut().enumerate() {
                let pos = offset + (i as u64);
                if pos >= self.high_offset && pos < payload_end {
                    let idx = usize::try_from(pos - self.high_offset)
                        .expect("payload index fits in usize");
                    *dst = self.high_payload[idx];
                } else {
                    *dst = 0;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn test_l44_5_blob_slice_source_above_4gib_zero_opfs_writes() -> Result<()> {
        const HIGH_OFFSET: u64 = 0x1_0000_0100; // > 4 GiB
        const EXPECTED_BYTES: [u8; 8] = [0x42, 0x13, 0x37, 0x99, 0xAA, 0xBB, 0xCC, 0xDD];
        let _test_lock = lock_mock_test();
        clear_mock_files();

        let reader = Arc::new(SparseVirtualFileBlob {
            size: HIGH_OFFSET + 64,
            high_offset: HIGH_OFFSET,
            high_payload: EXPECTED_BYTES.to_vec(),
        });
        let source = BlobSliceSource::from_reader("drag_and_drop_model.safetensors", reader)?;
        assert_eq!(source.len_u64(), HIGH_OFFSET + 64);
        assert_eq!(source.opfs_bytes_written(), 0);

        let mut out = [0u8; 8];
        source.read_exact_at_u64(HIGH_OFFSET, &mut out)?;
        assert_eq!(out, EXPECTED_BYTES);
        let mut fut = std::pin::pin!(query_opfs_file_size("drag_and_drop_model.safetensors"));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            matches!(fut.as_mut().poll(&mut cx), std::task::Poll::Ready(Ok(None))),
            "BlobSliceSource must write 0 bytes to OPFS"
        );
        Ok(())
    }
}
