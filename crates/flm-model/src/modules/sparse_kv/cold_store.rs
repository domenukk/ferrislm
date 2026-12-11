//! 4 KiB-aligned cold-page tiering store (`KvColdPageStore`, `Track L197.B-1`, `docs/design/prefix_cache.md` §17.1).

use core::{fmt, mem::size_of, ops::Range};
use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
};

use flm_common::{Error, Result};
use flm_safetensors::ByteSource;
#[cfg(not(target_arch = "wasm32"))]
use flm_stream::AlignedPageBuffer;
use flm_stream::compute_bundle_integrity_hash;

/// Mandatory byte alignment for cold-page slots and `FLMIKV1` sections (`4,096` B).
pub const COLD_PAGE_ALIGNMENT_BYTES: usize = 4_096;
/// Fixed byte length of the per-slot binary header (`64` B).
pub const COLD_PAGE_HEADER_BYTES: usize = 64;
/// 8-byte ASCII magic identifying a `KvColdPageStore` slot header (`"FLMKVP01"`).
pub const COLD_PAGE_MAGIC: [u8; 8] = *b"FLMKVP01";
/// Binary format version for `KvColdPageStore` slot headers (`1`).
pub const COLD_PAGE_FORMAT_VERSION: u32 = 1;
pub(crate) const U32_WORD_BYTES: usize = size_of::<u32>();

const SLOT_U32_FIELDS: usize = 6;
const HDR_FIELDS_START: usize = 8;
const HDR_CHECKSUM_START: usize = HDR_FIELDS_START + SLOT_U32_FIELDS * U32_WORD_BYTES;
const HDR_RESERVED_START: usize = HDR_CHECKSUM_START + size_of::<u64>();
#[cfg(windows)]
const WINDOWS_FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

const _: () = assert!(COLD_PAGE_ALIGNMENT_BYTES.is_power_of_two());
const _: () = assert!(HDR_RESERVED_START == 40 && HDR_RESERVED_START < COLD_PAGE_HEADER_BYTES);

/// Linux/Android `O_DIRECT` open flag matching the kernel ABI for the active architecture.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[must_use]
pub const fn linux_o_direct_flag() -> i32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    {
        0x0001_0000
    }
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "s390x"
    ))]
    {
        0x0000_4000
    }
    #[cfg(any(target_arch = "powerpc", target_arch = "powerpc64"))]
    {
        0x0002_0000
    }
    #[cfg(any(target_arch = "mips", target_arch = "mips64"))]
    {
        0x0000_8000
    }
    #[cfg(any(target_arch = "sparc", target_arch = "sparc64"))]
    {
        0x0010_0000
    }
}

#[must_use]
pub(crate) const fn align_up_4kib(len: usize) -> Option<usize> {
    len.checked_next_multiple_of(COLD_PAGE_ALIGNMENT_BYTES)
}

pub(crate) fn shape_err(msg: &str) -> Error {
    Error::InvalidShape(msg.to_owned())
}

pub(crate) fn arg_err(msg: &str) -> Error {
    Error::InvalidArgument(msg.to_owned())
}

pub(crate) fn hdr_err(msg: &str) -> Error {
    Error::Header(msg.to_owned())
}

pub(crate) fn cmul(a: usize, b: usize, tag: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| shape_err(tag))
}

pub(crate) fn cadd(a: usize, b: usize, tag: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| shape_err(tag))
}

pub(crate) fn cdiv(a: usize, b: usize, tag: &str) -> Result<usize> {
    a.checked_div(b).ok_or_else(|| shape_err(tag))
}

pub(crate) fn get<'a, T>(buf: &'a [T], r: Range<usize>, tag: &str) -> Result<&'a [T]> {
    buf.get(r).ok_or_else(|| shape_err(tag))
}

pub(crate) fn get_mut<'a, T>(buf: &'a mut [T], r: Range<usize>, tag: &str) -> Result<&'a mut [T]> {
    buf.get_mut(r).ok_or_else(|| shape_err(tag))
}

pub(crate) fn u32_of(v: usize, tag: &str) -> Result<u32> {
    u32::try_from(v).map_err(|e| Error::InvalidShape(format!("{tag}: {e}")))
}

pub(crate) fn u64_of(v: usize, tag: &str) -> Result<u64> {
    u64::try_from(v).map_err(|e| Error::InvalidShape(format!("{tag}: {e}")))
}

pub(crate) fn usize_of(v: u32, tag: &str) -> Result<usize> {
    usize::try_from(v).map_err(|e| Error::InvalidShape(format!("{tag}: {e}")))
}

pub(crate) fn read_arr<const N: usize>(buf: &[u8], r: Range<usize>, tag: &str) -> Result<[u8; N]> {
    get(buf, r, tag)?
        .try_into()
        .map_err(|e| Error::Header(format!("{tag}: {e}")))
}

pub(crate) fn write_bytes(dst: &mut [u8], r: Range<usize>, src: &[u8], tag: &str) -> Result<()> {
    get_mut(dst, r, tag)?.copy_from_slice(src);
    Ok(())
}

pub(crate) fn encode_words_le(words: &[u32], dst: &mut [u8]) -> Result<()> {
    if dst.len() != cmul(words.len(), U32_WORD_BYTES, "word byte len")? {
        return Err(shape_err("word destination length mismatch"));
    }
    let (chunks, _) = dst.as_chunks_mut::<U32_WORD_BYTES>();
    for (&w, slot) in words.iter().zip(chunks) {
        *slot = w.to_le_bytes();
    }
    Ok(())
}

pub(crate) fn decode_words_le(src: &[u8], count: usize) -> Result<Vec<u32>> {
    if src.len() != cmul(count, U32_WORD_BYTES, "word count")? {
        return Err(hdr_err("word source length mismatch"));
    }
    let (chunks, _) = src.as_chunks::<U32_WORD_BYTES>();
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn lock_state<'a, T>(m: &'a Mutex<T>, tag: &str) -> Result<MutexGuard<'a, T>> {
    m.lock()
        .map_err(|e| Error::Compute(format!("{tag} lock poisoned: {e}")))
}

fn check_offset(offset: u64) -> Result<()> {
    if !offset.is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES as u64) {
        return Err(arg_err("cold-page byte offset is not 4 KiB-aligned"));
    }
    Ok(())
}

fn check_slot_len(len: usize) -> Result<()> {
    if len == 0 || !len.is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES) {
        return Err(arg_err(
            "cold-page slot length must be a non-zero multiple of 4 KiB",
        ));
    }
    Ok(())
}

fn check_all_zero(slice: &[u8], msg: &str) -> Result<()> {
    if slice.iter().any(|&b| b != 0) {
        return Err(hdr_err(msg));
    }
    Ok(())
}

/// Sealed `WHT-KV4` token payload for a single sparse KV page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedWhtKv4Page {
    /// Zero-based sequential page index within the owning layer.
    pub page_idx: u32,
    /// Zero-based transformer layer index.
    pub layer_idx: u32,
    /// Number of valid tokens stored in this page.
    pub token_count: u32,
    /// Packed `WHT-KV4` key words (or split `MLA` `[WHT-KV4 latent, Bf16 k_rope]` words).
    pub k_kv4_words: Vec<u32>,
    /// Packed `WHT-KV4` value words (empty for shared-latent `MLA`).
    pub v_kv4_words: Vec<u32>,
}

impl SealedWhtKv4Page {
    /// Unpadded payload footprint in bytes (`(k_words + v_words) * 4`).
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        self.k_kv4_words
            .len()
            .saturating_add(self.v_kv4_words.len())
            .saturating_mul(U32_WORD_BYTES)
    }
}

/// Descriptor locating one 4 KiB-aligned sealed page inside a [`KvColdPageStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColdPageSlot {
    /// 4 KiB-aligned byte offset within the cold-page store.
    pub byte_offset: u64,
    /// Total 4 KiB-aligned byte length of the slot.
    pub aligned_byte_len: usize,
    /// Zero-based page index recorded in the slot header.
    pub page_idx: u32,
    /// Zero-based transformer layer index recorded in the slot header.
    pub layer_idx: u32,
    /// Number of valid tokens stored in the slot.
    pub token_count: u32,
    /// Packed `u32` word count of `k_kv4_words`.
    pub k_words: u32,
    /// Packed `u32` word count of `v_kv4_words`.
    pub v_words: u32,
    /// Deterministic 64-bit FNV-1a checksum over the unpadded payload bytes.
    pub checksum_u64: u64,
}

/// Cumulative I/O telemetry snapshot for a [`KvColdPageStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColdPageIoStats {
    /// Whether kernel page-cache bypass (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) is active.
    pub direct_io_active: bool,
    /// Total sealed pages written to cold storage.
    pub pages_written: u64,
    /// Total sealed pages fetched from cold storage.
    pub pages_read: u64,
    /// Total 4 KiB-aligned bytes written to cold storage.
    pub bytes_written: u64,
    /// Total 4 KiB-aligned bytes read from cold storage.
    pub bytes_read: u64,
}

/// Backing storage abstraction for 4 KiB-aligned [`KvColdPageStore`] slots.
pub trait ColdPageBackend: Send + Sync + fmt::Debug {
    /// Returns `true` when OS page-cache bypass is active on the backing handle.
    fn is_direct_io_active(&self) -> bool;

    /// Appends one 4 KiB-aligned slot and returns its 4 KiB-aligned byte offset.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid alignment, read-only backend, or I/O failure.
    fn write_aligned_slot(&self, aligned_bytes: &[u8]) -> Result<u64>;

    /// Reads one 4 KiB-aligned slot starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid alignment/bounds or I/O failure.
    fn read_aligned_slot(&self, byte_offset: u64, aligned_len: usize) -> Result<Vec<u8>>;

    /// Total byte length currently committed in this backend.
    fn total_bytes(&self) -> u64;
}

/// Cross-platform in-memory 4 KiB-aligned [`ColdPageBackend`] for `wasm32` and tests.
#[derive(Debug, Default)]
pub struct MemoryColdPageStore {
    bytes: Mutex<Vec<u8>>,
}

impl MemoryColdPageStore {
    /// Creates an empty in-memory cold-page backend.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Mutex::new(Vec::new()),
        }
    }

    /// Creates an in-memory backend pre-populated with 4 KiB-aligned slot bytes.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `bytes.len()` is not 4 KiB-aligned.
    pub fn from_aligned_bytes(bytes: Vec<u8>) -> Result<Self> {
        if !bytes.len().is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES) {
            return Err(arg_err("MemoryColdPageStore buffer is not 4 KiB-aligned"));
        }
        Ok(Self {
            bytes: Mutex::new(bytes),
        })
    }

    /// Returns a cloned byte snapshot of all committed 4 KiB-aligned slots.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the internal lock is poisoned.
    pub fn to_aligned_bytes(&self) -> Result<Vec<u8>> {
        Ok(lock_state(&self.bytes, "MemoryColdPageStore")?.clone())
    }
}

impl ColdPageBackend for MemoryColdPageStore {
    fn is_direct_io_active(&self) -> bool {
        false
    }

    fn write_aligned_slot(&self, aligned_bytes: &[u8]) -> Result<u64> {
        check_slot_len(aligned_bytes.len())?;
        let mut g = lock_state(&self.bytes, "MemoryColdPageStore")?;
        let off = u64_of(g.len(), "cold offset")?;
        g.extend_from_slice(aligned_bytes);
        drop(g);
        Ok(off)
    }

    fn read_aligned_slot(&self, byte_offset: u64, aligned_len: usize) -> Result<Vec<u8>> {
        check_offset(byte_offset)?;
        check_slot_len(aligned_len)?;
        let start = usize::try_from(byte_offset)
            .map_err(|e| Error::InvalidShape(format!("byte_offset: {e}")))?;
        let end = cadd(start, aligned_len, "cold read range")?;
        let g = lock_state(&self.bytes, "MemoryColdPageStore")?;
        let out = get(&g, start..end, "MemoryColdPageStore::read")?.to_vec();
        drop(g);
        Ok(out)
    }

    fn total_bytes(&self) -> u64 {
        match self.bytes.lock() {
            Ok(g) => match u64::try_from(g.len()) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(error = %err, "MemoryColdPageStore length overflows u64");
                    u64::MAX
                }
            },
            Err(err) => {
                tracing::warn!(error = %err, "MemoryColdPageStore lock poisoned");
                0
            }
        }
    }
}

/// Cross-platform read-only [`ColdPageBackend`] over any [`ByteSource`] (native or `wasm32` `OPFS`).
#[derive(Debug, Clone)]
pub struct KvColdByteSourceReader {
    source: Arc<dyn ByteSource>,
}

impl KvColdByteSourceReader {
    /// Wraps a read-only [`ByteSource`] containing 4 KiB-aligned `FLMKVP01` slots.
    #[must_use]
    pub const fn new(source: Arc<dyn ByteSource>) -> Self {
        Self { source }
    }

    /// Borrows the underlying [`ByteSource`].
    #[must_use]
    pub const fn source(&self) -> &Arc<dyn ByteSource> {
        &self.source
    }
}

impl ColdPageBackend for KvColdByteSourceReader {
    fn is_direct_io_active(&self) -> bool {
        false
    }

    fn write_aligned_slot(&self, _aligned_bytes: &[u8]) -> Result<u64> {
        Err(arg_err("KvColdByteSourceReader is read-only"))
    }

    fn read_aligned_slot(&self, byte_offset: u64, aligned_len: usize) -> Result<Vec<u8>> {
        check_offset(byte_offset)?;
        check_slot_len(aligned_len)?;
        let mut buf = vec![0u8; aligned_len];
        self.source.read_exact_at_u64(byte_offset, &mut buf)?;
        Ok(buf)
    }

    fn total_bytes(&self) -> u64 {
        self.source.len_u64()
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct FileColdPageState {
    path: PathBuf,
    file: File,
    next_offset: u64,
    direct_io_active: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn base_open_opts(truncate: bool) -> OpenOptions {
    let mut o = OpenOptions::new();
    o.read(true).write(true).create(true).truncate(truncate);
    o
}

#[cfg(not(target_arch = "wasm32"))]
fn open_backing_file(path: &Path, truncate: bool) -> Result<(File, bool)> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let res = {
        use std::os::unix::fs::OpenOptionsExt;
        base_open_opts(truncate)
            .custom_flags(linux_o_direct_flag())
            .open(path)
    };
    #[cfg(windows)]
    let res = {
        use std::os::windows::fs::OpenOptionsExt;
        base_open_opts(truncate)
            .custom_flags(WINDOWS_FILE_FLAG_NO_BUFFERING)
            .open(path)
    };
    #[cfg(any(target_os = "linux", target_os = "android", windows))]
    match res {
        Ok(f) => Ok((f, true)),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => {
            tracing::warn!(path = %path.display(), error = %e, "Direct I/O rejected (EINVAL); using buffered I/O");
            Ok((base_open_opts(truncate).open(path)?, false))
        }
        Err(e) => Err(Error::Io(e)),
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    {
        tracing::warn!(path = %path.display(), "O_DIRECT/F_NOCACHE unavailable under #![forbid(unsafe_code)]; using buffered I/O");
        Ok((base_open_opts(truncate).open(path)?, false))
    }
}

#[cfg(all(not(target_arch = "wasm32"), unix))]
fn file_write_at(file: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, off)
}

#[cfg(all(not(target_arch = "wasm32"), unix))]
fn file_read_at(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, off)
}

#[cfg(all(not(target_arch = "wasm32"), not(unix)))]
fn file_write_at(mut file: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(off))?;
    file.write_all(buf)
}

#[cfg(all(not(target_arch = "wasm32"), not(unix)))]
fn file_read_at(mut file: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(off))?;
    file.read_exact(buf)
}

/// Native 4 KiB-aligned file-backed [`ColdPageBackend`] using [`AlignedPageBuffer`] and `O_DIRECT`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct FileColdPageBackend {
    state: Mutex<FileColdPageState>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileColdPageBackend {
    /// Creates (or truncates) a backing cold-page file at `path`.
    ///
    /// # Errors
    /// Returns [`Error`] on non-`EINVAL` open failure or metadata failure.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_internal(path.as_ref(), true)
    }

    /// Opens an existing (or creates a new) backing cold-page file without truncating.
    ///
    /// # Errors
    /// Returns [`Error`] on open failure or unaligned existing file length.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_internal(path.as_ref(), false)
    }

    fn open_internal(path: &Path, truncate: bool) -> Result<Self> {
        let (file, direct_io_active) = open_backing_file(path, truncate)?;
        let next_offset = file.metadata()?.len();
        check_offset(next_offset)?;
        Ok(Self {
            state: Mutex::new(FileColdPageState {
                path: path.to_path_buf(),
                file,
                next_offset,
                direct_io_active,
            }),
        })
    }

    /// Filesystem path of the backing cold-page file.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the internal lock is poisoned.
    pub fn path(&self) -> Result<PathBuf> {
        Ok(lock_state(&self.state, "FileColdPageBackend")?.path.clone())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ColdPageBackend for FileColdPageBackend {
    fn is_direct_io_active(&self) -> bool {
        match self.state.lock() {
            Ok(g) => g.direct_io_active,
            Err(err) => {
                tracing::warn!(error = %err, "FileColdPageBackend lock poisoned");
                false
            }
        }
    }

    fn write_aligned_slot(&self, aligned_bytes: &[u8]) -> Result<u64> {
        check_slot_len(aligned_bytes.len())?;
        let mut buf = AlignedPageBuffer::zeroed(aligned_bytes.len())
            .map_err(|e| Error::Compute(format!("aligned write alloc: {e}")))?;
        buf.as_mut_slice().copy_from_slice(aligned_bytes);
        let mut g = lock_state(&self.state, "FileColdPageBackend")?;
        let off = g.next_offset;
        match file_write_at(&g.file, buf.as_slice(), off) {
            Ok(()) => {}
            Err(e) if g.direct_io_active && e.kind() == std::io::ErrorKind::InvalidInput => {
                tracing::warn!(path = %g.path.display(), error = %e, "O_DIRECT write EINVAL; reopening buffered");
                g.file = base_open_opts(false).open(&g.path)?;
                g.direct_io_active = false;
                file_write_at(&g.file, buf.as_slice(), off)?;
            }
            Err(e) => return Err(Error::Io(e)),
        }
        let len_u64 = u64_of(aligned_bytes.len(), "slot len")?;
        g.next_offset = off
            .checked_add(len_u64)
            .ok_or_else(|| shape_err("file offset overflow"))?;
        #[cfg(target_vendor = "apple")]
        if let Err(err) = flm_common::evict_file_from_page_cache(&g.path) {
            tracing::warn!(path = %g.path.display(), error = %err, "page-cache eviction failed");
        }
        drop(g);
        Ok(off)
    }

    fn read_aligned_slot(&self, byte_offset: u64, aligned_len: usize) -> Result<Vec<u8>> {
        check_offset(byte_offset)?;
        check_slot_len(aligned_len)?;
        let mut buf = AlignedPageBuffer::zeroed(aligned_len)
            .map_err(|e| Error::Compute(format!("aligned read alloc: {e}")))?;
        let end = byte_offset
            .checked_add(u64_of(aligned_len, "slot len")?)
            .ok_or_else(|| shape_err("read offset overflow"))?;
        let g = lock_state(&self.state, "FileColdPageBackend")?;
        if end > g.next_offset {
            return Err(Error::Tensor(format!(
                "read {byte_offset}..{end} past EOF {}",
                g.next_offset
            )));
        }
        file_read_at(&g.file, buf.as_mut_slice(), byte_offset)?;
        drop(g);
        Ok(buf.as_slice().to_vec())
    }

    fn total_bytes(&self) -> u64 {
        match self.state.lock() {
            Ok(g) => g.next_offset,
            Err(err) => {
                tracing::warn!(error = %err, "FileColdPageBackend lock poisoned");
                0
            }
        }
    }
}

/// 4 KiB-aligned cold-page KV tiering store with `FLMKVP01` headers and FNV-1a checksums.
#[derive(Debug)]
pub struct KvColdPageStore {
    backend: Arc<dyn ColdPageBackend>,
    pages_written: AtomicU64,
    pages_read: AtomicU64,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
}

impl KvColdPageStore {
    /// Wraps any [`ColdPageBackend`] in a [`KvColdPageStore`].
    #[must_use]
    pub fn from_backend(backend: Arc<dyn ColdPageBackend>) -> Self {
        Self {
            backend,
            pages_written: AtomicU64::new(0),
            pages_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        }
    }

    /// Creates an in-memory 4 KiB-aligned cold-page store.
    #[must_use]
    pub fn in_memory() -> Self {
        Self::from_backend(Arc::new(MemoryColdPageStore::new()))
    }

    /// Creates a read-only cold-page store over any [`ByteSource`] (native or `wasm32` `OPFS`).
    #[must_use]
    pub fn from_byte_source(source: Arc<dyn ByteSource>) -> Self {
        Self::from_backend(Arc::new(KvColdByteSourceReader::new(source)))
    }

    /// Creates (or truncates) a native file-backed cold-page store at `path`.
    ///
    /// # Errors
    /// Returns [`Error`] if creating the backing file fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn create_file(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::from_backend(Arc::new(FileColdPageBackend::create(
            path,
        )?)))
    }

    /// Opens an existing (or creates a new) native file-backed cold-page store at `path`.
    ///
    /// # Errors
    /// Returns [`Error`] if opening fails or existing length is not 4 KiB-aligned.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::from_backend(Arc::new(FileColdPageBackend::open(
            path,
        )?)))
    }

    /// Exact 4 KiB-aligned slot byte length for `(k_words, v_words)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on arithmetic overflow.
    pub fn aligned_slot_bytes(k_words: usize, v_words: usize) -> Result<usize> {
        let total = cadd(
            COLD_PAGE_HEADER_BYTES,
            cmul(cadd(k_words, v_words, "words")?, U32_WORD_BYTES, "bytes")?,
            "slot",
        )?;
        align_up_4kib(total).ok_or_else(|| shape_err("4 KiB alignment overflow"))
    }

    /// Encodes `page` into a 4 KiB-aligned `FLMKVP01` slot buffer and returns `(bytes, checksum_u64)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if word counts exceed `u32::MAX` or lengths overflow.
    pub fn encode_slot(page: &SealedWhtKv4Page) -> Result<(Vec<u8>, u64)> {
        let k_u32 = u32_of(page.k_kv4_words.len(), "k_words")?;
        let v_u32 = u32_of(page.v_kv4_words.len(), "v_words")?;
        let aligned = Self::aligned_slot_bytes(page.k_kv4_words.len(), page.v_kv4_words.len())?;
        let k_end = COLD_PAGE_HEADER_BYTES + page.k_kv4_words.len() * U32_WORD_BYTES;
        let v_end = k_end + page.v_kv4_words.len() * U32_WORD_BYTES;
        let mut buf = vec![0u8; aligned];
        encode_words_le(
            &page.k_kv4_words,
            get_mut(&mut buf, COLD_PAGE_HEADER_BYTES..k_end, "k")?,
        )?;
        encode_words_le(&page.v_kv4_words, get_mut(&mut buf, k_end..v_end, "v")?)?;
        let csum =
            compute_bundle_integrity_hash(get(&buf, COLD_PAGE_HEADER_BYTES..v_end, "payload")?);
        let fields = [
            COLD_PAGE_FORMAT_VERSION,
            page.page_idx,
            page.layer_idx,
            page.token_count,
            k_u32,
            v_u32,
        ];
        write_bytes(&mut buf, 0..HDR_FIELDS_START, &COLD_PAGE_MAGIC, "magic")?;
        encode_words_le(
            &fields,
            get_mut(&mut buf, HDR_FIELDS_START..HDR_CHECKSUM_START, "hdr")?,
        )?;
        write_bytes(
            &mut buf,
            HDR_CHECKSUM_START..HDR_RESERVED_START,
            &csum.to_le_bytes(),
            "csum",
        )?;
        Ok((buf, csum))
    }

    /// Decodes and verifies a 4 KiB-aligned `FLMKVP01` slot buffer.
    ///
    /// # Errors
    /// Returns [`Error`] on alignment, magic/version, padding, metadata, or checksum failure.
    pub fn decode_slot(raw: &[u8], expected: Option<ColdPageSlot>) -> Result<SealedWhtKv4Page> {
        check_slot_len(raw.len())?;
        if read_arr::<8>(raw, 0..HDR_FIELDS_START, "magic")? != COLD_PAGE_MAGIC {
            return Err(hdr_err("invalid cold-page slot magic"));
        }
        let f = decode_words_le(
            get(raw, HDR_FIELDS_START..HDR_CHECKSUM_START, "hdr")?,
            SLOT_U32_FIELDS,
        )?;
        let [ver, page_idx, layer_idx, token_count, k_words, v_words] = *f.as_slice() else {
            return Err(hdr_err("cold-page header field count mismatch"));
        };
        if ver != COLD_PAGE_FORMAT_VERSION {
            return Err(Error::Header(format!(
                "unsupported cold-page version {ver}"
            )));
        }
        let stored = u64::from_le_bytes(read_arr(
            raw,
            HDR_CHECKSUM_START..HDR_RESERVED_START,
            "csum",
        )?);
        check_all_zero(
            get(raw, HDR_RESERVED_START..COLD_PAGE_HEADER_BYTES, "reserved")?,
            "corrupt reserved bytes",
        )?;
        let (k_len, v_len) = (usize_of(k_words, "k_words")?, usize_of(v_words, "v_words")?);
        if raw.len() != Self::aligned_slot_bytes(k_len, v_len)? {
            return Err(hdr_err("cold-page slot byte length mismatch"));
        }
        if let Some(s) = expected
            && (
                s.page_idx,
                s.layer_idx,
                s.token_count,
                s.k_words,
                s.v_words,
                s.checksum_u64,
            ) != (page_idx, layer_idx, token_count, k_words, v_words, stored)
        {
            return Err(hdr_err("cold-page slot metadata mismatch"));
        }
        let k_end = COLD_PAGE_HEADER_BYTES + k_len * U32_WORD_BYTES;
        let v_end = k_end + v_len * U32_WORD_BYTES;
        let actual =
            compute_bundle_integrity_hash(get(raw, COLD_PAGE_HEADER_BYTES..v_end, "payload")?);
        if actual != stored {
            return Err(Error::Header(format!(
                "cold-page checksum mismatch (layer {layer_idx} page {page_idx}): expected 0x{stored:016x}, got 0x{actual:016x}"
            )));
        }
        check_all_zero(
            get(raw, v_end..raw.len(), "pad")?,
            "corrupt cold-page padding",
        )?;
        Ok(SealedWhtKv4Page {
            page_idx,
            layer_idx,
            token_count,
            k_kv4_words: decode_words_le(get(raw, COLD_PAGE_HEADER_BYTES..k_end, "k")?, k_len)?,
            v_kv4_words: decode_words_le(get(raw, k_end..v_end, "v")?, v_len)?,
        })
    }

    /// Spills `page` into a new 4 KiB-aligned slot on the backing store.
    ///
    /// # Errors
    /// Returns [`Error`] on encoding or backend write failure.
    pub fn write_page(&self, page: &SealedWhtKv4Page) -> Result<ColdPageSlot> {
        let (encoded, checksum_u64) = Self::encode_slot(page)?;
        let aligned_byte_len = encoded.len();
        let byte_offset = self.backend.write_aligned_slot(&encoded)?;
        self.pages_written.fetch_add(1, Ordering::Relaxed);
        self.bytes_written
            .fetch_add(u64_of(aligned_byte_len, "slot len")?, Ordering::Relaxed);
        Ok(ColdPageSlot {
            byte_offset,
            aligned_byte_len,
            page_idx: page.page_idx,
            layer_idx: page.layer_idx,
            token_count: page.token_count,
            k_words: u32_of(page.k_kv4_words.len(), "k_words")?,
            v_words: u32_of(page.v_kv4_words.len(), "v_words")?,
            checksum_u64,
        })
    }

    /// Reads and checksum-verifies the sealed page located at `slot`.
    ///
    /// # Errors
    /// Returns [`Error`] on I/O, alignment, metadata, or checksum failure.
    pub fn read_page(&self, slot: ColdPageSlot) -> Result<SealedWhtKv4Page> {
        let raw = self
            .backend
            .read_aligned_slot(slot.byte_offset, slot.aligned_byte_len)?;
        let page = Self::decode_slot(&raw, Some(slot))?;
        self.pages_read.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(
            u64_of(slot.aligned_byte_len, "slot len")?,
            Ordering::Relaxed,
        );
        Ok(page)
    }

    /// Point-in-time I/O telemetry snapshot for this store.
    #[must_use]
    pub fn stats(&self) -> ColdPageIoStats {
        ColdPageIoStats {
            direct_io_active: self.backend.is_direct_io_active(),
            pages_written: self.pages_written.load(Ordering::Relaxed),
            pages_read: self.pages_read.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
        }
    }

    /// Total committed bytes currently stored in the underlying backend.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.backend.total_bytes()
    }
}
