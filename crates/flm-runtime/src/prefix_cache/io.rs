//! I/O Backend for Prefix Cache (`docs/design/serve.md` §16.4).

use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    ops::Deref,
    path::{Path, PathBuf},
};

use flm_common::cache::{PrefixCompatibilityKey, PrefixKeyError};
use flm_safetensors::source::{ByteSource, MmapSource};
use serde::{Deserialize, Serialize};

use crate::error::RuntimeError;

/// Atomic staging-and-rename writer for `.flmprefix` files (`L164.E.4`).
mod write;
pub(crate) use write::StagedPrefixFile;
pub use write::{save_prefix_safetensors, save_prefix_safetensors_bytes};

/// Length of the little-endian `u64` safetensors header length prefix in bytes.
pub(crate) const SAFETENSORS_HEADER_LEN_BYTES: usize = 8;
/// Maximum allowed safetensors JSON header size in bytes (16 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Required safetensors header alignment boundary in bytes (16 KiB).
const SAFETENSORS_HEADER_ALIGNMENT: usize = 16_384;
/// Size of a single `f32` element in bytes.
const F32_BYTE_SIZE: usize = size_of::<f32>();
/// Hexadecimal radix for XXH3 hash parsing.
const HEX_RADIX: u32 = 16;
/// Reserved key in safetensors JSON header containing global metadata.
const METADATA_KEY: &str = "__metadata__";

/// Strongly-typed decoded `f32` tensor payload from a `.flmprefix` safetensors file.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixPayload(Vec<f32>);

impl PrefixPayload {
    /// Construct a new `PrefixPayload` from an owned vector of `f32` elements.
    #[must_use]
    pub const fn new(data: Vec<f32>) -> Self {
        Self(data)
    }

    /// Access the underlying `f32` slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Consume the wrapper and return the owned `Vec<f32>`.
    #[must_use]
    pub fn into_inner(self) -> Vec<f32> {
        self.0
    }
}

impl Deref for PrefixPayload {
    type Target = [f32];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl AsRef<[f32]> for PrefixPayload {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}
impl From<Vec<f32>> for PrefixPayload {
    fn from(data: Vec<f32>) -> Self {
        Self(data)
    }
}
impl From<PrefixPayload> for Vec<f32> {
    fn from(payload: PrefixPayload) -> Self {
        payload.0
    }
}
impl PartialEq<Vec<f32>> for PrefixPayload {
    fn eq(&self, other: &Vec<f32>) -> bool {
        &self.0 == other
    }
}
impl PartialEq<[f32]> for PrefixPayload {
    fn eq(&self, other: &[f32]) -> bool {
        self.0.as_slice() == other
    }
}

/// Metadata dictionary embedded in `.flmprefix` safetensors header under `__metadata__`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSafetensorsMetadata {
    /// Serialized JSON string of [`PrefixCompatibilityKey`].
    pub compatibility_key: String,
    /// Optional hex-encoded XXH3-64 hash of the binary payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_xxh3: Option<String>,
    /// Optional sequence length committed into this snapshot (`L103.I.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed_seq_len: Option<usize>,
    /// Optional ring slot index (`0` or `1`, `L103.I.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_idx: Option<usize>,
    /// Optional model-derived MLA/KDA checkpoint layout (`L149.A.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_layout: Option<PrefixCheckpointLayout>,
}

/// Descriptor for a single tensor entry in a `.flmprefix` safetensors header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixTensorEntry {
    /// Data type string (e.g. `"F32"`).
    pub dtype: String,
    /// Shape dimensions of the tensor.
    pub shape: Vec<usize>,
    /// `[begin, end]` byte offsets relative to the start of the binary payload.
    pub data_offsets: [u64; 2],
}

/// Discriminated entry in the top-level `.flmprefix` safetensors JSON object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PrefixHeaderEntry {
    /// Metadata dictionary under `"__metadata__"`.
    Metadata(PrefixSafetensorsMetadata),
    /// Tensor descriptor entry.
    Tensor(PrefixTensorEntry),
}

/// Strongly-typed `.flmprefix` safetensors header schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSafetensorsHeader {
    /// Mandatory metadata entry under `"__metadata__"`.
    #[serde(rename = "__metadata__")]
    pub metadata: PrefixSafetensorsMetadata,
    /// Named tensor entries.
    #[serde(flatten)]
    pub tensors: BTreeMap<String, PrefixTensorEntry>,
}

impl PrefixSafetensorsHeader {
    /// Serialize this header to a 16 KiB-aligned JSON string suitable for `.flmprefix` writing.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if JSON serialization fails.
    pub fn to_padded_json_string(&self) -> Result<String, RuntimeError> {
        let mut json_str = serde_json::to_string(self).map_err(|e| {
            RuntimeError::Internal(format!("Failed to serialize prefix header: {e}"))
        })?;
        pad_safetensors_header(&mut json_str);
        Ok(json_str)
    }
}

/// I/O operations backend for the prefix cache (`L75.H.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefixIoBackend {
    /// Baseline loading using `File::read_exact`.
    #[default]
    StdRead,
    /// Zero-allocation 16 KiB-aligned direct streaming into mapped `UnifiedDeviceLocal` (`PagedArena` / `KdaRecurrentState`) or pinned `Upload` ring (`L75.H.7`).
    DirectToDevice,
    /// WebGPU `wasm32` `FileSystemSyncAccessHandle` -> reusable `1.33 MiB` `Uint8Array` -> `queue.writeBuffer` chunked reload (`L75.H.7`).
    Opfs,
    /// Linux-only `io_uring` backend.
    #[cfg(feature = "io_uring")]
    IoUring,
    /// Desktop-only `mmap` backend.
    #[cfg(feature = "mmap-cache")]
    Mmap,
}

/// Parse and validate header length and payload base offset against total file length.
fn validate_header_bounds(
    header_len_u64: u64,
    file_len: usize,
) -> Result<(usize, usize), RuntimeError> {
    let header_len = usize::try_from(header_len_u64).map_err(|_e| {
        RuntimeError::CorruptedPrefix(format!("header length {header_len_u64} overflows usize"))
    })?;

    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(RuntimeError::CorruptedPrefix(format!(
            "Invalid header length: {header_len}"
        )));
    }

    let payload_base = header_len
        .checked_add(SAFETENSORS_HEADER_LEN_BYTES)
        .ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Header length causes offset overflow".to_owned())
        })?;

    if payload_base > file_len {
        return Err(RuntimeError::CorruptedPrefix(format!(
            "Header extends beyond file: header ends at {payload_base}, file size is {file_len}"
        )));
    }

    Ok((header_len, payload_base))
}

/// Validate safetensors header JSON against `expected_key` and file boundaries.
fn validate_and_parse_header(
    header_bytes: &[u8],
    payload_base: usize,
    file_len: usize,
    expected_key: &PrefixCompatibilityKey,
) -> Result<PrefixSafetensorsMetadata, RuntimeError> {
    let header_map: BTreeMap<String, PrefixHeaderEntry> = serde_json::from_slice(header_bytes)
        .map_err(|e| RuntimeError::Internal(format!("Failed to parse safetensors header: {e}")))?;

    let Some(PrefixHeaderEntry::Metadata(metadata)) = header_map.get(METADATA_KEY) else {
        return Err(RuntimeError::Internal(
            "Missing __metadata__ in safetensors".to_owned(),
        ));
    };

    let actual_key: PrefixCompatibilityKey = serde_json::from_str(&metadata.compatibility_key)
        .map_err(|e| RuntimeError::Internal(format!("Failed to parse compat key: {e}")))?;

    if &actual_key != expected_key {
        return Err(RuntimeError::PrefixKey(PrefixKeyError::Mismatch {
            expected: Box::new(expected_key.clone()),
            actual: Box::new(actual_key),
        }));
    }

    validate_tensor_offsets(&header_map, payload_base, file_len)?;
    Ok(metadata.clone())
}

fn validate_tensor_offsets(
    header_map: &BTreeMap<String, PrefixHeaderEntry>,
    payload_base: usize,
    file_len: usize,
) -> Result<(), RuntimeError> {
    for (name, entry) in header_map {
        if name == METADATA_KEY {
            continue;
        }
        match entry {
            PrefixHeaderEntry::Tensor(tensor) => {
                let [begin, end] = tensor.data_offsets;
                let begin_usize = match usize::try_from(begin) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, begin, "Tensor begin offset overflows usize");
                        usize::MAX
                    }
                };
                let end_usize = match usize::try_from(end) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, end, "Tensor end offset overflows usize");
                        usize::MAX
                    }
                };
                if begin_usize > end_usize {
                    return Err(RuntimeError::CorruptedPrefix(format!(
                        "Tensor {name} has begin > end"
                    )));
                }
                let abs_end = payload_base.checked_add(end_usize).ok_or_else(|| {
                    RuntimeError::CorruptedPrefix(format!("Tensor {name} offset overflow"))
                })?;
                if abs_end > file_len {
                    return Err(RuntimeError::CorruptedPrefix(format!(
                        "Tensor {name} data_offsets end {abs_end} exceeds file length {file_len}"
                    )));
                }
            }
            PrefixHeaderEntry::Metadata(_) => {
                return Err(RuntimeError::CorruptedPrefix(format!(
                    "Tensor {name} missing data_offsets"
                )));
            }
        }
    }
    Ok(())
}

/// Parse the mandatory XXH3-64 payload checksum recorded in `metadata` (`L164.E.4`).
///
/// Every `.flmprefix` writer records `payload_xxh3`; a header without it cannot be verified and is
/// rejected as corrupted rather than trusted.
fn expected_payload_hash(metadata: &PrefixSafetensorsMetadata) -> Result<u64, RuntimeError> {
    let hash_val = metadata.payload_xxh3.as_deref().ok_or_else(|| {
        RuntimeError::CorruptedPrefix("Missing mandatory payload_xxh3 checksum".to_owned())
    })?;
    u64::from_str_radix(hash_val, HEX_RADIX)
        .map_err(|e| RuntimeError::CorruptedPrefix(format!("Invalid payload_xxh3 hex string: {e}")))
}

/// Compare an expected and a computed XXH3-64 payload checksum.
fn check_payload_hash(expected_hash: u64, actual_hash: u64) -> Result<(), RuntimeError> {
    if expected_hash == actual_hash {
        Ok(())
    } else {
        Err(RuntimeError::CorruptedPrefix(format!(
            "Payload xxh3 hash mismatch: expected {expected_hash:0XXH3_HEX_WIDTH$x}, actual {actual_hash:0XXH3_HEX_WIDTH$x}"
        )))
    }
}

/// Verify the mandatory XXH3-64 payload checksum recorded in `metadata`.
fn verify_payload_hash(
    metadata: &PrefixSafetensorsMetadata,
    payload_bytes: &[u8],
) -> Result<(), RuntimeError> {
    check_payload_hash(
        expected_payload_hash(metadata)?,
        xxhash_rust::xxh3::xxh3_64(payload_bytes),
    )
}

/// Reads a `.flmprefix` safetensors file via `StdRead`.
///
/// Ensures the memory mapping uses `bytemuck` and allocates exactly what is needed.
///
/// # Errors
/// Returns [`RuntimeError`] if file open, header parsing, key verification, or payload reading fails.
pub fn load_prefix_std(
    path: &Path,
    expected_key: &PrefixCompatibilityKey,
) -> Result<PrefixPayload, RuntimeError> {
    let mut file = File::open(path)
        .map_err(|e| RuntimeError::Internal(format!("Failed to open prefix file: {e}")))?;
    let mut len_bytes = [0u8; SAFETENSORS_HEADER_LEN_BYTES];
    file.read_exact(&mut len_bytes)
        .map_err(|e| RuntimeError::Internal(format!("Failed to read safetensors prefix: {e}")))?;
    let md = file
        .metadata()
        .map_err(|e| RuntimeError::Internal(format!("Failed to read metadata: {e}")))?;
    let file_len = usize::try_from(md.len())
        .map_err(|e| RuntimeError::Internal(format!("File length overflows usize: {e}")))?;
    let (header_len, payload_base) =
        validate_header_bounds(u64::from_le_bytes(len_bytes), file_len)?;
    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf).map_err(|e| {
        RuntimeError::CorruptedPrefix(format!("Failed to read safetensors header: {e}"))
    })?;
    let metadata = validate_and_parse_header(&header_buf, payload_base, file_len, expected_key)?;
    let payload_len = file_len
        .checked_sub(payload_base)
        .ok_or_else(|| RuntimeError::CorruptedPrefix("Payload length underflow".to_owned()))?;
    if !payload_len.is_multiple_of(F32_BYTE_SIZE) {
        return Err(RuntimeError::CorruptedPrefix(
            "Payload length is not a multiple of 4".to_owned(),
        ));
    }
    let mut vec_f32 = vec![0.0f32; payload_len >> 2];
    let byte_slice = bytemuck::cast_slice_mut(&mut vec_f32);
    file.read_exact(byte_slice).map_err(|e| {
        RuntimeError::CorruptedPrefix(format!("Failed to read tensor payload: {e}"))
    })?;
    verify_payload_hash(&metadata, byte_slice)?;
    Ok(PrefixPayload::new(vec_f32))
}

/// Helper to pad a `.flmprefix` safetensors header JSON string to a 16 KiB alignment boundary.
pub fn pad_safetensors_header(json_str: &mut String) {
    let current_offset = SAFETENSORS_HEADER_LEN_BYTES + json_str.len();
    let remainder = current_offset % SAFETENSORS_HEADER_ALIGNMENT;
    if remainder != 0 {
        let padding = SAFETENSORS_HEADER_ALIGNMENT - remainder;
        json_str.extend(std::iter::repeat_n(' ', padding));
    }
}

/// Default tensor name used inside `.flmprefix` safetensors files.
pub const DEFAULT_PREFIX_TENSOR_NAME: &str = "prefix_state";
/// Safetensors dtype identifier for 32-bit floating point.
pub const DTYPE_F32: &str = "F32";
/// Hex formatting width for 64-bit XXH3 hash.
pub(crate) const XXH3_HEX_WIDTH: usize = 16;

/// Zero-`RssAnon` memory-mapped prefix cache entry backed by an [`MmapSource`].
///
/// Holds no anonymous heap (`Vec<u8>` / `Vec<f32>`) buffers. Tensor data resides in
/// OS file-backed page cache (`RssFile`) and can be reclaimed at any time via `MADV_DONTNEED`.
#[derive(Debug, Clone)]
pub struct MmapPrefixEntry {
    source: std::sync::Arc<MmapSource>,
    path: PathBuf,
    payload_offset: usize,
    payload_len_bytes: usize,
    metadata: PrefixSafetensorsMetadata,
}

impl MmapPrefixEntry {
    /// Open and validate a `.flmprefix` file via `MmapSource` without allocating heap buffers for payload.
    ///
    /// Always verifies the mandatory XXH3-64 payload checksum (`L164.E.4`): a mapping is never
    /// handed out for bytes that do not match the digest recorded at write time.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if mapping, header validation, compatibility key check, or XXH3 checksum fails.
    pub fn open(path: &Path, expected_key: &PrefixCompatibilityKey) -> Result<Self, RuntimeError> {
        let source = std::sync::Arc::new(MmapSource::open(path).map_err(|e| {
            RuntimeError::Internal(format!("Failed to memory-map prefix file: {e}"))
        })?);
        let file_bytes = source.as_slice().ok_or_else(|| {
            RuntimeError::Internal("MmapSource did not provide contiguous byte slice".to_owned())
        })?;
        let len_prefix: [u8; SAFETENSORS_HEADER_LEN_BYTES] = file_bytes
            .get(..SAFETENSORS_HEADER_LEN_BYTES)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("File too small".to_owned()))?
            .try_into()
            .map_err(|e| {
                RuntimeError::CorruptedPrefix(format!("Invalid header length prefix: {e}"))
            })?;
        let file_len = file_bytes.len();
        let (_header_len, payload_base) =
            validate_header_bounds(u64::from_le_bytes(len_prefix), file_len)?;
        let header_bytes = file_bytes
            .get(SAFETENSORS_HEADER_LEN_BYTES..payload_base)
            .ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Header slice out of bounds".to_owned())
            })?;
        let metadata =
            validate_and_parse_header(header_bytes, payload_base, file_len, expected_key)?;
        let payload = file_bytes.get(payload_base..).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Payload slice out of bounds".to_owned())
        })?;
        verify_payload_hash(&metadata, payload)?;
        let payload_len_bytes = payload.len();
        Ok(Self {
            source,
            path: path.to_path_buf(),
            payload_offset: payload_base,
            payload_len_bytes,
            metadata,
        })
    }

    /// Rebind the recorded on-disk path after the mapped file was atomically renamed (`L164.E.4`).
    ///
    /// The mapping keeps referencing the same inode, so only the bookkeeping path changes.
    #[must_use]
    pub(crate) fn with_path(mut self, path: PathBuf) -> Self {
        self.path = path;
        self
    }

    /// Access the parsed safetensors metadata embedded in the header.
    #[must_use]
    pub const fn metadata(&self) -> &PrefixSafetensorsMetadata {
        &self.metadata
    }

    /// View the entire binary tensor payload as a byte slice directly from the memory map.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if slice bounds check fails.
    pub fn payload_bytes(&self) -> Result<&[u8], RuntimeError> {
        let file_bytes = self
            .source
            .as_slice()
            .ok_or_else(|| RuntimeError::Internal("MmapSource slice unavailable".to_owned()))?;
        let end = self
            .payload_offset
            .checked_add(self.payload_len_bytes)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Payload offset overflow".to_owned()))?;
        file_bytes
            .get(self.payload_offset..end)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Payload range out of bounds".to_owned()))
    }

    /// Zero-copy view of the `f32` tensor payload directly from the memory-mapped file (`0` bytes `RssAnon`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if slice bounds or alignment checks fail.
    pub fn as_f32_slice(&self) -> Result<&[f32], RuntimeError> {
        let file_bytes = self
            .source
            .as_slice()
            .ok_or_else(|| RuntimeError::Internal("MmapSource slice unavailable".to_owned()))?;
        let end = self
            .payload_offset
            .checked_add(self.payload_len_bytes)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Payload offset overflow".to_owned()))?;
        let payload = file_bytes.get(self.payload_offset..end).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Payload range out of bounds".to_owned())
        })?;
        if !payload.len().is_multiple_of(F32_BYTE_SIZE) {
            return Err(RuntimeError::CorruptedPrefix(
                "Payload length is not a multiple of 4".to_owned(),
            ));
        }
        if payload.as_ptr().align_offset(align_of::<f32>()) != 0 {
            return Err(RuntimeError::CorruptedPrefix(
                "Mmap payload is not f32-aligned".to_owned(),
            ));
        }
        bytemuck::try_cast_slice(payload).map_err(|e| {
            RuntimeError::CorruptedPrefix(format!("Failed zero-copy cast to f32 slice: {e}"))
        })
    }

    /// Issue `MADV_DONTNEED` (`Advice::DontNeed`) on the underlying memory-mapped file to release OS page cache (`RssFile`).
    ///
    /// Returns the number of mapped bytes advised.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the `madvise` syscall fails.
    pub fn advise_dontneed(&self) -> Result<usize, RuntimeError> {
        let len = usize::try_from(self.source.len()).map_err(|_e| {
            RuntimeError::Internal("Mapped file length overflows usize".to_owned())
        })?;
        if len > 0 {
            self.source
                .advise(0..len, flm_safetensors::Advice::DontNeed)
                .map_err(|e| RuntimeError::Internal(format!("madvise DontNeed failed: {e}")))?;
        }
        Ok(len)
    }

    /// Access the underlying [`MmapSource`].
    #[must_use]
    pub const fn mmap_source(&self) -> &std::sync::Arc<MmapSource> {
        &self.source
    }

    /// File path on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Payload byte length.
    #[must_use]
    pub const fn payload_len_bytes(&self) -> usize {
        self.payload_len_bytes
    }
}

/// Reads a `.flmprefix` safetensors file via `MmapSource` and extracts the strongly-typed `PrefixPayload`.
///
/// # Errors
/// Returns [`RuntimeError`] if file mapping, header parsing, key verification, or payload reading fails.
pub fn load_prefix_mmap(
    path: &Path,
    expected_key: &PrefixCompatibilityKey,
) -> Result<PrefixPayload, RuntimeError> {
    let entry = MmapPrefixEntry::open(path, expected_key)?;
    let slice = entry.as_f32_slice()?;
    Ok(PrefixPayload::new(slice.to_vec()))
}

/// Required 16 KiB alignment boundary (`16_384` bytes) for `DirectToDevice` and `Opfs` prefix reloads (`L75.H.7`).
pub const PREFIX_RELOAD_ALIGNMENT_BYTES: usize = 16_384;

/// Reusable `1.33 MiB` (`1_392_640` bytes = `85 * 16_384`) staging buffer size for `Opfs` / `Upload` ring chunked reloads (`L75.H.7`).
pub const OPFS_REUSABLE_CHUNK_BYTES: usize = 85 * PREFIX_RELOAD_ALIGNMENT_BYTES;

/// Maximum permitted peak host/Wasm heap delta (`2 MiB`) during a 4k-token `.flmprefix` reload (`L75.H.7`).
pub const MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES: usize = 2 * 1024 * 1024;

/// Telemetry returned by a zero-allocation [`PrefixIoBackend::DirectToDevice`] or [`PrefixIoBackend::Opfs`] reload (`L75.H.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixReloadStats {
    /// I/O backend used (`DirectToDevice` or `Opfs`).
    pub backend: PrefixIoBackend,
    /// Byte offset where the binary tensor payload begins (invariant: multiple of `16_384`).
    pub payload_base_offset: usize,
    /// Total tensor payload bytes streamed into the destination device/arena buffers.
    pub payload_bytes_streamed: usize,
    /// Number of chunk transfers executed.
    pub chunk_count: usize,
    /// Peak transient staging buffer bytes used (`< 2 MiB`).
    pub peak_staging_bytes: usize,
}

/// Streams a 16 KiB-aligned `.flmprefix` KDA + MLA payload directly into a caller-supplied sink (`L75.H.7`).
///
/// Writes to a `UnifiedDeviceLocal` mapped slice, pinned `Upload` ring, or `Opfs` `writeBuffer`
/// using a caller-owned `staging_buf` without allocating an intermediate full-payload `Vec<f32>`.
///
/// The mandatory XXH3-64 payload checksum is computed incrementally over the streamed chunks and
/// checked after the last chunk (`L164.E.4`); on mismatch the sink has already received bytes that
/// must be discarded by the caller.
///
/// # Errors
/// Returns [`RuntimeError`] if the header is not 16 KiB-aligned, `expected_key` mismatches, chunk I/O
/// fails, or the streamed payload does not match its recorded XXH3-64 checksum.
pub fn stream_prefix_payload_chunks<F>(
    path: &Path,
    expected_key: &PrefixCompatibilityKey,
    backend: PrefixIoBackend,
    staging_buf: &mut [u8],
    mut sink: F,
) -> Result<PrefixReloadStats, RuntimeError>
where
    F: FnMut(usize, &[u8]) -> Result<(), RuntimeError>,
{
    if staging_buf.is_empty() {
        return Err(RuntimeError::Internal(
            "staging_buf must be non-empty for chunked prefix reload".to_owned(),
        ));
    }
    let mut file = File::open(path)
        .map_err(|e| RuntimeError::Internal(format!("Failed to open prefix file: {e}")))?;
    let md = file
        .metadata()
        .map_err(|e| RuntimeError::Internal(format!("Failed to stat prefix file: {e}")))?;
    let file_len = usize::try_from(md.len())
        .map_err(|_e| RuntimeError::Internal("Prefix file length overflows usize".to_owned()))?;

    let mut len_bytes = [0u8; SAFETENSORS_HEADER_LEN_BYTES];
    file.read_exact(&mut len_bytes)
        .map_err(|e| RuntimeError::Internal(format!("Failed to read header len: {e}")))?;
    let (header_len, payload_base) =
        validate_header_bounds(u64::from_le_bytes(len_bytes), file_len)?;

    if !payload_base.is_multiple_of(PREFIX_RELOAD_ALIGNMENT_BYTES) {
        return Err(RuntimeError::CorruptedPrefix(format!(
            "Prefix payload base offset {payload_base} is not 16 KiB-aligned ({PREFIX_RELOAD_ALIGNMENT_BYTES} B)"
        )));
    }

    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)
        .map_err(|e| RuntimeError::CorruptedPrefix(format!("Failed to read header: {e}")))?;
    let metadata = validate_and_parse_header(&header_buf, payload_base, file_len, expected_key)?;
    let expected_hash = expected_payload_hash(&metadata)?;
    let mut payload_hasher = xxhash_rust::xxh3::Xxh3::new();

    let payload_len = file_len
        .checked_sub(payload_base)
        .ok_or_else(|| RuntimeError::CorruptedPrefix("Payload length underflow".to_owned()))?;
    let mut remaining = payload_len;
    let mut offset = 0usize;
    let mut chunk_count = 0usize;

    while remaining > 0 {
        let to_read = remaining.min(staging_buf.len());
        let chunk = staging_buf
            .get_mut(..to_read)
            .ok_or_else(|| RuntimeError::Internal("staging_buf slice out of bounds".to_owned()))?;
        file.read_exact(chunk).map_err(|e| {
            RuntimeError::CorruptedPrefix(format!("Failed to stream prefix chunk at {offset}: {e}"))
        })?;
        payload_hasher.update(chunk);
        sink(offset, chunk)?;
        offset = offset.saturating_add(to_read);
        remaining = remaining.saturating_sub(to_read);
        chunk_count = chunk_count.saturating_add(1);
    }
    check_payload_hash(expected_hash, payload_hasher.digest())?;

    Ok(PrefixReloadStats {
        backend,
        payload_base_offset: payload_base,
        payload_bytes_streamed: payload_len,
        chunk_count,
        peak_staging_bytes: staging_buf.len().min(payload_len),
    })
}

/// Reloads a 16 KiB-aligned `.flmprefix` file directly into a pre-allocated device-mapped `f32` slice
///
/// (`DirectToDevice` / `Opfs`) without allocating a full-payload intermediate `Vec<f32>` (`L75.H.7`).
///
/// # Errors
/// Returns [`RuntimeError`] if validation or streaming fails.
pub fn reload_prefix_into_device_slice(
    path: &Path,
    expected_key: &PrefixCompatibilityKey,
    backend: PrefixIoBackend,
    staging_buf: &mut [u8],
    device_mapped_out: &mut [f32],
) -> Result<PrefixReloadStats, RuntimeError> {
    let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(device_mapped_out);
    stream_prefix_payload_chunks(path, expected_key, backend, staging_buf, |offset, chunk| {
        let end = offset.saturating_add(chunk.len());
        let Some(dst) = out_bytes.get_mut(offset..end) else {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Device slice capacity {} exceeded by range {offset}..{end}",
                out_bytes.len()
            )));
        };
        dst.copy_from_slice(chunk);
        Ok(())
    })
}

/// Number of slots in the rolling prefix checkpoint ring (`L103.I.1`).
pub const PREFIX_RING_SLOT_COUNT: usize = 2;
/// Ring slot index 0.
pub const PREFIX_SLOT_0: usize = 0;
/// Ring slot index 1.
pub const PREFIX_SLOT_1: usize = 1;
/// Safetensors U8 dtype string.
pub const DTYPE_U8: &str = "U8";
/// Tensor name for serialized KDA FP8 anchor weights.
pub const TENSOR_NAME_KDA_FP8: &str = "kda_fp8_state";
/// Tensor name for serialized KDA FP8 head scales.
pub const TENSOR_NAME_KDA_SCALES: &str = "kda_head_scales";
/// Tensor name for serialized MLA split KV cache.
pub const TENSOR_NAME_MLA_SPLIT_KV: &str = "mla_split_kv_state";
/// Number of recurrent KDA layers in Edge0-8B.
pub const KDA_NUM_LAYERS: usize = 18;
/// Number of recurrent KDA heads in Edge0-8B.
pub const KDA_NUM_HEADS: usize = 16;
/// Recurrent KDA head dimension in Edge0-8B.
pub const KDA_HEAD_DIM: usize = 128;
/// Number of MLA layers in Edge0-8B.
pub const MLA_NUM_LAYERS: usize = 6;
/// Serialized byte footprint per token across all 6 MLA layers.
pub const MLA_BYTES_PER_TOKEN: usize = 3864;
/// Serialized byte footprint per token for a single MLA layer.
pub const MLA_BYTES_PER_LAYER_TOKEN: usize = 644;
/// MLA compressed latent dimension.
pub const MLA_LATENT_DIM: usize = 512;
/// MLA RoPE key vector byte footprint in BF16 (64 elements * 2 bytes).
pub const MLA_ROPE_BYTES: usize = 128;
/// Byte size of KDA FP8 state tensor.
pub const KDA_FP8_BYTES: usize = 4_718_592;
/// Byte size of KDA FP8 scales tensor.
pub const KDA_SCALES_BYTES: usize = 1_152;
/// Filename prefix for active turn ring checkpoints.
pub const ACTIVE_TURN_PREFIX: &str = "active_turn_";
/// Suffix pattern for active turn ring slots.
pub const FLMPREFIX_SLOT_SUFFIX: &str = ".flmprefix.slot";

/// Model-derived layout descriptor for `.flmprefix` rolling and compressed-prefill checkpoints (`L149.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCheckpointLayout {
    /// Number of recurrent KDA layers in the model.
    pub kda_num_layers: usize,
    /// Number of recurrent KDA attention heads per layer.
    pub kda_num_heads: usize,
    /// Head dimension for each KDA recurrent state matrix (`head_dim x head_dim`).
    pub kda_head_dim: usize,
    /// Number of MLA layers in the model.
    pub mla_num_layers: usize,
    /// MLA compressed KV latent dimension (`kv_lora_rank`).
    pub mla_latent_dim: usize,
    /// MLA decoupled RoPE key dimension (`qk_rope_head_dim`).
    pub mla_rope_dim: usize,
}

impl PrefixCheckpointLayout {
    /// Default layout for the 24-layer `edge0-8b` architecture (`18` KDA + `6` MLA layers).
    #[must_use]
    pub const fn edge0_8b() -> Self {
        Self {
            kda_num_layers: KDA_NUM_LAYERS,
            kda_num_heads: KDA_NUM_HEADS,
            kda_head_dim: KDA_HEAD_DIM,
            mla_num_layers: MLA_NUM_LAYERS,
            mla_latent_dim: MLA_LATENT_DIM,
            mla_rope_dim: MLA_ROPE_BYTES.div_euclid(size_of::<u16>()),
        }
    }

    /// Derive the checkpoint layout directly from a [`flm_common::ModelSpec`] (`L149.A.2`).
    #[must_use]
    pub fn from_model_spec(spec: &flm_common::ModelSpec) -> Self {
        let mut kda_num_layers = 0usize;
        let mut kda_num_heads = 0usize;
        let mut kda_head_dim = 0usize;
        let mut mla_num_layers = 0usize;
        let mut mla_latent_dim = 0usize;
        let mut mla_rope_dim = 0usize;

        for layer in &spec.layers {
            match spec.attn_cfgs.get(layer.attn_cfg.get()) {
                Some(flm_common::AttentionSpec::Kda(kda)) => {
                    kda_num_layers = kda_num_layers.saturating_add(1);
                    kda_num_heads = kda.num_heads.get();
                    kda_head_dim = kda.head_dim;
                }
                Some(flm_common::AttentionSpec::Mla(mla)) => {
                    mla_num_layers = mla_num_layers.saturating_add(1);
                    mla_latent_dim = mla.kv_lora_rank;
                    mla_rope_dim = mla.qk_rope_head_dim;
                }
                Some(
                    flm_common::AttentionSpec::Gqa(_)
                    | flm_common::AttentionSpec::Mamba2(_)
                    | flm_common::AttentionSpec::Rwkv7(_),
                )
                | None => {}
            }
        }

        Self {
            kda_num_layers,
            kda_num_heads,
            kda_head_dim,
            mla_num_layers,
            mla_latent_dim,
            mla_rope_dim,
        }
    }

    /// Derive the checkpoint layout from a [`flm_model::model::ModelState`] (`L149.A.2`).
    #[must_use]
    pub fn from_model_state(model_state: &flm_model::model::ModelState) -> Self {
        let (
            kda_num_layers,
            kda_num_heads,
            kda_head_dim,
            mla_num_layers,
            mla_latent_dim,
            mla_rope_dim,
        ) = flm_model::modules::mla::split_cache::model_state_checkpoint_dims(model_state);
        Self {
            kda_num_layers,
            kda_num_heads,
            kda_head_dim,
            mla_num_layers,
            mla_latent_dim,
            mla_rope_dim,
        }
    }

    /// Derive the checkpoint layout from an [`flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache`]
    /// and [`flm_model::modules::kda::KdaFp8AnchorCheckpoint`] (`L149.A.2`).
    #[must_use]
    pub fn from_caches(
        mla_cache: &flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
        kda_checkpoint: &flm_model::modules::kda::KdaFp8AnchorCheckpoint,
    ) -> Self {
        let mla_num_layers = mla_cache.num_layers();
        let (mla_latent_dim, mla_rope_dim) = if mla_num_layers == 0 {
            (0, 0)
        } else {
            let first_entry = mla_cache.layers.iter().find_map(|l| l.first());
            let lat = if mla_cache.latent_dim > 0 {
                mla_cache.latent_dim
            } else {
                first_entry.map_or(0, |e| e.c_kv_fp8.len())
            };
            let rope = if mla_cache.rope_dim > 0 {
                mla_cache.rope_dim
            } else {
                first_entry.map_or(0, |e| e.k_rope_bf16.len())
            };
            (lat, rope)
        };
        Self {
            kda_num_layers: kda_checkpoint.num_layers,
            kda_num_heads: kda_checkpoint.num_heads,
            kda_head_dim: kda_checkpoint.head_dim,
            mla_num_layers,
            mla_latent_dim,
            mla_rope_dim,
        }
    }

    /// Total byte length of the serialized `kda_fp8_state` tensor.
    #[must_use]
    pub const fn kda_fp8_bytes(&self) -> usize {
        self.kda_num_layers
            .saturating_mul(self.kda_num_heads)
            .saturating_mul(self.kda_head_dim)
            .saturating_mul(self.kda_head_dim)
    }

    /// Number of `f32` scale elements in `kda_head_scales`.
    #[must_use]
    pub const fn kda_scales_len(&self) -> usize {
        self.kda_num_layers.saturating_mul(self.kda_num_heads)
    }

    /// Total byte length of the serialized `kda_head_scales` tensor.
    #[must_use]
    pub const fn kda_scales_bytes(&self) -> usize {
        self.kda_scales_len().saturating_mul(size_of::<f32>())
    }

    /// Byte footprint per token for a single MLA layer (`latent_dim + 4 + rope_dim * 2`).
    #[must_use]
    pub const fn mla_bytes_per_layer_token(&self) -> usize {
        if self.mla_num_layers == 0 || (self.mla_latent_dim == 0 && self.mla_rope_dim == 0) {
            0
        } else {
            self.mla_latent_dim
                .saturating_add(size_of::<f32>())
                .saturating_add(self.mla_rope_dim.saturating_mul(size_of::<u16>()))
        }
    }

    /// Byte footprint per token across all MLA layers.
    #[must_use]
    pub const fn mla_bytes_per_token(&self) -> usize {
        self.mla_num_layers
            .saturating_mul(self.mla_bytes_per_layer_token())
    }

    /// Validate that `self` matches the `expected` layout, returning a typed [`PrefixCheckpointLayoutError`] on mismatch.
    ///
    /// # Errors
    /// Returns [`PrefixCheckpointLayoutError::LayoutMismatch`] if `self != expected`.
    pub fn validate_matches(&self, expected: &Self) -> Result<(), PrefixCheckpointLayoutError> {
        if self != expected {
            return Err(PrefixCheckpointLayoutError::LayoutMismatch {
                expected: *expected,
                actual: *self,
            });
        }
        Ok(())
    }
}

/// Typed error returned when a `.flmprefix` checkpoint header layout does not match the loaded model (`L149.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrefixCheckpointLayoutError {
    /// The checkpoint header layout does not match the loaded model's layout.
    #[error(
        "prefix checkpoint layout mismatch: expected model layout {expected:?}, found checkpoint layout {actual:?}"
    )]
    LayoutMismatch {
        /// Expected layout derived from the loaded model's [`flm_common::ModelSpec`].
        expected: PrefixCheckpointLayout,
        /// Actual layout recorded in the `.flmprefix` safetensors header.
        actual: PrefixCheckpointLayout,
    },
    /// The checkpoint header is missing the required `checkpoint_layout` metadata.
    #[error("prefix checkpoint header missing checkpoint_layout metadata")]
    MissingHeaderLayout,
    /// Underlying runtime error while opening or reading the checkpoint.
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
}

/// Encodes MLA split KV cache into tightly packed binary bytes (`L103.I.1`, `L149.A.2`).
#[must_use]
pub fn encode_mla_split_kv_bytes(
    cache: &flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
    seq_len: usize,
) -> Vec<u8> {
    let num_layers = cache.num_layers();
    let bytes_per_layer_tok = cache.bytes_per_layer_token();
    let bytes_per_tok = num_layers.saturating_mul(bytes_per_layer_tok);
    if bytes_per_tok == 0 || seq_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(seq_len.saturating_mul(bytes_per_tok));
    for tok_idx in 0..seq_len {
        for layer_idx in 0..num_layers {
            if let Some(entry) = cache.layers.get(layer_idx).and_then(|l| l.get(tok_idx)) {
                out.extend_from_slice(&entry.c_kv_fp8);
                out.extend_from_slice(&entry.c_kv_scale.to_le_bytes());
                out.extend_from_slice(bytemuck::cast_slice(&entry.k_rope_bf16));
            } else {
                out.resize(out.len().saturating_add(bytes_per_layer_tok), 0);
            }
        }
    }
    out
}

/// Decodes binary bytes into an [`flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache`]
/// according to `layout` (`L149.A.2`).
///
/// # Errors
/// Returns [`RuntimeError::CorruptedPrefix`] if bytes are truncated or invalid.
pub fn decode_mla_split_kv_bytes_with_layout(
    bytes: &[u8],
    seq_len: usize,
    layout: &PrefixCheckpointLayout,
) -> Result<flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache, RuntimeError> {
    let mut cache = flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache::with_dimensions(
        layout.mla_num_layers,
        layout.mla_latent_dim,
        layout.mla_rope_dim,
    );
    let bytes_per_layer_tok = layout.mla_bytes_per_layer_token();
    let bytes_per_tok = layout.mla_bytes_per_token();
    let expected_len = seq_len.saturating_mul(bytes_per_tok);
    if bytes.len() < expected_len {
        return Err(RuntimeError::CorruptedPrefix(format!(
            "MLA byte length {} smaller than expected {expected_len}",
            bytes.len()
        )));
    }
    if bytes_per_tok == 0 || seq_len == 0 {
        return Ok(cache);
    }
    for tok_idx in 0..seq_len {
        let tok_start = tok_idx.saturating_mul(bytes_per_tok);
        for layer_idx in 0..layout.mla_num_layers {
            let layer_start =
                tok_start.saturating_add(layer_idx.saturating_mul(bytes_per_layer_tok));
            let chunk = bytes
                .get(layer_start..layer_start + bytes_per_layer_tok)
                .ok_or_else(|| {
                    RuntimeError::CorruptedPrefix("MLA slice out of bounds".to_owned())
                })?;
            let (latent_slice, rest) = chunk.split_at(layout.mla_latent_dim);
            let (scale_bytes, rope_bytes) = rest.split_at(size_of::<f32>());
            let c_kv_fp8 = latent_slice.to_vec();
            let scale_array: [u8; 4] = scale_bytes
                .try_into()
                .map_err(|e| RuntimeError::CorruptedPrefix(format!("Invalid scale: {e}")))?;
            let c_kv_scale = f32::from_le_bytes(scale_array);
            let k_pe_bf16: &[u16] = bytemuck::try_cast_slice(rope_bytes).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!("MLA rope alignment failed: {e}"))
            })?;
            let k_rope_bf16 = k_pe_bf16.to_vec();
            if let Some(layer) = cache.layers.get_mut(layer_idx) {
                layer.push(flm_model::modules::mla::cache::MlaSplitKvEntry {
                    c_kv_fp8,
                    c_kv_scale,
                    k_rope_bf16,
                });
            }
        }
    }
    Ok(cache)
}

/// Decodes binary bytes into an [`flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache`] (`L103.I.1`).
///
/// # Errors
/// Returns [`RuntimeError::CorruptedPrefix`] if bytes are truncated or invalid.
pub fn decode_mla_split_kv_bytes(
    bytes: &[u8],
    seq_len: usize,
) -> Result<flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache, RuntimeError> {
    decode_mla_split_kv_bytes_with_layout(bytes, seq_len, &PrefixCheckpointLayout::edge0_8b())
}

/// Re-exported dependencies for testing and consumers.
pub use bytemuck;
/// Re-exported model definitions.
pub use flm_model;
/// Re-exported half-precision library.
pub use half;

pub use super::rolling::*;
