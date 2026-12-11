//! Streaming declare-then-append safetensors writer with 4096-byte payload alignment,
//! running SHA-256 digest calculation, atomic temp-fsync-rename persistence, and multi-shard index emission.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use flm_common::{DType, Error, Result, Shape};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::file::FILE_SAFETENSORS_INDEX;

/// Alignment boundary in bytes for every tensor payload start (`data_offsets.0` and absolute file offset).
///
/// A 4096-byte page boundary satisfies both direct-I/O (`O_DIRECT` / `mmap` zero-copy page alignment)
/// and 64-byte SIMD/cache-line alignment (`4096 = 64 * 64`).
pub const TENSOR_PAYLOAD_ALIGNMENT: u64 = 4096;

/// Cache-line / SIMD alignment in bytes (`TENSOR_PAYLOAD_ALIGNMENT` is an exact multiple of this).
pub const CACHE_LINE_ALIGNMENT: u64 = 64;

/// Length of the safetensors header length prefix in bytes (`u64` little-endian).
pub const HEADER_LEN_PREFIX_BYTES: u64 = 8;

/// Bounded chunk size (64 KiB) used when streaming tensor payloads to the writer and SHA-256 hasher.
pub const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Size of the static zero-padding scratch slice used to align tensor payloads.
const ZERO_PAD_CHUNK_LEN: usize = 4096;

/// Static 4096-byte zero buffer for writing alignment padding without heap allocation.
const ZERO_PAD_BYTES: [u8; ZERO_PAD_CHUNK_LEN] = [0u8; ZERO_PAD_CHUNK_LEN];

/// ASCII space character (`0x20`) used to pad JSON header strings to a 4096-byte file boundary.
const HEADER_PAD_BYTE: u8 = b' ';

/// Reserved safetensors header key for file-level string metadata.
pub const METADATA_HEADER_KEY: &str = "__metadata__";

/// Provenance metadata key: comma-separated SHA-256 digests of source files.
pub const META_SOURCE_DIGESTS: &str = "flm.source_digests";
/// Provenance metadata key: source quantization scheme name.
pub const META_SOURCE_SCHEME: &str = "flm.source_scheme";
/// Provenance metadata key: target quantization scheme name.
pub const META_TARGET_SCHEME: &str = "flm.target_scheme";
/// Provenance metadata key: quantization group size.
pub const META_GROUP_SIZE: &str = "flm.group_size";
/// Provenance metadata key: quantization scale/bias estimator.
pub const META_ESTIMATOR: &str = "flm.estimator";
/// Provenance metadata key: calibration corpus SHA-256 digest.
pub const META_CALIBRATION_DIGEST: &str = "flm.calibration_digest";
/// Provenance metadata key: `flm-safetensors` writer version.
pub const META_WRITER_VERSION: &str = "flm.writer_version";
/// Provenance metadata key: exact producer command line.
pub const META_COMMAND_LINE: &str = "flm.command_line";

pub mod gguf;
pub use gguf::{GgufTensorEntry, GgufWriter, GgufWriterReceipt, verify_gguf_tensor_alignment};

/// Monotonic counter for unique temporary filenames within the current process.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Up-front declaration of a tensor to be written into a safetensors archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredTensor {
    /// Canonical tensor name.
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Tensor dimensions.
    pub shape: Shape,
    /// Exact byte length of the tensor payload (`shape.numel * dtype.size_bytes`).
    pub byte_len: u64,
}

impl DeclaredTensor {
    /// Construct a [`DeclaredTensor`] whose `byte_len` is derived from `shape` and `dtype`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if `name` is empty or `shape` byte size overflows.
    pub fn new(name: impl Into<String>, dtype: DType, shape: Shape) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name == METADATA_HEADER_KEY {
            return Err(Error::Header(format!(
                "Invalid declared tensor name '{name}'"
            )));
        }
        let byte_size = shape
            .byte_size(dtype.size_bytes())
            .map_err(|err| Error::Header(format!("Tensor '{name}' invalid shape size: {err}")))?;
        let byte_len = u64::try_from(byte_size)
            .map_err(|err| Error::Header(format!("Tensor '{name}' byte_len conversion: {err}")))?;
        Ok(Self {
            name,
            dtype,
            shape,
            byte_len,
        })
    }

    /// Construct a [`DeclaredTensor`] with an explicit `byte_len`, verifying it matches `shape` and `dtype`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if `byte_len` does not equal `shape.byte_size(dtype.size_bytes)`.
    pub fn with_byte_len(
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        byte_len: u64,
    ) -> Result<Self> {
        let declared = Self::new(name, dtype, shape)?;
        if declared.byte_len != byte_len {
            return Err(Error::Header(format!(
                "Declared byte_len {byte_len} for tensor '{}' does not match dtype {:?} and shape {:?} ({} bytes)",
                declared.name, declared.dtype, declared.shape, declared.byte_len
            )));
        }
        Ok(declared)
    }
}

/// Structured provenance metadata recorded in `__metadata__` per `docs/design/training_and_quant.md` §3.3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct WriterProvenance {
    /// Digests of input checkpoint files.
    pub source_digests: Vec<String>,
    /// Source weight scheme (e.g. `Plain(BF16)`).
    pub source_scheme: String,
    /// Target weight scheme (e.g. `Affine4`).
    pub target_scheme: String,
    /// Quantization group size (e.g. `64`).
    pub group_size: u32,
    /// Scale/bias estimator (e.g. `RoundToNearest` or `MseSearch`).
    pub estimator: String,
    /// Optional SHA-256 digest of the calibration dataset.
    pub calibration_digest: Option<String>,
    /// Version string of the writer crate.
    pub writer_version: String,
    /// Command line invocation that produced this archive.
    pub command_line: String,
}

impl WriterProvenance {
    /// Populate a metadata map with canonical `flm.*` provenance keys.
    pub fn insert_into(&self, metadata: &mut BTreeMap<String, String>) {
        metadata.insert(
            META_SOURCE_DIGESTS.to_owned(),
            self.source_digests.join(","),
        );
        metadata.insert(META_SOURCE_SCHEME.to_owned(), self.source_scheme.clone());
        metadata.insert(META_TARGET_SCHEME.to_owned(), self.target_scheme.clone());
        metadata.insert(META_GROUP_SIZE.to_owned(), self.group_size.to_string());
        metadata.insert(META_ESTIMATOR.to_owned(), self.estimator.clone());
        if let Some(cal) = &self.calibration_digest {
            metadata.insert(META_CALIBRATION_DIGEST.to_owned(), cal.clone());
        }
        metadata.insert(META_WRITER_VERSION.to_owned(), self.writer_version.clone());
        metadata.insert(META_COMMAND_LINE.to_owned(), self.command_line.clone());
    }

    /// Convert this provenance record into a standalone [`BTreeMap`].
    #[must_use]
    pub fn to_metadata_map(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        self.insert_into(&mut map);
        map
    }
}

/// Strongly typed receipt returned upon completing a safetensors write operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterReceipt {
    /// Total bytes written to the output file (or across all shards).
    pub total_bytes: u64,
    /// Lowercase hexadecimal SHA-256 digest of the output stream.
    pub sha256_hex: String,
    /// Per-tensor `(begin, end)` byte offsets relative to `payload_base`.
    pub tensor_offsets: BTreeMap<String, (u64, u64)>,
    /// Per-tensor absolute file `(begin, end)` byte offsets (`payload_base + begin`, `payload_base + end`).
    pub file_offsets: BTreeMap<String, (u64, u64)>,
    /// Byte offset where the first tensor payload begins (`8 + header_len`).
    pub payload_base: u64,
    /// Filenames of written shards (empty for in-memory writers, 1 for single-file, N for sharded).
    pub shard_files: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SerializedTensorHeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
struct PlannedTensor {
    decl: DeclaredTensor,
    data_offsets: (u64, u64),
}

#[derive(Debug, Clone, Copy)]
struct ActiveTensorState {
    index: usize,
    written: u64,
    expected: u64,
}

/// Align `offset` upward to the next multiple of `alignment` (where `alignment` is a power of two).
#[must_use]
pub const fn align_up_u64(offset: u64, alignment: u64) -> Option<u64> {
    let rem = offset % alignment;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(alignment - rem)
    }
}

/// Encode a 32-byte SHA-256 digest as a 64-character lowercase hex string.
#[must_use]
fn encode_sha256_hex(digest_bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(digest_bytes.len() * 2);
    for &b in digest_bytes {
        let hi = char::from_digit(u32::from(b >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(b & 0x0F), 16).unwrap_or('0');
        hex.push(hi);
        hex.push(lo);
    }
    hex
}

/// Build the 4096-byte-aligned header bytes (`[8-byte LE header_len][JSON header + space padding]`)
/// and planned tensor offset table.
fn build_aligned_header_and_plan(
    declarations: Vec<DeclaredTensor>,
    metadata: BTreeMap<String, String>,
) -> Result<(Vec<u8>, u64, Vec<PlannedTensor>)> {
    let mut seen_names = BTreeSet::new();
    let mut planned = Vec::with_capacity(declarations.len());
    let mut cursor: u64 = 0;

    for (idx, decl) in declarations.into_iter().enumerate() {
        let validated =
            DeclaredTensor::with_byte_len(&decl.name, decl.dtype, decl.shape, decl.byte_len)?;
        if !seen_names.insert(validated.name.clone()) {
            return Err(Error::Header(format!(
                "Duplicate tensor declaration '{}' in SafeTensorsWriter",
                validated.name
            )));
        }
        let begin = if idx == 0 {
            0
        } else {
            align_up_u64(cursor, TENSOR_PAYLOAD_ALIGNMENT).ok_or_else(|| {
                Error::Header(format!(
                    "Offset alignment overflow before tensor '{}'",
                    validated.name
                ))
            })?
        };
        let end = begin.checked_add(validated.byte_len).ok_or_else(|| {
            Error::Header(format!(
                "Offset overflow for tensor '{}' of length {}",
                validated.name, validated.byte_len
            ))
        })?;
        cursor = end;
        planned.push(PlannedTensor {
            decl: validated,
            data_offsets: (begin, end),
        });
    }

    let mut root_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k, serde_json::Value::String(v));
        }
        root_map.insert(
            METADATA_HEADER_KEY.to_owned(),
            serde_json::Value::Object(meta_obj),
        );
    }

    for item in &planned {
        let entry = SerializedTensorHeaderEntry {
            dtype: item.decl.dtype.as_safetensors_str(),
            shape: item.decl.shape.as_slice(),
            data_offsets: item.data_offsets.into(),
        };
        let entry_val = serde_json::to_value(entry).map_err(|err| {
            Error::Header(format!(
                "Failed to serialize header entry for '{}': {err}",
                item.decl.name
            ))
        })?;
        root_map.insert(item.decl.name.clone(), entry_val);
    }

    let mut json_bytes = serde_json::to_vec(&root_map)
        .map_err(|err| Error::Header(format!("Failed to serialize safetensors header: {err}")))?;

    let unpadded_total = HEADER_LEN_PREFIX_BYTES
        .checked_add(
            u64::try_from(json_bytes.len())
                .map_err(|err| Error::Header(format!("Header length overflow: {err}")))?,
        )
        .ok_or_else(|| Error::Header("Header total length overflow".to_owned()))?;

    let aligned_payload_base = align_up_u64(unpadded_total, TENSOR_PAYLOAD_ALIGNMENT)
        .ok_or_else(|| Error::Header("Aligned payload base overflow".to_owned()))?;
    let pad_bytes_u64 = aligned_payload_base.saturating_sub(unpadded_total);
    let pad_bytes = usize::try_from(pad_bytes_u64)
        .map_err(|err| Error::Header(format!("Header padding conversion failed: {err}")))?;

    json_bytes.resize(json_bytes.len() + pad_bytes, HEADER_PAD_BYTE);
    let header_len_u64 = u64::try_from(json_bytes.len())
        .map_err(|err| Error::Header(format!("Padded header length overflow: {err}")))?;

    let mut prefix_and_header = Vec::with_capacity(8 + json_bytes.len());
    prefix_and_header.extend_from_slice(&header_len_u64.to_le_bytes());
    prefix_and_header.extend_from_slice(&json_bytes);

    Ok((prefix_and_header, aligned_payload_base, planned))
}

/// Streaming declare-then-append safetensors writer over any [`Write`] sink.
///
/// Guarantees that `payload_base` and every tensor's `data_offsets.0` (as well as every tensor's
/// absolute file offset `payload_base + data_offsets.0`) are aligned to [`TENSOR_PAYLOAD_ALIGNMENT`]
/// (4096 bytes) and [`CACHE_LINE_ALIGNMENT`] (64 bytes).
#[derive(Debug)]
pub struct SafeTensorsWriter<W: Write> {
    writer: W,
    hasher: Sha256,
    planned: Vec<PlannedTensor>,
    payload_base: u64,
    payload_cursor: u64,
    total_bytes_written: u64,
    next_tensor_idx: usize,
    active_tensor: Option<ActiveTensorState>,
}

impl<W: Write> SafeTensorsWriter<W> {
    /// Initialize a streaming safetensors writer, immediately writing the 4096-byte-aligned header.
    ///
    /// # Errors
    /// Returns [`Error::Header`] on invalid declarations or [`Error::Io`] on write failure.
    pub fn new(
        mut writer: W,
        declarations: Vec<DeclaredTensor>,
        metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        let (header_bytes, payload_base, planned) =
            build_aligned_header_and_plan(declarations, metadata)?;
        let mut hasher = Sha256::new();
        writer.write_all(&header_bytes)?;
        hasher.update(&header_bytes);

        Ok(Self {
            writer,
            hasher,
            planned,
            payload_base,
            payload_cursor: 0,
            total_bytes_written: payload_base,
            next_tensor_idx: 0,
            active_tensor: None,
        })
    }

    /// Initialize a streaming safetensors writer with structured [`WriterProvenance`] merged into `__metadata__`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] on invalid declarations or [`Error::Io`] on write failure.
    pub fn with_provenance(
        writer: W,
        declarations: Vec<DeclaredTensor>,
        mut metadata: BTreeMap<String, String>,
        provenance: &WriterProvenance,
    ) -> Result<Self> {
        provenance.insert_into(&mut metadata);
        Self::new(writer, declarations, metadata)
    }

    /// Returns the 64-bit file offset where the tensor payload region starts (`8 + header_len`).
    #[must_use]
    pub const fn payload_base(&self) -> u64 {
        self.payload_base
    }

    /// Start streaming the payload for the next declared tensor `name`.
    ///
    /// Automatically emits zero-padding bytes between the end of the previous tensor and the
    /// 4096-byte-aligned start offset of `name`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if another tensor is currently active, all tensors were already written,
    /// or `name` does not match the next declared tensor in order.
    pub fn begin_tensor(&mut self, name: &str) -> Result<()> {
        if let Some(active) = self.active_tensor {
            let active_name = self
                .planned
                .get(active.index)
                .map_or("<unknown>", |p| p.decl.name.as_str());
            return Err(Error::Tensor(format!(
                "Cannot begin tensor '{name}' while tensor '{active_name}' is still open ({}/{} bytes written)",
                active.written, active.expected
            )));
        }

        let Some(target) = self.planned.get(self.next_tensor_idx) else {
            return Err(Error::Tensor(format!(
                "Unexpected extra tensor '{name}': all {} declared tensors have already been written",
                self.planned.len()
            )));
        };

        if target.decl.name != name {
            return Err(Error::Tensor(format!(
                "Out-of-order tensor write: expected '{}' at index {}, got '{name}'",
                target.decl.name, self.next_tensor_idx
            )));
        }

        let target_begin = target.data_offsets.0;
        let expected_len = target.decl.byte_len;
        if target_begin < self.payload_cursor {
            return Err(Error::Tensor(format!(
                "Internal offset invariant violated before '{name}': target_begin {target_begin} < cursor {}",
                self.payload_cursor
            )));
        }

        let mut pad_remaining = target_begin - self.payload_cursor;
        while pad_remaining > 0 {
            let step = usize::try_from(pad_remaining.min(ZERO_PAD_CHUNK_LEN as u64))
                .map_err(|err| Error::Tensor(format!("Padding step conversion failed: {err}")))?;
            let pad_slice = ZERO_PAD_BYTES
                .get(..step)
                .ok_or_else(|| Error::Tensor("Padding slice out of bounds".to_owned()))?;
            self.writer.write_all(pad_slice)?;
            self.hasher.update(pad_slice);
            let step_u64 = step as u64;
            pad_remaining -= step_u64;
            self.payload_cursor += step_u64;
            self.total_bytes_written += step_u64;
        }

        self.active_tensor = Some(ActiveTensorState {
            index: self.next_tensor_idx,
            written: 0,
            expected: expected_len,
        });
        Ok(())
    }

    /// Stream a slice of bytes for the currently active tensor in bounded [`STREAM_CHUNK_BYTES`] chunks.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if no tensor is active or if `chunk` would exceed the tensor's declared `byte_len`.
    pub fn write_tensor_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let Some(mut state) = self.active_tensor else {
            return Err(Error::Tensor(
                "write_tensor_chunk called without an active tensor (call begin_tensor first)"
                    .to_owned(),
            ));
        };

        let chunk_len_u64 = u64::try_from(chunk.len())
            .map_err(|err| Error::Tensor(format!("Chunk length conversion failed: {err}")))?;
        let new_written = state
            .written
            .checked_add(chunk_len_u64)
            .ok_or_else(|| Error::Tensor("Tensor written byte counter overflow".to_owned()))?;

        if new_written > state.expected {
            let tensor_name = self
                .planned
                .get(state.index)
                .map_or("<unknown>", |p| p.decl.name.as_str());
            return Err(Error::Tensor(format!(
                "Tensor '{tensor_name}' write overflow: attempted to write {new_written} bytes, but declared byte_len is {}",
                state.expected
            )));
        }

        for sub_chunk in chunk.chunks(STREAM_CHUNK_BYTES) {
            self.writer.write_all(sub_chunk)?;
            self.hasher.update(sub_chunk);
        }

        state.written = new_written;
        self.active_tensor = Some(state);
        self.payload_cursor += chunk_len_u64;
        self.total_bytes_written += chunk_len_u64;
        Ok(())
    }

    /// Complete the currently active tensor, enforcing that the exact declared byte count was written.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if fewer bytes were written than declared.
    pub fn end_tensor(&mut self) -> Result<()> {
        let Some(state) = self.active_tensor.take() else {
            return Err(Error::Tensor(
                "end_tensor called without an active tensor".to_owned(),
            ));
        };

        let tensor_name = self
            .planned
            .get(state.index)
            .map_or("<unknown>", |p| p.decl.name.as_str());

        if state.written != state.expected {
            return Err(Error::Tensor(format!(
                "Tensor '{tensor_name}' short write: wrote {} bytes, but declared byte_len is {}",
                state.written, state.expected
            )));
        }

        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Write a complete tensor payload (`begin_tensor` + `write_tensor_chunk` + `end_tensor`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] on name/order/length mismatch or [`Error::Io`] on write error.
    pub fn write_tensor(&mut self, name: &str, data: &[u8]) -> Result<()> {
        self.begin_tensor(name)?;
        self.write_tensor_chunk(data)?;
        self.end_tensor()
    }

    /// Finalize the safetensors stream, verifying that every declared tensor was completely written,
    /// flushing the underlying writer, and returning the inner writer plus the [`WriterReceipt`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if any tensor is incomplete or missing, or [`Error::Io`] on flush failure.
    pub fn finish_into_inner(mut self) -> Result<(W, WriterReceipt)> {
        if let Some(active) = self.active_tensor {
            let active_name = self
                .planned
                .get(active.index)
                .map_or("<unknown>", |p| p.decl.name.as_str());
            return Err(Error::Tensor(format!(
                "Cannot finish SafeTensorsWriter while tensor '{active_name}' is still open ({}/{} bytes written)",
                active.written, active.expected
            )));
        }

        if self.next_tensor_idx != self.planned.len() {
            return Err(Error::Tensor(format!(
                "Incomplete safetensors archive: wrote {} of {} declared tensors",
                self.next_tensor_idx,
                self.planned.len()
            )));
        }

        self.writer.flush()?;
        let digest = self.hasher.finalize();
        let sha256_hex = encode_sha256_hex(&digest);

        let mut tensor_offsets = BTreeMap::new();
        let mut file_offsets = BTreeMap::new();
        for p in &self.planned {
            tensor_offsets.insert(p.decl.name.clone(), p.data_offsets);
            file_offsets.insert(
                p.decl.name.clone(),
                (
                    self.payload_base + p.data_offsets.0,
                    self.payload_base + p.data_offsets.1,
                ),
            );
        }

        let receipt = WriterReceipt {
            total_bytes: self.total_bytes_written,
            sha256_hex,
            tensor_offsets,
            file_offsets,
            payload_base: self.payload_base,
            shard_files: Vec::new(),
        };
        Ok((self.writer, receipt))
    }

    /// Finalize the safetensors stream and return the [`WriterReceipt`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if any tensor is incomplete or missing, or [`Error::Io`] on flush failure.
    pub fn finish(self) -> Result<WriterReceipt> {
        let (writer, receipt) = self.finish_into_inner()?;
        drop(writer);
        Ok(receipt)
    }
}

fn make_temp_sibling_path(final_path: &Path) -> Result<PathBuf> {
    let parent = final_path.parent().ok_or_else(|| {
        Error::Header(format!(
            "Target path '{}' has no parent directory",
            final_path.display()
        ))
    })?;
    let file_name = final_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            Error::Header(format!(
                "Target path '{}' has no valid UTF-8 filename",
                final_path.display()
            ))
        })?;
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut temp_name = String::with_capacity(file_name.len() + 32);
    let write_res = write!(temp_name, ".{file_name}.tmp.{pid}.{seq}");
    if write_res.is_err() {
        return Err(Error::Header(
            "Failed to format temporary filename".to_owned(),
        ));
    }
    Ok(parent.join(temp_name))
}

/// Atomic single-file safetensors writer that stages to a temporary sibling file.
///
/// Calls `fsync` on completion and atomically renames into place. If dropped before [`Self::finish`],
/// the temporary file is removed and nothing is ever created under `final_path`.
#[derive(Debug)]
pub struct AtomicFileSafeTensorsWriter {
    inner: Option<SafeTensorsWriter<BufWriter<File>>>,
    temp_path: PathBuf,
    final_path: PathBuf,
    committed: bool,
}

impl AtomicFileSafeTensorsWriter {
    /// Create a new atomic safetensors file writer targeting `final_path`.
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::Header`] if the temporary file or header cannot be initialized.
    pub fn create(
        final_path: impl AsRef<Path>,
        declarations: Vec<DeclaredTensor>,
        metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        let final_path = final_path.as_ref().to_path_buf();
        let temp_path = make_temp_sibling_path(&final_path)?;
        let file = File::create(&temp_path)?;
        let buf_writer = BufWriter::new(file);
        let inner = match SafeTensorsWriter::new(buf_writer, declarations, metadata) {
            Ok(w) => w,
            Err(err) => {
                if temp_path.exists()
                    && let Err(rm_err) = fs::remove_file(&temp_path)
                {
                    tracing::warn!(path = %temp_path.display(), error = %rm_err, "Failed to remove temporary safetensors file after header error");
                }
                return Err(err);
            }
        };
        Ok(Self {
            inner: Some(inner),
            temp_path,
            final_path,
            committed: false,
        })
    }

    /// Returns the path of the temporary staging file.
    #[must_use]
    pub fn temp_path(&self) -> &Path {
        &self.temp_path
    }

    /// Returns the target path that will appear only after [`Self::finish`] succeeds.
    #[must_use]
    pub fn final_path(&self) -> &Path {
        &self.final_path
    }

    /// Start streaming the next declared tensor `name`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] on failure.
    pub fn begin_tensor(&mut self, name: &str) -> Result<()> {
        let writer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Tensor("Atomic writer already finished".to_owned()))?;
        writer.begin_tensor(name)
    }

    /// Stream a chunk of bytes for the currently active tensor.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] on failure.
    pub fn write_tensor_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let writer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Tensor("Atomic writer already finished".to_owned()))?;
        writer.write_tensor_chunk(chunk)
    }

    /// Complete the currently active tensor.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] on short write.
    pub fn end_tensor(&mut self) -> Result<()> {
        let writer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Tensor("Atomic writer already finished".to_owned()))?;
        writer.end_tensor()
    }

    /// Write a complete tensor payload (`begin_tensor` + `write_tensor_chunk` + `end_tensor`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] on failure.
    pub fn write_tensor(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let writer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Tensor("Atomic writer already finished".to_owned()))?;
        writer.write_tensor(name, data)
    }

    /// Flush, `fsync` (`sync_all`), and close the staging file WITHOUT renaming it to `final_path` yet.
    /// Used by [`ShardedSafeTensorsWriter`] so all shards are staged and synced before the final commit rename.
    fn finish_staged(&mut self) -> Result<WriterReceipt> {
        let writer = self
            .inner
            .take()
            .ok_or_else(|| Error::Tensor("Atomic writer already finished".to_owned()))?;
        let (buf_writer, mut receipt) = writer.finish_into_inner()?;
        {
            let file = buf_writer
                .into_inner()
                .map_err(|err| Error::Io(err.into_error()))?;
            file.sync_all()?;
        }
        if let Some(fname) = self.final_path.file_name().and_then(|s| s.to_str()) {
            receipt.shard_files.push(fname.to_owned());
        }
        Ok(receipt)
    }

    /// Atomically rename the already-synced staging file to `final_path`.
    fn commit_rename(&mut self) -> Result<()> {
        fs::rename(&self.temp_path, &self.final_path)?;
        self.committed = true;
        Ok(())
    }

    /// Finalize the archive, `fsync` the temporary file, atomically rename it to `final_path`,
    /// and return the [`WriterReceipt`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if declared tensors are incomplete or [`Error::Io`] on sync/rename failure.
    pub fn finish(mut self) -> Result<WriterReceipt> {
        let receipt = self.finish_staged()?;
        self.commit_rename()?;
        Ok(receipt)
    }
}

impl Drop for AtomicFileSafeTensorsWriter {
    fn drop(&mut self) {
        self.inner.take();
        if !self.committed
            && self.temp_path.exists()
            && let Err(err) = fs::remove_file(&self.temp_path)
        {
            tracing::warn!(path = %self.temp_path.display(), error = %err, "Failed to clean up uncommitted temporary safetensors file");
        }
    }
}

#[derive(Debug, Serialize)]
struct SerializedSafetensorsIndex<'a> {
    metadata: &'a BTreeMap<String, serde_json::Value>,
    weight_map: &'a BTreeMap<String, String>,
}

/// Multi-shard streaming safetensors writer bounded by `max_shard_bytes`.
///
/// Emits `model-0000N-of-0000M.safetensors` plus `model.safetensors.index.json`
/// in the exact layout read by [`crate::file::SafeTensors::open_sharded`] and [`crate::source::ShardedSource`].
#[derive(Debug)]
pub struct ShardedSafeTensorsWriter {
    output_dir: PathBuf,
    metadata: BTreeMap<String, String>,
    shard_writers: Vec<AtomicFileSafeTensorsWriter>,
    shard_declarations: Vec<Vec<DeclaredTensor>>,
    shard_filenames: Vec<String>,
    weight_map: BTreeMap<String, String>,
    current_shard_idx: usize,
    current_tensor_in_shard: usize,
    total_declared_tensors: usize,
    total_completed_tensors: usize,
}

impl ShardedSafeTensorsWriter {
    /// Create a sharded safetensors writer in `output_dir` splitting tensors so each shard stays within `max_shard_bytes`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if `declarations` is empty or `max_shard_bytes == 0`, or [`Error::Io`] on file creation error.
    pub fn create(
        output_dir: impl AsRef<Path>,
        max_shard_bytes: u64,
        declarations: Vec<DeclaredTensor>,
        metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        if declarations.is_empty() {
            return Err(Error::Header(
                "ShardedSafeTensorsWriter requires at least one declared tensor".to_owned(),
            ));
        }
        if max_shard_bytes == 0 {
            return Err(Error::Header(
                "max_shard_bytes must be greater than 0".to_owned(),
            ));
        }

        let output_dir = output_dir.as_ref().to_path_buf();
        let total_declared_tensors = declarations.len();

        // Partition declarations into shards respecting max_shard_bytes.
        let mut shard_declarations: Vec<Vec<DeclaredTensor>> = Vec::new();
        let mut current_group: Vec<DeclaredTensor> = Vec::new();
        let mut current_group_bytes: u64 = TENSOR_PAYLOAD_ALIGNMENT;

        for decl in declarations {
            let validated =
                DeclaredTensor::with_byte_len(&decl.name, decl.dtype, decl.shape, decl.byte_len)?;
            let aligned_contribution = align_up_u64(validated.byte_len, TENSOR_PAYLOAD_ALIGNMENT)
                .unwrap_or(validated.byte_len);

            if !current_group.is_empty()
                && current_group_bytes.saturating_add(aligned_contribution) > max_shard_bytes
            {
                shard_declarations.push(current_group);
                current_group = Vec::new();
                current_group_bytes = TENSOR_PAYLOAD_ALIGNMENT;
            }
            current_group_bytes = current_group_bytes.saturating_add(aligned_contribution);
            current_group.push(validated);
        }
        if !current_group.is_empty() {
            shard_declarations.push(current_group);
        }

        let num_shards = shard_declarations.len();
        let mut shard_filenames = Vec::with_capacity(num_shards);
        let mut shard_writers = Vec::with_capacity(num_shards);
        let mut weight_map = BTreeMap::new();

        for (idx, group) in shard_declarations.iter().enumerate() {
            let shard_name = format!("model-{:05}-of-{:05}.safetensors", idx + 1, num_shards);
            for decl in group {
                weight_map.insert(decl.name.clone(), shard_name.clone());
            }
            let shard_path = output_dir.join(&shard_name);
            let writer =
                AtomicFileSafeTensorsWriter::create(&shard_path, group.clone(), metadata.clone())?;
            shard_filenames.push(shard_name);
            shard_writers.push(writer);
        }

        Ok(Self {
            output_dir,
            metadata,
            shard_writers,
            shard_declarations,
            shard_filenames,
            weight_map,
            current_shard_idx: 0,
            current_tensor_in_shard: 0,
            total_declared_tensors,
            total_completed_tensors: 0,
        })
    }

    /// Write a complete tensor payload to the appropriate shard in declaration order.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] on failure.
    pub fn write_tensor(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let Some(shard_writer) = self.shard_writers.get_mut(self.current_shard_idx) else {
            return Err(Error::Tensor(format!(
                "Unexpected tensor '{name}': all {} shards are already full",
                self.shard_writers.len()
            )));
        };

        shard_writer.write_tensor(name, data)?;
        self.current_tensor_in_shard += 1;
        self.total_completed_tensors += 1;

        let shard_len = self
            .shard_declarations
            .get(self.current_shard_idx)
            .map_or(0, Vec::len);
        if self.current_tensor_in_shard >= shard_len {
            self.current_shard_idx += 1;
            self.current_tensor_in_shard = 0;
        }
        Ok(())
    }

    /// Finalize all shard files (`fsync` + atomic rename) and atomically write `model.safetensors.index.json`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if fewer than `total_declared_tensors` were written or [`Error::Io`] on filesystem failure.
    pub fn finish(mut self) -> Result<WriterReceipt> {
        if self.total_completed_tensors != self.total_declared_tensors {
            return Err(Error::Tensor(format!(
                "Incomplete sharded safetensors archive: wrote {} of {} declared tensors",
                self.total_completed_tensors, self.total_declared_tensors
            )));
        }

        let mut total_bytes: u64 = 0;
        let mut combined_hasher = Sha256::new();
        let mut tensor_offsets = BTreeMap::new();
        let mut file_offsets = BTreeMap::new();
        let mut first_payload_base: u64 = 0;

        for (idx, shard_writer) in self.shard_writers.iter_mut().enumerate() {
            let shard_receipt = shard_writer.finish_staged()?;
            if idx == 0 {
                first_payload_base = shard_receipt.payload_base;
            }
            let virtual_base = total_bytes;
            for (t_name, rel_off) in shard_receipt.tensor_offsets {
                tensor_offsets.insert(t_name, rel_off);
            }
            for (t_name, abs_off) in shard_receipt.file_offsets {
                file_offsets.insert(t_name, (virtual_base + abs_off.0, virtual_base + abs_off.1));
            }
            combined_hasher.update(shard_receipt.sha256_hex.as_bytes());
            total_bytes = total_bytes.saturating_add(shard_receipt.total_bytes);
        }

        // Write model.safetensors.index.json via atomic temp + fsync + rename.
        let index_final_path = self.output_dir.join(FILE_SAFETENSORS_INDEX);
        let index_temp_path = make_temp_sibling_path(&index_final_path)?;
        let mut index_meta = BTreeMap::new();
        for (k, v) in &self.metadata {
            index_meta.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        index_meta.insert(
            "total_size".to_owned(),
            serde_json::Value::Number(serde_json::Number::from(total_bytes)),
        );
        let index_payload = SerializedSafetensorsIndex {
            metadata: &index_meta,
            weight_map: &self.weight_map,
        };
        let index_bytes = serde_json::to_vec_pretty(&index_payload).map_err(|err| {
            Error::Header(format!("Failed to serialize safetensors index JSON: {err}"))
        })?;

        {
            let mut index_file = File::create(&index_temp_path)?;
            index_file.write_all(&index_bytes)?;
            index_file.sync_all()?;
        }

        // Commit all shard files and the index file atomically.
        for shard_writer in &mut self.shard_writers {
            shard_writer.commit_rename()?;
        }
        fs::rename(&index_temp_path, &index_final_path)?;

        let sha256_hex = encode_sha256_hex(&combined_hasher.finalize());
        Ok(WriterReceipt {
            total_bytes,
            sha256_hex,
            tensor_offsets,
            file_offsets,
            payload_base: first_payload_base,
            shard_files: self.shard_filenames,
        })
    }
}

#[cfg(test)]
mod tests;
