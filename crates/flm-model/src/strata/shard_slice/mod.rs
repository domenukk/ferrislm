//! Native layer-scoped `StrataPack` shard slicing and local sliced-shard opening.
//!
//! Produces self-contained, phone-sized `StrataPack` shard directories containing only the
//! assigned `[start_layer..end_layer)` slice of `model-skeleton.gguf`, `experts.bin`,
//! `latent_dense_q{4,8}.bin`, and `native_experts.txt` (plus optional head/tail I/O tensors and
//! `ple-fp8.gguf`) so phones open sliced shards directly into `ResidentFast` local RAM.

#[cfg(not(target_arch = "wasm32"))]
mod open_local;
#[cfg(not(target_arch = "wasm32"))]
mod slicer;

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::{
    io::{Read, Seek, SeekFrom, Write},
    ops::Range,
    path::PathBuf,
};
#[cfg(not(target_arch = "wasm32"))]
use std::{path::Path, sync::Arc};

#[cfg(not(target_arch = "wasm32"))]
use flm_common::memory_budget::StrataPackSizing;
use flm_common::{Error, Result};
use flm_safetensors::ByteSource;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use open_local::{
    OpenedLocalPackMeta, file_len_opt, open_local_strata_pack_meta, open_ple_and_tokenizer,
};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
pub use slicer::{slice_local_strata_pack, slice_remote_strata_pack_from_sources};

#[cfg(not(target_arch = "wasm32"))]
use super::config::StrataGeometry;
use super::{
    config::{StrataExpertFormat, StrataExpertsManifest, StrataLayerExpertSpec},
    gguf_header::{
        ByteSourceReader, GGUF_V3_MAGIC, GGUF_V3_PREFIX_BYTES, GGUF_V3_VERSION, StrataGgufHeader,
        TensorHeaderEntry, parse_gguf_v3_raw_layout,
    },
};

/// Canonical manifest filename placed in every layer-sliced `StrataPack` shard directory.
pub const FILE_STRATA_SHARD_MANIFEST: &str = "strata_shard.json";
/// Supported schema version of [`StrataShardManifest`] (`1`).
pub const STRATA_SHARD_MANIFEST_VERSION: u32 = 1;
/// Streaming copy buffer capacity (`4 MiB`) avoiding full-file RAM materialization.
pub(super) const STREAM_COPY_BUF_BYTES: usize = 4 * 1024 * 1024;
/// Maximum zero-padding stack buffer size (`4 KiB`) for GGUF section alignment.
const ZERO_PAD_CHUNK_BYTES: usize = 4_096;

const GGUF_BLK_PREFIX: &str = "blk.";
const KV_TOKENS: &str = "tokenizer.ggml.tokens";
const KV_VOCAB_SIZE: &str = "qwen4exp.vocab_size";
pub(super) const FILE_DU_Q4: &str = "latent_dense_q4.bin";
pub(super) const FILE_DU_Q8: &str = "latent_dense_q8.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_SKELETON_GGUF: &str = "model-skeleton.gguf";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_NATIVE_EXPERTS: &str = "native_experts.txt";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_EXPERTS_BIN: &str = "experts.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_LABELS_BIN: &str = "labels.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_PLE_GGUF: &str = "ple-fp8.gguf";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_MODEL_JSON: &str = "model.json";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_INDEX_TXT: &str = "index.txt";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_DENSE_BIN: &str = "dense.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const DIR_SCALES: &str = "scales";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const DIR_TOKENIZER: &str = "tokenizer";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const DIR_MTP: &str = "mtp";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_MTP_DENSE_TXT: &str = "dense.txt";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_MTP_DENSE_BIN: &str = "dense.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_MTP_EXPERTS_BIN: &str = "experts.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_MTP_DRAFT_VOCAB_BIN: &str = "draft_vocab.bin";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_TOKENIZER_JSON: &str = "tokenizer.json";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_VOCAB_JSON: &str = "vocab.json";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const FILE_STRATA_SHARD_MANIFEST_TMP: &str = "strata_shard.json.tmp";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const SCALE_FILE_PREFIX: &str = "l";
#[cfg(not(target_arch = "wasm32"))]
pub(super) const SCALE_FILE_SUFFIX: &str = ".f32";

/// Strongly-typed `strata_shard.json` manifest describing a layer-scoped `StrataPack` shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataShardManifest {
    /// Manifest format version (must equal [`STRATA_SHARD_MANIFEST_VERSION`]).
    pub format_version: u32,
    /// Total transformer layer count of the unsliced parent model (e.g. `48`).
    pub total_layers: usize,
    /// Inclusive first global transformer layer index retained by this shard.
    pub start_layer: usize,
    /// Exclusive end global transformer layer index (`start_layer == end_layer` for coordinator).
    pub end_layer: usize,
    /// Whether head/tail I/O tensors (`token_embd.weight`, `output.weight`, `output_hc_*`) are retained.
    pub include_head_io: bool,
    /// Whether `ple-fp8.gguf` is present on disk for this shard.
    pub include_ple: bool,
    /// Filename of the sliced latent dense archive (`"latent_dense_q4.bin"` or `"latent_dense_q8.bin"`).
    pub du_file: String,
    /// Number of routing groups `G` per layer (needed to validate `0`-layer coordinator shards).
    pub du_num_groups: usize,
    /// Exact byte length of the sliced `experts.bin` archive (`0` for `0`-layer coordinator).
    pub experts_bytes: u64,
    /// Exact byte length of the sliced `du_file` archive (`0` for `0`-layer coordinator).
    pub du_bytes: u64,
}

impl StrataShardManifest {
    /// Return the shard's global layer range `self.start_layer..self.end_layer`.
    #[inline]
    #[must_use]
    pub const fn layer_range(&self) -> Range<usize> {
        self.start_layer..self.end_layer
    }

    /// Strictly validate every invariant of this manifest.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on unsupported version, inverted/out-of-bounds range, empty
    /// non-head shard, invalid `du_file` name, zero `du_num_groups`, or non-zero payload on a
    /// `0`-layer coordinator shard.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != STRATA_SHARD_MANIFEST_VERSION {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: unsupported format_version {} (expected {STRATA_SHARD_MANIFEST_VERSION})",
                self.format_version
            )));
        }
        if self.total_layers == 0 {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: total_layers must be > 0"
            )));
        }
        if self.start_layer > self.end_layer || self.end_layer > self.total_layers {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: invalid layer range {}..{} for total_layers={}",
                self.start_layer, self.end_layer, self.total_layers
            )));
        }
        if self.start_layer == self.end_layer && !self.include_head_io {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: empty layer range {}..{} requires include_head_io=true",
                self.start_layer, self.end_layer
            )));
        }
        if self.du_file != FILE_DU_Q4 && self.du_file != FILE_DU_Q8 {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: unsupported du_file '{}' (expected '{FILE_DU_Q4}' or '{FILE_DU_Q8}')",
                self.du_file
            )));
        }
        if self.du_num_groups == 0 {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: du_num_groups must be > 0"
            )));
        }
        if self.start_layer == self.end_layer && (self.experts_bytes != 0 || self.du_bytes != 0) {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST}: 0-layer coordinator shard must have experts_bytes=0 and du_bytes=0 (got {}, {})",
                self.experts_bytes, self.du_bytes
            )));
        }
        Ok(())
    }

    /// Read and validate `strata_shard.json` from `dir` when present (`Ok(None)` for unsliced packs).
    ///
    /// # Errors
    /// Fails loudly with [`Error::Config`] or [`Error::Io`] on unreadable files, corrupt JSON,
    /// unsupported `format_version`, or invalid layer bounds.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_optional(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join(FILE_STRATA_SHARD_MANIFEST);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read(&path).map_err(|e| {
            Error::Config(format!(
                "cannot read {FILE_STRATA_SHARD_MANIFEST} at {}: {e}",
                path.display()
            ))
        })?;
        let manifest: Self = serde_json::from_slice(&raw).map_err(|e| {
            Error::Config(format!(
                "corrupt {FILE_STRATA_SHARD_MANIFEST} at {}: {e}",
                path.display()
            ))
        })?;
        manifest.validate()?;
        Ok(Some(manifest))
    }
}

/// Options governing layer-scoped slicing of a `StrataPack` into a shard directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataShardSliceOptions {
    /// Contiguous `[start..end)` global transformer layer range to retain (`0..0` for coordinator).
    pub layer_range: Range<usize>,
    /// Retain non-`blk.` head/tail I/O tensors (`token_embd.weight`, `output.weight`, `output_hc_*`).
    pub include_head_io: bool,
    /// Retain `ple-fp8.gguf` in the output directory (required on head/coordinator, omitted on workers).
    pub include_ple: bool,
    /// Prefer `latent_dense_q4.bin` over `latent_dense_q8.bin` when both exist.
    pub prefer_q4_du: bool,
    /// Attempt `std::fs::hard_link` for `ple-fp8.gguf` on local disk before falling back to streaming copy.
    pub hardlink_ple: bool,
}

impl StrataShardSliceOptions {
    /// Construct shard-slicing options with phone-friendly defaults (`prefer_q4_du = true`, `hardlink_ple = true`).
    #[must_use]
    pub const fn for_role(
        layer_range: Range<usize>,
        include_head_io: bool,
        include_ple: bool,
    ) -> Self {
        Self {
            layer_range,
            include_head_io,
            include_ple,
            prefer_q4_du: true,
            hardlink_ple: true,
        }
    }
}

/// Receipt reporting exact output paths, layer scope, and byte sizes of a sliced `StrataPack` shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataShardSliceReceipt {
    /// Destination directory containing the sliced shard.
    pub output_dir: PathBuf,
    /// Retained global `[start..end)` layer range.
    pub layer_range: Range<usize>,
    /// Whether head/tail I/O tensors were retained.
    pub include_head_io: bool,
    /// Whether `ple-fp8.gguf` was retained.
    pub include_ple: bool,
    /// Byte length of the sliced `model-skeleton.gguf`.
    pub skeleton_bytes: u64,
    /// Byte length of the sliced `experts.bin`.
    pub experts_bytes: u64,
    /// Byte length of the sliced `latent_dense_q{4,8}.bin`.
    pub du_bytes: u64,
    /// Byte length of `ple-fp8.gguf` (`0` when omitted).
    pub ple_bytes: u64,
    /// Total byte footprint written into `output_dir`.
    pub total_bytes: u64,
    /// Number of tensors retained inside `model-skeleton.gguf`.
    pub kept_tensors: usize,
}

/// Result summary returned by [`slice_gguf_v3_stream`] and [`slice_gguf_v3_from_byte_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufSliceSummary {
    /// Total bytes written to the destination GGUF v3 stream.
    pub bytes_written: u64,
    /// Number of tensors retained in the destination GGUF v3 file.
    pub kept_tensors: usize,
}

/// Remote or in-memory [`ByteSource`] handles and metadata buffers for slicing a `StrataPack`
/// without downloading full weight archives.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct StrataRemoteSliceSources {
    /// 64-bit random-access source for `model-skeleton.gguf`.
    pub skeleton_gguf: Arc<dyn ByteSource>,
    /// 64-bit random-access source for `experts.bin`.
    pub experts_bin: Arc<dyn ByteSource>,
    /// Selected 64-bit random-access source for `latent_dense_q{4,8}.bin`.
    pub latent_dense: Arc<dyn ByteSource>,
    /// `true` when `latent_dense` is `latent_dense_q4.bin`, `false` for `latent_dense_q8.bin`.
    pub latent_dense_is_q4: bool,
    /// Optional 64-bit random-access source for `ple-fp8.gguf`.
    pub ple_gguf: Option<Arc<dyn ByteSource>>,
    /// Optional raw `model.json` bytes.
    pub model_json: Option<Vec<u8>>,
    /// Raw `native_experts.txt` bytes.
    pub native_experts_txt: Vec<u8>,
    /// Raw `labels.bin` bytes.
    pub labels_bin: Vec<u8>,
    /// Per-layer `Q3_K` shared column scales (`scales/l{layer}.f32` bytes).
    pub scales_f32: BTreeMap<usize, Vec<u8>>,
    /// Tokenizer files (`tokenizer/tokenizer.json`, `tokenizer/vocab.json`, ..., or `tokenizer.json`).
    pub tokenizer_files: BTreeMap<String, Vec<u8>>,
}

/// Parse the zero-based layer index `<l>` from a `"blk.<l>.<rest>"` GGUF tensor name.
#[must_use]
pub fn parse_blk_layer_index(tensor_name: &str) -> Option<usize> {
    let rest = tensor_name.strip_prefix(GGUF_BLK_PREFIX)?;
    let dot = rest.find('.')?;
    let digits = rest.get(..dot)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match digits.parse::<usize>() {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::debug!(tensor_name, error = %err, "non-usize blk layer index");
            None
        }
    }
}

fn should_keep_gguf_tensor(
    tensor_name: &str,
    layer_range: &Range<usize>,
    include_head_io: bool,
) -> bool {
    match parse_blk_layer_index(tensor_name) {
        Some(layer_idx) => layer_range.contains(&layer_idx),
        None => include_head_io,
    }
}

const fn aligned_padding(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 { 0 } else { alignment - rem }
}

fn write_zero_bytes<W: Write>(dst: &mut W, mut count: u64) -> Result<()> {
    const ZEROS: [u8; ZERO_PAD_CHUNK_BYTES] = [0u8; ZERO_PAD_CHUNK_BYTES];
    while count > 0 {
        let take_u64 = count.min(ZERO_PAD_CHUNK_BYTES as u64);
        let take = usize::try_from(take_u64)
            .map_err(|_e| Error::InvalidShape("zero padding length overflows usize".to_owned()))?;
        let slice = ZEROS
            .get(..take)
            .ok_or_else(|| Error::InvalidShape("zero padding slice out of bounds".to_owned()))?;
        dst.write_all(slice).map_err(Error::Io)?;
        count -= take_u64;
    }
    Ok(())
}

pub(super) fn copy_exact_stream<R: Read, W: Write>(
    src: &mut R,
    dst: &mut W,
    mut remaining: u64,
    buf: &mut [u8],
    ctx: &str,
) -> Result<()> {
    let cap = buf.len() as u64;
    while remaining > 0 {
        let chunk_u64 = remaining.min(cap);
        let chunk_len = usize::try_from(chunk_u64)
            .map_err(|_e| Error::InvalidShape(format!("{ctx}: chunk length overflows usize")))?;
        let slice = buf
            .get_mut(..chunk_len)
            .ok_or_else(|| Error::InvalidShape(format!("{ctx}: copy buffer out of bounds")))?;
        src.read_exact(slice)
            .map_err(|e| Error::Config(format!("{ctx}: truncated source stream: {e}")))?;
        dst.write_all(slice).map_err(Error::Io)?;
        remaining -= chunk_u64;
    }
    Ok(())
}

fn write_gguf_tensor_descriptor<W: Write>(
    dst: &mut W,
    entry: &TensorHeaderEntry,
    new_rel_offset: u64,
) -> Result<u64> {
    let name_bytes = entry.name.as_bytes();
    let n_dims_u32 = u32::try_from(entry.dims.len()).map_err(|_e| {
        Error::InvalidShape(format!("tensor '{}' dims len overflows u32", entry.name))
    })?;
    dst.write_all(&(name_bytes.len() as u64).to_le_bytes())
        .map_err(Error::Io)?;
    dst.write_all(name_bytes).map_err(Error::Io)?;
    dst.write_all(&n_dims_u32.to_le_bytes())
        .map_err(Error::Io)?;
    for &dim in &entry.dims {
        dst.write_all(&dim.to_le_bytes()).map_err(Error::Io)?;
    }
    dst.write_all(&entry.ggml_type.to_le_bytes())
        .map_err(Error::Io)?;
    dst.write_all(&new_rel_offset.to_le_bytes())
        .map_err(Error::Io)?;
    let desc_bytes = 8u64
        .saturating_add(name_bytes.len() as u64)
        .saturating_add(4)
        .saturating_add((entry.dims.len() as u64).saturating_mul(8))
        .saturating_add(4)
        .saturating_add(8);
    Ok(desc_bytes)
}

/// Stream-slice a GGUF v3 file retaining all metadata KV bytes verbatim and only tensors matching
/// `layer_range` (for `"blk.<l>.*"`) and `include_head_io` (for non-`"blk."` tensors).
///
/// Uses a bounded `4 MiB` copy buffer and never materializes multi-GB tensor payloads in memory.
///
/// # Errors
/// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::Io`] on malformed GGUF input,
/// empty selection, or I/O failure.
pub fn slice_gguf_v3_stream<R: Read + Seek, W: Write>(
    src: &mut R,
    src_len: u64,
    dst: &mut W,
    layer_range: Range<usize>,
    include_head_io: bool,
    ctx: &str,
) -> Result<GgufSliceSummary> {
    if layer_range.start > layer_range.end {
        return Err(Error::Config(format!(
            "{ctx}: invalid GGUF slice layer_range {layer_range:?}"
        )));
    }
    let raw_layout = parse_gguf_v3_raw_layout(&mut *src, src_len, ctx)?;
    if raw_layout.kv_end_offset < GGUF_V3_PREFIX_BYTES {
        return Err(Error::Config(format!(
            "{ctx}: invalid kv_end_offset {} < {GGUF_V3_PREFIX_BYTES}",
            raw_layout.kv_end_offset
        )));
    }
    let alignment = raw_layout.alignment;
    let kept: Vec<&TensorHeaderEntry> = raw_layout
        .tensors
        .iter()
        .filter(|entry| should_keep_gguf_tensor(&entry.name, &layer_range, include_head_io))
        .collect();
    if kept.is_empty() {
        return Err(Error::Config(format!(
            "{ctx}: GGUF slice for layers {layer_range:?} (include_head_io={include_head_io}) selected zero tensors"
        )));
    }

    let mut new_offsets = Vec::with_capacity(kept.len());
    let mut next_rel = 0u64;
    for entry in &kept {
        new_offsets.push(next_rel);
        let after = next_rel
            .checked_add(entry.byte_len)
            .ok_or_else(|| Error::InvalidShape(format!("{ctx}: GGUF rel_offset overflow")))?;
        let pad = aligned_padding(after, alignment);
        next_rel = after
            .checked_add(pad)
            .ok_or_else(|| Error::InvalidShape(format!("{ctx}: GGUF aligned offset overflow")))?;
    }

    dst.write_all(GGUF_V3_MAGIC).map_err(Error::Io)?;
    dst.write_all(&GGUF_V3_VERSION.to_le_bytes())
        .map_err(Error::Io)?;
    dst.write_all(&(kept.len() as u64).to_le_bytes())
        .map_err(Error::Io)?;
    dst.write_all(&raw_layout.kv_count.to_le_bytes())
        .map_err(Error::Io)?;

    let kv_bytes_len = raw_layout.kv_end_offset - GGUF_V3_PREFIX_BYTES;
    src.seek(SeekFrom::Start(GGUF_V3_PREFIX_BYTES))
        .map_err(|e| Error::Config(format!("{ctx}: seek to KV section failed: {e}")))?;
    let mut copy_buf = vec![0u8; STREAM_COPY_BUF_BYTES];
    copy_exact_stream(src, dst, kv_bytes_len, &mut copy_buf, ctx)?;

    let mut header_written = raw_layout.kv_end_offset;
    for (&entry, &new_rel) in kept.iter().zip(new_offsets.iter()) {
        let desc_len = write_gguf_tensor_descriptor(dst, entry, new_rel)?;
        header_written = header_written.saturating_add(desc_len);
    }

    let header_pad = aligned_padding(header_written, alignment);
    write_zero_bytes(dst, header_pad)?;
    let mut total_written = header_written.saturating_add(header_pad);

    for entry in &kept {
        src.seek(SeekFrom::Start(entry.abs_data_offset))
            .map_err(|e| {
                Error::Config(format!(
                    "{ctx}: seek to tensor '{}' offset {} failed: {e}",
                    entry.name, entry.abs_data_offset
                ))
            })?;
        copy_exact_stream(src, dst, entry.byte_len, &mut copy_buf, ctx)?;
        let pad = aligned_padding(entry.byte_len, alignment);
        write_zero_bytes(dst, pad)?;
        total_written = total_written
            .saturating_add(entry.byte_len)
            .saturating_add(pad);
    }
    dst.flush().map_err(Error::Io)?;

    Ok(GgufSliceSummary {
        bytes_written: total_written,
        kept_tensors: kept.len(),
    })
}

/// Stream-slice a GGUF v3 file directly from any 64-bit [`ByteSource`] (including HTTP `Range`).
///
/// # Errors
/// Propagates any validation or read/write error from [`slice_gguf_v3_stream`].
pub fn slice_gguf_v3_from_byte_source<W: Write>(
    source: &dyn ByteSource,
    dst: &mut W,
    layer_range: Range<usize>,
    include_head_io: bool,
    ctx: &str,
) -> Result<GgufSliceSummary> {
    let mut reader = ByteSourceReader::new(source);
    slice_gguf_v3_stream(
        &mut reader,
        source.len_u64(),
        dst,
        layer_range,
        include_head_io,
        ctx,
    )
}

/// Resolve vocabulary size from a full or worker-sliced `model-skeleton.gguf` header.
pub(super) fn resolve_shard_vocab_from_header(
    hdr: &StrataGgufHeader,
    n_embd: usize,
    include_head_io: bool,
    fallback_vocab: Option<usize>,
) -> Result<usize> {
    let n_vocab = if let Some(emb_tensor) = hdr.tensors.get("token_embd.weight") {
        let &[emb_ne0, emb_ne1] = emb_tensor.dims.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "token_embd.weight dims {:?} must be 2-D",
                emb_tensor.dims
            )));
        };
        if emb_ne0 != n_embd as u64 {
            return Err(Error::InvalidShape(format!(
                "token_embd.weight dims {:?} incompatible with n_embd={n_embd}",
                emb_tensor.dims
            )));
        }
        usize::try_from(emb_ne1)
            .map_err(|_e| Error::InvalidShape("vocab size overflows usize".to_owned()))?
    } else if include_head_io {
        return Err(Error::Config(
            "model-skeleton.gguf missing token_embd.weight".to_owned(),
        ));
    } else if let Some(tok_len) = hdr
        .metadata
        .get(KV_TOKENS)
        .and_then(super::gguf_header::StrataGgufValue::array_len)
        .filter(|&n| n > 0)
    {
        tok_len
    } else if let Some(raw_vocab) = hdr
        .metadata
        .get(KV_VOCAB_SIZE)
        .and_then(super::gguf_header::StrataGgufValue::as_u64)
    {
        let parsed = usize::try_from(raw_vocab).map_err(|_e| {
            Error::InvalidShape(format!("{KV_VOCAB_SIZE}={raw_vocab} overflows usize"))
        })?;
        if parsed == 0 {
            return Err(Error::InvalidShape(format!("{KV_VOCAB_SIZE} must be > 0")));
        }
        parsed
    } else if let Some(hint) = fallback_vocab.filter(|&n| n > 0) {
        hint
    } else {
        return Err(Error::Config(
            "sliced worker model-skeleton.gguf cannot determine vocab size (missing token_embd.weight, tokenizer.ggml.tokens, and tokenizer vocab_size)".to_owned(),
        ));
    };
    if let Some(tok_arr) = hdr.metadata.get(KV_TOKENS)
        && let Some(tok_len) = tok_arr.array_len()
        && tok_len != n_vocab
    {
        return Err(Error::Config(format!(
            "{KV_TOKENS} len {tok_len} != token_embd.weight vocab {n_vocab}"
        )));
    }
    Ok(n_vocab)
}

/// Finalize per-layer expert specs into a full-indexed [`StrataExpertsManifest`] for `active_range`.
pub(super) fn finalize_native_experts_layers(
    layer_specs: Vec<Option<StrataLayerExpertSpec>>,
    active_range: &Range<usize>,
    meta: (u32, usize, usize, usize, bool),
) -> Result<StrataExpertsManifest> {
    let (ver, n_expert, latent_dim, expert_ff, header_mentions_nvfp4) = meta;
    let fallback_fmt = if header_mentions_nvfp4 {
        StrataExpertFormat::Nvfp4
    } else {
        StrataExpertFormat::Q3kIq4Nl
    };
    let mut layers = Vec::with_capacity(layer_specs.len());
    let mut cursor = 0u64;
    let mut max_blob_bytes = 0usize;
    let mut uniform_format: Option<StrataExpertFormat> = None;

    for (l, slot) in layer_specs.into_iter().enumerate() {
        if !active_range.contains(&l) {
            layers.push(StrataLayerExpertSpec {
                layer: l,
                format: uniform_format.unwrap_or(fallback_fmt),
                latent_dim,
                expert_ff,
                layer_offset: 0,
                blob_bytes: 0,
                gu_row_bytes: 0,
                down_row_bytes: 0,
                up_offset: 0,
                down_offset: 0,
                tail_offset: None,
            });
            continue;
        }
        let spec = slot.ok_or_else(|| {
            Error::Config(format!("native_experts.txt missing entry for layer {l}"))
        })?;
        if spec.layer_offset != cursor {
            return Err(Error::Config(format!(
                "native_experts.txt layer {l} offset {} != contiguous offset {cursor}",
                spec.layer_offset
            )));
        }
        if let Some(prev) = uniform_format
            && prev != spec.format
        {
            return Err(Error::Config(format!(
                "native_experts.txt mixes expert formats ({prev:?} vs {:?}) at layer {l}",
                spec.format
            )));
        }
        uniform_format = Some(spec.format);
        max_blob_bytes = max_blob_bytes.max(spec.blob_bytes);
        let layer_bytes = (spec.blob_bytes as u64)
            .checked_mul(n_expert as u64)
            .ok_or_else(|| Error::InvalidShape("experts.bin layer size overflow".to_owned()))?;
        cursor = cursor
            .checked_add(layer_bytes)
            .ok_or_else(|| Error::InvalidShape("experts.bin total size overflow".to_owned()))?;
        layers.push(spec);
    }

    let format = match uniform_format {
        Some(fmt) => fmt,
        None if active_range.is_empty() => fallback_fmt,
        None => {
            return Err(Error::Config(
                "native_experts.txt defines zero layers".to_owned(),
            ));
        }
    };
    for spec in &mut layers {
        if spec.blob_bytes == 0 {
            spec.format = format;
        }
    }
    Ok(StrataExpertsManifest {
        version: ver,
        format,
        latent_dim,
        expert_ff,
        n_expert,
        total_bytes: cursor,
        max_blob_bytes,
        layers,
    })
}

/// Build [`StrataPackSizing`] counting only active layers inside `active_range` for `StrataFitPlan`.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn build_pack_sizing_for_shard(
    geom: &StrataGeometry,
    experts: &StrataExpertsManifest,
    active_range: &Range<usize>,
    num_groups: usize,
    bytes: super::config::StrataPackByteTotals,
) -> StrataPackSizing {
    let active_layers = active_range.end.saturating_sub(active_range.start);
    let mut active_gdn = 0usize;
    let mut active_qsa = 0usize;
    for l in active_range.clone() {
        if geom.is_qsa_layer(l) {
            active_qsa += 1;
        } else {
            active_gdn += 1;
        }
    }
    StrataPackSizing {
        skeleton_bytes: bytes.skeleton_bytes,
        max_layer_skeleton_bytes: bytes.max_layer_skeleton_bytes,
        lm_head_bytes: bytes.lm_head_bytes,
        latent_dense_q8_bytes: bytes.latent_dense_q8_bytes,
        latent_dense_q4_bytes: bytes.latent_dense_q4_bytes,
        experts_bytes: experts.total_bytes,
        max_expert_blob_bytes: experts.max_blob_bytes as u64,
        ple_table_bytes: bytes.ple_table_bytes,
        num_layers: active_layers.max(1),
        num_gdn_layers: active_gdn,
        num_qsa_layers: active_qsa,
        hidden_dim: geom.n_embd,
        latent_dim: experts.latent_dim,
        num_groups,
        top_k: geom.n_expert_used,
        hc_count: geom.hc_count,
        ssm_state_size: geom.ssm_state_size,
        ssm_v_heads: geom.ssm_v_heads,
        ssm_conv_channels: geom.ssm_conv_channels,
        ssm_d_conv: geom.ssm_d_conv,
        qsa_kv_heads: geom.n_head_kv,
        qsa_head_dim: geom.head_dim,
        idx_key_dim: geom.idx_key_dim,
        idx_block: geom.idx_block,
        ple_hist_rows: geom.ple.hist_rows,
    }
}
