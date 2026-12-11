//! Partial-disk split-GGUF shard opening and streaming header tensor-name inspection.
//!
//! Enables distributed layer-range workers and thin coordinators to open split GGUF archives
//! (`<prefix>-00001-of-0000N.gguf` .. `<prefix>-0000N-of-0000N.gguf`) when non-owned sibling
//! shards are absent from disk, and to enumerate shard tensor names from small HTTP `Range`
//! byte prefixes without downloading multi-gigabyte tensor payloads.

use std::collections::BTreeSet;
#[cfg(target_arch = "wasm32")]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::BTreeMap,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{Error, Result};

#[cfg(not(target_arch = "wasm32"))]
use super::ParsedSingleShard;
use super::{
    GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufMetadataValueType, GgufTensorType,
    GgufWireHeader, MAX_GGUF_ARRAY_NESTING_DEPTH,
};
use crate::advise::Advice;
#[cfg(not(target_arch = "wasm32"))]
use crate::source::{ByteSource, MmapSource};

const GGUF_FILE_SUFFIX: &str = ".gguf";
#[cfg(not(target_arch = "wasm32"))]
const GGUF_LOWER_EXT: &str = "gguf";
const SPLIT_DIGITS_LEN: usize = 5;
const SPLIT_OF_INFIX: &str = "-of-";
const SPLIT_SUFFIX_LEN: usize = 1 + SPLIT_DIGITS_LEN + SPLIT_OF_INFIX.len() + SPLIT_DIGITS_LEN;
const DECIMAL_RADIX: usize = 10;
const GGUF_VERSION_END_OFFSET: usize = 8;

/// Upper bound on tensor descriptor count accepted during streaming prefix parsing.
const MAX_PREFIX_TENSOR_COUNT: u64 = 4_194_304;
/// Upper bound on metadata KV entry count accepted during streaming prefix parsing.
const MAX_PREFIX_KV_COUNT: u64 = 1_048_576;
/// Upper bound on a single UTF-8 string byte length accepted during streaming prefix parsing (`64 MiB`).
const MAX_PREFIX_STRING_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on metadata array element count accepted during streaming prefix parsing (`16M`).
const MAX_PREFIX_ARRAY_COUNT: u64 = 16_777_216;
/// Upper bound on tensor rank (`n_dims`) accepted during streaming prefix parsing.
const MAX_PREFIX_TENSOR_DIMS: u32 = 16;
/// Initial `Vec` preallocation cap before the full tensor table has been verified in-bounds.
const INITIAL_TENSOR_VEC_CAP: usize = 1024;

#[cfg(not(target_arch = "wasm32"))]
const CURRENT_DIR_FALLBACK: &str = ".";
#[cfg(not(target_arch = "wasm32"))]
const META_SPLIT_COUNT: &str = "split.count";
#[cfg(not(target_arch = "wasm32"))]
const META_SPLIT_NO: &str = "split.no";

fn parse_5_ascii_digits(digits: &str) -> Option<usize> {
    if digits.len() != SPLIT_DIGITS_LEN {
        return None;
    }
    let mut acc = 0usize;
    for byte in digits.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }
        acc = acc * DECIMAL_RADIX + usize::from(byte - b'0');
    }
    Some(acc)
}

/// Parse `<prefix>-<DDDDD>-of-<DDDDD>` from a GGUF file stem into `(prefix, one_based_index, shard_count)`.
pub(super) fn parse_split_gguf_stem(stem: &str) -> Option<(&str, usize, usize)> {
    if stem.len() <= SPLIT_SUFFIX_LEN {
        return None;
    }
    let split_pos = stem.len() - SPLIT_SUFFIX_LEN;
    if !stem.is_char_boundary(split_pos) {
        return None;
    }
    let prefix = stem.get(..split_pos)?;
    let suffix = stem.get(split_pos..)?;
    let basename_prefix = match prefix.rsplit_once(['/', '\\']) {
        Some((_, base)) => base,
        None => prefix,
    };
    if basename_prefix.is_empty()
        || !suffix.starts_with('-')
        || suffix.get(1 + SPLIT_DIGITS_LEN..1 + SPLIT_DIGITS_LEN + SPLIT_OF_INFIX.len())
            != Some(SPLIT_OF_INFIX)
    {
        return None;
    }
    let index_one_based = parse_5_ascii_digits(suffix.get(1..=SPLIT_DIGITS_LEN)?)?;
    let count_start = 1 + SPLIT_DIGITS_LEN + SPLIT_OF_INFIX.len();
    let shard_count = parse_5_ascii_digits(suffix.get(count_start..SPLIT_SUFFIX_LEN)?)?;
    if shard_count == 0 || index_one_based == 0 || index_one_based > shard_count {
        return None;
    }
    Some((prefix, index_one_based, shard_count))
}

/// Parse a split-GGUF path or filename (`<prefix>-<DDDDD>-of-<DDDDD>.gguf`, case-insensitive
/// `.gguf` extension) into `(prefix, one_based_shard_index, total_shard_count)`.
///
/// Returns `None` for single non-split `.gguf` files, non-GGUF extensions, or invalid indices.
#[must_use]
pub fn parse_split_gguf_filename(path: &str) -> Option<(&str, usize, usize)> {
    if path.len() <= GGUF_FILE_SUFFIX.len() + SPLIT_SUFFIX_LEN {
        return None;
    }
    let ext_pos = path.len() - GGUF_FILE_SUFFIX.len();
    if !path.is_char_boundary(ext_pos) {
        return None;
    }
    let ext = path.get(ext_pos..)?;
    if !ext.eq_ignore_ascii_case(GGUF_FILE_SUFFIX) {
        return None;
    }
    let stem = path.get(..ext_pos)?;
    parse_split_gguf_stem(stem)
}

enum PrefixStep<T> {
    Ready(T),
    NeedMore,
}

struct PrefixCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

const fn fixed_scalar_wire_bytes(vtype: GgufMetadataValueType) -> Option<usize> {
    match vtype {
        GgufMetadataValueType::Uint8
        | GgufMetadataValueType::Int8
        | GgufMetadataValueType::Bool => Some(1),
        GgufMetadataValueType::Uint16 | GgufMetadataValueType::Int16 => Some(2),
        GgufMetadataValueType::Uint32
        | GgufMetadataValueType::Int32
        | GgufMetadataValueType::Float32 => Some(4),
        GgufMetadataValueType::Uint64
        | GgufMetadataValueType::Int64
        | GgufMetadataValueType::Float64 => Some(8),
        GgufMetadataValueType::String | GgufMetadataValueType::Array => None,
    }
}

impl<'a> PrefixCursor<'a> {
    fn read_exact(&mut self, len: usize) -> Result<PrefixStep<&'a [u8]>> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::Tensor("GGUF prefix cursor overflow".to_owned()))?;
        let Some(slice) = self.bytes.get(self.pos..end) else {
            return Ok(PrefixStep::NeedMore);
        };
        self.pos = end;
        Ok(PrefixStep::Ready(slice))
    }

    fn read_u32(&mut self) -> Result<PrefixStep<u32>> {
        let PrefixStep::Ready(raw) = self.read_exact(size_of::<u32>())? else {
            return Ok(PrefixStep::NeedMore);
        };
        let mut arr = [0u8; size_of::<u32>()];
        arr.copy_from_slice(raw);
        Ok(PrefixStep::Ready(u32::from_le_bytes(arr)))
    }

    fn read_u64(&mut self) -> Result<PrefixStep<u64>> {
        let PrefixStep::Ready(raw) = self.read_exact(size_of::<u64>())? else {
            return Ok(PrefixStep::NeedMore);
        };
        let mut arr = [0u8; size_of::<u64>()];
        arr.copy_from_slice(raw);
        Ok(PrefixStep::Ready(u64::from_le_bytes(arr)))
    }

    fn read_utf8_slice(&mut self) -> Result<PrefixStep<&'a str>> {
        let PrefixStep::Ready(raw_len) = self.read_u64()? else {
            return Ok(PrefixStep::NeedMore);
        };
        if raw_len > MAX_PREFIX_STRING_BYTES {
            return Err(Error::Tensor(format!(
                "GGUF string length {raw_len} exceeds {MAX_PREFIX_STRING_BYTES} byte limit"
            )));
        }
        let len = usize::try_from(raw_len)
            .map_err(|err| Error::Tensor(format!("GGUF string length overflow: {err}")))?;
        let PrefixStep::Ready(str_bytes) = self.read_exact(len)? else {
            return Ok(PrefixStep::NeedMore);
        };
        let valid = std::str::from_utf8(str_bytes)
            .map_err(|err| Error::Tensor(format!("invalid UTF-8 in GGUF string: {err}")))?;
        Ok(PrefixStep::Ready(valid))
    }

    fn skip_metadata_value(
        &mut self,
        vtype: GgufMetadataValueType,
        depth: usize,
    ) -> Result<PrefixStep<()>> {
        if let Some(width) = fixed_scalar_wire_bytes(vtype) {
            return match self.read_exact(width)? {
                PrefixStep::Ready(_) => Ok(PrefixStep::Ready(())),
                PrefixStep::NeedMore => Ok(PrefixStep::NeedMore),
            };
        }
        match vtype {
            GgufMetadataValueType::String => match self.read_utf8_slice()? {
                PrefixStep::Ready(_) => Ok(PrefixStep::Ready(())),
                PrefixStep::NeedMore => Ok(PrefixStep::NeedMore),
            },
            GgufMetadataValueType::Array => self.skip_metadata_array(depth),
            _ => Ok(PrefixStep::Ready(())),
        }
    }

    fn skip_metadata_array(&mut self, depth: usize) -> Result<PrefixStep<()>> {
        if depth >= MAX_GGUF_ARRAY_NESTING_DEPTH {
            return Err(Error::Tensor(format!(
                "GGUF nested array depth exceeds maximum {MAX_GGUF_ARRAY_NESTING_DEPTH}"
            )));
        }
        let PrefixStep::Ready(elem_raw) = self.read_u32()? else {
            return Ok(PrefixStep::NeedMore);
        };
        let elem_type = GgufMetadataValueType::try_from(elem_raw)?;
        let PrefixStep::Ready(raw_count) = self.read_u64()? else {
            return Ok(PrefixStep::NeedMore);
        };
        if raw_count > MAX_PREFIX_ARRAY_COUNT {
            return Err(Error::Tensor(format!(
                "GGUF metadata array count {raw_count} exceeds {MAX_PREFIX_ARRAY_COUNT} element limit"
            )));
        }
        let count = usize::try_from(raw_count)
            .map_err(|err| Error::Tensor(format!("GGUF array count overflow: {err}")))?;
        if let Some(elem_width) = fixed_scalar_wire_bytes(elem_type) {
            let byte_span = count
                .checked_mul(elem_width)
                .ok_or_else(|| Error::Tensor("GGUF scalar array byte span overflow".to_owned()))?;
            return match self.read_exact(byte_span)? {
                PrefixStep::Ready(_) => Ok(PrefixStep::Ready(())),
                PrefixStep::NeedMore => Ok(PrefixStep::NeedMore),
            };
        }
        for _ in 0..count {
            let PrefixStep::Ready(()) = self.skip_metadata_value(elem_type, depth + 1)? else {
                return Ok(PrefixStep::NeedMore);
            };
        }
        Ok(PrefixStep::Ready(()))
    }

    fn read_tensor_name_entry(&mut self) -> Result<PrefixStep<String>> {
        let PrefixStep::Ready(name_str) = self.read_utf8_slice()? else {
            return Ok(PrefixStep::NeedMore);
        };
        let name = name_str.to_owned();
        let PrefixStep::Ready(raw_dims) = self.read_u32()? else {
            return Ok(PrefixStep::NeedMore);
        };
        if raw_dims > MAX_PREFIX_TENSOR_DIMS {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' rank {raw_dims} exceeds maximum {MAX_PREFIX_TENSOR_DIMS}"
            )));
        }
        let mut numel = 1usize;
        for _ in 0..raw_dims {
            let PrefixStep::Ready(dim) = self.read_u64()? else {
                return Ok(PrefixStep::NeedMore);
            };
            let dim_usize = usize::try_from(dim).map_err(|err| {
                Error::Tensor(format!("GGUF tensor '{name}' dim overflow: {err}"))
            })?;
            numel = numel.checked_mul(dim_usize).ok_or_else(|| {
                Error::Tensor(format!("GGUF tensor '{name}' element count overflow"))
            })?;
        }
        let PrefixStep::Ready(raw_type) = self.read_u32()? else {
            return Ok(PrefixStep::NeedMore);
        };
        let ggml_type = GgufTensorType::from_u32(raw_type)?;
        let _expected_bytes = ggml_type.byte_len_for_numel(numel)?;
        let PrefixStep::Ready(_rel_offset) = self.read_u64()? else {
            return Ok(PrefixStep::NeedMore);
        };
        Ok(PrefixStep::Ready(name))
    }
}

/// Parse all tensor names declared in a GGUF v3 header + metadata + tensor-info byte prefix.
///
/// Designed for progressive HTTP `Range: bytes=0-<end>` probing of split `.gguf` shards:
/// - Returns `Ok(None)` when `bytes` ends before the full header, KV section, and tensor directory
///   finish, signaling the caller to double its `Range` window.
/// - Returns `Ok(Some(names))` in declaration order once all tensor descriptors are complete,
///   without requiring any tensor payload bytes.
/// - Returns `Err(Error::Tensor)` immediately on invalid GGUF magic, unsupported version, corrupt
///   metadata/tensor type codes, invalid UTF-8, duplicate tensor names, or out-of-bounds counts.
///
/// # Errors
/// Returns [`Error::Tensor`] if `bytes` contains malformed GGUF v3 header, metadata, or tensor descriptors.
pub fn parse_gguf_tensor_names_from_prefix(bytes: &[u8]) -> Result<Option<Vec<String>>> {
    if let Some(magic_prefix) = bytes.get(..GGUF_MAGIC.len())
        && magic_prefix != GGUF_MAGIC
    {
        return Err(Error::Tensor(format!(
            "invalid GGUF magic: {magic_prefix:?}"
        )));
    }
    if let Some(ver_slice) = bytes.get(GGUF_MAGIC.len()..GGUF_VERSION_END_OFFSET) {
        let mut ver_arr = [0u8; size_of::<u32>()];
        ver_arr.copy_from_slice(ver_slice);
        let version = u32::from_le_bytes(ver_arr);
        if version != GGUF_VERSION_V3 {
            return Err(Error::Tensor(format!(
                "unsupported GGUF version {version} (expected {GGUF_VERSION_V3})"
            )));
        }
    }
    let mut cur = PrefixCursor { bytes, pos: 0 };
    let PrefixStep::Ready(hdr_slice) = cur.read_exact(size_of::<GgufWireHeader>())? else {
        return Ok(None);
    };
    let wire = bytemuck::try_from_bytes::<GgufWireHeader>(hdr_slice)
        .copied()
        .unwrap_or_else(|_unaligned| bytemuck::pod_read_unaligned::<GgufWireHeader>(hdr_slice));
    let raw_tensor_count = u64::from_le(wire.tensor_count_le);
    let raw_kv_count = u64::from_le(wire.metadata_kv_count_le);
    if raw_tensor_count > MAX_PREFIX_TENSOR_COUNT {
        return Err(Error::Tensor(format!(
            "GGUF tensor_count {raw_tensor_count} exceeds {MAX_PREFIX_TENSOR_COUNT} limit"
        )));
    }
    if raw_kv_count > MAX_PREFIX_KV_COUNT {
        return Err(Error::Tensor(format!(
            "GGUF metadata_kv_count {raw_kv_count} exceeds {MAX_PREFIX_KV_COUNT} limit"
        )));
    }
    let tensor_count = usize::try_from(raw_tensor_count)
        .map_err(|err| Error::Tensor(format!("GGUF tensor_count overflow: {err}")))?;
    let kv_count = usize::try_from(raw_kv_count)
        .map_err(|err| Error::Tensor(format!("GGUF kv_count overflow: {err}")))?;

    for _ in 0..kv_count {
        let PrefixStep::Ready(_key) = cur.read_utf8_slice()? else {
            return Ok(None);
        };
        let PrefixStep::Ready(vtype_raw) = cur.read_u32()? else {
            return Ok(None);
        };
        let vtype = GgufMetadataValueType::try_from(vtype_raw)?;
        let PrefixStep::Ready(()) = cur.skip_metadata_value(vtype, 0)? else {
            return Ok(None);
        };
    }

    let mut names = Vec::with_capacity(tensor_count.min(INITIAL_TENSOR_VEC_CAP));
    let mut seen = BTreeSet::new();
    for _ in 0..tensor_count {
        let PrefixStep::Ready(name) = cur.read_tensor_name_entry()? else {
            return Ok(None);
        };
        if !seen.insert(name.clone()) {
            return Err(Error::Tensor(format!(
                "duplicate tensor '{name}' in GGUF header"
            )));
        }
        names.push(name);
    }
    Ok(Some(names))
}

#[cfg(not(target_arch = "wasm32"))]
enum ShardPathStatus {
    Present,
    Absent,
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_split_shard_file(path: &Path, canonical_base_dir: &Path) -> Result<ShardPathStatus> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(ShardPathStatus::Absent),
        Err(err) => return Err(Error::Io(err)),
    };
    if meta.file_type().is_symlink() {
        return Err(Error::Header(format!(
            "Refusing to open symlinked split GGUF shard: '{}'",
            path.display()
        )));
    }
    if !meta.file_type().is_file() {
        return Err(Error::Header(format!(
            "Split GGUF shard is not a regular file: '{}'",
            path.display()
        )));
    }
    let canonical_shard = path.canonicalize()?;
    if !canonical_shard.starts_with(canonical_base_dir)
        || canonical_shard.parent() != Some(canonical_base_dir)
    {
        return Err(Error::Header(format!(
            "Split GGUF shard '{}' escapes base directory '{}'",
            path.display(),
            canonical_base_dir.display()
        )));
    }
    Ok(ShardPathStatus::Present)
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_split_shard_invariants(
    parsed: &ParsedSingleShard,
    expected_zero_based_idx: usize,
    expected_split_count: usize,
    shard_path: &Path,
    seen_tensors: &mut BTreeSet<String>,
) -> Result<()> {
    if parsed.alignment == 0 || !parsed.alignment.is_power_of_two() {
        return Err(Error::Tensor(format!(
            "split GGUF shard '{}' declares non-power-of-two general.alignment={}",
            shard_path.display(),
            parsed.alignment
        )));
    }
    if let Some(val) = parsed.metadata.get(META_SPLIT_COUNT)
        && let Some(declared_count) = val.as_non_negative_usize(META_SPLIT_COUNT)?
        && declared_count != expected_split_count
    {
        return Err(Error::Tensor(format!(
            "GGUF shard '{}' declares split.count={declared_count}, expected {expected_split_count}",
            shard_path.display()
        )));
    }
    if let Some(val) = parsed.metadata.get(META_SPLIT_NO)
        && let Some(declared_no) = val.as_non_negative_usize(META_SPLIT_NO)?
        && declared_no != expected_zero_based_idx
    {
        return Err(Error::Tensor(format!(
            "GGUF shard '{}' declares split.no={declared_no}, expected {expected_zero_based_idx}",
            shard_path.display()
        )));
    }
    for desc in parsed.tensors.values() {
        if !desc.abs_offset.is_multiple_of(parsed.alignment) {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{}' in shard '{}' offset {} is not aligned to {} bytes",
                desc.name,
                shard_path.display(),
                desc.abs_offset,
                parsed.alignment
            )));
        }
        if !seen_tensors.insert(desc.name.clone()) {
            return Err(Error::Tensor(format!(
                "duplicate tensor '{}' across split GGUF shards",
                desc.name
            )));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn release_unselected_shard_payload(mmap: MmapSource, data_section_offset: usize) {
    let raw_len = mmap.len_u64();
    match usize::try_from(raw_len) {
        Ok(total_usize) if data_section_offset < total_usize => {
            if let Err(err) = mmap.advise(data_section_offset..total_usize, Advice::DontNeed) {
                tracing::debug!(
                    error = %err,
                    data_section_offset,
                    total_usize,
                    "advisory DontNeed before dropping unselected split GGUF shard failed"
                );
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::debug!(
                error = %err,
                raw_len,
                "unselected split GGUF shard length exceeded usize before unmap"
            );
        }
    }
    drop(mmap);
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_sibling_shard_path(
    base_dir: &Path,
    prefix: &str,
    shard_one_based: usize,
    split_count: usize,
    ext_str: &str,
    canonical_base_dir: &Path,
) -> Result<Option<PathBuf>> {
    let candidate = base_dir.join(format!(
        "{prefix}-{shard_one_based:05}-of-{split_count:05}.{ext_str}"
    ));
    match verify_split_shard_file(&candidate, canonical_base_dir)? {
        ShardPathStatus::Present => Ok(Some(candidate)),
        ShardPathStatus::Absent if ext_str != GGUF_LOWER_EXT => {
            let lower_candidate = base_dir.join(format!(
                "{prefix}-{shard_one_based:05}-of-{split_count:05}.{GGUF_LOWER_EXT}"
            ));
            match verify_split_shard_file(&lower_candidate, canonical_base_dir)? {
                ShardPathStatus::Present => Ok(Some(lower_candidate)),
                ShardPathStatus::Absent => Ok(None),
            }
        }
        ShardPathStatus::Absent => Ok(None),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_split_gguf_filtered<F: FnMut(&str) -> bool>(
    base_dir: &Path,
    prefix: &str,
    split_count: usize,
    ext_str: &str,
    mut keep_tensor: F,
) -> Result<GgufMappedStore> {
    let effective_base = if base_dir.as_os_str().is_empty() {
        Path::new(CURRENT_DIR_FALLBACK)
    } else {
        base_dir
    };
    let canonical_base_dir = effective_base.canonicalize()?;

    let Some(shard1_path) = resolve_sibling_shard_path(
        effective_base,
        prefix,
        1,
        split_count,
        ext_str,
        &canonical_base_dir,
    )?
    else {
        let missing_primary =
            effective_base.join(format!("{prefix}-00001-of-{split_count:05}.{ext_str}"));
        return Err(Error::Tensor(format!(
            "missing required primary split GGUF shard 1 of {split_count}: '{}' (shard 00001 holds model metadata and vocabulary)",
            missing_primary.display()
        )));
    };

    let mut kept_shards: Vec<Arc<dyn ByteSource>> = Vec::new();
    let mut merged_tensors = BTreeMap::new();
    let mut seen_tensors = BTreeSet::new();

    let mmap1 = MmapSource::open(&shard1_path)?;
    let parsed1 = GgufMappedStore::parse_single_shard(&mmap1, 0)?;
    validate_split_shard_invariants(&parsed1, 0, split_count, &shard1_path, &mut seen_tensors)?;

    let primary_version = parsed1.version;
    let primary_alignment = parsed1.alignment;
    let primary_data_offset = parsed1.data_section_offset;
    let mut merged_metadata = parsed1.metadata;

    let keep_primary = parsed1.tensors.keys().any(|name| keep_tensor(name));
    if keep_primary {
        kept_shards.push(Arc::new(mmap1));
        merged_tensors.extend(parsed1.tensors);
    } else {
        release_unselected_shard_payload(mmap1, primary_data_offset);
    }

    for shard_one_based in 2..=split_count {
        let Some(shard_path) = resolve_sibling_shard_path(
            effective_base,
            prefix,
            shard_one_based,
            split_count,
            ext_str,
            &canonical_base_dir,
        )?
        else {
            continue;
        };
        let mmap = MmapSource::open(&shard_path)?;
        let next_mapped_idx = kept_shards.len();
        let parsed = GgufMappedStore::parse_single_shard(&mmap, next_mapped_idx)?;
        validate_split_shard_invariants(
            &parsed,
            shard_one_based - 1,
            split_count,
            &shard_path,
            &mut seen_tensors,
        )?;
        for (key, val) in parsed.metadata {
            merged_metadata.entry(key).or_insert(val);
        }
        let keep_shard = parsed.tensors.keys().any(|name| keep_tensor(name));
        if keep_shard {
            kept_shards.push(Arc::new(mmap));
            merged_tensors.extend(parsed.tensors);
        } else {
            release_unselected_shard_payload(mmap, parsed.data_section_offset);
        }
    }

    tracing::debug!(
        split_count,
        mapped_shards = kept_shards.len(),
        mapped_tensors = merged_tensors.len(),
        inspected_tensors = seen_tensors.len(),
        "opened partial-disk filtered split GGUF store"
    );

    Ok(GgufMappedStore {
        shards: kept_shards,
        version: primary_version,
        alignment: primary_alignment,
        data_section_offset: primary_data_offset,
        metadata: merged_metadata,
        tensors: merged_tensors,
    })
}

impl GgufMappedStore {
    /// Open a single-file or partial-disk split GGUF archive, keeping tensor payload mappings
    /// only for present shards containing at least one tensor where `keep_tensor(name)` is `true`.
    ///
    /// - For non-split `.gguf` files, delegates directly to [`Self::open`].
    /// - For split GGUF paths (`<prefix>-DDDDD-of-DDDDD.gguf`, pointing to shard `00001` or any
    ///   sibling shard), requires shard `00001` to exist on disk for full model KV metadata and
    ///   tokenizer vocabulary, inspects every present sibling shard `00002..=N` while skipping
    ///   absent sibling shards, validates symlinks, alignment, duplicate tensor names, split
    ///   indices, and byte bounds on all opened shards, and releases/drops tensor payload
    ///   mappings for any shard (including `00001`) whose tensors all fail `keep_tensor`.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Header`], or [`Error::Tensor`] if shard `00001` is
    /// missing, any present shard is symlinked, misaligned, truncated, or contains duplicate
    /// tensor names, or if single-file opening fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_filtered<F: FnMut(&str) -> bool>(
        path: impl AsRef<Path>,
        keep_tensor: F,
    ) -> Result<Self> {
        let path = path.as_ref();
        let ext = path.extension().and_then(|e| e.to_str());
        let stem = path.file_stem().and_then(|s| s.to_str());
        if let (Some(ext_str), Some(stem_str)) = (ext, stem)
            && ext_str.eq_ignore_ascii_case(GGUF_LOWER_EXT)
            && let Some((prefix, _idx, split_count)) = parse_split_gguf_stem(stem_str)
        {
            let base_dir = path
                .parent()
                .unwrap_or_else(|| Path::new(CURRENT_DIR_FALLBACK));
            return open_split_gguf_filtered(base_dir, prefix, split_count, ext_str, keep_tensor);
        }
        Self::open(path)
    }

    /// Filesystem `mmap` opening is unsupported on `wasm32-unknown-unknown`; use [`Self::from_source`].
    ///
    /// # Errors
    /// Always returns [`Error::Header`] on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub fn open_filtered<F: FnMut(&str) -> bool>(
        path: impl AsRef<Path>,
        _keep_tensor: F,
    ) -> Result<Self> {
        Self::open(path)
    }

    /// Borrow a zero-copy sub-slice (`byte_offset..byte_offset + byte_len`) of tensor `name`
    /// directly from its owning shard [`crate::source::ByteSource`] (`0 B` copy).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `name` is absent, the sub-range overflows or exceeds the
    /// tensor's byte length, or the underlying shard slice fails.
    pub fn tensor_byte_range(
        &self,
        name: &str,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<&[u8]> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(format!("tensor not found: {name}")))?;
        let rel_end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::Tensor("GGUF tensor sub-range overflow".to_owned()))?;
        if rel_end > desc.byte_len {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' sub-range {byte_offset}..{rel_end} exceeds tensor byte_len {}",
                desc.byte_len
            )));
        }
        let shard = self.shards.get(desc.shard_idx).ok_or_else(|| {
            Error::Tensor(format!(
                "GGUF shard index {} out of bounds for '{name}'",
                desc.shard_idx
            ))
        })?;
        let abs_start = desc
            .abs_offset
            .checked_add(byte_offset)
            .ok_or_else(|| Error::Tensor("GGUF tensor sub-range abs_start overflow".to_owned()))?;
        let start = u64::try_from(abs_start)
            .map_err(|e| Error::Tensor(format!("abs_start u64 overflow: {e}")))?;
        let len = u64::try_from(byte_len)
            .map_err(|e| Error::Tensor(format!("byte_len u64 overflow: {e}")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Tensor("GGUF tensor sub-range end overflow".to_owned()))?;
        shard.slice_u64(start..end)
    }

    /// Issue [`crate::advise::Advice::DontNeed`] on a sub-range (`byte_offset..byte_offset + byte_len`)
    /// of tensor `name` to reclaim `RssFile` pages for that slice (e.g., one routed MoE expert).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] if `name` is absent, the sub-range overflows or
    /// exceeds the tensor's byte length, or OS advice fails.
    pub fn advise_tensor_range_dontneed(
        &self,
        name: &str,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<()> {
        if byte_len == 0 {
            return Ok(());
        }
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(format!("tensor not found: {name}")))?;
        let rel_end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::Tensor("GGUF tensor advise sub-range overflow".to_owned()))?;
        if rel_end > desc.byte_len {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' advise sub-range {byte_offset}..{rel_end} exceeds tensor byte_len {}",
                desc.byte_len
            )));
        }
        let shard = self.shards.get(desc.shard_idx).ok_or_else(|| {
            Error::Tensor(format!(
                "GGUF shard index {} out of bounds for '{name}'",
                desc.shard_idx
            ))
        })?;
        let abs_start = desc
            .abs_offset
            .checked_add(byte_offset)
            .ok_or_else(|| Error::Tensor("GGUF tensor advise abs_start overflow".to_owned()))?;
        let abs_end = abs_start
            .checked_add(byte_len)
            .ok_or_else(|| Error::Tensor("GGUF tensor advise abs_end overflow".to_owned()))?;
        shard.advise(abs_start..abs_end, Advice::DontNeed)
    }
}
