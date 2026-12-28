//! Multi-shard safetensors path resolution, shard descriptors, and stack-allocated per-shard range
//! coalescing for [`super::DirectIoReader`] (`L180.D`).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
    path::{Component, Path, PathBuf},
};

use flm_common::{LayerIdx, Projection, WeightPart};
use serde::Deserialize;

use super::{DirectIoMode, ranges, ranges::EXPERT_BUNDLE_TENSOR_COUNT};
use crate::{
    error::{Result, StreamError},
    store::{ExpertLayout, NamingScheme, QuantScheme},
};

/// Standard single-file safetensors filename inside a checkpoint directory.
pub const MODEL_SAFETENSORS_FILE: &str = "model.safetensors";

/// Standard sharded safetensors index filename inside a checkpoint directory.
pub const MODEL_SAFETENSORS_INDEX_FILE: &str = "model.safetensors.index.json";

const INDEX_JSON_SUFFIX: &str = ".index.json";
const SHARD_FILE_PREFIX: &str = "model-";
const SHARD_FILE_SUFFIX: &str = ".safetensors";
const ERR_EMPTY_SHARD_LIST: &str = "DirectIoReader requires at least one safetensors shard";
const ERR_EMPTY_INDEX_WEIGHT_MAP: &str = "Sharded safetensors index has an empty weight_map";
const ERR_INDEX_MISSING_PARENT: &str = "Sharded safetensors index path has no parent directory";
const ERR_NO_SAFETENSORS_IN_DIR: &str = "No safetensors archive or shard index found in directory";

/// Strongly-typed zero-based shard index inside a multi-shard [`super::DirectIoReader`] (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShardIdx(usize);

impl ShardIdx {
    /// Construct a [`ShardIdx`] from a zero-based shard ordinal.
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Return the underlying zero-based shard ordinal.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Shard-qualified 64-bit absolute byte range `(shard_idx, offset..end)` inside a multi-shard
/// checkpoint (`L180.D`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSpan {
    /// Owning shard index within [`super::DirectIoReader`].
    pub shard: ShardIdx,
    /// Shard-local absolute file byte range `[start, end)`.
    pub range: Range<u64>,
}

impl ShardSpan {
    /// Returns an empty zero-length span on shard `0`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            shard: ShardIdx::new(0),
            range: 0..0,
        }
    }

    /// Returns the byte length of this shard span.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.range.end.saturating_sub(self.range.start)
    }

    /// Returns `true` when `range.start >= range.end`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.range.start >= self.range.end
    }
}

/// Stack-allocated coalesced non-empty shard byte spans (`0` heap allocations, `L180.D`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedShardRanges {
    spans: [ShardSpan; EXPERT_BUNDLE_TENSOR_COUNT],
    count: usize,
}

impl CoalescedShardRanges {
    /// Active coalesced non-empty shard byte ranges in canonical up-first read order.
    #[must_use]
    pub fn as_slice(&self) -> &[ShardSpan] {
        match self.spans.get(..self.count) {
            Some(active) => active,
            None => &self.spans,
        }
    }

    /// Number of coalesced spans across all referenced shards.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if every input sub-tensor range was empty (`0..0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Merge adjacent contiguous [`ShardSpan`]s belonging to the same shard (`L180.D`).
///
/// Adjacent spans with `prev.shard == next.shard && prev.range.end == next.range.start` are
/// fused in-place while skipping empty `0..0` spans with zero heap allocations.
#[must_use]
pub fn coalesce_contiguous_shard_ranges(
    ranges: &[(Projection, WeightPart, ShardSpan)],
) -> CoalescedShardRanges {
    let mut spans: [ShardSpan; EXPERT_BUNDLE_TENSOR_COUNT] =
        [const { ShardSpan::empty() }; EXPERT_BUNDLE_TENSOR_COUNT];
    let mut count = 0usize;
    for (_, _, span) in ranges {
        if span.is_empty() {
            continue;
        }
        if count > 0
            && let Some(prev) = spans.get_mut(count - 1)
            && prev.shard == span.shard
        {
            let prev_end = prev.range.end;
            let next_start = span.range.start;
            if prev_end == next_start {
                prev.range.end = span.range.end;
                continue;
            }
        }
        if let Some(slot) = spans.get_mut(count) {
            *slot = span.clone();
            count += 1;
        }
    }
    CoalescedShardRanges { spans, count }
}

/// Per-shard open file descriptors, size, mode, virtual base offset, and parsed header (`L180.D`).
pub(super) struct DirectIoShard {
    pub(super) path: PathBuf,
    pub(super) file_size: u64,
    pub(super) virtual_base: u64,
    #[cfg(any(unix, windows))]
    pub(super) direct_file: Option<std::fs::File>,
    #[cfg(any(unix, windows))]
    pub(super) standard_file: std::fs::File,
    #[cfg(not(any(unix, windows)))]
    pub(super) file: std::sync::Mutex<std::fs::File>,
    pub(super) mode: DirectIoMode,
    pub(super) header: flm_safetensors::Header,
}

#[derive(Deserialize)]
struct SafetensorsShardIndex {
    weight_map: BTreeMap<String, String>,
}

fn validate_relative_shard_filename(name: &str) -> Result<&Path> {
    if name.is_empty() || name.contains('\\') {
        return Err(StreamError::Core(flm_common::Error::Header(format!(
            "Invalid safetensors shard filename '{name}'"
        ))));
    }
    let rel = Path::new(name);
    if rel.is_absolute() {
        return Err(StreamError::Core(flm_common::Error::Header(format!(
            "Absolute safetensors shard path rejected: '{name}'"
        ))));
    }
    let mut saw_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(StreamError::Core(flm_common::Error::Header(format!(
                    "Unsafe path traversal in safetensors shard filename '{name}'"
                ))));
            }
        }
    }
    if !saw_normal {
        return Err(StreamError::Core(flm_common::Error::Header(format!(
            "Empty normalized safetensors shard filename '{name}'"
        ))));
    }
    Ok(rel)
}

/// Parse a `model.safetensors.index.json` manifest into deduplicated ordered shard paths (`L180.D`).
///
/// # Errors
/// Returns [`StreamError`] on I/O error, malformed JSON, empty `weight_map`, path traversal, or
/// missing shard file.
pub fn parse_safetensors_index_shards(index_path: &Path) -> Result<Vec<PathBuf>> {
    let base_dir = index_path.parent().ok_or_else(|| {
        StreamError::Core(flm_common::Error::Header(
            ERR_INDEX_MISSING_PARENT.to_owned(),
        ))
    })?;
    let raw = std::fs::read(index_path).map_err(StreamError::Io)?;
    let parsed: SafetensorsShardIndex = serde_json::from_slice(&raw).map_err(|err| {
        StreamError::Core(flm_common::Error::Header(format!(
            "Failed to parse sharded safetensors index '{}': {err}",
            index_path.display()
        )))
    })?;
    if parsed.weight_map.is_empty() {
        return Err(StreamError::Core(flm_common::Error::Header(
            ERR_EMPTY_INDEX_WEIGHT_MAP.to_owned(),
        )));
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut ordered_names: Vec<String> = Vec::new();
    for shard_name in parsed.weight_map.values() {
        if seen.insert(shard_name.clone()) {
            ordered_names.push(shard_name.clone());
        }
    }
    ordered_names.sort();
    let mut shard_paths = Vec::with_capacity(ordered_names.len());
    for shard_name in &ordered_names {
        let rel = validate_relative_shard_filename(shard_name)?;
        let full = base_dir.join(rel);
        if !full.is_file() {
            return Err(StreamError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "Missing safetensors shard '{}' referenced by '{}'",
                    full.display(),
                    index_path.display()
                ),
            )));
        }
        shard_paths.push(full);
    }
    Ok(shard_paths)
}

/// Resolve a safetensors file, `.index.json` manifest, or checkpoint directory into one or more
/// ordered shard file paths (`L180.D`).
///
/// # Errors
/// Returns [`StreamError`] if no safetensors shard exists or an index manifest is invalid.
pub fn resolve_checkpoint_shard_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_dir() {
        let single = path.join(MODEL_SAFETENSORS_FILE);
        if single.is_file() {
            return Ok(vec![single]);
        }
        let index = path.join(MODEL_SAFETENSORS_INDEX_FILE);
        if index.is_file() {
            return parse_safetensors_index_shards(&index);
        }
        let entries = std::fs::read_dir(path).map_err(StreamError::Io)?;
        let mut shard_files: Vec<PathBuf> = Vec::new();
        for entry_res in entries {
            let entry = entry_res.map_err(StreamError::Io)?;
            let candidate = entry.path();
            let file_name = entry.file_name();
            let name = file_name.to_string_lossy();
            if name.starts_with(SHARD_FILE_PREFIX)
                && name.ends_with(SHARD_FILE_SUFFIX)
                && candidate.is_file()
            {
                shard_files.push(candidate);
            }
        }
        shard_files.sort();
        if shard_files.is_empty() {
            return Err(StreamError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{ERR_NO_SAFETENSORS_IN_DIR}: '{}'", path.display()),
            )));
        }
        return Ok(shard_files);
    }
    let is_index = path
        .file_name()
        .is_some_and(|n| n.to_string_lossy().ends_with(INDEX_JSON_SUFFIX));
    if is_index {
        return parse_safetensors_index_shards(path);
    }
    Ok(vec![path.to_path_buf()])
}

pub(super) fn validate_non_empty_shards<P: AsRef<Path>>(shard_paths: &[P]) -> Result<Vec<PathBuf>> {
    if shard_paths.is_empty() {
        return Err(StreamError::Core(flm_common::Error::Header(
            ERR_EMPTY_SHARD_LIST.to_owned(),
        )));
    }
    Ok(shard_paths
        .iter()
        .map(|p| p.as_ref().to_path_buf())
        .collect())
}

const DEFAULT_QUANT_GROUP_SIZE: usize = 64;
const DEFAULT_FP8_BLOCK_SIZE: usize = 128;
const U32_NIBBLES_4BIT: usize = 8;
const U32_BYTES_8BIT: usize = 4;
const BITS_4: usize = 4;
const BITS_8: usize = 8;
const WEIGHT_SUFFIX: &str = ".weight";
const SCALES_SUFFIX: &str = ".scales";
const BIASES_SUFFIX: &str = ".biases";
const PACKED_SB_SUFFIX: &str = ".packed_sb";
const QWEIGHT_SUFFIX: &str = ".qweight";
const G_IDX_SUFFIX: &str = ".g_idx";
const WEIGHT_SCALE_INV_SUFFIX: &str = ".weight_scale_inv";
const EXPERTS_MARKER: &str = "experts";
const SWITCH_MLP_MARKER: &str = "switch_mlp";
const META_BITS_KEY: &str = "bits";
const META_GROUP_SIZE_KEY: &str = "group_size";

pub(super) type ShardsLayoutIndex = (
    NamingScheme,
    ExpertLayout,
    HashMap<String, ShardIdx>,
    HashMap<LayerIdx, (ShardIdx, String)>,
);

pub(super) fn resolve_shards_layout(shards: &[DirectIoShard]) -> ShardsLayoutIndex {
    let total_tensors: usize = shards.iter().map(|s| s.header.tensor_infos.len()).sum();
    let mut tensor_to_shard = HashMap::with_capacity(total_tensors);
    // Declared tensors first: an alias inferred from one shard must not shadow another shard's data.
    for alias_pass in [false, true] {
        for (idx, shard) in shards.iter().enumerate() {
            let shard_id = ShardIdx::new(idx);
            for name in shard.header.tensor_infos.keys() {
                if shard.header.is_alias(name) == alias_pass {
                    tensor_to_shard.entry(name.clone()).or_insert(shard_id);
                }
            }
        }
    }
    let naming = NamingScheme::detect_from_keys(
        shards
            .iter()
            .flat_map(|s| s.header.tensor_infos.keys().map(String::as_str)),
    );
    let any_packed = shards
        .iter()
        .any(|s| ranges::is_packed_bundle_header(&s.header));
    let layout = if any_packed {
        ExpertLayout::ContiguousBundle
    } else {
        match naming {
            NamingScheme::Mixtral | NamingScheme::PerExpertLayers => ExpertLayout::PerExpert,
            _ => ExpertLayout::Stacked,
        }
    };
    let mut packed_layer_tensors = HashMap::new();
    if layout == ExpertLayout::ContiguousBundle {
        for (idx, shard) in shards.iter().enumerate() {
            let shard_id = ShardIdx::new(idx);
            for (layer, name) in ranges::index_packed_layer_tensors(&shard.header, layout) {
                packed_layer_tensors
                    .entry(layer)
                    .or_insert((shard_id, name));
            }
        }
    }
    (naming, layout, tensor_to_shard, packed_layer_tensors)
}

fn parse_shards_usize(shards: &[DirectIoShard], key: &str) -> Option<usize> {
    for shard in shards {
        if let Some(raw) = shard.header.metadata.get(key) {
            match raw.parse::<usize>() {
                Ok(val) => return Some(val),
                Err(err) => {
                    tracing::warn!(key, value = %raw, error = %err, "Ignoring non-usize safetensors metadata entry");
                }
            }
        }
    }
    None
}

pub(super) fn lookup_tensor_across_shards<'a>(
    shards: &'a [DirectIoShard],
    tensor_to_shard: &HashMap<String, ShardIdx>,
    name: &str,
) -> Option<&'a flm_safetensors::TensorInfo> {
    let shard_id = *tensor_to_shard.get(name)?;
    shards.get(shard_id.get())?.header.tensor_infos.get(name)
}

pub(super) fn derive_quant_scheme_from_shards(
    shards: &[DirectIoShard],
    tensor_to_shard: &HashMap<String, ShardIdx>,
) -> QuantScheme {
    let meta_bits = parse_shards_usize(shards, META_BITS_KEY);
    let meta_gs = parse_shards_usize(shards, META_GROUP_SIZE_KEY).filter(|&g| g > 0);
    let all_tensors = || shards.iter().flat_map(|s| s.header.tensor_infos.iter());

    if let Some((q_name, q_info)) = all_tensors()
        .filter(|(k, _)| k.ends_with(QWEIGHT_SUFFIX))
        .min_by_key(|(k, _)| k.as_str())
        && let Some(stem) = q_name.strip_suffix(QWEIGHT_SUFFIX)
    {
        let g_idx_key = format!("{stem}{G_IDX_SUFFIX}");
        let scales_key = format!("{stem}{SCALES_SUFFIX}");
        let act_order = tensor_to_shard.contains_key(&g_idx_key);
        let group_size = meta_gs.unwrap_or_else(|| {
            if let (Some(&w_rows), Some(s_info)) = (
                q_info.shape.first(),
                lookup_tensor_across_shards(shards, tensor_to_shard, &scales_key),
            ) && let Some(&s_rows) = s_info.shape.first()
                && w_rows > 0
                && s_rows > 0
            {
                (w_rows * U32_NIBBLES_4BIT).div_ceil(s_rows)
            } else {
                DEFAULT_QUANT_GROUP_SIZE
            }
        });
        return QuantScheme::Gptq4 {
            group_size,
            act_order,
        };
    }

    let preferred_weight = all_tensors()
        .filter(|(k, _)| {
            k.ends_with(WEIGHT_SUFFIX)
                && (k.contains(EXPERTS_MARKER) || k.contains(SWITCH_MLP_MARKER))
        })
        .min_by_key(|(k, _)| k.as_str())
        .or_else(|| {
            all_tensors()
                .filter(|(k, _)| k.ends_with(WEIGHT_SUFFIX))
                .min_by_key(|(k, _)| k.as_str())
        });

    if let Some((w_name, w_info)) = preferred_weight
        && let Some(stem) = w_name.strip_suffix(WEIGHT_SUFFIX)
    {
        let scales_key = format!("{stem}{SCALES_SUFFIX}");
        let packed_sb_key = format!("{stem}{PACKED_SB_SUFFIX}");
        let scale_inv_key = format!("{stem}{WEIGHT_SCALE_INV_SUFFIX}");
        let biases_key = format!("{stem}{BIASES_SUFFIX}");
        let s_opt = lookup_tensor_across_shards(shards, tensor_to_shard, &scales_key)
            .or_else(|| lookup_tensor_across_shards(shards, tensor_to_shard, &packed_sb_key))
            .or_else(|| lookup_tensor_across_shards(shards, tensor_to_shard, &scale_inv_key));
        let has_biases = tensor_to_shard.contains_key(&biases_key)
            || tensor_to_shard.contains_key(&packed_sb_key);
        let w_cols = match w_info.shape.last() {
            Some(&val) => val,
            None => 0,
        };
        let s_cols = match s_opt.and_then(|s| s.shape.last().copied()).as_ref() {
            Some(&val) => val,
            None => 0,
        };

        match w_info.dtype {
            flm_common::DType::F32 | flm_common::DType::BF16 | flm_common::DType::F16 => {
                return QuantScheme::Plain {
                    dtype: w_info.dtype,
                };
            }
            flm_common::DType::U8 => {
                if let Some(s_info) = s_opt
                    && w_cols > 0
                    && s_cols > 0
                {
                    if s_info.dtype == flm_common::DType::F32 && !has_biases {
                        let block_size = meta_gs.unwrap_or_else(|| w_cols.div_ceil(s_cols).max(1));
                        return QuantScheme::Fp8E4m3 { block_size };
                    }
                    let group_size = meta_gs.unwrap_or_else(|| w_cols.div_ceil(s_cols).max(1));
                    return QuantScheme::Affine8Bit { group_size };
                }
                return QuantScheme::Plain {
                    dtype: w_info.dtype,
                };
            }
            flm_common::DType::U32 | flm_common::DType::I32 => {
                if let Some(s_info) = s_opt {
                    if s_info.dtype == flm_common::DType::U8 && !has_biases {
                        return QuantScheme::Mxfp4;
                    }
                    if s_info.dtype == flm_common::DType::F32
                        && !has_biases
                        && meta_bits != Some(BITS_4)
                        && meta_bits != Some(BITS_8)
                    {
                        let block_size = if w_cols > 0 && s_cols > 0 {
                            (w_cols * U32_BYTES_8BIT).div_ceil(s_cols)
                        } else {
                            DEFAULT_FP8_BLOCK_SIZE
                        };
                        return QuantScheme::Fp8E4m3 { block_size };
                    }
                    if meta_bits == Some(BITS_8) {
                        let group_size = meta_gs.unwrap_or_else(|| {
                            if w_cols > 0 && s_cols > 0 {
                                (w_cols * U32_BYTES_8BIT).div_ceil(s_cols)
                            } else {
                                DEFAULT_QUANT_GROUP_SIZE
                            }
                        });
                        return QuantScheme::Affine8Bit { group_size };
                    }
                    let group_size = meta_gs.unwrap_or_else(|| {
                        if w_cols > 0 && s_cols > 0 {
                            (w_cols * U32_NIBBLES_4BIT).div_ceil(s_cols)
                        } else {
                            DEFAULT_QUANT_GROUP_SIZE
                        }
                    });
                    return QuantScheme::Affine4Bit { group_size };
                }
                return QuantScheme::Plain {
                    dtype: w_info.dtype,
                };
            }
            _ => {}
        }
    }

    QuantScheme::Affine4Bit {
        group_size: meta_gs.unwrap_or(DEFAULT_QUANT_GROUP_SIZE),
    }
}
