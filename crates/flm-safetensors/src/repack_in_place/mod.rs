//! Three-mode `EXPERT_BUNDLE_PACKED` (`[E, BUNDLE_BYTES]`, 16 KiB-aligned) storage layout.
//!
//! Implements crash-safe in-place cycle-leader transpose (`repack_safetensors_in_place`) with
//! `.repack.wal`, and `ResidentScaleVectoredReader` 3-slice vectored fallback (`L103.A.1`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
};

use flm_common::{DType, Error, Result, Shape};
use serde::Serialize;

mod reader;
mod relocate;
pub use reader::{PackedBundleDirectReader, ResidentScaleVectoredReader};
use reader::{
    WAL_PHASE_CYCLE, WAL_PHASE_HEADER, WalRecord, compute_file_sha256_hex,
    decode_compact_packed_header, encode_compact_packed_header, read_wal_record, u64_to_f64,
    write_at_all, write_wal_record,
};
pub(crate) use reader::{read_at_exact, read_file_header};
use relocate::{
    RelocationCtx, build_relocation_moves, choose_cycle_unit_bytes, decompose_layer_cycles,
    execute_relocation_and_padding,
};

use crate::{
    header::{Header, TensorInfo},
    writer::{HEADER_LEN_PREFIX_BYTES, METADATA_HEADER_KEY, align_up_u64},
};

/// Required file and bundle stride alignment (`16 KiB`) for `EXPERT_BUNDLE_PACKED` (`L103.A.1`).
pub const EXPERT_BUNDLE_ALIGNMENT: u64 = 16_384;
/// Number of component slices per MoE expert (`[up_w, up_s, up_b, gate_w, gate_s, gate_b, down_w, down_s, down_b]`).
pub const EXPERT_BUNDLE_COMPONENT_COUNT: usize = 9;
/// Number of weight slices fetched via vectored I/O in [`ResidentScaleVectoredReader`].
pub const VECTORED_WEIGHT_SLICE_COUNT: usize = 3;
/// Metadata key recording the physical expert bundle layout in `__metadata__`.
pub const META_BUNDLE_LAYOUT_KEY: &str = "flm.bundle_layout";
/// Metadata value indicating `[E, BUNDLE_BYTES]` 16 KiB-aligned packed expert bundles.
pub const META_BUNDLE_LAYOUT_PACKED: &str = "EXPERT_BUNDLE_PACKED";
/// Metadata key recording the unpadded per-expert bundle byte length.
pub const META_RAW_BUNDLE_BYTES_KEY: &str = "flm.raw_bundle_bytes";
/// Metadata key recording the 16 KiB-aligned per-expert bundle stride in bytes.
pub const META_ALIGNED_BUNDLE_BYTES_KEY: &str = "flm.aligned_bundle_bytes";
/// Write-ahead recovery journal suffix used by [`repack_safetensors_in_place`].
pub const REPACK_WAL_SUFFIX: &str = ".repack.wal";
/// 8-byte magic header identifying a valid `.repack.wal` recovery journal (`L103.A.1`).
pub const REPACK_WAL_MAGIC: [u8; 8] = *b"FLMWAL01";
const WAL_HEADER_BYTES: usize = 96;
const HEADER_PAD_BYTE: u8 = b' ';
const LAYERS_PREFIX_MARKER: &str = "layers.";
const MIN_WAL_CYCLE_SLOT_TAIL_BYTES: u64 = 128;
const BPS_DENOMINATOR: u64 = 10_000;
const TORN_HEADER_FAULT_PREFIX_BYTES: usize = 32;

/// Canonical up-first tensor suffix order matching `ExpertBundleLayout` (`[up, gate, down]`).
pub const COMPONENT_SUFFIXES_UP_FIRST: [&str; EXPERT_BUNDLE_COMPONENT_COUNT] = [
    "up_proj.weight",
    "up_proj.scales",
    "up_proj.biases",
    "gate_proj.weight",
    "gate_proj.scales",
    "gate_proj.biases",
    "down_proj.weight",
    "down_proj.scales",
    "down_proj.biases",
];

/// Suffix produced for the packed `[E, aligned_bundle_bytes]` tensor of each MoE layer.
pub const PACKED_EXPERT_TENSOR_SUFFIX: &str = "expert_bundle";

/// Default maximum WAL size in basis points (`25 bps = 0.25% = 0.0025x` of the file size).
pub const DEFAULT_MAX_WAL_FRACTION_BPS: u64 = 25;

/// Descriptor for one of the 9 expert component tensors within a MoE layer (`L103.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertComponentSpec {
    /// Component index (`0..9`).
    pub component_idx: usize,
    /// Original tensor name in the `SEPARATE` archive.
    pub tensor_name: String,
    /// Original element data type.
    pub dtype: DType,
    /// Original tensor shape (`[E, ...]`).
    pub shape: Shape,
    /// `[begin, end)` byte offsets relative to `separate_payload_base`.
    pub src_data_offsets: (u64, u64),
    /// Byte length of one expert's slice (`total_bytes / E`).
    pub slice_bytes: u64,
    /// Byte offset of this component within a single expert's packed bundle.
    pub bundle_slice_offset: u64,
}

/// Repack layout plan for a single MoE layer (`[9, E, slice_k] -> [E, aligned_bundle_bytes]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBundleLayerPlan {
    /// Numeric layer index (`0..num_layers`).
    pub layer_idx: usize,
    /// Common prefix before the component suffix.
    pub layer_prefix: String,
    /// Packed destination tensor name (`"<layer_prefix>.expert_bundle"`).
    pub packed_tensor_name: String,
    /// Number of routed experts `E` in this layer.
    pub num_experts: usize,
    /// Sum of `slice_bytes` across all 9 components.
    pub raw_bundle_bytes: u64,
    /// `raw_bundle_bytes` rounded up to [`EXPERT_BUNDLE_ALIGNMENT`] (`16,384`).
    pub aligned_bundle_bytes: u64,
    /// Source `[begin, end)` byte span across the 9 component tensors.
    pub src_layer_span: (u64, u64),
    /// Destination `[begin, end)` byte offsets relative to `packed_payload_base`.
    pub dst_data_offsets: (u64, u64),
    /// The 9 component specifications in canonical up-first order.
    pub components: [ExpertComponentSpec; EXPERT_BUNDLE_COMPONENT_COUNT],
}

/// Plan for a non-expert tensor preserved unchanged across the repack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassthroughTensorPlan {
    /// Tensor name.
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Tensor dimensions.
    pub shape: Shape,
    /// `[begin, end)` offsets relative to `separate_payload_base`.
    pub src_data_offsets: (u64, u64),
    /// `[begin, end)` offsets relative to `packed_payload_base`.
    pub dst_data_offsets: (u64, u64),
}

/// Complete layout transformation plan from `SEPARATE` `[9, E, slice_k]` to `EXPERT_BUNDLE_PACKED` `[E, BUNDLE_BYTES]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBundleRepackPlan {
    /// Source `payload_base` and total file size in bytes.
    pub separate_payload_base: u64,
    /// Total byte length of the source `SEPARATE` archive.
    pub separate_total_bytes: u64,
    /// Serialized and 16 KiB-padded `[8-byte LE len][JSON + spaces]` header for the packed archive.
    pub packed_header_bytes: Vec<u8>,
    /// `payload_base` of the destination `EXPERT_BUNDLE_PACKED` archive (multiple of `16,384`).
    pub packed_payload_base: u64,
    /// Total byte length of the destination `EXPERT_BUNDLE_PACKED` archive.
    pub packed_total_bytes: u64,
    /// Per-layer MoE bundle transpose plans sorted by `layer_idx`.
    pub layers: Vec<ExpertBundleLayerPlan>,
    /// Non-expert tensors copied unchanged.
    pub passthrough_tensors: Vec<PassthroughTensorPlan>,
}

impl ExpertBundleRepackPlan {
    /// Returns `true` if every layer and passthrough tensor occupies the exact same file offset range.
    #[must_use]
    pub fn is_zero_shift_in_place(&self) -> bool {
        self.packed_payload_base == self.separate_payload_base
            && self.packed_total_bytes == self.separate_total_bytes
            && self
                .passthrough_tensors
                .iter()
                .all(|p| p.src_data_offsets == p.dst_data_offsets)
            && self.layers.iter().all(|l| {
                l.src_layer_span == l.dst_data_offsets
                    && l.raw_bundle_bytes == l.aligned_bundle_bytes
            })
    }
}

/// Options controlling [`repack_safetensors_in_place_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepackInPlaceOptions {
    /// Optional fault-injection step limit: if `Some(k)`, aborts after writing `k` WAL steps mid-layer.
    pub crash_after_wal_steps: Option<usize>,
    /// Maximum allowed `.repack.wal` size in basis points of `file_bytes` (default `25` = `0.25%`).
    pub max_wal_fraction_bps: u64,
}

impl Default for RepackInPlaceOptions {
    fn default() -> Self {
        Self {
            crash_after_wal_steps: None,
            max_wal_fraction_bps: DEFAULT_MAX_WAL_FRACTION_BPS,
        }
    }
}

/// Execution and disk-overhead receipt returned by [`repack_safetensors_in_place`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepackInPlaceReceipt {
    /// Final packed `.safetensors` file size, peak WAL bytes, and combined disk bytes.
    pub file_bytes: u64,
    /// Peak `.repack.wal` byte length observed during execution.
    pub peak_wal_bytes: u64,
    /// Peak combined disk usage (`file_bytes + peak_wal_bytes`).
    pub peak_total_disk_bytes: u64,
    /// Ratio `peak_total_disk_bytes / initial_file_bytes` (`<= 1.003`).
    pub peak_disk_overhead_ratio: f64,
    /// Number of MoE layers transposed and cycles executed.
    pub layers_repacked: usize,
    /// Total permutation cycles executed across all layers.
    pub cycles_executed: usize,
    /// Whether execution resumed from an existing interrupted `.repack.wal` journal.
    pub recovered_from_wal: bool,
    /// Lowercase hexadecimal SHA-256 of the resulting `EXPERT_BUNDLE_PACKED` file.
    pub sha256_hex: String,
}

/// Telemetry report returned by [`ResidentScaleVectoredReader::read_expert_bundle`] and [`PackedBundleDirectReader::read_expert_bundle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectoredReadReport {
    /// Number of logical vectored read operations (`1`) and `iovec` slices (`1` or `3`).
    pub logical_vectored_calls: usize,
    /// Number of `iovec` slices used (`3` for `ResidentScaleVectoredReader`, `1` for `PackedBundleDirectReader`).
    pub iovec_count: usize,
    /// Number of disk read syscalls issued for scale and bias tensors (`0`).
    pub disk_syscalls_for_scales_and_biases: usize,
    /// Total weight bytes read from disk and scale/bias bytes copied from RAM.
    pub total_weight_bytes_read: usize,
    /// Total scale/bias bytes copied from pinned RAM (`ResidentScaleVectoredReader`).
    pub total_scale_bias_bytes_copied: usize,
    /// Whether all weight file offsets and lengths were exact multiples of `16,384` bytes.
    pub all_weight_slices_16k_aligned: bool,
}

#[derive(Debug, Serialize)]
struct RawHeaderTensorEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [u64; 2],
}

fn parse_layer_prefix_and_index(tensor_name: &str) -> Option<(usize, String, usize)> {
    for (comp_idx, suffix) in COMPONENT_SUFFIXES_UP_FIRST.iter().enumerate() {
        let dot_suffix = format!(".{suffix}");
        if let Some(prefix) = tensor_name.strip_suffix(&dot_suffix) {
            let pos = prefix.find(LAYERS_PREFIX_MARKER)?;
            let after_layers = prefix.get(pos + LAYERS_PREFIX_MARKER.len()..)?;
            let dot_pos = after_layers.find('.')?;
            let layer_str = after_layers.get(..dot_pos)?;
            let layer_idx = match layer_str.parse::<usize>() {
                Ok(idx) => idx,
                Err(err) => {
                    tracing::debug!(layer_str, error = %err, "failed to parse MoE layer index from tensor prefix");
                    return None;
                }
            };
            return Some((layer_idx, prefix.to_owned(), comp_idx));
        }
    }
    None
}

type LayerGroupEntry = (String, [Option<TensorInfo>; EXPERT_BUNDLE_COMPONENT_COUNT]);

fn collect_separate_layer_groups(
    separate_header: &Header,
) -> Result<(BTreeMap<usize, LayerGroupEntry>, Vec<TensorInfo>)> {
    let mut layer_groups: BTreeMap<usize, LayerGroupEntry> = BTreeMap::new();
    let mut matched_names = BTreeSet::new();

    for (name, info) in &separate_header.tensor_infos {
        // Ignore synthetic alias entries that duplicate the exact data_offsets of another entry
        if let Some((layer_idx, prefix, comp_idx)) = parse_layer_prefix_and_index(name) {
            let entry = layer_groups
                .entry(layer_idx)
                .or_insert_with(|| (prefix.clone(), Default::default()));
            if entry.0 == prefix
                && let Some(slot) = entry.1.get_mut(comp_idx)
                && slot.is_none()
            {
                *slot = Some(info.clone());
                matched_names.insert(name.clone());
            }
        }
    }

    if layer_groups.is_empty() {
        return Err(Error::Header(
            "No 9-component SEPARATE MoE layers found in safetensors header".to_owned(),
        ));
    }

    // Also mark any alias pointing to the same data_offsets as matched so we don't duplicate it
    let matched_ranges: BTreeSet<(u64, u64)> = layer_groups
        .values()
        .flat_map(|(_, arr)| arr.iter().flatten().map(|info| info.data_offsets))
        .collect();

    let mut raw_passthrough: Vec<TensorInfo> = Vec::new();
    let mut seen_passthrough_ranges = BTreeSet::new();
    for info in separate_header.tensor_infos.values() {
        if matched_names.contains(&info.name) || matched_ranges.contains(&info.data_offsets) {
            continue;
        }
        if seen_passthrough_ranges.insert(info.data_offsets) {
            raw_passthrough.push(info.clone());
        }
    }
    raw_passthrough.sort_by_key(|info| info.data_offsets.0);
    Ok((layer_groups, raw_passthrough))
}

fn build_single_layer_plan(
    layer_idx: usize,
    prefix: String,
    opt_components: [Option<TensorInfo>; EXPERT_BUNDLE_COMPONENT_COUNT],
) -> Result<(ExpertBundleLayerPlan, bool)> {
    let mut built_components: Vec<ExpertComponentSpec> =
        Vec::with_capacity(EXPERT_BUNDLE_COMPONENT_COUNT);
    let mut num_experts_opt: Option<usize> = None;
    let mut raw_bundle_bytes = 0u64;
    let mut min_src = u64::MAX;
    let mut max_src = 0u64;

    for (comp_idx, opt_info) in opt_components.into_iter().enumerate() {
        let info = opt_info.ok_or_else(|| {
            Error::Header(format!("Layer {layer_idx} missing component {comp_idx}"))
        })?;
        let &first_dim = info
            .shape
            .as_slice()
            .first()
            .ok_or_else(|| Error::Header("scalar shape".to_owned()))?;
        if first_dim == 0 {
            return Err(Error::Header(format!(
                "Tensor '{}' has 0 experts",
                info.name
            )));
        }
        if let Some(expected_e) = num_experts_opt {
            if first_dim != expected_e {
                return Err(Error::Header(format!(
                    "Layer {layer_idx} E mismatch: {expected_e} vs {first_dim}"
                )));
            }
        } else {
            num_experts_opt = Some(first_dim);
        }
        let total_comp_bytes = info.byte_size_u64();
        let e_u64 = first_dim as u64;
        if !total_comp_bytes.is_multiple_of(e_u64) {
            return Err(Error::Header(format!(
                "Tensor '{}' size not divisible by E={first_dim}",
                info.name
            )));
        }
        let slice_bytes = total_comp_bytes
            .checked_div(e_u64)
            .ok_or_else(|| Error::Header("zero experts".to_owned()))?;
        let bundle_slice_offset = raw_bundle_bytes;
        raw_bundle_bytes = raw_bundle_bytes
            .checked_add(slice_bytes)
            .ok_or_else(|| Error::Header("bundle size overflow".to_owned()))?;
        min_src = min_src.min(info.data_offsets.0);
        max_src = max_src.max(info.data_offsets.1);
        built_components.push(ExpertComponentSpec {
            component_idx: comp_idx,
            tensor_name: info.name,
            dtype: info.dtype,
            shape: info.shape,
            src_data_offsets: info.data_offsets,
            slice_bytes,
            bundle_slice_offset,
        });
    }

    let num_experts = num_experts_opt
        .ok_or_else(|| Error::Header(format!("Layer {layer_idx} has no components")))?;
    let aligned_bundle_bytes = align_up_u64(raw_bundle_bytes, EXPERT_BUNDLE_ALIGNMENT)
        .ok_or_else(|| Error::Header("Aligned bundle size overflow".to_owned()))?;
    let packed_layer_bytes = (num_experts as u64)
        .checked_mul(aligned_bundle_bytes)
        .ok_or_else(|| Error::Header("Packed layer size overflow".to_owned()))?;

    let exact_aligned = aligned_bundle_bytes == raw_bundle_bytes
        && min_src.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT)
        && max_src.saturating_sub(min_src) == packed_layer_bytes;

    let components_arr: [ExpertComponentSpec; EXPERT_BUNDLE_COMPONENT_COUNT] = built_components
        .try_into()
        .map_err(|_v| Error::Header("Component array conversion failed".to_owned()))?;
    let dst_end = min_src
        .checked_add(packed_layer_bytes)
        .ok_or_else(|| Error::Header("Layer destination end offset overflow".to_owned()))?;

    let plan = ExpertBundleLayerPlan {
        layer_idx,
        packed_tensor_name: format!("{prefix}.{PACKED_EXPERT_TENSOR_SUFFIX}"),
        layer_prefix: prefix,
        num_experts,
        raw_bundle_bytes,
        aligned_bundle_bytes,
        src_layer_span: (min_src, max_src),
        dst_data_offsets: (min_src, dst_end),
        components: components_arr,
    };
    Ok((plan, exact_aligned))
}

/// Build a deterministic [`ExpertBundleRepackPlan`] from a parsed `SEPARATE` [`Header`] (`L103.A.1`).
///
/// # Errors
/// Returns [`Error::Header`] if any MoE layer is missing one of its 9 component tensors,
/// has inconsistent expert counts `E`, or if offset arithmetic overflows.
pub fn build_expert_bundle_packed_plan(separate_header: &Header) -> Result<ExpertBundleRepackPlan> {
    let (layer_groups, raw_passthrough) = collect_separate_layer_groups(separate_header)?;

    // Check whether the source payload layout already satisfies 16 KiB layer & bundle alignment
    let mut layers = Vec::with_capacity(layer_groups.len());
    let mut can_preserve_exact_offsets = separate_header
        .payload_base_u64
        .is_multiple_of(EXPERT_BUNDLE_ALIGNMENT);

    for (layer_idx, (prefix, opt_components)) in layer_groups {
        let (layer_plan, exact_aligned) =
            build_single_layer_plan(layer_idx, prefix, opt_components)?;
        if !exact_aligned {
            can_preserve_exact_offsets = false;
        }
        layers.push(layer_plan);
    }

    // Ensure passthrough tensors are 16 KiB aligned and never sit inside a layer's source span on zero-shift path
    if can_preserve_exact_offsets {
        for pt in &raw_passthrough {
            if !pt.data_offsets.0.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT) {
                can_preserve_exact_offsets = false;
            }
            for layer in &layers {
                if pt.data_offsets.0 < layer.src_layer_span.1
                    && pt.data_offsets.1 > layer.src_layer_span.0
                {
                    can_preserve_exact_offsets = false;
                }
            }
        }
    }

    let mut passthrough_tensors = Vec::with_capacity(raw_passthrough.len());
    if can_preserve_exact_offsets {
        for info in raw_passthrough {
            passthrough_tensors.push(PassthroughTensorPlan {
                name: info.name,
                dtype: info.dtype,
                shape: info.shape,
                src_data_offsets: info.data_offsets,
                dst_data_offsets: info.data_offsets,
            });
        }
    } else {
        #[derive(Clone, Copy)]
        enum LayoutItem {
            Passthrough(usize),
            Layer(usize),
        }
        let mut items: Vec<(u64, LayoutItem)> =
            Vec::with_capacity(raw_passthrough.len() + layers.len());
        for (idx, info) in raw_passthrough.iter().enumerate() {
            items.push((info.data_offsets.0, LayoutItem::Passthrough(idx)));
            passthrough_tensors.push(PassthroughTensorPlan {
                name: info.name.clone(),
                dtype: info.dtype,
                shape: info.shape,
                src_data_offsets: info.data_offsets,
                dst_data_offsets: (0, 0),
            });
        }
        for (idx, layer) in layers.iter().enumerate() {
            items.push((layer.src_layer_span.0, LayoutItem::Layer(idx)));
        }
        items.sort_by_key(|(src_start, _)| *src_start);

        let mut cursor = 0u64;
        for (_, item) in items {
            let aligned_start = if cursor == 0 {
                0
            } else {
                align_up_u64(cursor, EXPERT_BUNDLE_ALIGNMENT)
                    .ok_or_else(|| Error::Header("Repack alignment overflow".to_owned()))?
            };
            match item {
                LayoutItem::Passthrough(idx) => {
                    let pt = passthrough_tensors
                        .get_mut(idx)
                        .ok_or_else(|| Error::Header("Passthrough index".to_owned()))?;
                    let len = pt.src_data_offsets.1.saturating_sub(pt.src_data_offsets.0);
                    let end = aligned_start
                        .checked_add(len)
                        .ok_or_else(|| Error::Header("Passthrough dst end overflow".to_owned()))?;
                    pt.dst_data_offsets = (aligned_start, end);
                    cursor = end;
                }
                LayoutItem::Layer(idx) => {
                    let layer = layers
                        .get_mut(idx)
                        .ok_or_else(|| Error::Header("Layer index".to_owned()))?;
                    let len = (layer.num_experts as u64)
                        .checked_mul(layer.aligned_bundle_bytes)
                        .ok_or_else(|| Error::Header("Layer dst length overflow".to_owned()))?;
                    let end = aligned_start
                        .checked_add(len)
                        .ok_or_else(|| Error::Header("Layer dst end overflow".to_owned()))?;
                    layer.dst_data_offsets = (aligned_start, end);
                    cursor = end;
                }
            }
        }
    }

    let plan = serialize_packed_plan_header(
        separate_header,
        can_preserve_exact_offsets,
        layers,
        passthrough_tensors,
    )?;
    if !plan.is_zero_shift_in_place() {
        build_relocation_moves(&plan)?;
    }
    Ok(plan)
}

fn serialize_packed_plan_header(
    separate_header: &Header,
    can_preserve_exact_offsets: bool,
    layers: Vec<ExpertBundleLayerPlan>,
    passthrough_tensors: Vec<PassthroughTensorPlan>,
) -> Result<ExpertBundleRepackPlan> {
    // Build serialized JSON header for the EXPERT_BUNDLE_PACKED file
    let mut metadata = separate_header.metadata.clone();
    metadata.insert(
        META_BUNDLE_LAYOUT_KEY.to_owned(),
        META_BUNDLE_LAYOUT_PACKED.to_owned(),
    );
    if let Some(first_layer) = layers.first() {
        metadata.insert(
            META_RAW_BUNDLE_BYTES_KEY.to_owned(),
            first_layer.raw_bundle_bytes.to_string(),
        );
        metadata.insert(
            META_ALIGNED_BUNDLE_BYTES_KEY.to_owned(),
            first_layer.aligned_bundle_bytes.to_string(),
        );
    }

    let mut root_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (k, v) in metadata {
        meta_obj.insert(k, serde_json::Value::String(v));
    }
    root_map.insert(
        METADATA_HEADER_KEY.to_owned(),
        serde_json::Value::Object(meta_obj),
    );

    for pt in &passthrough_tensors {
        let entry = RawHeaderTensorEntry {
            dtype: pt.dtype.as_safetensors_str(),
            shape: pt.shape.as_slice(),
            data_offsets: pt.dst_data_offsets.into(),
        };
        let val = serde_json::to_value(entry)
            .map_err(|e| Error::Header(format!("Serialize passthrough tensor entry: {e}")))?;
        root_map.insert(pt.name.clone(), val);
    }

    for layer in &layers {
        let bundle_usize = usize::try_from(layer.aligned_bundle_bytes)
            .map_err(|e| Error::Header(format!("Aligned bundle bytes usize overflow: {e}")))?;
        let shape_arr = [layer.num_experts, bundle_usize];
        let entry = RawHeaderTensorEntry {
            dtype: DType::U8.as_safetensors_str(),
            shape: &shape_arr,
            data_offsets: layer.dst_data_offsets.into(),
        };
        let val = serde_json::to_value(entry)
            .map_err(|e| Error::Header(format!("Serialize packed layer entry: {e}")))?;
        root_map.insert(layer.packed_tensor_name.clone(), val);
    }

    let mut json_bytes = serde_json::to_vec(&root_map)
        .map_err(|e| Error::Header(format!("Serialize packed header JSON: {e}")))?;
    let min_header_total = HEADER_LEN_PREFIX_BYTES
        .checked_add(json_bytes.len() as u64)
        .ok_or_else(|| Error::Header("Packed header byte length overflow".to_owned()))?;
    let min_separate_aligned =
        align_up_u64(separate_header.payload_base_u64, EXPERT_BUNDLE_ALIGNMENT)
            .ok_or_else(|| Error::Header("Separate payload base alignment overflow".to_owned()))?;
    let mut packed_payload_base = align_up_u64(min_header_total, EXPERT_BUNDLE_ALIGNMENT)
        .ok_or_else(|| Error::Header("Packed payload base alignment overflow".to_owned()))?
        .max(min_separate_aligned);
    if can_preserve_exact_offsets && packed_payload_base <= separate_header.payload_base_u64 {
        packed_payload_base = separate_header.payload_base_u64;
    }

    let target_json_len = usize::try_from(packed_payload_base - HEADER_LEN_PREFIX_BYTES)
        .map_err(|e| Error::Header(format!("Target JSON length conversion: {e}")))?;
    json_bytes.resize(target_json_len, HEADER_PAD_BYTE);

    let mut packed_header_bytes = Vec::with_capacity(8 + json_bytes.len());
    packed_header_bytes.extend_from_slice(&(target_json_len as u64).to_le_bytes());
    packed_header_bytes.extend_from_slice(&json_bytes);

    let max_src_end = separate_header
        .tensor_infos
        .values()
        .fold(0u64, |acc, t| acc.max(t.data_offsets.1));
    let separate_total_bytes = separate_header
        .payload_base_u64
        .checked_add(max_src_end)
        .ok_or_else(|| Error::Header("Separate total file size overflow".to_owned()))?;

    let max_dst_end = layers
        .iter()
        .map(|l| l.dst_data_offsets.1)
        .chain(passthrough_tensors.iter().map(|p| p.dst_data_offsets.1))
        .fold(0u64, u64::max);
    let packed_total_bytes = packed_payload_base
        .checked_add(max_dst_end)
        .ok_or_else(|| Error::Header("Packed total file size overflow".to_owned()))?;

    Ok(ExpertBundleRepackPlan {
        separate_payload_base: separate_header.payload_base_u64,
        separate_total_bytes,
        packed_header_bytes,
        packed_payload_base,
        packed_total_bytes,
        layers,
        passthrough_tensors,
    })
}

struct RepackSession<'a> {
    file: &'a fs::File,
    wal_file: &'a fs::File,
    existing_wal: Option<WalRecord>,
    resume_point: Option<(usize, usize, usize)>,
    options: &'a RepackInPlaceOptions,
    slot_stride: u64,
    max_wal_bytes: u64,
    max_chunk: u64,
    next_seq: u64,
    peak_wal_bytes: u64,
    steps_executed: usize,
    total_cycles_executed: usize,
}

impl RepackSession<'_> {
    fn alloc_seq(&mut self) -> Result<u64> {
        let seq = self.next_seq;
        self.next_seq = seq
            .checked_add(1)
            .ok_or_else(|| Error::Header("WAL sequence overflow".to_owned()))?;
        Ok(seq)
    }

    fn execute_relocation(&mut self, plan: &ExpertBundleRepackPlan) -> Result<()> {
        let mut ctx = RelocationCtx {
            file: self.file,
            wal_file: self.wal_file,
            existing_wal: self.existing_wal.as_ref(),
            options: self.options,
            slot_stride: self.slot_stride,
            max_wal_bytes: self.max_wal_bytes,
            max_chunk: self.max_chunk,
            next_seq: &mut self.next_seq,
            peak_wal_bytes: &mut self.peak_wal_bytes,
            steps_executed: &mut self.steps_executed,
        };
        execute_relocation_and_padding(&mut ctx, plan)
    }

    fn execute_layer(
        &mut self,
        l_pos: usize,
        layer: &ExpertBundleLayerPlan,
        plan: &ExpertBundleRepackPlan,
    ) -> Result<()> {
        if self
            .resume_point
            .is_some_and(|(res_layer, _, _)| l_pos < res_layer)
        {
            return Ok(());
        }
        let unit_bytes = if let Some((res_layer, _, _)) = self.resume_point
            && l_pos == res_layer
            && let Some(wal_rec) = &self.existing_wal
            && wal_rec.phase == WAL_PHASE_CYCLE
        {
            let recorded_unit = u64::from(wal_rec.unit_bytes);
            if recorded_unit == 0 {
                return Err(Error::Header(
                    "Invalid zero unit_bytes in .repack.wal cycle record".to_owned(),
                ));
            }
            recorded_unit
        } else {
            choose_cycle_unit_bytes(layer, self.slot_stride)
        };
        let u_usize = usize::try_from(unit_bytes)
            .map_err(|e| Error::Header(format!("unit_bytes conversion: {e}")))?;
        let cycles = decompose_layer_cycles(layer, unit_bytes)?;
        let layer_file_base = plan
            .packed_payload_base
            .checked_add(layer.dst_data_offsets.0)
            .ok_or_else(|| Error::Header("Layer file base offset overflow".to_owned()))?;

        for (c_idx, cycle) in cycles.iter().enumerate() {
            self.execute_cycle(
                (l_pos, c_idx),
                cycle,
                layer_file_base,
                (unit_bytes, u_usize),
                plan,
            )?;
        }
        Ok(())
    }

    fn execute_cycle(
        &mut self,
        (l_pos, c_idx): (usize, usize),
        cycle: &[usize],
        layer_file_base: u64,
        (unit_bytes, u_usize): (u64, usize),
        plan: &ExpertBundleRepackPlan,
    ) -> Result<()> {
        self.total_cycles_executed += 1;
        let (cycle_len, mut start_step) = (cycle.len(), 1usize);
        let mut leader_buf = vec![0u8; u_usize];

        if let Some((res_layer, res_cycle, res_step)) = self.resume_point
            && l_pos == res_layer
        {
            if c_idx < res_cycle {
                return Ok(());
            }
            if c_idx == res_cycle
                && let Some(wal_rec) = &self.existing_wal
                && wal_rec.phase == WAL_PHASE_CYCLE
            {
                if wal_rec.leader_block.len() != u_usize || wal_rec.payload_block.len() != u_usize {
                    return Err(Error::Header(
                        "WAL cycle block length mismatches unit_bytes".to_owned(),
                    ));
                }
                leader_buf.clone_from(&wal_rec.leader_block);
                let replay_off = layer_file_base + u64::from(wal_rec.dst_block_idx) * unit_bytes;
                write_at_all(self.file, replay_off, &wal_rec.payload_block)?;
                start_step = (res_step + 1).max(1);
            }
        }

        if start_step == 1 {
            let &leader_block_idx = cycle
                .first()
                .ok_or_else(|| Error::Header("empty cycle".to_owned()))?;
            read_at_exact(
                self.file,
                layer_file_base + (leader_block_idx as u64) * unit_bytes,
                &mut leader_buf,
            )?;
        }

        let mut payload_buf = vec![0u8; u_usize];
        for step in start_step..=cycle_len {
            let (dst_block_idx, payload_slice): (usize, &[u8]) = if step < cycle_len {
                let src_pos = cycle_len - step;
                let &src_blk = cycle
                    .get(src_pos)
                    .ok_or_else(|| Error::Header("cycle src_pos".to_owned()))?;
                let &dst_blk = cycle
                    .get((src_pos + 1).rem_euclid(cycle_len))
                    .ok_or_else(|| Error::Header("cycle dst_pos".to_owned()))?;
                read_at_exact(
                    self.file,
                    layer_file_base + (src_blk as u64) * unit_bytes,
                    &mut payload_buf,
                )?;
                (dst_blk, &payload_buf)
            } else {
                let &dst_blk = cycle
                    .get(1)
                    .ok_or_else(|| Error::Header("cycle index 1".to_owned()))?;
                (dst_blk, &leader_buf)
            };

            let to_u32 = |v: usize| u32::try_from(v).map_err(|e| Error::Header(e.to_string()));
            let seq = self.alloc_seq()?;
            let wal_rec = WalRecord {
                seq,
                slot_stride: self.slot_stride,
                max_wal_bytes: self.max_wal_bytes,
                max_chunk: self.max_chunk,
                phase: WAL_PHASE_CYCLE,
                layer_idx: to_u32(l_pos)?,
                cycle_idx: to_u32(c_idx)?,
                step_idx: to_u32(step)?,
                dst_block_idx: to_u32(dst_block_idx)?,
                unit_bytes: u32::try_from(unit_bytes).map_err(|e| Error::Header(e.to_string()))?,
                relocate_dst_offset: 0,
                packed_payload_base: plan.packed_payload_base,
                packed_total_bytes: plan.packed_total_bytes,
                leader_block: leader_buf.clone(),
                payload_block: payload_slice.to_vec(),
            };
            self.peak_wal_bytes = self
                .peak_wal_bytes
                .max(write_wal_record(self.wal_file, &wal_rec)?);
            write_at_all(
                self.file,
                layer_file_base + (dst_block_idx as u64) * unit_bytes,
                payload_slice,
            )?;
            self.steps_executed += 1;

            if self
                .options
                .crash_after_wal_steps
                .is_some_and(|lim| self.steps_executed >= lim)
            {
                self.file.sync_data()?;
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "simulated mid-layer crash after WAL step",
                )));
            }
        }
        Ok(())
    }

    fn commit_journaled_header(
        &mut self,
        plan: &ExpertBundleRepackPlan,
        compact_hdr: Vec<u8>,
    ) -> Result<()> {
        let hdr_len_u32 =
            u32::try_from(compact_hdr.len()).map_err(|e| Error::Header(e.to_string()))?;
        let seq = self.alloc_seq()?;
        let hdr_wal = WalRecord {
            seq,
            slot_stride: self.slot_stride,
            max_wal_bytes: self.max_wal_bytes,
            max_chunk: self.max_chunk,
            phase: WAL_PHASE_HEADER,
            layer_idx: 0,
            cycle_idx: 0,
            step_idx: 0,
            dst_block_idx: 0,
            unit_bytes: hdr_len_u32,
            relocate_dst_offset: 0,
            packed_payload_base: plan.packed_payload_base,
            packed_total_bytes: plan.packed_total_bytes,
            leader_block: Vec::new(),
            payload_block: compact_hdr,
        };
        self.peak_wal_bytes = self
            .peak_wal_bytes
            .max(write_wal_record(self.wal_file, &hdr_wal)?);
        self.steps_executed += 1;
        if self
            .options
            .crash_after_wal_steps
            .is_some_and(|lim| self.steps_executed >= lim)
        {
            let torn_prefix = [0xFFu8; TORN_HEADER_FAULT_PREFIX_BYTES];
            write_at_all(self.file, 0, &torn_prefix)?;
            self.file.sync_data()?;
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "simulated header commit crash after WAL step",
            )));
        }
        write_at_all(self.file, 0, &plan.packed_header_bytes)?;
        self.file.set_len(plan.packed_total_bytes)?;
        self.file.sync_all()?;
        Ok(())
    }
}

/// Transpose an on-disk `SEPARATE` `[9, E, slice_k]` `.safetensors` file in-place into
/// `EXPERT_BUNDLE_PACKED` `[E, BUNDLE_BYTES]` using Cycle-Leader Permutation backed by `.repack.wal`.
///
/// # Errors
///
/// Returns [`Error`] on header parse failure, I/O error, or corrupted WAL state.
pub fn repack_safetensors_in_place(path: impl AsRef<Path>) -> Result<RepackInPlaceReceipt> {
    repack_safetensors_in_place_with_options(path, &RepackInPlaceOptions::default())
}

/// Transpose an on-disk `SEPARATE` `.safetensors` file in-place with explicit [`RepackInPlaceOptions`].
///
/// # Errors
/// Returns [`Error`] on header parse failure, I/O error, or when `crash_after_wal_steps` triggers.
pub fn repack_safetensors_in_place_with_options(
    path: impl AsRef<Path>,
    options: &RepackInPlaceOptions,
) -> Result<RepackInPlaceReceipt> {
    let path = path.as_ref();
    let wal_path = PathBuf::from(format!("{}{REPACK_WAL_SUFFIX}", path.display()));
    let existing_wal = read_wal_record(&wal_path)?;
    let recovered_from_wal = existing_wal.is_some();
    let (plan, initial_file_bytes, peak_wal_bytes, total_cycles_executed) = {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        if let Some(ref wal_rec) = existing_wal
            && wal_rec.phase == WAL_PHASE_HEADER
        {
            let full_header =
                decode_compact_packed_header(&wal_rec.payload_block, wal_rec.packed_payload_base)?;
            write_at_all(&file, 0, &full_header)?;
            file.set_len(wal_rec.packed_total_bytes)?;
            file.sync_all()?;
        }
        let initial_file_bytes = file.metadata()?.len();
        let parsed_header = read_file_header(&file, initial_file_bytes)?;
        if parsed_header
            .metadata
            .get(META_BUNDLE_LAYOUT_KEY)
            .is_some_and(|v| v == META_BUNDLE_LAYOUT_PACKED)
        {
            let recorded_wal_bytes = if wal_path.exists() {
                let len = fs::metadata(&wal_path)?.len();
                fs::remove_file(&wal_path)?;
                len
            } else {
                0
            };
            let sha256_hex = compute_file_sha256_hex(path)?;
            let peak_total_disk_bytes = initial_file_bytes.saturating_add(recorded_wal_bytes);
            let peak_disk_overhead_ratio = if initial_file_bytes > 0 {
                u64_to_f64(peak_total_disk_bytes)? / u64_to_f64(initial_file_bytes)?
            } else {
                1.0
            };
            return Ok(RepackInPlaceReceipt {
                file_bytes: initial_file_bytes,
                peak_wal_bytes: recorded_wal_bytes,
                peak_total_disk_bytes,
                peak_disk_overhead_ratio,
                layers_repacked: 0,
                cycles_executed: 0,
                recovered_from_wal,
                sha256_hex,
            });
        }
        let plan = build_expert_bundle_packed_plan(&parsed_header)?;
        let compact_hdr = encode_compact_packed_header(&plan.packed_header_bytes)?;
        let work_bytes = initial_file_bytes.max(plan.packed_total_bytes);
        if work_bytes > initial_file_bytes {
            file.set_len(work_bytes)?;
        }
        let (slot_stride, max_wal_bytes, max_chunk, next_seq) =
            if let Some(ref wal_rec) = existing_wal {
                let next = wal_rec
                    .seq
                    .checked_add(1)
                    .ok_or_else(|| Error::Header("WAL sequence overflow".to_owned()))?;
                (
                    wal_rec.slot_stride,
                    wal_rec.max_wal_bytes,
                    wal_rec.max_chunk,
                    next,
                )
            } else {
                let raw_budget = plan
                    .separate_total_bytes
                    .saturating_mul(options.max_wal_fraction_bps)
                    .checked_div(BPS_DENOMINATOR)
                    .ok_or_else(|| Error::Header("WAL BPS denominator is zero".to_owned()))?;
                let min_hdr_slot = (WAL_HEADER_BYTES as u64)
                    .checked_add(compact_hdr.len() as u64)
                    .ok_or_else(|| Error::Header("WAL header slot overflow".to_owned()))?;
                let min_cycle_slot = (WAL_HEADER_BYTES as u64) + MIN_WAL_CYCLE_SLOT_TAIL_BYTES;
                let stride = (raw_budget >> 1).max(min_cycle_slot).max(min_hdr_slot);
                let total_wal = stride
                    .checked_mul(2)
                    .ok_or_else(|| Error::Header("WAL 2-slot size overflow".to_owned()))?;
                let chunk = stride.saturating_sub(WAL_HEADER_BYTES as u64).max(1);
                (stride, total_wal, chunk, 1u64)
            };

        let wal_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&wal_path)?;
        if existing_wal.is_none() {
            wal_file.set_len(max_wal_bytes)?;
            wal_file.sync_data()?;
        }
        let peak_wal_bytes = wal_file.metadata()?.len();
        let resume_point = existing_wal
            .as_ref()
            .filter(|w| w.phase == WAL_PHASE_CYCLE)
            .map(|w| {
                (
                    w.layer_idx as usize,
                    w.cycle_idx as usize,
                    w.step_idx as usize,
                )
            });
        let mut session = RepackSession {
            file: &file,
            wal_file: &wal_file,
            existing_wal,
            resume_point,
            options,
            slot_stride,
            max_wal_bytes,
            max_chunk,
            next_seq,
            peak_wal_bytes,
            steps_executed: 0,
            total_cycles_executed: 0,
        };

        if !plan.is_zero_shift_in_place() {
            session.execute_relocation(&plan)?;
        }

        for (l_pos, layer) in plan.layers.iter().enumerate() {
            session.execute_layer(l_pos, layer, &plan)?;
        }
        session.commit_journaled_header(&plan, compact_hdr)?;
        let (peak_wal_bytes, total_cycles_executed) =
            (session.peak_wal_bytes, session.total_cycles_executed);
        (
            plan,
            initial_file_bytes,
            peak_wal_bytes,
            total_cycles_executed,
        )
    };
    if wal_path.exists() {
        fs::remove_file(&wal_path)?;
    }

    let sha256_hex = compute_file_sha256_hex(path)?;
    let peak_total_disk_bytes = plan.packed_total_bytes.saturating_add(peak_wal_bytes);
    let peak_disk_overhead_ratio = if initial_file_bytes > 0 {
        u64_to_f64(peak_total_disk_bytes)? / u64_to_f64(initial_file_bytes)?
    } else {
        1.0
    };
    Ok(RepackInPlaceReceipt {
        file_bytes: plan.packed_total_bytes,
        peak_wal_bytes,
        peak_total_disk_bytes,
        peak_disk_overhead_ratio,
        layers_repacked: plan.layers.len(),
        cycles_executed: total_cycles_executed,
        recovered_from_wal,
        sha256_hex,
    })
}
