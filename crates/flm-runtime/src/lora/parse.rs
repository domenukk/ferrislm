//! `SafeTensors` and PEFT `adapter_config.json` parsing into validated [`LoraLowRankPair`]s.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use flm_common::{Error, Result};
use flm_model::{
    LoraActivation,
    modules::lora::{
        CANONICAL_LM_HEAD_TARGET, FORBIDDEN_EXPERTS_SUBSTR, LoraMatrixRole, META_KEY_ALPHA,
        META_KEY_LORA_ALPHA, META_KEY_R, META_KEY_RANK, MODEL_LAYERS_PREFIX,
        decode_lora_float_bytes, lora_safetensors_dtype_bytes, parse_peft_lora_tensor_name,
    },
    parse_lora_activation_from_adapter_config_json, parse_lora_activation_from_safetensors,
};
use serde::Deserialize;

use super::low_rank::{
    DEFAULT_BASE_LORA_SCALE, LoraLowRankPair, LoraLowRankSpec, LoraProjectionKind, rank_to_f32,
};
use crate::prefix_cache::radix::sha256_digest;

const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
const SAFETENSORS_METADATA_KEY: &str = "__metadata__";
const MATRIX_NDIM: usize = 2;
const EXPECTED_OFFSET_PAIR_LEN: usize = 2;

const DIGEST_DOMAIN_TAG: &[u8] = b"flm.lora.adapter.v2:";
const ACTIVATION_TAG_ALWAYS: u8 = 0;
const ACTIVATION_TAG_AFTER_INVOCATION: u8 = 1;

#[derive(Debug, Deserialize)]
struct SafetensorsTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SafetensorsHeaderEntry {
    Tensor(SafetensorsTensorHeader),
    Metadata(BTreeMap<String, String>),
}

#[derive(Debug, Default, Deserialize)]
struct PeftAdapterConfigJson {
    #[serde(default)]
    r: Option<usize>,
    #[serde(default)]
    lora_alpha: Option<f32>,
    #[serde(default)]
    target_modules: Vec<String>,
}

#[derive(Debug)]
struct DecodedMatrix {
    raw_name: String,
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

#[derive(Debug, Default)]
struct PendingPair {
    down_a: Option<DecodedMatrix>,
    up_b: Option<DecodedMatrix>,
}

pub(super) struct ParsedAdapterArtifact {
    pub(super) pairs: Vec<LoraLowRankPair>,
    pub(super) activation: LoraActivation,
    pub(super) rank: usize,
    pub(super) lora_alpha: f32,
    pub(super) target_layers: Vec<usize>,
    pub(super) target_modules: Vec<String>,
    pub(super) total_weight_bytes: usize,
    pub(super) tensor_l2_norm: f64,
    pub(super) raw_file_sha256: [u8; 32],
}

fn validate_safetensors_header_offsets(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let prefix = flm_safetensors::SafetensorsHeaderPrefix::parse_prefix(bytes).map_err(|err| {
        Error::Config(format!(
            "Truncated safetensors file (fewer than 8 header length bytes): {err}"
        ))
    })?;
    let header_len_u64 = prefix.header_json_len();
    let header_len = usize::try_from(header_len_u64).map_err(|err| {
        Error::Config(format!(
            "Invalid safetensors header length {header_len_u64}: {err}"
        ))
    })?;
    let data_start = flm_safetensors::SAFETENSORS_HEADER_LEN_PREFIX_BYTES
        .checked_add(header_len)
        .ok_or_else(|| Error::Config("Safetensors header length overflow".to_owned()))?;
    let Some(header_slice) =
        bytes.get(flm_safetensors::SAFETENSORS_HEADER_LEN_PREFIX_BYTES..data_start)
    else {
        return Err(Error::Config(format!(
            "Truncated safetensors header: declared {header_len} bytes, file size is {}",
            bytes.len()
        )));
    };
    let data_region_len = bytes.len().saturating_sub(data_start);
    let entries: BTreeMap<String, SafetensorsHeaderEntry> = serde_json::from_slice(header_slice)
        .map_err(|err| Error::Config(format!("Invalid safetensors JSON header: {err}")))?;

    let mut metadata = BTreeMap::new();
    for (key, entry) in entries {
        if key == SAFETENSORS_METADATA_KEY {
            if let SafetensorsHeaderEntry::Metadata(map) = entry {
                metadata = map;
            }
            continue;
        }
        let SafetensorsHeaderEntry::Tensor(tensor) = entry else {
            return Err(Error::Config(format!(
                "LoRA tensor '{key}' has malformed header descriptor"
            )));
        };
        if tensor.data_offsets.len() != EXPECTED_OFFSET_PAIR_LEN {
            return Err(Error::Config(format!(
                "LoRA tensor '{key}' invalid data_offsets length {}",
                tensor.data_offsets.len()
            )));
        }
        let &[start, end] = tensor.data_offsets.as_slice() else {
            return Err(Error::Config(format!(
                "LoRA tensor '{key}' missing start/end data_offsets"
            )));
        };
        if start > end || end > data_region_len {
            return Err(Error::Config(format!(
                "Truncated safetensors tensor '{key}': offsets [{start}, {end}] exceed data region length {data_region_len}"
            )));
        }
        let elem_bytes = lora_safetensors_dtype_bytes(&tensor.dtype)?;
        let mut num_elems = 1_usize;
        for &dim in &tensor.shape {
            num_elems = num_elems.checked_mul(dim).ok_or_else(|| {
                Error::InvalidShape(format!("LoRA tensor '{key}' shape product overflow"))
            })?;
        }
        let expected_bytes = num_elems.checked_mul(elem_bytes).ok_or_else(|| {
            Error::InvalidShape(format!("LoRA tensor '{key}' byte length overflow"))
        })?;
        let slice_len = end.saturating_sub(start);
        if slice_len != expected_bytes {
            return Err(Error::Config(format!(
                "Invalid safetensors tensor '{key}': byte slice has {slice_len} bytes, shape {:?} ({}) requires {expected_bytes} bytes",
                tensor.shape, tensor.dtype
            )));
        }
    }
    Ok(metadata)
}

fn classify_canonical_target(target: &str) -> Result<LoraProjectionKind> {
    if target.contains(FORBIDDEN_EXPERTS_SUBSTR) {
        return Err(Error::Tensor(format!(
            "Forbidden LoRA target '{target}': hot-swap inference LoRA must not target expert projections"
        )));
    }
    if target == CANONICAL_LM_HEAD_TARGET {
        return Ok(LoraProjectionKind::LmHead);
    }
    let Some(rest) = target.strip_prefix(MODEL_LAYERS_PREFIX) else {
        return Err(Error::Config(format!(
            "Unsupported LoRA target '{target}': expected 'model.layers.<idx>.<submodule>.<proj>' or 'lm_head'"
        )));
    };
    let (layer_str, after_layer) = rest.split_once('.').ok_or_else(|| {
        Error::Config(format!(
            "Malformed layer LoRA target '{target}': missing submodule after layer index"
        ))
    })?;
    let layer_idx = layer_str.parse::<usize>().map_err(|err| {
        Error::Config(format!(
            "Invalid layer index '{layer_str}' in LoRA target '{target}': {err}"
        ))
    })?;
    let (submodule, module) = after_layer.rsplit_once('.').ok_or_else(|| {
        Error::Config(format!(
            "Malformed layer LoRA target '{target}': expected '<submodule>.<module>'"
        ))
    })?;
    if submodule.is_empty() || module.is_empty() {
        return Err(Error::Config(format!(
            "Malformed layer LoRA target '{target}': empty submodule or module name"
        )));
    }
    Ok(LoraProjectionKind::LayerProjection {
        layer_idx,
        submodule: submodule.to_owned(),
        module: module.to_owned(),
    })
}

fn read_optional_adapter_config(
    resolved_path: &Path,
    activation: &mut LoraActivation,
) -> Result<(Option<usize>, Option<f32>, Vec<String>)> {
    let Some(cfg_path) = resolved_path
        .parent()
        .map(|parent| parent.join(ADAPTER_CONFIG_FILENAME))
    else {
        return Ok((None, None, Vec::new()));
    };
    if !cfg_path.is_file() {
        return Ok((None, None, Vec::new()));
    }
    let raw_cfg = std::fs::read_to_string(&cfg_path).map_err(|err| {
        Error::Config(format!(
            "Failed to read adapter_config.json at {}: {err}",
            cfg_path.display()
        ))
    })?;
    if !activation.is_after_invocation() {
        *activation = parse_lora_activation_from_adapter_config_json(raw_cfg.as_bytes())
            .map_err(|err| Error::Config(format!("Invalid aLoRA adapter_config.json: {err}")))?;
    }
    let parsed: PeftAdapterConfigJson = serde_json::from_str(&raw_cfg).map_err(|err| {
        Error::Config(format!(
            "Invalid adapter_config.json at {}: {err}",
            cfg_path.display()
        ))
    })?;
    if parsed.r == Some(0) {
        return Err(Error::InvalidShape(format!(
            "adapter_config.json at {} declares invalid LoRA rank r = 0",
            cfg_path.display()
        )));
    }
    if let Some(alpha) = parsed.lora_alpha
        && !alpha.is_finite()
    {
        return Err(Error::Config(format!(
            "adapter_config.json at {} declares non-finite lora_alpha {alpha}",
            cfg_path.display()
        )));
    }
    Ok((parsed.r, parsed.lora_alpha, parsed.target_modules))
}

fn parse_metadata_rank_and_alpha(
    meta: &BTreeMap<String, String>,
) -> Result<(Option<usize>, Option<f32>)> {
    let raw_rank = meta.get(META_KEY_R).or_else(|| meta.get(META_KEY_RANK));
    let meta_rank = match raw_rank {
        Some(text) => {
            let parsed = text.trim().parse::<usize>().map_err(|err| {
                Error::Config(format!(
                    "Invalid LoRA rank '{text}' in safetensors metadata: {err}"
                ))
            })?;
            if parsed == 0 {
                return Err(Error::InvalidShape(
                    "Safetensors metadata declares invalid LoRA rank 0".to_owned(),
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    let raw_alpha = meta
        .get(META_KEY_LORA_ALPHA)
        .or_else(|| meta.get(META_KEY_ALPHA));
    let meta_alpha = match raw_alpha {
        Some(text) => {
            let parsed = text.trim().parse::<f32>().map_err(|err| {
                Error::Config(format!(
                    "Invalid LoRA alpha '{text}' in safetensors metadata: {err}"
                ))
            })?;
            if !parsed.is_finite() {
                return Err(Error::Config(format!(
                    "Safetensors metadata declares non-finite LoRA alpha {parsed}"
                )));
            }
            Some(parsed)
        }
        None => None,
    };
    Ok((meta_rank, meta_alpha))
}

pub(super) fn parse_adapter_safetensors(
    resolved_path: &Path,
    explicit_target_layers: Vec<usize>,
) -> Result<ParsedAdapterArtifact> {
    let bytes = std::fs::read(resolved_path).map_err(|err| {
        Error::Config(format!(
            "Failed to read LoRA adapter at {}: {err}",
            resolved_path.display()
        ))
    })?;
    let raw_file_sha256 = sha256_digest(&bytes);
    let header_meta = validate_safetensors_header_offsets(&bytes)?;
    let safetensors = flm_safetensors::SafeTensors::from_bytes(&bytes).map_err(|err| {
        Error::Config(format!(
            "Failed to parse LoRA safetensors at {}: {err}",
            resolved_path.display()
        ))
    })?;

    let mut activation = parse_lora_activation_from_safetensors(&safetensors)
        .map_err(|err| Error::Config(format!("Invalid aLoRA safetensors metadata: {err}")))?;
    let (meta_rank, meta_alpha) = parse_metadata_rank_and_alpha(&header_meta)?;
    let (cfg_rank, cfg_alpha, cfg_targets) =
        read_optional_adapter_config(resolved_path, &mut activation)?;
    let declared_rank = cfg_rank.or(meta_rank);
    let declared_alpha = cfg_alpha.or(meta_alpha);

    let (pending, total_weight_bytes, sum_sq) = collect_pending_pairs(&safetensors)?;
    if pending.is_empty() {
        return Err(Error::Config(
            "LoRA safetensors contains zero tensors".to_owned(),
        ));
    }

    let mut pairs = Vec::with_capacity(pending.len());
    let mut inferred_layers = BTreeSet::new();
    let mut inferred_targets = BTreeSet::new();
    let mut first_rank: Option<usize> = None;
    let mut first_alpha: Option<f32> = None;

    for (target, entry) in pending {
        let pair = finalize_pending_pair(target, entry, declared_rank, declared_alpha)?;
        match &pair.kind {
            LoraProjectionKind::LayerProjection {
                layer_idx, module, ..
            } => {
                inferred_layers.insert(*layer_idx);
                inferred_targets.insert(module.clone());
            }
            LoraProjectionKind::LmHead => {
                inferred_targets.insert(CANONICAL_LM_HEAD_TARGET.to_owned());
            }
        }
        first_rank.get_or_insert(pair.rank);
        first_alpha.get_or_insert(pair.lora_alpha);
        pairs.push(pair);
    }

    let Some(rank) = declared_rank.or(first_rank) else {
        return Err(Error::InvalidShape(
            "LoRA adapter contains no valid low-rank pairs".to_owned(),
        ));
    };
    let default_alpha = DEFAULT_BASE_LORA_SCALE * rank_to_f32(rank)?;
    let lora_alpha = declared_alpha.or(first_alpha).unwrap_or(default_alpha);
    let target_modules = if cfg_targets.is_empty() {
        inferred_targets.into_iter().collect()
    } else {
        cfg_targets
    };
    let target_layers = if explicit_target_layers.is_empty() {
        inferred_layers.into_iter().collect()
    } else {
        explicit_target_layers
    };

    Ok(ParsedAdapterArtifact {
        pairs,
        activation,
        rank,
        lora_alpha,
        target_layers,
        target_modules,
        total_weight_bytes,
        tensor_l2_norm: sum_sq.sqrt(),
        raw_file_sha256,
    })
}

fn collect_pending_pairs(
    safetensors: &flm_safetensors::SafeTensors,
) -> Result<(BTreeMap<String, PendingPair>, usize, f64)> {
    let mut pending: BTreeMap<String, PendingPair> = BTreeMap::new();
    let mut total_weight_bytes = 0_usize;
    let mut sum_sq = 0.0_f64;

    for tensor_name in safetensors.tensor_names() {
        let desc = safetensors.desc(tensor_name).ok_or_else(|| {
            Error::Config(format!("Missing tensor description for '{tensor_name}'"))
        })?;
        if desc.shape.len() != MATRIX_NDIM {
            return Err(Error::InvalidShape(format!(
                "LoRA tensor '{tensor_name}' must be rank-2, got shape {:?}",
                desc.shape
            )));
        }
        let &[rows, cols] = desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "LoRA tensor '{tensor_name}' must have 2 dimensions"
            )));
        };
        if rows == 0 || cols == 0 {
            return Err(Error::InvalidShape(format!(
                "LoRA tensor '{tensor_name}' has zero-sized shape [{rows}, {cols}]"
            )));
        }
        let tensor_bytes = safetensors.bytes(tensor_name).map_err(|err| {
            Error::Config(format!(
                "LoRA tensor '{tensor_name}' byte slice invalid: {err}"
            ))
        })?;
        if tensor_bytes.is_empty() {
            return Err(Error::Config(format!(
                "LoRA tensor '{tensor_name}' payload is empty"
            )));
        }
        let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
            Error::InvalidShape(format!("LoRA tensor '{tensor_name}' element overflow"))
        })?;
        let values = decode_lora_float_bytes(tensor_name, desc.dtype, tensor_bytes)?;
        if values.len() != expected_elems {
            return Err(Error::InvalidShape(format!(
                "LoRA tensor '{tensor_name}' decoded {} elements, expected {expected_elems}",
                values.len()
            )));
        }
        for &val in &values {
            if !val.is_finite() {
                return Err(Error::Config(format!(
                    "LoRA tensor '{tensor_name}' contains non-finite value {val}"
                )));
            }
            let wide = f64::from(val);
            sum_sq += wide * wide;
        }
        total_weight_bytes = total_weight_bytes.saturating_add(tensor_bytes.len());

        let (canonical_target, role) = parse_peft_lora_tensor_name(tensor_name)?;
        let slot = pending.entry(canonical_target.clone()).or_default();
        let matrix = DecodedMatrix {
            raw_name: tensor_name.to_owned(),
            rows,
            cols,
            values,
        };
        match role {
            LoraMatrixRole::DownA => {
                if slot.down_a.is_some() {
                    return Err(Error::Config(format!(
                        "Duplicate lora_A tensor '{tensor_name}' for target '{canonical_target}'"
                    )));
                }
                slot.down_a = Some(matrix);
            }
            LoraMatrixRole::UpB => {
                if slot.up_b.is_some() {
                    return Err(Error::Config(format!(
                        "Duplicate lora_B tensor '{tensor_name}' for target '{canonical_target}'"
                    )));
                }
                slot.up_b = Some(matrix);
            }
        }
    }
    Ok((pending, total_weight_bytes, sum_sq))
}

fn finalize_pending_pair(
    target: String,
    entry: PendingPair,
    declared_rank: Option<usize>,
    declared_alpha: Option<f32>,
) -> Result<LoraLowRankPair> {
    let down_a = entry.down_a.ok_or_else(|| {
        Error::InvalidShape(format!(
            "LoRA target '{target}' has lora_B without a matching lora_A matrix"
        ))
    })?;
    let up_b = entry.up_b.ok_or_else(|| {
        Error::InvalidShape(format!(
            "LoRA target '{target}' ('{}') is missing its matching lora_B matrix",
            down_a.raw_name
        ))
    })?;
    let rank_a = down_a.rows;
    let in_features = down_a.cols;
    let out_features = up_b.rows;
    let rank_b = up_b.cols;
    if rank_a != rank_b {
        return Err(Error::InvalidShape(format!(
            "LoRA rank mismatch for '{target}': '{}' is [{rank_a}, {in_features}] but '{}' is [{out_features}, {rank_b}]",
            down_a.raw_name, up_b.raw_name
        )));
    }
    if let Some(expected_r) = declared_rank
        && rank_a != expected_r
    {
        return Err(Error::InvalidShape(format!(
            "LoRA target '{target}' has tensor rank {rank_a}, declared config rank is {expected_r}"
        )));
    }
    let kind = classify_canonical_target(&target)?;
    let rank_f32 = rank_to_f32(rank_a)?;
    let lora_alpha = declared_alpha.unwrap_or(DEFAULT_BASE_LORA_SCALE * rank_f32);
    LoraLowRankPair::new(LoraLowRankSpec {
        target,
        kind,
        rank: rank_a,
        in_features,
        out_features,
        lora_alpha,
        lora_a: down_a.values,
        lora_b: up_b.values,
    })
}

/// Compute a canonical 32-byte SHA-256 content/configuration digest for an adapter artifact.
///
/// Any change to the raw `.safetensors` weights, `rank`, `lora_alpha`, `target_layers`, or
/// [`LoraActivation`] produces a distinct digest — even when reloaded under the exact same name.
#[must_use]
pub(super) fn compute_adapter_content_digest(
    raw_file_sha256: &[u8; 32],
    rank: usize,
    lora_alpha: f32,
    target_layers: &[usize],
    activation: &LoraActivation,
) -> [u8; 32] {
    let normalized_alpha = if lora_alpha == 0.0 {
        0.0_f32.to_bits()
    } else {
        lora_alpha.to_bits()
    };
    let mut sorted_layers = target_layers.to_vec();
    sorted_layers.sort_unstable();
    sorted_layers.dedup();

    let mut buf = Vec::with_capacity(96 + sorted_layers.len() * 8);
    buf.extend_from_slice(DIGEST_DOMAIN_TAG);
    buf.extend_from_slice(raw_file_sha256);
    buf.extend_from_slice(&(rank as u64).to_le_bytes());
    buf.extend_from_slice(&normalized_alpha.to_le_bytes());
    buf.extend_from_slice(&(sorted_layers.len() as u64).to_le_bytes());
    for layer in sorted_layers {
        buf.extend_from_slice(&(layer as u64).to_le_bytes());
    }
    match activation {
        LoraActivation::Always => {
            buf.push(ACTIVATION_TAG_ALWAYS);
        }
        LoraActivation::AfterInvocation { invocation_tokens } => {
            buf.push(ACTIVATION_TAG_AFTER_INVOCATION);
            buf.extend_from_slice(&(invocation_tokens.len() as u64).to_le_bytes());
            for &tok in invocation_tokens {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
        }
    }
    sha256_digest(&buf)
}
