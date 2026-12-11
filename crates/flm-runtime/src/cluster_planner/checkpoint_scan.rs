//! Header-only `safetensors` and `GGUF` checkpoint scanner for [`ModelShardingProfile`].
//!
//! Reads strictly 8-byte length prefixes, JSON tensor headers, `model.safetensors.index.json`,
//! or `GGUF` metadata/tensor descriptors without loading or faulting weight pages into RAM.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read as _,
    path::{Path, PathBuf},
};

use flm_common::{Error, Result, SAFETENSORS_HEADER_LEN_PREFIX_BYTES};
use flm_model::{
    arch::ArchRegistry,
    loader::gguf::{build_gguf_model_spec, count_trailing_gguf_nextn_blocks},
};
use flm_safetensors::{
    CANONICAL_EXPERTS_SUBSTR, FILE_MODEL_SAFETENSORS, GgufMappedStore, GgufMetadataValue, Header,
    MAX_HEADER_BYTES, MLX_SWITCH_MLP_SUBSTR,
};
use serde::Deserialize;

use super::model_profile::{
    ARCH_QWEN4EXP, BITS_PER_WEIGHT_Q4_K, DEFAULT_QWEN4EXP_PLE_LAYER, ModelShardingProfile,
    estimate_qwen4exp_ple_table_bytes, quant_scheme_bits_per_weight,
};

pub(super) const GGUF_FILE_EXTENSION: &str = "gguf";
const META_EMBEDDING_LEN_SUFFIX: &str = "embedding_length";
const META_PLE_LAYERS_SUFFIX: &str = "ple.layers";
const META_HYPER_CONN_COUNT_SUFFIX: &str = "hyper_connection.count";
const META_BLOCK_COUNT_SUFFIX: &str = "block_count";
const META_CONTEXT_LEN_SUFFIX: &str = "context_length";
const META_VOCAB_SIZE_SUFFIX: &str = "vocab_size";
const PLE_TOKEN_EMBD_SUBSTR: &str = "per_layer_token_embd";
const FINAL_NORM_GATE_PREFIX: &str = "model.norm.gate_";
const LANGUAGE_MODEL_NORM_GATE_PREFIX: &str = "language_model.norm.gate_";
const NESTED_MODEL_NORM_GATE_SUBSTR: &str = ".model.norm.gate_";
const NESTED_LANGUAGE_MODEL_NORM_GATE_SUBSTR: &str = ".language_model.norm.gate_";

#[derive(Debug, Deserialize)]
struct SafetensorsShardIndex {
    weight_map: BTreeMap<String, String>,
}

const MTP_PREFIXES: &[&str] = &[
    "mtp.",
    "model.mtp.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "model.text_model.mtp.",
    "nextn.",
];

const MTP_LAYER_SUBSTRS: &[&str] = &[
    ".nextn.",
    ".enorm.",
    ".hnorm.",
    ".eh_proj.",
    ".shared_head.",
    ".shared_head_norm.",
    ".shared_head_head.",
    ".pre_fc_norm_embedding.",
    ".pre_fc_norm_hidden.",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorOwner {
    Embed,
    Head,
    PleTable,
    Mtp {
        predictor_index: Option<usize>,
    },
    Layer {
        index: usize,
        is_routed_expert: bool,
    },
    Other,
}

fn meta_val_to_usize(val: &GgufMetadataValue) -> Option<usize> {
    match *val {
        GgufMetadataValue::U8(v) => Some(usize::from(v)),
        GgufMetadataValue::U16(v) => Some(usize::from(v)),
        GgufMetadataValue::U32(v) => usize::try_from(v).ok_logged(),
        GgufMetadataValue::U64(v) => usize::try_from(v).ok_logged(),
        GgufMetadataValue::I8(v) => usize::try_from(v).ok_logged(),
        GgufMetadataValue::I16(v) => usize::try_from(v).ok_logged(),
        GgufMetadataValue::I32(v) => usize::try_from(v).ok_logged(),
        GgufMetadataValue::I64(v) => usize::try_from(v).ok_logged(),
        _ => None,
    }
}

trait TryIntLogExt<T> {
    fn ok_logged(self) -> Option<T>;
}

impl<T, E: std::fmt::Display> TryIntLogExt<T> for std::result::Result<T, E> {
    fn ok_logged(self) -> Option<T> {
        match self {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::trace!(%err, "ignoring out-of-range GGUF integer metadata value");
                None
            }
        }
    }
}

fn extract_gguf_usize(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    arch: &str,
    suffix: &str,
) -> Option<usize> {
    let primary = format!("{arch}.{suffix}");
    let fallback = format!("{ARCH_QWEN4EXP}.{suffix}");
    metadata
        .get(&primary)
        .or_else(|| metadata.get(&fallback))
        .and_then(meta_val_to_usize)
}

fn extract_gguf_ple_layers(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    arch: &str,
) -> Option<Vec<usize>> {
    let primary = format!("{arch}.{META_PLE_LAYERS_SUFFIX}");
    let fallback = format!("{ARCH_QWEN4EXP}.{META_PLE_LAYERS_SUFFIX}");
    let val = metadata.get(&primary).or_else(|| metadata.get(&fallback))?;
    let mut out = BTreeSet::new();
    match val {
        GgufMetadataValue::U32Array(arr) => {
            for &v in arr {
                if let Some(idx) = usize::try_from(v).ok_logged() {
                    out.insert(idx);
                }
            }
        }
        GgufMetadataValue::I32Array(arr) => {
            for &v in arr {
                if let Some(idx) = usize::try_from(v).ok_logged() {
                    out.insert(idx);
                }
            }
        }
        GgufMetadataValue::U64Array(arr) => {
            for &v in arr {
                if let Some(idx) = usize::try_from(v).ok_logged() {
                    out.insert(idx);
                }
            }
        }
        GgufMetadataValue::I64Array(arr) => {
            for &v in arr {
                if let Some(idx) = usize::try_from(v).ok_logged() {
                    out.insert(idx);
                }
            }
        }
        GgufMetadataValue::Array(items) => {
            for item in items {
                if let Some(idx) = meta_val_to_usize(item) {
                    out.insert(idx);
                }
            }
        }
        scalar => {
            if let Some(idx) = meta_val_to_usize(scalar) {
                out.insert(idx);
            }
        }
    }
    Some(out.into_iter().collect())
}

fn apply_gguf_ple_and_hc_metadata(
    store: &GgufMappedStore,
    meta_arch: &str,
    gguf_path: &Path,
    accum: &TensorByteAccumulator,
    profile: &mut ModelShardingProfile,
) {
    if let Some(hc) = extract_gguf_usize(store.metadata(), meta_arch, META_HYPER_CONN_COUNT_SUFFIX)
        && hc > 0
    {
        profile.hc_count = hc;
    }
    if let Some(layers) = extract_gguf_ple_layers(store.metadata(), meta_arch) {
        profile.ple_layers = layers;
    } else if accum.ple_table_bytes > 0 && profile.ple_layers.is_empty() {
        profile.ple_layers = vec![DEFAULT_QWEN4EXP_PLE_LAYER];
    }
    if accum.ple_table_bytes > 0 {
        profile.ple_table_bytes = accum.ple_table_bytes;
    } else if !profile.ple_layers.is_empty() && profile.ple_table_bytes == 0 {
        profile.ple_table_bytes = estimate_qwen4exp_ple_table_bytes(profile.bits_per_weight);
    }
    if profile.ple_table_bytes > 0
        && !profile.ple_layers.is_empty()
        && let Some(fname) = gguf_path.file_name().and_then(|s| s.to_str())
    {
        profile.ple_shard_files = vec![fname.to_owned()];
    }
}

fn profile_qwen4exp_gguf_store(
    store: &GgufMappedStore,
    gguf_path: &Path,
    model_name: &str,
    weight_bits_override: Option<f64>,
) -> ModelShardingProfile {
    let bpw = weight_bits_override.unwrap_or(BITS_PER_WEIGHT_Q4_K);
    let mut profile = ModelShardingProfile::qwen3_8_flash_next(bpw);
    model_name.clone_into(&mut profile.model_name);
    let meta = store.metadata();
    if let Some(h) = extract_gguf_usize(meta, ARCH_QWEN4EXP, META_EMBEDDING_LEN_SUFFIX)
        && h > 0
    {
        profile.hidden_size = h;
    }
    if let Some(ctx) = extract_gguf_usize(meta, ARCH_QWEN4EXP, META_CONTEXT_LEN_SUFFIX)
        && ctx > 0
    {
        profile.max_position_embeddings = ctx;
    }
    if let Some(vocab) = extract_gguf_usize(meta, ARCH_QWEN4EXP, META_VOCAB_SIZE_SUFFIX)
        .or_else(|| store.vocabulary_tokens().map(<[String]>::len))
        && vocab > 0
    {
        profile.vocab_size = vocab;
    }
    if let Some(raw_layers) = extract_gguf_usize(meta, ARCH_QWEN4EXP, META_BLOCK_COUNT_SUFFIX) {
        let n_layers =
            raw_layers.saturating_sub(count_trailing_gguf_nextn_blocks(store, raw_layers));
        if n_layers > 0 && n_layers != profile.layers.len() {
            if n_layers < profile.layers.len() {
                profile.layers.truncate(n_layers);
            } else if let Some(template) = profile.layers.last().cloned() {
                while profile.layers.len() < n_layers {
                    let mut next = template.clone();
                    next.layer_index = profile.layers.len();
                    profile.layers.push(next);
                }
            }
        }
    }
    let gguf_shard_names: Vec<String> = match flm_safetensors::gguf::discover_split_gguf_shards(
        gguf_path,
    ) {
        Ok(paths) => paths
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .collect(),
        Err(err) => {
            tracing::debug!(path = %gguf_path.display(), error = %err, "Falling back to primary GGUF filename for shard_files");
            gguf_path
                .file_name()
                .and_then(|s| s.to_str())
                .map_or_else(Vec::new, |s| vec![s.to_owned()])
        }
    };
    if !gguf_shard_names.is_empty() {
        profile.embed_shard_files.clone_from(&gguf_shard_names);
        profile.head_shard_files.clone_from(&gguf_shard_names);
        for layer in &mut profile.layers {
            layer.shard_files.clone_from(&gguf_shard_names);
        }
    }
    let mut accum = TensorByteAccumulator::new(profile.layers.len());
    for (name, desc) in store.tensors() {
        accum.record_tensor(name, desc.byte_len as u64);
    }
    if weight_bits_override.is_none() {
        accum.apply_to_profile(&mut profile);
    }
    apply_gguf_ple_and_hc_metadata(store, ARCH_QWEN4EXP, gguf_path, &accum, &mut profile);
    if profile.mtp_layers > 0 && !gguf_shard_names.is_empty() {
        profile.mtp_shard_files = gguf_shard_names;
    }
    profile
}

pub(super) fn profile_gguf_file(
    gguf_path: &Path,
    model_name: &str,
    arch_hint: Option<&str>,
    weight_bits_override: Option<f64>,
) -> Result<ModelShardingProfile> {
    let store = GgufMappedStore::open(gguf_path)?;
    let raw_arch = store.architecture().ok_or_else(|| {
        Error::Config(format!(
            "GGUF file '{}' is missing 'general.architecture' metadata",
            gguf_path.display()
        ))
    })?;
    let requested = arch_hint.unwrap_or(raw_arch);
    if requested.eq_ignore_ascii_case(ARCH_QWEN4EXP) {
        return Ok(profile_qwen4exp_gguf_store(
            &store,
            gguf_path,
            model_name,
            weight_bits_override,
        ));
    }
    let adapter =
        ArchRegistry::resolve_gguf(requested).map_err(|err| Error::Config(err.to_string()))?;
    let canonical_prefix =
        ArchRegistry::gguf_arch_for_id(adapter.id()).unwrap_or_else(|| adapter.id().0);
    let meta_arch = if store
        .metadata()
        .contains_key(&format!("{raw_arch}.{META_EMBEDDING_LEN_SUFFIX}"))
    {
        raw_arch
    } else {
        canonical_prefix
    };
    let mut dims = ArchRegistry::extract_dims_from_gguf_metadata(meta_arch, store.metadata())
        .map_err(|err| Error::Config(err.to_string()))?;
    let trailing_mtp = count_trailing_gguf_nextn_blocks(&store, dims.num_hidden_layers);
    dims.num_hidden_layers = dims.num_hidden_layers.saturating_sub(trailing_mtp);
    if dims.vocab_size == 0
        && let Some(tokens) = store.vocabulary_tokens()
    {
        dims.vocab_size = tokens.len();
    }
    let spec = build_gguf_model_spec(adapter, meta_arch, &dims, store.metadata())?;
    let bpw = weight_bits_override.unwrap_or_else(|| quant_scheme_bits_per_weight(spec.quant));
    let mut profile = ModelShardingProfile::from_model_spec(model_name, &spec, bpw);
    let gguf_shard_names: Vec<String> = match flm_safetensors::gguf::discover_split_gguf_shards(
        gguf_path,
    ) {
        Ok(paths) => paths
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .collect(),
        Err(err) => {
            tracing::debug!(path = %gguf_path.display(), error = %err, "Falling back to primary GGUF filename for shard_files");
            gguf_path
                .file_name()
                .and_then(|s| s.to_str())
                .map_or_else(Vec::new, |s| vec![s.to_owned()])
        }
    };
    if !gguf_shard_names.is_empty() {
        profile.embed_shard_files.clone_from(&gguf_shard_names);
        profile.head_shard_files.clone_from(&gguf_shard_names);
        for layer in &mut profile.layers {
            layer.shard_files.clone_from(&gguf_shard_names);
        }
    }
    let mut accum = TensorByteAccumulator::new(profile.layers.len());
    for (name, desc) in store.tensors() {
        accum.record_tensor(name, desc.byte_len as u64);
    }
    if weight_bits_override.is_none() {
        accum.apply_to_profile(&mut profile);
    } else if !accum.mtp_indices.is_empty() {
        profile.mtp_layers = accum.mtp_indices.len();
        profile.mtp_bytes = profile
            .estimate_single_mtp_module_bytes()
            .saturating_mul(profile.mtp_layers as u64);
    }
    apply_gguf_ple_and_hc_metadata(&store, meta_arch, gguf_path, &accum, &mut profile);
    if profile.mtp_layers > 0 && !gguf_shard_names.is_empty() {
        profile.mtp_shard_files = gguf_shard_names;
    }
    Ok(profile)
}

pub(super) fn apply_safetensors_index(
    dir: &Path,
    index_path: &Path,
    profile: &mut ModelShardingProfile,
    read_exact_headers: bool,
) -> Result<()> {
    let raw = std::fs::read(index_path)?;
    let parsed: SafetensorsShardIndex = serde_json::from_slice(&raw).map_err(|err| {
        Error::Header(format!(
            "failed parsing safetensors index '{}': {err}",
            index_path.display()
        ))
    })?;

    let num_layers = profile.layers.len();
    let mut embed_shards = BTreeSet::new();
    let mut head_shards = BTreeSet::new();
    let mut mtp_shards = BTreeSet::new();
    let mut ple_shards = BTreeSet::new();
    let mut mtp_indices = BTreeSet::new();
    let mut saw_any_mtp = false;
    let mut layer_shards: Vec<BTreeSet<String>> = vec![BTreeSet::new(); num_layers];
    let mut unique_shards = BTreeSet::new();

    // First pass: catch any MTP layer indices that declare `.enorm.` / `.eh_proj.` / `.nextn.`.
    let mut explicit_mtp_layers = BTreeSet::new();
    for tensor_name in parsed.weight_map.keys() {
        if let TensorOwner::Mtp {
            predictor_index: Some(pred),
        } = classify_tensor_name(tensor_name, num_layers, None)
            && !MTP_PREFIXES.iter().any(|&p| tensor_name.starts_with(p))
        {
            explicit_mtp_layers.insert(num_layers.saturating_add(pred));
        }
    }

    for (tensor_name, shard_file) in &parsed.weight_map {
        unique_shards.insert(shard_file.clone());
        match classify_tensor_name(tensor_name, num_layers, Some(&explicit_mtp_layers)) {
            TensorOwner::Embed => {
                embed_shards.insert(shard_file.clone());
            }
            TensorOwner::Head => {
                head_shards.insert(shard_file.clone());
            }
            TensorOwner::PleTable => {
                ple_shards.insert(shard_file.clone());
            }
            TensorOwner::Mtp { predictor_index } => {
                saw_any_mtp = true;
                mtp_shards.insert(shard_file.clone());
                if let Some(pred) = predictor_index {
                    mtp_indices.insert(pred);
                }
            }
            TensorOwner::Layer { index, .. } => {
                if let Some(set) = layer_shards.get_mut(index) {
                    set.insert(shard_file.clone());
                }
            }
            TensorOwner::Other => {}
        }
    }

    if profile.tie_word_embeddings && head_shards.is_empty() {
        head_shards.clone_from(&embed_shards);
    }
    profile.embed_shard_files = embed_shards.into_iter().collect();
    profile.head_shard_files = head_shards.into_iter().collect();
    profile.mtp_shard_files = mtp_shards.into_iter().collect();
    profile.ple_shard_files = ple_shards.into_iter().collect();
    if !profile.ple_shard_files.is_empty() && profile.ple_layers.is_empty() {
        profile.ple_layers = vec![DEFAULT_QWEN4EXP_PLE_LAYER];
    }
    if !profile.ple_shard_files.is_empty() && profile.ple_table_bytes == 0 {
        profile.ple_table_bytes = estimate_qwen4exp_ple_table_bytes(profile.bits_per_weight);
    }
    for (layer, shards) in profile.layers.iter_mut().zip(layer_shards) {
        layer.shard_files = shards.into_iter().collect();
    }
    if saw_any_mtp {
        let detected_layers = mtp_indices.len().max(1);
        if profile.mtp_layers == 0 {
            profile.mtp_layers = detected_layers;
        }
        if profile.mtp_bytes == 0 {
            profile.mtp_bytes = profile
                .estimate_single_mtp_module_bytes()
                .saturating_mul(profile.mtp_layers as u64);
        }
    }

    if read_exact_headers && unique_shards.iter().all(|s| dir.join(s).is_file()) {
        let mut accum = TensorByteAccumulator::new(profile.layers.len());
        for shard_name in &unique_shards {
            read_safetensors_header_only(&dir.join(shard_name), &mut accum)?;
        }
        accum.apply_to_profile(profile);
    }
    Ok(())
}

pub(super) fn apply_single_safetensors_header(
    file_path: &Path,
    profile: &mut ModelShardingProfile,
    read_exact_header: bool,
) -> Result<()> {
    let shard_name = FILE_MODEL_SAFETENSORS.to_owned();
    profile.embed_shard_files = vec![shard_name.clone()];
    profile.head_shard_files = vec![shard_name.clone()];
    for layer in &mut profile.layers {
        layer.shard_files = vec![shard_name.clone()];
    }
    if read_exact_header {
        let mut accum = TensorByteAccumulator::new(profile.layers.len());
        read_safetensors_header_only(file_path, &mut accum)?;
        accum.apply_to_profile(profile);
    }
    if profile.mtp_layers > 0 {
        profile.mtp_shard_files = vec![shard_name];
    }
    Ok(())
}

pub(super) fn find_first_gguf_in_dir(dir: &Path) -> Result<Option<PathBuf>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let entries = std::fs::read_dir(dir)?;
    let mut candidates = Vec::new();
    for entry_res in entries {
        let entry = entry_res?;
        let path = entry.path();
        let is_model_gguf = path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(GGUF_FILE_EXTENSION))
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with("mmproj"));
        if is_model_gguf {
            candidates.push(path);
        }
    }
    candidates.sort();
    Ok(candidates.into_iter().next())
}

fn read_safetensors_header_only(path: &Path, accum: &mut TensorByteAccumulator) -> Result<()> {
    let file_len = std::fs::metadata(path)?.len();
    let mut file = std::fs::File::open(path)?;
    let mut prefix = [0_u8; SAFETENSORS_HEADER_LEN_PREFIX_BYTES];
    file.read_exact(&mut prefix).map_err(|e| {
        Error::Header(format!(
            "failed reading 8-byte header prefix from '{}': {e}",
            path.display()
        ))
    })?;
    let header_len_u64 = u64::from_le_bytes(prefix);
    if header_len_u64 > MAX_HEADER_BYTES as u64 {
        return Err(Error::Header(format!(
            "safetensors header in '{}' ({header_len_u64} bytes) exceeds limit ({MAX_HEADER_BYTES})",
            path.display()
        )));
    }
    let header_len = usize::try_from(header_len_u64)
        .map_err(|e| Error::Header(format!("header length overflow: {e}")))?;
    let mut raw_json = vec![0_u8; header_len];
    file.read_exact(&mut raw_json).map_err(|e| {
        Error::Header(format!(
            "failed reading header JSON from '{}': {e}",
            path.display()
        ))
    })?;
    let header = Header::from_raw_header_bytes(&raw_json, Some(file_len))?;
    let mut seen_ranges = BTreeSet::new();
    for (name, info) in &header.tensor_infos {
        let byte_size = info.byte_size_u64();
        if byte_size == 0 || seen_ranges.insert(info.data_offsets) {
            accum.record_tensor(name, byte_size);
        }
    }
    Ok(())
}

pub(super) fn classify_tensor_name(
    name: &str,
    num_layers: usize,
    explicit_mtp_layers: Option<&BTreeSet<usize>>,
) -> TensorOwner {
    for &pfx in MTP_PREFIXES {
        if let Some(rest) = name.strip_prefix(pfx) {
            let predictor_index = rest
                .strip_prefix("layers.")
                .and_then(|after| after.split_once('.'))
                .and_then(|(digits, _)| match digits.parse::<usize>() {
                    Ok(idx) => Some(idx),
                    Err(err) => {
                        tracing::trace!(%err, name, "non-numeric mtp layer index");
                        None
                    }
                });
            return TensorOwner::Mtp { predictor_index };
        }
    }
    if let Some(after_layers) = name
        .split_once("layers.")
        .map(|(_pfx, rest)| rest)
        .or_else(|| name.strip_prefix("blk."))
        && let Some((idx_str, suffix)) = after_layers.split_once('.')
        && let Ok(index) = idx_str.parse::<usize>()
    {
        let full_dot = format!(".{suffix}");
        let is_mtp_layer = index >= num_layers
            || MTP_LAYER_SUBSTRS.iter().any(|&sub| full_dot.contains(sub))
            || explicit_mtp_layers.is_some_and(|set| set.contains(&index));
        if is_mtp_layer {
            return TensorOwner::Mtp {
                predictor_index: Some(index.saturating_sub(num_layers)),
            };
        }
        let is_routed_expert = (full_dot.contains(CANONICAL_EXPERTS_SUBSTR)
            || full_dot.contains(MLX_SWITCH_MLP_SUBSTR)
            || suffix.ends_with("_exps.weight"))
            && !suffix.contains("shared_expert")
            && !suffix.contains("_shexp");
        return TensorOwner::Layer {
            index,
            is_routed_expert,
        };
    }
    if name.contains(PLE_TOKEN_EMBD_SUBSTR) {
        return TensorOwner::PleTable;
    }
    if name.contains("embed_tokens")
        || name.contains("word_embeddings")
        || name.starts_with("token_embd.")
        || name.ends_with(".wte.weight")
    {
        return TensorOwner::Embed;
    }
    if name.contains("lm_head")
        || name.starts_with("output.")
        || name.starts_with("output_norm.")
        || name == "model.norm.weight"
        || name.ends_with(".model.norm.weight")
        || name.ends_with(".language_model.norm.weight")
        || name.starts_with(FINAL_NORM_GATE_PREFIX)
        || name.starts_with(LANGUAGE_MODEL_NORM_GATE_PREFIX)
        || name.contains(NESTED_MODEL_NORM_GATE_SUBSTR)
        || name.contains(NESTED_LANGUAGE_MODEL_NORM_GATE_SUBSTR)
    {
        return TensorOwner::Head;
    }
    TensorOwner::Other
}

struct TensorByteAccumulator {
    embed_bytes: u64,
    head_bytes: u64,
    ple_table_bytes: u64,
    mtp_bytes: u64,
    mtp_indices: BTreeSet<usize>,
    saw_mtp_tensor: bool,
    layer_non_routed: Vec<u64>,
    layer_routed: Vec<u64>,
    observed_any_layer: bool,
}

impl TensorByteAccumulator {
    fn new(num_layers: usize) -> Self {
        Self {
            embed_bytes: 0,
            head_bytes: 0,
            ple_table_bytes: 0,
            mtp_bytes: 0,
            mtp_indices: BTreeSet::new(),
            saw_mtp_tensor: false,
            layer_non_routed: vec![0; num_layers],
            layer_routed: vec![0; num_layers],
            observed_any_layer: false,
        }
    }

    fn record_tensor(&mut self, name: &str, bytes: u64) {
        let num_layers = self.layer_non_routed.len();
        match classify_tensor_name(name, num_layers, None) {
            TensorOwner::Embed => {
                self.embed_bytes = self.embed_bytes.saturating_add(bytes);
            }
            TensorOwner::Head => {
                self.head_bytes = self.head_bytes.saturating_add(bytes);
            }
            TensorOwner::PleTable => {
                self.ple_table_bytes = self.ple_table_bytes.saturating_add(bytes);
            }
            TensorOwner::Mtp { predictor_index } => {
                self.saw_mtp_tensor = true;
                self.mtp_bytes = self.mtp_bytes.saturating_add(bytes);
                if let Some(idx) = predictor_index {
                    self.mtp_indices.insert(idx);
                }
            }
            TensorOwner::Layer {
                index,
                is_routed_expert,
            } => {
                if is_routed_expert {
                    if let Some(slot) = self.layer_routed.get_mut(index) {
                        *slot = slot.saturating_add(bytes);
                        self.observed_any_layer = true;
                    }
                } else if let Some(slot) = self.layer_non_routed.get_mut(index) {
                    *slot = slot.saturating_add(bytes);
                    self.observed_any_layer = true;
                }
            }
            TensorOwner::Other => {}
        }
    }

    fn apply_to_profile(&self, profile: &mut ModelShardingProfile) {
        if self.ple_table_bytes > 0 {
            profile.ple_table_bytes = self.ple_table_bytes;
            if profile.ple_layers.is_empty() {
                profile.ple_layers = vec![DEFAULT_QWEN4EXP_PLE_LAYER];
            }
        }
        if self.saw_mtp_tensor {
            let detected = self.mtp_indices.len().max(1);
            profile.mtp_layers = profile.mtp_layers.max(detected);
            if self.mtp_bytes > 0 {
                profile.mtp_bytes = self.mtp_bytes;
            }
        }
        if !self.observed_any_layer {
            return;
        }
        if self.embed_bytes > 0 {
            profile.embed_weight_bytes = self.embed_bytes;
        }
        if self.head_bytes > 0 {
            profile.head_weight_bytes = self.head_bytes;
        }
        for layer in &mut profile.layers {
            let non_routed = self
                .layer_non_routed
                .get(layer.layer_index)
                .map_or(0, |&val| val);
            let routed = self
                .layer_routed
                .get(layer.layer_index)
                .map_or(0, |&val| val);
            let total = non_routed.saturating_add(routed);
            if total == 0 {
                continue;
            }
            layer.resident_weight_bytes = total;
            if layer.is_moe && layer.total_experts > 0 && routed > 0 {
                let active_routed = (u128::from(routed)
                    .saturating_mul(u128::from(layer.active_experts as u64)))
                .div_ceil(u128::from(layer.total_experts as u64));
                let active_routed_u64 = match u64::try_from(active_routed) {
                    Ok(val) => val,
                    Err(err) => {
                        tracing::trace!(error = %err, "saturating active_routed byte count to u64::MAX");
                        u64::MAX
                    }
                };
                layer.active_weight_bytes_per_token = non_routed.saturating_add(active_routed_u64);
            } else {
                layer.active_weight_bytes_per_token = total;
            }
        }
    }
}
