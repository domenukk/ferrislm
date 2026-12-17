#![forbid(unsafe_code)]
//! Structural checkpoint geometry resolution and zero-`mmap` `LowRamStream` / MoE resident-floor helpers (`L193.A`).

use std::path::Path;

use flm_agent::capabilities::ModelCapabilities;
use flm_common::ModelSpec;

use super::{
    DEFAULT_FALLBACK_LAYERS, DEFAULT_FALLBACK_MAX_CONTEXT, KEY_HIDDEN_SIZE, KEY_INTERMEDIATE_SIZE,
    KEY_MAX_POS, KEY_NUM_EXPERTS, KEY_NUM_EXPERTS_PER_TOK, KEY_NUM_PARAMS, KEY_NUM_ROUTED_EXPERTS,
    KEY_TEXT_CONFIG, KEY_VOCAB_SIZE, MOE_FULL_SIZE_HIDDEN_THRESHOLD, ResidencyClass,
    ResolvedGeometryExtras, STREAMED_MOE_MIN_RESIDENT_BYTES, compute_spec_kv_bytes_per_tok,
    estimate_spec_geometry, inspect_safetensors_headers_in_dir, lookup_geometry_extras,
    record_geometry_extras,
};
use crate::catalogue::{FILE_CONFIG_JSON, ModelEntry};

pub(crate) const DEFAULT_QUANT_CODE: &str = "q4k";

const FILE_STRATA_SKELETON_GGUF: &str = "model-skeleton.gguf";
const KEY_MODEL_TYPE: &str = "model_type";
const DEFAULT_UNPROBED_MAX_CONTEXT: usize = 32_768;
const DEFAULT_KV_BYTES_PER_LAYER_FALLBACK: u32 = 256;
const DEFAULT_STRATA_FALLBACK_LAYERS_U32: u32 = 48;
const DEFAULT_GGUF_FALLBACK_LAYERS_U32: u32 = 32;
const DEFAULT_UNPROBED_KV_PER_TOK: u32 = 4_096;

const STRATA_DEFAULT_LAYERS: usize = 48;
const STRATA_DEFAULT_TOP_K: usize = 10;
const STRATA_REAL_SKELETON_MIN_BYTES: u64 = 64 * flm_common::constants::MIB;
const STRATA_EST_SINGLE_LAYER_SKELETON_BYTES: u64 = 144 * flm_common::constants::MIB;
const STRATA_SINGLE_LAYER_DU_Q4_EST_BYTES: u64 = 40 * flm_common::constants::MIB;
const STRATA_MIN_LAYER_STREAM_ARENA_BYTES: u64 = 384 * flm_common::constants::MIB;
const STRATA_MAX_LAYER_STREAM_ARENA_BYTES: u64 = 528 * flm_common::constants::MIB;
const STRATA_EST_EXPERT_BLOB_BYTES: u64 = 1_638_400;
const STRATA_EXPERT_STAGING_SLACK_SLOTS: u64 = 2;
const STRATA_MIN_EXPERT_STAGING_BYTES: u64 = 16 * flm_common::constants::MIB;
const STRATA_MAX_EXPERT_STAGING_BYTES: u64 = 64 * flm_common::constants::MIB;
const STRATA_LOWRAM_SESSION_FLOOR_BYTES: u64 = 448 * flm_common::constants::MIB;

pub(super) struct ResolvedEntryGeometry {
    pub(super) layers: usize,
    pub(super) raw_max_context: usize,
    pub(super) max_context: usize,
    pub(super) probed_max_context: Option<usize>,
    pub(super) quantisation: String,
    pub(super) residency_class: ResidencyClass,
    pub(super) params_total: u64,
    pub(super) params_active: u64,
    pub(super) structural_params_total: Option<u64>,
    pub(super) effective_disk_bytes: u64,
    pub(super) resident_min_bytes: u64,
    pub(super) kv_per_tok: u32,
    pub(super) recurrent_bytes: u64,
    pub(super) architecture: Option<String>,
    pub(super) skeleton_architecture: Option<String>,
    pub(super) pack_kind: Option<flm_get::CheckpointPackKind>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub(super) fn resolve_spec_from_json_value(
    id: &str,
    value: &serde_json::Value,
) -> Option<ModelSpec> {
    match flm_engine::ArchRegistry::resolve(None, value) {
        Ok(arch) => match arch.spec(value) {
            Ok(spec) => Some(spec),
            Err(err) => {
                tracing::debug!("ArchRegistry spec parse fallback for {id}: {err:?}");
                None
            }
        },
        Err(err) => {
            tracing::debug!("ArchRegistry resolve fallback for {id}: {err:?}");
            None
        }
    }
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "local-inference")))]
pub(super) const fn resolve_spec_from_json_value(
    _id: &str,
    _value: &serde_json::Value,
) -> Option<ModelSpec> {
    None
}

pub(super) fn resolve_config_json_params(
    value: &serde_json::Value,
    resolved_spec: Option<&ModelSpec>,
    header_stats: Option<(u64, u64, u64)>,
    layers: usize,
    is_moe: bool,
) -> (u64, u64, u64) {
    if let Some((h_total, h_active, h_bytes)) = header_stats
        && h_total > 0
    {
        return (h_total, h_active, h_bytes);
    }
    if let Some(explicit_params) = json_u64_either(value, KEY_NUM_PARAMS).filter(|&p| p > 0) {
        let active = if is_moe {
            let n_exp = json_u64(value, KEY_NUM_EXPERTS)
                .or_else(|| json_u64(value, KEY_NUM_ROUTED_EXPERTS))
                .unwrap_or(3)
                .max(1);
            let top_k = json_u64(value, KEY_NUM_EXPERTS_PER_TOK)
                .unwrap_or(1)
                .clamp(1, n_exp);
            explicit_params
                .saturating_mul(top_k)
                .div_euclid(n_exp)
                .max(explicit_params.div_euclid(3))
        } else {
            explicit_params
        };
        return (explicit_params, active, explicit_params.div_euclid(2));
    }
    if let Some(spec) = resolved_spec {
        return estimate_spec_geometry(spec);
    }
    let Some(hidden) = json_u64_either(value, KEY_HIDDEN_SIZE) else {
        return (0, 0, 0);
    };
    let inter =
        json_u64_either(value, KEY_INTERMEDIATE_SIZE).unwrap_or_else(|| hidden.saturating_mul(4));
    let embed_params = if let Some(vocab) = json_u64_either(value, KEY_VOCAB_SIZE) {
        vocab.saturating_mul(hidden)
    } else {
        0
    };
    let per_layer = hidden.saturating_mul(
        hidden
            .saturating_mul(4)
            .saturating_add(inter.saturating_mul(3)),
    );
    let total = embed_params.saturating_add(per_layer.saturating_mul(layers as u64));
    let active = if is_moe { total.div_euclid(3) } else { total };
    (total, active, total.div_euclid(2))
}

pub(super) fn cap_bounded_context(caps: &ModelCapabilities, model_ctx: usize) -> usize {
    if caps.max_context.0 > 0 {
        usize::try_from(caps.max_context.0)
            .unwrap_or(model_ctx)
            .min(model_ctx)
    } else {
        model_ctx
    }
}

#[cfg(test)]
std::thread_local! {
    static TL_GEOMETRY_DISK_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TL_SAFETENSORS_HEADER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn record_tl_geometry_disk_probe() {
    TL_GEOMETRY_DISK_PROBES.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(test)]
fn record_tl_safetensors_header_probe() {
    TL_SAFETENSORS_HEADER_PROBES.with(|c| c.set(c.get().saturating_add(1)));
}

fn inspect_safetensors_headers_for_entry(entry: &ModelEntry) -> Option<(u64, u64, u64)> {
    #[cfg(test)]
    record_tl_safetensors_header_probe();
    inspect_safetensors_headers_in_dir(&entry.path, entry.spec.as_ref())
}

pub(super) fn probe_structural_total_params_for_entry(entry: &ModelEntry) -> Option<u64> {
    #[cfg(test)]
    record_tl_geometry_disk_probe();
    if entry.spec.is_some() {
        return inspect_safetensors_headers_for_entry(entry)
            .and_then(|(h_tot, _, _)| (h_tot > 0).then_some(h_tot));
    }
    if entry.path.is_file() {
        return inspect_gguf_entry_path(&entry.path)
            .and_then(|(g, _)| (g.params_total > 0).then_some(g.params_total));
    }
    if let Some(strata) = flm_get::inspect_local_strata_pack(&entry.path) {
        return strata.params_total.filter(|&p| p > 0);
    }
    if let Some((gguf, _)) = inspect_gguf_entry_path(&entry.path) {
        return (gguf.params_total > 0).then_some(gguf.params_total);
    }
    inspect_safetensors_headers_for_entry(entry)
        .and_then(|(h_tot, _, _)| (h_tot > 0).then_some(h_tot))
}

pub(super) fn inspect_gguf_entry_path(
    path: &Path,
) -> Option<(flm_get::GgufHeaderSummary, Option<String>)> {
    if path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str())?;
        return flm_get::inspect_gguf_header_summary(path)
            .map(|h| (h, flm_get::extract_quant_tag(name)));
    }
    let rd = match std::fs::read_dir(path) {
        Ok(rd) => rd,
        Err(_err) => return None,
    };
    for entry in rd.flatten() {
        let ep = entry.path();
        if let Some(name) = entry.file_name().to_str()
            && ep.is_file()
            && flm_get::is_gguf_file(name)
            && !flm_get::is_mmproj_file(name)
            && let Some(h) = flm_get::inspect_gguf_header_summary(&ep)
        {
            return Some((h, flm_get::extract_quant_tag(name)));
        }
    }
    None
}

fn probe_config_json_context_and_arch(dir: &Path) -> (Option<usize>, Option<String>) {
    let cfg_path = dir.join(FILE_CONFIG_JSON);
    let content = match std::fs::read_to_string(&cfg_path) {
        Ok(c) => c,
        Err(_err) => return (None, None),
    };
    let value: serde_json::Value = match serde_json::from_str(&content) {
        Ok(v) => v,
        Err(_err) => return (None, None),
    };
    let ctx = json_usize_either(&value, KEY_MAX_POS).filter(|&c| c > 0);
    let arch = value
        .get(KEY_MODEL_TYPE)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    (ctx, arch)
}

/// Computes the zero-`mmap` `LowRamStream` minimum resident footprint in bytes for a `StrataPack`.
pub(super) fn compute_strata_lowram_floor_bytes(
    dir: &Path,
    strata: &flm_get::StrataPackManifestSummary,
    effective_disk_bytes: u64,
) -> u64 {
    let layers = strata.layers.unwrap_or(STRATA_DEFAULT_LAYERS).max(1) as u64;
    let skeleton_file_bytes = match std::fs::metadata(dir.join(FILE_STRATA_SKELETON_GGUF)) {
        Ok(meta) if meta.is_file() => meta.len(),
        _ => 0,
    };
    let single_layer_skel = if skeleton_file_bytes >= STRATA_REAL_SKELETON_MIN_BYTES {
        skeleton_file_bytes.div_euclid(layers)
    } else {
        STRATA_EST_SINGLE_LAYER_SKELETON_BYTES
    };
    let double_buffered_and_slack_slots =
        flm_common::memory_budget::STRATA_DOUBLE_BUFFER_SLOTS.saturating_add(1);
    let max_packed_layer_bytes_est = double_buffered_and_slack_slots
        .saturating_mul(single_layer_skel)
        .saturating_add(STRATA_SINGLE_LAYER_DU_Q4_EST_BYTES)
        .clamp(
            STRATA_MIN_LAYER_STREAM_ARENA_BYTES,
            STRATA_MAX_LAYER_STREAM_ARENA_BYTES,
        );
    let top_k = strata
        .n_experts_active
        .unwrap_or(STRATA_DEFAULT_TOP_K)
        .max(1) as u64;
    let expert_staging = top_k
        .saturating_mul(STRATA_EST_EXPERT_BLOB_BYTES)
        .saturating_mul(STRATA_EXPERT_STAGING_SLACK_SLOTS)
        .clamp(
            STRATA_MIN_EXPERT_STAGING_BYTES,
            STRATA_MAX_EXPERT_STAGING_BYTES,
        );
    let ple_and_runtime = flm_common::memory_budget::STRATA_PLE_CACHE_LOWRAM_BYTES
        .saturating_add(flm_common::memory_budget::STRATA_LM_HEAD_STREAM_CHUNK_BYTES)
        .saturating_add(flm_common::memory_budget::STRATA_RUNTIME_WORKSPACE_BYTES);
    let raw_floor = max_packed_layer_bytes_est
        .saturating_add(expert_staging)
        .saturating_add(ple_and_runtime)
        .saturating_add(STRATA_LOWRAM_SESSION_FLOOR_BYTES);
    if effective_disk_bytes > 0 {
        raw_floor.min(effective_disk_bytes)
    } else {
        raw_floor
    }
}

pub(super) fn resolve_entry_geometry_fields(
    entry: &ModelEntry,
    capabilities: &ModelCapabilities,
    disk_bytes: u64,
) -> ResolvedEntryGeometry {
    #[cfg(test)]
    record_tl_geometry_disk_probe();
    if let Some(ref spec) = entry.spec {
        let header_stats = inspect_safetensors_headers_for_entry(entry);
        let raw_ctx = spec.max_position_embeddings();
        let max_context = cap_bounded_context(capabilities, raw_ctx);
        let layers = spec.layers.len().max(spec.dims.num_hidden_layers);
        let is_moe = !spec.is_dense();
        let (spec_total, spec_active, spec_bytes) = estimate_spec_geometry(spec);
        let structural_params_total =
            header_stats.and_then(|(h_tot, _, _)| (h_tot > 0).then_some(h_tot));
        let (params_total, params_active, effective_disk_bytes) = match header_stats {
            Some((h_tot, h_act, h_bytes)) if h_tot > 0 => {
                (h_tot, h_act, disk_bytes.max(h_bytes).max(spec_bytes))
            }
            _ => {
                let eff = disk_bytes.max(spec_bytes);
                let tot = if spec_total > 0 { spec_total } else { eff * 2 };
                let act = if spec_active > 0 {
                    spec_active
                } else if is_moe {
                    tot.div_euclid(3)
                } else {
                    tot
                };
                (tot, act, eff)
            }
        };
        let resident_min_bytes =
            compute_resident_min_bytes(Some(spec), is_moe, effective_disk_bytes);
        return ResolvedEntryGeometry {
            layers,
            raw_max_context: raw_ctx,
            max_context,
            probed_max_context: (raw_ctx > 0).then_some(max_context),
            quantisation: format_quant_scheme_code(&spec.quant),
            residency_class: if is_moe {
                ResidencyClass::Streaming
            } else {
                ResidencyClass::Resident
            },
            params_total,
            params_active,
            structural_params_total,
            effective_disk_bytes,
            resident_min_bytes,
            kv_per_tok: compute_spec_kv_bytes_per_tok(spec),
            recurrent_bytes: spec.recurrent_state_bytes() as u64,
            architecture: Some(spec.arch.as_str().to_owned()),
            skeleton_architecture: None,
            pack_kind: Some(flm_get::CheckpointPackKind::SafeTensors),
        };
    }

    if !entry.path.is_file()
        && let Some(strata) = flm_get::inspect_local_strata_pack(&entry.path)
    {
        let layers = strata.layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
        let probed_ctx = strata.max_context.filter(|&c| c > 0);
        let raw_max_context = probed_ctx.unwrap_or(DEFAULT_UNPROBED_MAX_CONTEXT);
        let max_context = cap_bounded_context(capabilities, raw_max_context);
        let eff_bytes = disk_bytes.max(strata.total_bytes);
        let structural_params_total = strata.params_total.filter(|&p| p > 0);
        let params_total = structural_params_total.unwrap_or_else(|| eff_bytes.saturating_mul(2));
        let params_active = strata
            .params_active
            .unwrap_or_else(|| params_total.div_euclid(10).max(1));
        let resident_min_bytes = compute_strata_lowram_floor_bytes(&entry.path, &strata, eff_bytes);
        let layers_u32 = u32::try_from(layers).unwrap_or(DEFAULT_STRATA_FALLBACK_LAYERS_U32);
        return ResolvedEntryGeometry {
            layers,
            raw_max_context,
            max_context,
            probed_max_context: probed_ctx.map(|c| cap_bounded_context(capabilities, c)),
            quantisation: strata.expert_build.as_quant_label().to_owned(),
            residency_class: ResidencyClass::Streaming,
            params_total,
            params_active,
            structural_params_total,
            effective_disk_bytes: eff_bytes,
            resident_min_bytes,
            kv_per_tok: layers_u32.saturating_mul(DEFAULT_KV_BYTES_PER_LAYER_FALLBACK),
            recurrent_bytes: 0,
            architecture: strata.architecture,
            skeleton_architecture: strata.skeleton_architecture,
            pack_kind: Some(flm_get::CheckpointPackKind::StrataPack),
        };
    }

    if let Some((gguf, quant_hint)) = inspect_gguf_entry_path(&entry.path) {
        let layers = gguf.layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
        let probed_ctx = gguf.max_context.filter(|&c| c > 0);
        let raw_max_context = probed_ctx.unwrap_or(DEFAULT_UNPROBED_MAX_CONTEXT);
        let max_context = cap_bounded_context(capabilities, raw_max_context);
        let structural_params_total = (gguf.params_total > 0).then_some(gguf.params_total);
        let params_total = structural_params_total.unwrap_or_else(|| disk_bytes.saturating_mul(2));
        let params_active = if gguf.params_active > 0 {
            gguf.params_active
        } else {
            params_total
        };
        let is_moe = params_active < params_total;
        let resident_min_bytes = compute_resident_min_bytes(None, is_moe, disk_bytes);
        let layers_u32 = u32::try_from(layers).unwrap_or(DEFAULT_GGUF_FALLBACK_LAYERS_U32);
        return ResolvedEntryGeometry {
            layers,
            raw_max_context,
            max_context,
            probed_max_context: probed_ctx.map(|c| cap_bounded_context(capabilities, c)),
            quantisation: quant_hint
                .or(gguf.dominant_quant)
                .unwrap_or_else(|| DEFAULT_QUANT_CODE.to_owned()),
            residency_class: if is_moe {
                ResidencyClass::Streaming
            } else {
                ResidencyClass::Resident
            },
            params_total,
            params_active,
            structural_params_total,
            effective_disk_bytes: disk_bytes,
            resident_min_bytes,
            kv_per_tok: layers_u32.saturating_mul(DEFAULT_KV_BYTES_PER_LAYER_FALLBACK),
            recurrent_bytes: 0,
            architecture: gguf.architecture.clone(),
            skeleton_architecture: gguf.architecture,
            pack_kind: Some(flm_get::CheckpointPackKind::Gguf),
        };
    }

    let header_stats = inspect_safetensors_headers_for_entry(entry);
    let (cfg_ctx, cfg_arch) = probe_config_json_context_and_arch(&entry.path);
    let raw_max_context = cfg_ctx.unwrap_or(DEFAULT_UNPROBED_MAX_CONTEXT);
    let max_context = if let Some(c) = cfg_ctx {
        cap_bounded_context(capabilities, c)
    } else if capabilities.max_context.0 > 0 {
        usize::try_from(capabilities.max_context.0).unwrap_or(DEFAULT_UNPROBED_MAX_CONTEXT)
    } else {
        DEFAULT_UNPROBED_MAX_CONTEXT
    };
    let structural_params_total =
        header_stats.and_then(|(h_tot, _, _)| (h_tot > 0).then_some(h_tot));
    let (params_total, params_active, effective_disk_bytes) = match header_stats {
        Some((h_tot, h_act, h_bytes)) if h_tot > 0 => (h_tot, h_act, disk_bytes.max(h_bytes)),
        _ => (
            disk_bytes.saturating_mul(2),
            disk_bytes.saturating_mul(2),
            disk_bytes,
        ),
    };
    let is_moe = params_active < params_total;
    let resident_min_bytes = compute_resident_min_bytes(None, is_moe, effective_disk_bytes);
    ResolvedEntryGeometry {
        layers: DEFAULT_FALLBACK_LAYERS,
        raw_max_context,
        max_context,
        probed_max_context: cfg_ctx.map(|c| cap_bounded_context(capabilities, c)),
        quantisation: DEFAULT_QUANT_CODE.to_owned(),
        residency_class: if is_moe {
            ResidencyClass::Streaming
        } else {
            ResidencyClass::Resident
        },
        params_total,
        params_active,
        structural_params_total,
        effective_disk_bytes,
        resident_min_bytes,
        kv_per_tok: DEFAULT_UNPROBED_KV_PER_TOK,
        recurrent_bytes: 0,
        architecture: cfg_arch,
        skeleton_architecture: None,
        pack_kind: None,
    }
}

pub(super) fn resolve_structural_resident_min_bytes_for_entry(entry: &ModelEntry) -> Option<u64> {
    if let Some(extras) = lookup_geometry_extras(&entry.id)
        && extras.matches_entry(entry)
    {
        if extras.pack_kind == Some(flm_get::CheckpointPackKind::StrataPack)
            || (extras.resident_min_bytes > 0 && extras.resident_min_bytes < extras.disk_bytes)
        {
            return Some(extras.resident_min_bytes);
        }
        if extras.pack_kind.is_some() && extras.resident_min_bytes >= extras.disk_bytes {
            return None;
        }
    }

    #[cfg(test)]
    record_tl_geometry_disk_probe();
    if let Some(ref spec) = entry.spec {
        let is_moe = spec
            .layers
            .iter()
            .any(|l| matches!(l.mlp, flm_common::plan::MlpKind::Moe))
            || !spec.is_dense();
        let raw_ctx = spec.max_position_embeddings();
        let floor = compute_resident_min_bytes(Some(spec), is_moe, entry.disk_usage_bytes);
        record_geometry_extras(
            &entry.id,
            ResolvedGeometryExtras {
                source_path: Some(entry.path.clone()),
                source_disk_bytes: entry.disk_usage_bytes,
                geometry_probed: true,
                disk_bytes: entry.disk_usage_bytes,
                resident_min_bytes: floor,
                probed_max_context: (raw_ctx > 0).then_some(raw_ctx),
                kv_bytes_per_tok: compute_spec_kv_bytes_per_tok(spec),
                recurrent_state_bytes: spec.recurrent_state_bytes() as u64,
                architecture: Some(spec.arch.as_str().to_owned()),
                skeleton_architecture: None,
                pack_kind: Some(flm_get::CheckpointPackKind::SafeTensors),
                structural_params_probed: false,
                params_total_structural: None,
                full_geometry: None,
                modality: None,
            },
        );
        return is_moe.then_some(floor);
    }

    if !entry.path.is_file()
        && let Some(strata) = flm_get::inspect_local_strata_pack(&entry.path)
    {
        let eff_disk = entry.disk_usage_bytes.max(strata.total_bytes);
        let floor = compute_strata_lowram_floor_bytes(&entry.path, &strata, eff_disk);
        let layers = strata.layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
        let layers_u32 = u32::try_from(layers).unwrap_or(DEFAULT_STRATA_FALLBACK_LAYERS_U32);
        record_geometry_extras(
            &entry.id,
            ResolvedGeometryExtras {
                source_path: Some(entry.path.clone()),
                source_disk_bytes: entry.disk_usage_bytes,
                geometry_probed: true,
                disk_bytes: eff_disk,
                resident_min_bytes: floor,
                probed_max_context: strata.max_context.filter(|&c| c > 0),
                kv_bytes_per_tok: layers_u32.saturating_mul(DEFAULT_KV_BYTES_PER_LAYER_FALLBACK),
                recurrent_state_bytes: 0,
                architecture: strata.architecture,
                skeleton_architecture: strata.skeleton_architecture,
                pack_kind: Some(flm_get::CheckpointPackKind::StrataPack),
                structural_params_probed: true,
                params_total_structural: strata.params_total.filter(|&p| p > 0),
                full_geometry: None,
                modality: None,
            },
        );
        return Some(floor);
    }

    if let Some((gguf, _quant_hint)) = inspect_gguf_entry_path(&entry.path) {
        let is_moe = gguf.params_active > 0 && gguf.params_active < gguf.params_total;
        let floor = compute_resident_min_bytes(None, is_moe, entry.disk_usage_bytes);
        let layers = gguf.layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
        let layers_u32 = u32::try_from(layers).unwrap_or(DEFAULT_GGUF_FALLBACK_LAYERS_U32);
        record_geometry_extras(
            &entry.id,
            ResolvedGeometryExtras {
                source_path: Some(entry.path.clone()),
                source_disk_bytes: entry.disk_usage_bytes,
                geometry_probed: true,
                disk_bytes: entry.disk_usage_bytes,
                resident_min_bytes: floor,
                probed_max_context: gguf.max_context.filter(|&c| c > 0),
                kv_bytes_per_tok: layers_u32.saturating_mul(DEFAULT_KV_BYTES_PER_LAYER_FALLBACK),
                recurrent_state_bytes: 0,
                architecture: gguf.architecture.clone(),
                skeleton_architecture: gguf.architecture,
                pack_kind: Some(flm_get::CheckpointPackKind::Gguf),
                structural_params_probed: true,
                params_total_structural: (gguf.params_total > 0).then_some(gguf.params_total),
                full_geometry: None,
                modality: None,
            },
        );
        return is_moe.then_some(floor);
    }

    let (cfg_ctx, cfg_arch) = probe_config_json_context_and_arch(&entry.path);
    if cfg_ctx.is_some() || cfg_arch.is_some() {
        record_geometry_extras(
            &entry.id,
            ResolvedGeometryExtras {
                source_path: Some(entry.path.clone()),
                source_disk_bytes: entry.disk_usage_bytes,
                geometry_probed: true,
                disk_bytes: entry.disk_usage_bytes,
                resident_min_bytes: entry.disk_usage_bytes,
                probed_max_context: cfg_ctx,
                kv_bytes_per_tok: DEFAULT_UNPROBED_KV_PER_TOK,
                recurrent_state_bytes: 0,
                architecture: cfg_arch,
                skeleton_architecture: None,
                pack_kind: Some(flm_get::CheckpointPackKind::SafeTensors),
                structural_params_probed: false,
                params_total_structural: None,
                full_geometry: None,
                modality: None,
            },
        );
    }
    None
}

pub(super) fn compute_resident_min_bytes(
    spec: Option<&ModelSpec>,
    is_moe: bool,
    effective_disk_bytes: u64,
) -> u64 {
    if !is_moe {
        return effective_disk_bytes;
    }
    if let Some(s) = spec
        && s.dims.hidden_size >= MOE_FULL_SIZE_HIDDEN_THRESHOLD
    {
        return match u64::try_from(s.non_expert_resident_bytes()) {
            Ok(v) => v.max(STREAMED_MOE_MIN_RESIDENT_BYTES),
            Err(_overflow) => STREAMED_MOE_MIN_RESIDENT_BYTES,
        };
    }
    effective_disk_bytes.min(STREAMED_MOE_MIN_RESIDENT_BYTES)
}

pub(crate) fn format_quant_scheme_code(quant: &flm_common::QuantScheme) -> String {
    let code = match quant {
        flm_common::QuantScheme::Plain { dtype } => {
            return dtype.as_safetensors_str().to_lowercase();
        }
        flm_common::QuantScheme::Affine4Bit { .. } => DEFAULT_QUANT_CODE,
        flm_common::QuantScheme::Affine8Bit { .. } => "q8",
        flm_common::QuantScheme::Awq4 { .. } => "awq4",
        flm_common::QuantScheme::Gptq4 { .. } => "gptq4",
        flm_common::QuantScheme::Mxfp4 => "mxfp4",
        flm_common::QuantScheme::Fp8E4m3 { .. } => "fp8",
        flm_common::QuantScheme::Q4K => "q4_k",
        flm_common::QuantScheme::Iq4Nl => "iq4_nl",
        flm_common::QuantScheme::Q6K => "q6_k",
        flm_common::QuantScheme::Q5K => "q5_k",
        flm_common::QuantScheme::Q3K => "q3_k",
        flm_common::QuantScheme::Q2K => "q2_k",
        flm_common::QuantScheme::Iq4Xs => "iq4_xs",
    };
    code.to_owned()
}

fn json_usize(value: &serde_json::Value, key: &str) -> Option<usize> {
    let n = value.get(key)?.as_u64()?;
    match usize::try_from(n) {
        Ok(u) => Some(u),
        Err(conv_err) => {
            tracing::trace!("usize conversion failed for key {key}: {conv_err}");
            None
        }
    }
}

fn json_u64(value: &serde_json::Value, key: &str) -> Option<u64> {
    value.get(key).and_then(serde_json::Value::as_u64)
}

pub(super) fn json_u64_either(value: &serde_json::Value, key: &str) -> Option<u64> {
    json_u64(value, key).or_else(|| value.get(KEY_TEXT_CONFIG).and_then(|tc| json_u64(tc, key)))
}

pub(super) fn json_usize_either(value: &serde_json::Value, key: &str) -> Option<usize> {
    json_usize(value, key).or_else(|| {
        value
            .get(KEY_TEXT_CONFIG)
            .and_then(|tc| json_usize(tc, key))
    })
}

pub(super) fn fallback_max_context_or(probed: Option<usize>) -> usize {
    probed.unwrap_or(DEFAULT_FALLBACK_MAX_CONTEXT)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::catalogue::{
        CATALOGUE_SCAN_CACHE_TTL, ModelCard, ModelCatalogue, ModelEntry, ModelStatus,
    };

    fn write_minimal_gguf_v3(
        path: &Path,
        arch: &str,
        ctx_len: u32,
        tensor_dim: u64,
    ) -> std::io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count = 2

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        // kv 0: general.architecture = arch (GGUF_TYPE_STRING = 8)
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, arch);
        // kv 1: <arch>.context_length = ctx_len (GGUF_TYPE_UINT32 = 4)
        write_str(&mut buf, &format!("{arch}.context_length"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&ctx_len.to_le_bytes());
        // tensor 0: blk.0.ffn_gate.weight [tensor_dim, tensor_dim] F32
        write_str(&mut buf, "blk.0.ffn_gate.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&tensor_dim.to_le_bytes());
        buf.extend_from_slice(&tensor_dim.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        std::fs::write(path, buf)
    }

    fn write_minimal_strata_dir(
        dir: &Path,
        params_total: u64,
        context: u32,
    ) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(flm_get::STRATA_FILE_EXPERTS_BIN), b"experts")?;
        std::fs::write(
            dir.join(flm_get::STRATA_FILE_INDEX_TXT),
            b"# strata pack index\n",
        )?;
        std::fs::write(
            dir.join(flm_get::STRATA_FILE_NATIVE_EXPERTS_TXT),
            b"# strata native experts\n",
        )?;
        std::fs::write(dir.join(flm_get::STRATA_FILE_LABELS_BIN), b"labels")?;
        std::fs::write(
            dir.join(flm_get::STRATA_FILE_LATENT_DENSE_Q4),
            b"latent_dense_q4",
        )?;
        write_minimal_gguf_v3(
            &dir.join(flm_get::STRATA_FILE_SKELETON_GGUF),
            "latent_moe",
            context,
            64,
        )?;
        let model_json = format!(
            "{{\"architecture\":\"latent_moe\",\"params\":{params_total},\"active_params\":1500000000,\"layers\":24,\"context\":{context}}}"
        );
        std::fs::write(dir.join(flm_get::STRATA_FILE_MODEL_JSON), model_json)
    }

    #[test]
    fn from_entry_and_structural_params_hit_cache_and_skip_safetensors_on_gguf_and_strata() {
        let temp = tempfile::tempdir().expect("tempdir");

        // 1. Strata pack directory
        let strata_dir = temp.path().join("synthetic-strata-pack");
        write_minimal_strata_dir(&strata_dir, 12_000_000_000, 65_536).expect("write strata dir");
        let strata_entry = ModelEntry::new(
            "synthetic-strata-cache-test",
            strata_dir.clone(),
            ModelStatus::Ready,
            4096,
            None,
        );
        let st_before = TL_SAFETENSORS_HEADER_PROBES.with(std::cell::Cell::get);
        let geo_before = TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get);

        let card1 = ModelCard::from_entry(
            &strata_entry,
            flm_common::model_card::ModelResidency::Unloaded,
            crate::catalogue::ModelMeasurements::Unmeasured,
            ModelCapabilities::local_default(flm_agent::TokenCount(0)),
        );
        assert_eq!(card1.geometry.params_total, 12_000_000_000);
        assert_eq!(card1.geometry.max_context, 65_536);
        assert_eq!(
            TL_SAFETENSORS_HEADER_PROBES.with(std::cell::Cell::get),
            st_before,
            "StrataPack dir must NEVER invoke inspect_safetensors_headers_in_dir"
        );
        assert_eq!(
            TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get),
            geo_before + 1,
            "cold StrataPack from_entry must probe disk exactly once"
        );

        // Delete strata metadata on disk to prove subsequent calls are pure cache hits!
        std::fs::remove_dir_all(&strata_dir).expect("remove strata dir");
        let geo_after_first = TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get);
        let card2 = ModelCard::from_entry(
            &strata_entry,
            flm_common::model_card::ModelResidency::Unloaded,
            crate::catalogue::ModelMeasurements::Unmeasured,
            ModelCapabilities::local_default(flm_agent::TokenCount(0)),
        );
        let cached_params = ModelCard::structural_total_params(&strata_entry);
        assert_eq!(card2.geometry.params_total, 12_000_000_000);
        assert_eq!(cached_params, Some(12_000_000_000));
        assert_eq!(
            TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get),
            geo_after_first,
            "warm StrataPack from_entry + structural_total_params must perform 0 disk probes"
        );

        // 2. GGUF directory
        let gguf_dir = temp.path().join("synthetic-gguf-pack");
        std::fs::create_dir_all(&gguf_dir).expect("create gguf dir");
        write_minimal_gguf_v3(&gguf_dir.join("weights-q4_k_m.gguf"), "llama", 16_384, 512)
            .expect("write minimal gguf");
        let gguf_entry = ModelEntry::new(
            "synthetic-gguf-cache-test",
            gguf_dir.clone(),
            ModelStatus::Ready,
            2048,
            None,
        );
        let st_before_gguf = TL_SAFETENSORS_HEADER_PROBES.with(std::cell::Cell::get);
        let gguf_geo_before = TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get);
        let gguf_params_1 = ModelCard::structural_total_params(&gguf_entry);
        assert_eq!(gguf_params_1, Some(512 * 512));
        assert_eq!(
            TL_SAFETENSORS_HEADER_PROBES.with(std::cell::Cell::get),
            st_before_gguf,
            "GGUF dir must NEVER invoke inspect_safetensors_headers_in_dir"
        );
        assert_eq!(
            TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get),
            gguf_geo_before + 1
        );

        std::fs::remove_dir_all(&gguf_dir).expect("remove gguf dir");
        let gguf_params_2 = ModelCard::structural_total_params(&gguf_entry);
        assert_eq!(gguf_params_2, Some(512 * 512));
        assert_eq!(
            TL_GEOMETRY_DISK_PROBES.with(std::cell::Cell::get),
            gguf_geo_before + 1,
            "warm GGUF structural_total_params must perform 0 disk probes"
        );
    }

    #[tokio::test]
    async fn resolve_modality_caches_and_catalogue_mutations_invalidate_immediately() {
        assert_eq!(
            CATALOGUE_SCAN_CACHE_TTL,
            std::time::Duration::from_secs(30),
            "catalogue scan cache TTL must be raised to 30s"
        );

        let temp = tempfile::tempdir().expect("tempdir");
        let models_root = temp.path().join("models");
        let m1_dir = models_root.join("synthetic-modality-model");
        std::fs::create_dir_all(&m1_dir).expect("create m1 dir");
        std::fs::write(
            m1_dir.join(FILE_CONFIG_JSON),
            r#"{"model_type":"multimodal_test","vision_config":{"hidden_size":128}}"#,
        )
        .expect("write vision config.json");
        std::fs::write(m1_dir.join("model.safetensors"), b"placeholder").expect("write weight");

        let mut catalogue = ModelCatalogue::new(&models_root);
        let initial = catalogue.scan().await.expect("initial scan");
        assert_eq!(initial.len(), 1);
        assert!(
            catalogue.is_scan_fresh(),
            "catalogue must report fresh right after scan"
        );

        // Warm modality cache, then rewrite config.json without vision_config: cache must serve hit.
        let mod_first = crate::models::resolve_modality("synthetic-modality-model", &m1_dir).await;
        assert!(mod_first.supports_vision);
        std::fs::write(
            m1_dir.join(FILE_CONFIG_JSON),
            r#"{"model_type":"text_only_test"}"#,
        )
        .expect("rewrite text-only config.json");
        let mod_cached = crate::models::resolve_modality("synthetic-modality-model", &m1_dir).await;
        assert!(
            mod_cached.supports_vision,
            "resolve_modality must hit cache without re-reading disk before invalidation"
        );

        // Add a second model directory on disk while scan cache is fresh: scan_if_stale reuses cache.
        let m2_dir = models_root.join("synthetic-second-model");
        std::fs::create_dir_all(&m2_dir).expect("create m2 dir");
        std::fs::write(m2_dir.join(FILE_CONFIG_JSON), r#"{"model_type":"dense"}"#)
            .expect("write m2 config");
        std::fs::write(m2_dir.join("model.safetensors"), b"placeholder").expect("write m2 weight");
        let cached_list = catalogue.scan_if_stale().await.expect("scan_if_stale");
        assert_eq!(
            cached_list.len(),
            1,
            "scan_if_stale must reuse 30s TTL cache while fresh"
        );

        // Mutating the catalogue (`register_model`) must IMMEDIATELY invalidate BOTH the scan TTL
        // cache AND the geometry/modality cache for that model!
        catalogue.register_model(ModelEntry::new(
            "synthetic-modality-model",
            m1_dir.clone(),
            ModelStatus::Ready,
            256,
            None,
        ));
        assert!(
            !catalogue.is_scan_fresh(),
            "register_model must immediately invalidate the 30s scan cache"
        );
        let mod_refreshed =
            crate::models::resolve_modality("synthetic-modality-model", &m1_dir).await;
        assert!(
            !mod_refreshed.supports_vision,
            "register_model must immediately invalidate cached modality so updated config.json is read"
        );

        let after_register = catalogue
            .scan_if_stale()
            .await
            .expect("scan_if_stale after register");
        assert_eq!(
            after_register.len(),
            2,
            "scan_if_stale after mutation must re-scan disk immediately and discover new model"
        );
        assert!(catalogue.is_scan_fresh());

        // `prune_model` must also immediately invalidate the scan cache.
        let pruned = catalogue
            .prune_model("synthetic-second-model")
            .await
            .expect("prune_model");
        assert!(pruned.is_some());
        assert!(
            !catalogue.is_scan_fresh(),
            "prune_model must immediately invalidate the 30s scan cache"
        );
    }
}
