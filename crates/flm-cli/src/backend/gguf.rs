//! Direct `.gguf` checkpoint and GGUF directory loading (`L144`, `L190.A`).
//!
//! [`flm_model::loader::load_model_from_gguf_file`] keeps `Q4_0` projections bit-exact as CPU tile
//! weights, so a `.gguf` file or downloaded GGUF directory (including `ollama://` pulls) runs the
//! same weights here as in `llama.cpp`.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{GenerationConfig, Result};
use flm_engine::Engine;
use flm_model::loader::ActiveLayerMask;
use flm_safetensors::gguf::{GgufMappedStore, GgufMetadataValue, GgufTensorType};
use gpu_compute::ComputeDevice;

use super::{
    BackendKind, init_context,
    model_dir_resolver::{
        has_any_safetensors_in_dir, resolve_model_dir, resolve_primary_gguf_in_dir,
    },
};

/// File extension of GGUF checkpoints.
const GGUF_EXTENSION: &str = "gguf";
const FILE_TOKENIZER_JSON: &str = "tokenizer.json";
const FILE_GENERATION_CONFIG_JSON: &str = "generation_config.json";
const GGUF_BLOCK_PREFIX: &str = "blk.";
const GGUF_EXPS_WEIGHT_SUFFIX: &str = "_exps.weight";
const DEFAULT_GGUF_ARCHITECTURE: &str = "llama";
const GGUF_FFN_UP_EXPS_SUFFIX: &str = ".ffn_up_exps.weight";
const GGUF_FFN_GATE_EXPS_SUFFIX: &str = ".ffn_gate_exps.weight";
const GGUF_FFN_DOWN_EXPS_SUFFIX: &str = ".ffn_down_exps.weight";
const MXFP4_NIBBLES_PER_U32: usize = 8;
const MXFP4_BYTES_PER_U32: usize = 4;
const MXFP4_SCALE_GROUP_SIZE: usize = 32;
const MXFP4_SCALE_ALIGN_BYTES: usize = 4;

fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(GGUF_EXTENSION))
}

/// Resolves a `.gguf` file or GGUF model directory to its primary `.gguf` checkpoint (`L190.A`).
///
/// Supports direct `.gguf` files, single-file or multi-shard (`00001-of-0000N.gguf`) GGUF
/// directories, `gguf/` subdirectories, `ollama://` pulled directories, and named installed models.
/// Returns `None` for directories that contain `SafeTensors` weights so native `SafeTensors` loading
/// retains priority, and returns `None` for directories containing only `mmproj-*.gguf`.
#[must_use]
pub fn resolve_gguf_entry(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return has_gguf_extension(path).then(|| path.to_path_buf());
    }
    if path.is_dir() {
        if has_any_safetensors_in_dir(path) {
            return None;
        }
        return resolve_primary_gguf_in_dir(path);
    }
    let raw = path.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    let resolved = resolve_model_dir(path);
    if resolved == path {
        return None;
    }
    if resolved.is_file() {
        return has_gguf_extension(&resolved).then_some(resolved);
    }
    if resolved.is_dir() && !has_any_safetensors_in_dir(&resolved) {
        return resolve_primary_gguf_in_dir(&resolved);
    }
    None
}

/// Returns `true` when `path` names an existing `.gguf` file or resolves to a loadable GGUF
/// model directory (including `ollama://` pulled directories) (`L190.A`).
#[must_use]
pub fn is_gguf_file(path: &Path) -> bool {
    resolve_gguf_entry(path).is_some()
}

fn resolve_generation_config_for_gguf(search_dirs: &[PathBuf]) -> GenerationConfig {
    for dir in search_dirs {
        let gen_cfg_path = dir.join(FILE_GENERATION_CONFIG_JSON);
        if gen_cfg_path.is_file() {
            match GenerationConfig::from_file(&gen_cfg_path) {
                Ok(cfg) => return cfg,
                Err(err) => {
                    tracing::warn!(
                        path = %gen_cfg_path.display(),
                        error = %err,
                        "Failed parsing generation_config.json for GGUF checkpoint; using defaults"
                    );
                }
            }
        }
    }
    GenerationConfig::default()
}

struct ResolvedGgufArtifacts {
    gguf_path: PathBuf,
    search_dirs: Vec<PathBuf>,
    tokenizer: Arc<dyn flm_tokenizer::Tokenizer>,
}

fn resolve_gguf_and_tokenizer(path: &Path) -> Result<ResolvedGgufArtifacts> {
    let gguf_path = resolve_gguf_entry(path).ok_or_else(|| {
        flm_common::Error::Config(format!(
            "No loadable primary .gguf checkpoint found at {}",
            path.display()
        ))
    })?;
    let gguf_parent = gguf_path.parent().ok_or_else(|| {
        flm_common::Error::Config(format!(
            "GGUF path has no parent directory: {}",
            gguf_path.display()
        ))
    })?;
    let mut search_dirs = vec![gguf_parent.to_path_buf()];
    if path.is_dir() && path != gguf_parent {
        search_dirs.push(path.to_path_buf());
    }
    let tokenizer_dir = search_dirs
        .iter()
        .find(|dir| dir.join(FILE_TOKENIZER_JSON).is_file());
    let tokenizer = if let Some(tok_dir) = tokenizer_dir {
        flm_tokenizer::load_tokenizer_from_dir(tok_dir)?
    } else {
        flm_tokenizer::TokenizerSource::GgufVocab(gguf_path.clone())
            .load()
            .map_err(|err| {
                flm_common::Error::Config(format!(
                    "GGUF checkpoint {} has no sibling tokenizer.json and embedded GGUF vocabulary failed to load: {err}",
                    gguf_path.display()
                ))
            })?
    };
    Ok(ResolvedGgufArtifacts {
        gguf_path,
        search_dirs,
        tokenizer,
    })
}

/// Reads the total transformer layer count (`<arch>.block_count`) from a GGUF header without
/// loading tensor weights.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the GGUF header cannot be opened or lacks `block_count`.
pub fn inspect_gguf_num_layers(path: &Path) -> Result<usize> {
    let gguf_path = resolve_gguf_entry(path).ok_or_else(|| {
        flm_common::Error::Config(format!(
            "No loadable primary .gguf checkpoint found at {}",
            path.display()
        ))
    })?;
    let store = GgufMappedStore::open(&gguf_path).map_err(|err| {
        flm_common::Error::Config(format!(
            "Failed opening GGUF header {}: {err}",
            gguf_path.display()
        ))
    })?;
    let arch = if let Some(name) = store.architecture() {
        name
    } else {
        tracing::debug!(
            path = %gguf_path.display(),
            default_arch = DEFAULT_GGUF_ARCHITECTURE,
            "GGUF metadata missing general.architecture; using default fallback for sizing"
        );
        DEFAULT_GGUF_ARCHITECTURE
    };
    let block_count_key = format!("{arch}.block_count");
    let count_u64 = match store.metadata().get(&block_count_key) {
        Some(GgufMetadataValue::U32(v)) => u64::from(*v),
        Some(GgufMetadataValue::U64(v)) => *v,
        Some(GgufMetadataValue::I32(v)) => u64::try_from(*v).map_err(|err| {
            flm_common::Error::Config(format!(
                "Invalid negative {block_count_key} in {}: {err}",
                gguf_path.display()
            ))
        })?,
        Some(GgufMetadataValue::I64(v)) => u64::try_from(*v).map_err(|err| {
            flm_common::Error::Config(format!(
                "Invalid negative {block_count_key} in {}: {err}",
                gguf_path.display()
            ))
        })?,
        _ => {
            return Err(flm_common::Error::Config(format!(
                "GGUF checkpoint {} is missing required '{block_count_key}' metadata",
                gguf_path.display()
            )));
        }
    };
    let raw_count = usize::try_from(count_u64).map_err(|err| {
        flm_common::Error::Config(format!(
            "GGUF {block_count_key} ({count_u64}) overflows usize: {err}"
        ))
    })?;
    let trailing_nextn =
        flm_model::loader::gguf::count_trailing_gguf_nextn_blocks(&store, raw_count);
    Ok(raw_count.saturating_sub(trailing_nextn))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GgufFallbackGeometry {
    total_experts: usize,
    slot_bytes: usize,
    non_expert_bytes: u64,
}

fn gguf_meta_usize(store: &GgufMappedStore, key: &str) -> Option<usize> {
    let raw_u64 = match store.metadata().get(key)? {
        GgufMetadataValue::U32(v) => u64::from(*v),
        GgufMetadataValue::U64(v) => *v,
        GgufMetadataValue::I32(v) => match u64::try_from(*v) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(key, error = %err, "Ignoring negative I32 GGUF metadata value");
                return None;
            }
        },
        GgufMetadataValue::I64(v) => match u64::try_from(*v) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(key, error = %err, "Ignoring negative I64 GGUF metadata value");
                return None;
            }
        },
        _ => return None,
    };
    match usize::try_from(raw_u64) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(key, raw_u64, error = %err, "GGUF metadata integer overflows usize");
            None
        }
    }
}

const fn mxfp4_proj_slot_bytes(out_features: usize, in_features: usize) -> usize {
    let w_bytes = out_features
        .saturating_mul(in_features.div_euclid(MXFP4_NIBBLES_PER_U32))
        .saturating_mul(MXFP4_BYTES_PER_U32);
    let s_bytes = out_features
        .saturating_mul(in_features.div_euclid(MXFP4_SCALE_GROUP_SIZE))
        .next_multiple_of(MXFP4_SCALE_ALIGN_BYTES);
    w_bytes.saturating_add(s_bytes)
}

const fn mxfp4_expert_bundle_slot_bytes(hidden: usize, intermediate: usize) -> usize {
    let up_gate = mxfp4_proj_slot_bytes(intermediate, hidden).saturating_mul(2);
    let down = mxfp4_proj_slot_bytes(hidden, intermediate);
    up_gate.saturating_add(down)
}

fn parse_gguf_block_index(tensor_name: &str) -> Option<usize> {
    let rest = tensor_name.strip_prefix(GGUF_BLOCK_PREFIX)?;
    let (idx_str, _) = rest.split_once('.')?;
    match idx_str.parse::<usize>() {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::trace!(tensor = tensor_name, error = %err, "Non-numeric GGUF block prefix");
            None
        }
    }
}

fn inspect_gguf_fallback_geometry(
    gguf_path: &Path,
    layer_mask: ActiveLayerMask,
) -> Option<GgufFallbackGeometry> {
    let store = match GgufMappedStore::open(gguf_path) {
        Ok(opened) => opened,
        Err(err) => {
            tracing::debug!(
                path = %gguf_path.display(),
                error = %err,
                "Failed inspecting GGUF header for fallback stream sizing"
            );
            return None;
        }
    };
    let arch = if let Some(name) = store.architecture() {
        name
    } else {
        tracing::debug!(
            path = %gguf_path.display(),
            default_arch = DEFAULT_GGUF_ARCHITECTURE,
            "GGUF metadata missing general.architecture; using default fallback for sizing"
        );
        DEFAULT_GGUF_ARCHITECTURE
    };
    let raw_layers = gguf_meta_usize(&store, &format!("{arch}.block_count"))?;
    let trailing_nextn =
        flm_model::loader::gguf::count_trailing_gguf_nextn_blocks(&store, raw_layers);
    let num_layers = raw_layers.saturating_sub(trailing_nextn);
    let experts_per_layer = gguf_meta_usize(&store, &format!("{arch}.expert_count"))?;
    if experts_per_layer == 0 || num_layers == 0 {
        return None;
    }

    let mut active_moe_layers = 0usize;
    let mut first_active_moe_layer = None;
    for layer_idx in 0..num_layers {
        if !layer_mask.is_layer_active(layer_idx) {
            continue;
        }
        let up_key = format!("{GGUF_BLOCK_PREFIX}{layer_idx}{GGUF_FFN_UP_EXPS_SUFFIX}");
        let gate_key = format!("{GGUF_BLOCK_PREFIX}{layer_idx}{GGUF_FFN_GATE_EXPS_SUFFIX}");
        if store.tensors().contains_key(&up_key) || store.tensors().contains_key(&gate_key) {
            active_moe_layers = active_moe_layers.saturating_add(1);
            if first_active_moe_layer.is_none() {
                first_active_moe_layer = Some(layer_idx);
            }
        }
    }
    let total_experts = active_moe_layers.saturating_mul(experts_per_layer);
    if total_experts == 0 {
        return None;
    }

    let sample_layer = first_active_moe_layer?;
    let sample_keys = [
        format!("{GGUF_BLOCK_PREFIX}{sample_layer}{GGUF_FFN_UP_EXPS_SUFFIX}"),
        format!("{GGUF_BLOCK_PREFIX}{sample_layer}{GGUF_FFN_GATE_EXPS_SUFFIX}"),
        format!("{GGUF_BLOCK_PREFIX}{sample_layer}{GGUF_FFN_DOWN_EXPS_SUFFIX}"),
    ];
    let has_mxfp4_exps = sample_keys.iter().any(|k| {
        store
            .tensors()
            .get(k)
            .is_some_and(|d| d.ggml_type == GgufTensorType::Mxfp4)
    });
    let hidden_opt = gguf_meta_usize(&store, &format!("{arch}.embedding_length"));
    let inter_opt = gguf_meta_usize(&store, &format!("{arch}.expert_feed_forward_length"))
        .or_else(|| gguf_meta_usize(&store, &format!("{arch}.feed_forward_length")));
    let slot_bytes = if has_mxfp4_exps
        && let (Some(hidden), Some(inter)) = (hidden_opt, inter_opt)
        && hidden > 0
        && inter > 0
    {
        mxfp4_expert_bundle_slot_bytes(hidden, inter)
    } else {
        let summed: usize = sample_keys
            .iter()
            .filter_map(|k| store.tensors().get(k))
            .map(|d| d.byte_len.div_euclid(experts_per_layer))
            .sum();
        if summed > 0 {
            summed
        } else {
            flm_stream::store::BUNDLE_BYTES
        }
    };

    let mut non_expert_bytes = 0_u64;
    for (name, desc) in store.tensors() {
        if name.ends_with(GGUF_EXPS_WEIGHT_SUFFIX) {
            continue;
        }
        if let Some(layer_idx) = parse_gguf_block_index(name)
            && !layer_mask.is_layer_active(layer_idx)
        {
            continue;
        }
        non_expert_bytes = non_expert_bytes.saturating_add(desc.byte_len as u64);
    }
    Some(GgufFallbackGeometry {
        total_experts,
        slot_bytes,
        non_expert_bytes,
    })
}

fn derive_gguf_fallback_stream_options_from_geometry(
    geom: Option<GgufFallbackGeometry>,
    caps: &flm_common::HostCapabilities,
    explicit_slots: Option<usize>,
) -> flm_stream::StreamOptions {
    let mut opts = flm_stream::StreamOptions {
        mode: flm_stream::StreamMode::Verify,
        warm_on_start: !caps.unified_memory,
        prefetch_depth: flm_common::policy::MIN_ACTIVE_PREFETCH_DEPTH,
        io_threads: flm_stream::DEFAULT_IO_THREADS,
        ..flm_stream::StreamOptions::default()
    };
    if let Some(s) = explicit_slots {
        opts.set_explicit_slots(s);
        return opts;
    }
    let (budget_num, budget_den) = if caps.unified_memory {
        (
            flm_common::policy::UNIFIED_REGIME_S_BUDGET_NUMERATOR,
            flm_common::policy::UNIFIED_REGIME_S_BUDGET_DENOMINATOR,
        )
    } else {
        (
            flm_common::policy::UNIVERSAL_REGIME_S_BUDGET_NUMERATOR,
            flm_common::policy::UNIVERSAL_REGIME_S_BUDGET_DENOMINATOR,
        )
    };
    let candidate = if let Some(g) = geom {
        let slot_bytes = (g.slot_bytes.max(1)) as u64;
        let avail_for_experts = caps.device_memory_bytes.saturating_sub(g.non_expert_bytes);
        let slot_budget = avail_for_experts
            .saturating_mul(budget_num)
            .div_euclid(budget_den);
        let raw_slots = match usize::try_from(slot_budget.div_euclid(slot_bytes)) {
            Ok(slots) => slots,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    total_experts = g.total_experts,
                    "Fallback GGUF slot budget exceeded usize; saturating to total_experts"
                );
                g.total_experts
            }
        };
        // Keep fallback candidates strictly below `total_experts` so `try_init_static_moe_residency`
        // never attempts a doomed static GPU upload after the fit planner already failed;
        // `allocate_device_slot_pool` then re-sizes against live post-trunk memory.
        let streaming_ceiling = g.total_experts.saturating_sub(1).max(1);
        raw_slots.clamp(
            flm_common::policy::MIN_SLOTS.min(streaming_ceiling),
            streaming_ceiling,
        )
    } else {
        let slot_budget = caps
            .device_memory_bytes
            .saturating_mul(budget_num)
            .div_euclid(budget_den);
        let fallback_stride = flm_stream::store::BUNDLE_BYTES.max(1) as u64;
        let raw_fallback = match usize::try_from(slot_budget.div_euclid(fallback_stride)) {
            Ok(slots) => slots,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    max_slots = flm_stream::MAX_SLOTS,
                    "Fallback GGUF slot budget exceeded usize; saturating to MAX_SLOTS"
                );
                flm_stream::MAX_SLOTS
            }
        };
        raw_fallback.clamp(flm_common::policy::MIN_SLOTS, flm_stream::MAX_SLOTS)
    };
    opts.set_dynamic_auto_slots(candidate);
    opts
}

fn derive_gguf_fallback_stream_options(
    gguf_path: &Path,
    caps: &flm_common::HostCapabilities,
    explicit_slots: Option<usize>,
    layer_mask: ActiveLayerMask,
) -> flm_stream::StreamOptions {
    let geom = inspect_gguf_fallback_geometry(gguf_path, layer_mask);
    derive_gguf_fallback_stream_options_from_geometry(geom, caps, explicit_slots)
}

#[derive(Debug, Clone, Copy)]
struct GgufFinishLoadConfig {
    force_cpu: bool,
    layer_mask: ActiveLayerMask,
    fitted_ctx_len: Option<usize>,
}

fn finish_load_gguf_engine(
    artifacts: ResolvedGgufArtifacts,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
    stream_options: flm_stream::StreamOptions,
    finish_cfg: GgufFinishLoadConfig,
) -> Result<Engine> {
    let explicit_ctx = super::active_fit_overrides()
        .explicit_context
        .filter(|&ctx| ctx > 0);
    let effective_ctx_cap =
        explicit_ctx.or_else(|| finish_cfg.fitted_ctx_len.filter(|&ctx| ctx > 0));
    let loaded_model = flm_model::loader::load_model_from_gguf_file_with_mask(
        context,
        &artifacts.gguf_path,
        arch,
        finish_cfg.layer_mask,
    )?;
    let model = Arc::new(match effective_ctx_cap {
        Some(ctx_len) => super::cap_model_max_position_embeddings(loaded_model, ctx_len),
        None => loaded_model,
    });
    let gen_config = resolve_generation_config_for_gguf(&artifacts.search_dirs);
    let mut engine =
        Engine::with_stream_options(model, artifacts.tokenizer, gen_config, stream_options)?;
    if let Some(ctx_len) = effective_ctx_cap {
        let effective_ctx = engine
            .model
            .config
            .max_position_embeddings
            .min(ctx_len)
            .max(1);
        let max_pages = effective_ctx
            .div_ceil(flm_common::policy::DEFAULT_TOKENS_PER_PAGE)
            .max(1);
        engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
            max_pages,
            tokens_per_page: flm_common::policy::DEFAULT_TOKENS_PER_PAGE,
        };
    }
    super::apply_cli_kv_policy_overrides(&mut engine.policy);
    if finish_cfg.force_cpu || engine.model.context.name() == "cpu" {
        engine = engine.with_force_cpu(true);
    }
    engine.set_oracle(None);
    tracing::info!(
        path = %artifacts.gguf_path.display(),
        device = engine.model.context.name(),
        max_position_embeddings = engine.model.config.max_position_embeddings,
        layer_mask = ?finish_cfg.layer_mask,
        "Loaded GGUF checkpoint"
    );
    Ok(engine)
}

/// Loads an [`Engine`] straight from a `.gguf` file or GGUF model directory using an existing
/// [`ComputeDevice`] context and custom [`flm_stream::StreamOptions`] (`L190.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GGUF resolution, tokenizer resolution, or model loading fails.
pub fn load_gguf_engine_with_context(
    path: &Path,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
    stream_options: flm_stream::StreamOptions,
) -> Result<Engine> {
    let artifacts = resolve_gguf_and_tokenizer(path)?;
    let force_cpu = context.name() == "cpu";
    finish_load_gguf_engine(
        artifacts,
        arch,
        context,
        stream_options,
        GgufFinishLoadConfig {
            force_cpu,
            layer_mask: ActiveLayerMask::All,
            fitted_ctx_len: None,
        },
    )
}

/// Loads an [`Engine`] from a `.gguf` file or directory using the unified fit planner (`L203`).
///
/// Honors `--slots`, `--max-ram`, `--memory-mode`, `--ctx-size`, `--prefill-ondemand`, and
/// [`ActiveLayerMask`], deriving [`flm_common::ExecutionPlan`] (`AllResident` or lossless
/// `StreamMode::Verify`) instead of falling back to lossy `StreamMode::SoftMiss` with 64
/// hardcoded slots.
///
/// # Errors
/// Returns [`flm_common::Error`] if GGUF resolution, tokenizer resolution, backend initialization,
/// fit planning, or model loading fails.
pub fn load_gguf_engine_with_options(
    path: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    slots: Option<usize>,
    prefill_mode: flm_engine::StreamedPrefillMode,
    layer_mask: ActiveLayerMask,
) -> Result<Engine> {
    let artifacts = resolve_gguf_and_tokenizer(path)?;
    let context = init_context(backend)?;
    let caps = flm_common::host_capabilities(context.as_ref());
    let (mut stream_options, fitted_ctx_len) = match super::derive_fitted_stream_options(
        path, arch, backend, &caps, slots, layer_mask,
    ) {
        Ok((opts, ctx_len, _chunk)) => (opts, Some(ctx_len)),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "GGUF fit planner unavailable; deriving dynamic auto-sized lossless Verify stream options"
            );
            (
                derive_gguf_fallback_stream_options(&artifacts.gguf_path, &caps, slots, layer_mask),
                None,
            )
        }
    };
    if prefill_mode == flm_engine::StreamedPrefillMode::OnDemand {
        stream_options.prefill_whole_layer = false;
        stream_options.warm_on_start = false;
    }
    let mut engine = finish_load_gguf_engine(
        artifacts,
        arch,
        context,
        stream_options,
        GgufFinishLoadConfig {
            force_cpu: backend == BackendKind::Cpu,
            layer_mask,
            fitted_ctx_len,
        },
    )?;
    engine.set_streamed_prefill_mode(prefill_mode);
    Ok(engine)
}

/// Loads an [`Engine`] from a `.gguf` file or GGUF model directory using a sparse
/// [`ActiveLayerMask`] so distributed worker and head nodes retain only their assigned layers.
///
/// # Errors
/// Returns [`flm_common::Error`] if GGUF resolution, tokenizer resolution, backend initialization,
/// or model loading fails.
pub fn load_gguf_engine_with_layer_mask(
    path: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    layer_mask: ActiveLayerMask,
) -> Result<Engine> {
    load_gguf_engine_with_options(
        path,
        arch,
        backend,
        None,
        flm_engine::StreamedPrefillMode::Auto,
        layer_mask,
    )
}

/// Loads an [`Engine`] straight from a `.gguf` file or GGUF model directory on the requested backend.
///
/// The tokenizer is read from a sibling `tokenizer.json` when present, falling back to the
/// vocabulary embedded inside the GGUF metadata (`tokenizer.ggml.*`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GGUF resolution, tokenizer resolution, backend initialization,
/// or model loading fails.
pub fn load_gguf_engine(path: &Path, arch: Option<&str>, backend: BackendKind) -> Result<Engine> {
    load_gguf_engine_with_layer_mask(path, arch, backend, ActiveLayerMask::All)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_gguf_entry_handles_single_sharded_ollama_and_ignores_mmproj_and_safetensors() {
        let tmp = tempfile::tempdir().expect("create tempdir");

        // 1. Direct .gguf file
        let direct_file = tmp.path().join("direct.gguf");
        std::fs::write(&direct_file, b"GGUF").expect("write direct.gguf");
        assert!(is_gguf_file(&direct_file));
        assert_eq!(resolve_gguf_entry(&direct_file), Some(direct_file));

        // 2. Multi-shard GGUF dir with sibling mmproj -> resolves shard 1, never mmproj
        let sharded_dir = tmp.path().join("sharded_qwen");
        std::fs::create_dir_all(&sharded_dir).expect("create sharded_dir");
        std::fs::write(sharded_dir.join("mmproj-BF16.gguf"), b"GGUF").expect("write mmproj");
        std::fs::write(
            sharded_dir.join("Qwen3-Q4_K_M-00002-of-00002.gguf"),
            b"GGUF",
        )
        .expect("write shard 2");
        let shard1 = sharded_dir.join("Qwen3-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&shard1, b"GGUF").expect("write shard 1");
        assert!(is_gguf_file(&sharded_dir));
        assert_eq!(resolve_gguf_entry(&sharded_dir), Some(shard1));

        // 3. mmproj-only dir -> rejected as non-runnable
        let mmproj_only = tmp.path().join("mmproj_only");
        std::fs::create_dir_all(&mmproj_only).expect("create mmproj_only");
        std::fs::write(mmproj_only.join("mmproj-model-f16.gguf"), b"GGUF").expect("write mmproj");
        assert!(!is_gguf_file(&mmproj_only));
        assert_eq!(resolve_gguf_entry(&mmproj_only), None);

        // 4. Ollama pulled dir with model.gguf + mmproj.gguf + draft.gguf -> resolves model.gguf
        let ollama_dir = tmp.path().join("ollama_gemma4");
        std::fs::create_dir_all(&ollama_dir).expect("create ollama_dir");
        let ollama_model = ollama_dir.join("model.gguf");
        std::fs::write(&ollama_model, b"GGUF").expect("write model.gguf");
        std::fs::write(ollama_dir.join("mmproj.gguf"), b"GGUF").expect("write mmproj.gguf");
        std::fs::write(ollama_dir.join("draft.gguf"), b"GGUF").expect("write draft.gguf");
        assert!(is_gguf_file(&ollama_dir));
        assert_eq!(resolve_gguf_entry(&ollama_dir), Some(ollama_model));

        // 5. Hybrid safetensors + gguf dir -> safetensors loader retains priority
        let hybrid_dir = tmp.path().join("hybrid_model");
        std::fs::create_dir_all(&hybrid_dir).expect("create hybrid_dir");
        std::fs::write(hybrid_dir.join("model.safetensors"), b"ST").expect("write safetensors");
        std::fs::write(hybrid_dir.join("model.gguf"), b"GGUF").expect("write gguf");
        assert!(!is_gguf_file(&hybrid_dir));
        assert_eq!(resolve_gguf_entry(&hybrid_dir), None);
    }

    #[test]
    fn gguf_fallback_stream_options_scales_above_legacy_64_slot_baseline_on_12gb_android() {
        const MIB: u64 = 1024 * 1024;
        const GPT_OSS_HIDDEN: usize = 2_880;
        const GPT_OSS_INTER: usize = 2_880;
        const GPT_OSS_SLOT_BYTES: usize = 13_219_200;
        const GPT_OSS_TOTAL_EXPERTS: usize = 24 * 32;
        const GPT_OSS_NON_EXPERT_BYTES: u64 = 1_392 * MIB;
        const LEGACY_BASELINE_SLOTS: usize = 64;
        const EXPLICIT_SLOTS: usize = 96;

        assert_eq!(
            mxfp4_expert_bundle_slot_bytes(GPT_OSS_HIDDEN, GPT_OSS_INTER),
            GPT_OSS_SLOT_BYTES,
            "MXFP4 expert bundle stride must match exact 13,219,200 B gpt-oss-20b layout"
        );
        let geom = GgufFallbackGeometry {
            total_experts: GPT_OSS_TOTAL_EXPERTS,
            slot_bytes: GPT_OSS_SLOT_BYTES,
            non_expert_bytes: GPT_OSS_NON_EXPERT_BYTES,
        };
        let sdk37_caps = flm_common::HostCapabilities::new(
            5_376 * MIB,
            flm_common::plan::VULKAN_SSBO_LIMIT_SDK37_BYTES,
            flm_common::plan::VULKAN_SSBO_LIMIT_SDK37_BYTES,
            true,
        );
        let sdk33_caps = flm_common::HostCapabilities::new(
            5_376 * MIB,
            flm_common::plan::VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES,
            flm_common::plan::VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES,
            true,
        );

        for caps in [sdk37_caps, sdk33_caps] {
            let auto_opts =
                derive_gguf_fallback_stream_options_from_geometry(Some(geom), &caps, None);
            assert_eq!(auto_opts.mode, flm_stream::StreamMode::Verify);
            assert_eq!(
                auto_opts.slot_sizing,
                flm_stream::SlotSizingPolicy::DynamicAuto,
                "fallback auto mode must stay DynamicAuto so post-trunk live sizing runs"
            );
            assert!(
                !auto_opts.warm_on_start,
                "UMA/Android fallback must disable duplicate Tier-2 page-cache warming"
            );
            assert!(
                auto_opts.slots > LEGACY_BASELINE_SLOTS && auto_opts.slots < GPT_OSS_TOTAL_EXPERTS,
                "12 GB Android fallback must scale well above legacy 64 slots without forcing static residency, got {}",
                auto_opts.slots
            );

            let explicit_opts = derive_gguf_fallback_stream_options_from_geometry(
                Some(geom),
                &caps,
                Some(EXPLICIT_SLOTS),
            );
            assert_eq!(
                explicit_opts.slot_sizing,
                flm_stream::SlotSizingPolicy::Explicit
            );
            assert_eq!(explicit_opts.slots, EXPLICIT_SLOTS);
        }
    }

    #[test]
    fn inspect_gguf_fallback_geometry_reads_mxfp4_experts_and_scopes_layer_mask() {
        const NUM_LAYERS: u32 = 2;
        const NUM_EXPERTS: u32 = 4;
        const HIDDEN_U32: u32 = 64;
        const INTER_U32: u32 = 64;
        const HIDDEN: usize = HIDDEN_U32 as usize;
        const INTER: usize = INTER_U32 as usize;
        const BLOCK_BYTES: usize = 17;
        const GROUP_SIZE: usize = 32;

        let tmp = tempfile::tempdir().expect("create tempdir");
        let gguf_path = tmp.path().join("mini_mxfp4.gguf");
        let proj_bytes =
            (INTER * HIDDEN.div_euclid(GROUP_SIZE) * BLOCK_BYTES) * (NUM_EXPERTS as usize);
        let mut writer = flm_safetensors::GgufWriter::new();
        writer.add_string("general.architecture", "gpt-oss");
        writer.add_u32("gpt-oss.block_count", NUM_LAYERS);
        writer.add_u32("gpt-oss.expert_count", NUM_EXPERTS);
        writer.add_u32("gpt-oss.embedding_length", HIDDEN_U32);
        writer.add_u32("gpt-oss.feed_forward_length", INTER_U32);
        for layer in 0..NUM_LAYERS {
            for suffix in [
                "ffn_up_exps.weight",
                "ffn_gate_exps.weight",
                "ffn_down_exps.weight",
            ] {
                writer.add_tensor(
                    format!("blk.{layer}.{suffix}"),
                    vec![
                        u64::from(HIDDEN_U32),
                        u64::from(INTER_U32),
                        u64::from(NUM_EXPERTS),
                    ],
                    GgufTensorType::Mxfp4,
                    vec![0_u8; proj_bytes],
                );
            }
        }
        writer
            .write_to_file(&gguf_path)
            .expect("write synthetic MXFP4 gguf");

        let full = inspect_gguf_fallback_geometry(&gguf_path, ActiveLayerMask::All)
            .expect("full geometry resolves");
        assert_eq!(full.total_experts, (NUM_LAYERS * NUM_EXPERTS) as usize);
        assert_eq!(
            full.slot_bytes,
            mxfp4_expert_bundle_slot_bytes(HIDDEN, INTER)
        );

        let half = inspect_gguf_fallback_geometry(
            &gguf_path,
            ActiveLayerMask::Range {
                start: 0,
                end: 1,
                include_embed: true,
                include_head: false,
                include_mtp: false,
            },
        )
        .expect("half shard geometry resolves");
        assert_eq!(half.total_experts, NUM_EXPERTS as usize);
        assert_eq!(half.slot_bytes, full.slot_bytes);
    }
}
