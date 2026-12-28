#![forbid(unsafe_code)]
//! Explicit fit overrides, canonical `flm-config` setting resolution, and `FitPlan` solver (`L140.A.3`, `L181.A`).

use std::{
    path::{Path, PathBuf},
    str::FromStr,
};

use flm_common::{
    Result,
    memory_budget::{ExtraModel, FitPlan, FitTarget},
};
use flm_config::{
    ByteSize, CONFIG_FILE_NAME, FlmConfig, MemoryCoexistenceMode,
    schema::{
        CanonicalFitSettings, ENV_FIT_BATCH_SIZE, ENV_FIT_LEAVE_FREE_RAM, ENV_FIT_MAX_CONTEXT,
        ENV_FIT_MAX_RAM, ENV_FIT_MEMORY_MODE, ENV_FIT_MODEL_DRAFT, FLAG_FIT_BATCH_SIZE,
        FLAG_FIT_BATCH_SIZE_EQ, FLAG_FIT_CTX_SIZE, FLAG_FIT_CTX_SIZE_EQ, FLAG_FIT_LEAVE_FREE_RAM,
        FLAG_FIT_LEAVE_FREE_RAM_EQ, FLAG_FIT_MAX_RAM, FLAG_FIT_MAX_RAM_EQ, FLAG_FIT_MEMORY_MODE,
        FLAG_FIT_MEMORY_MODE_EQ, FLAG_FIT_MODEL_DRAFT, FLAG_FIT_MODEL_DRAFT_EQ,
    },
};
use flm_model::ArchRegistry;
use flm_safetensors::gguf::{GgufMappedStore, GgufMetadataValue};

use super::{
    BackendKind,
    execution_plan::build_device_profile,
    init_context,
    model_dir_resolver::{FILE_CONFIG_JSON, resolve_model_dir, validate_not_unsupported_gguf},
};

const EXT_GGUF: &str = "gguf";
const FALLBACK_DRAFT_KV_BYTES_PER_TOKEN: u64 = 512;
const BF16_KV_ELEM_BYTES: u64 = 4;
const BINDING_CTX_PAGE_ALIGN: usize = 256;
const FALLBACK_KV_PAGE_TOKENS: usize = 16;
const GGUF_META_EMBEDDING_LEN_SUFFIX: &str = "embedding_length";
const GGUF_BITS_PER_BYTE_F64: f64 = 8.0;
const GGUF_Q2K_MAX_BPW: f64 = 2.75;
const GGUF_Q3K_MAX_BPW: f64 = 3.85;
const GGUF_MXFP4_MAX_BPW: f64 = 4.35;
const GGUF_Q4K_MAX_BPW: f64 = 5.15;
const GGUF_Q5K_MAX_BPW: f64 = 5.95;
const GGUF_Q6K_MAX_BPW: f64 = 6.95;
const GGUF_Q8_MAX_BPW: f64 = 9.50;
const GGUF_DEFAULT_AFFINE8_GROUP_SIZE: usize = 64;
/// Host total RAM ceiling (`<= 8 GiB`) at or below which fit planning defaults to `coexist` sizing.
pub const LOW_RAM_COEXIST_THRESHOLD_BYTES: u64 = 8 * flm_common::policy::GIB_BYTES;
/// Numerator (`115 / 100 = 1.15x`) requiring `avail_ram >= predicted_rss * 1.15` before non-coexist sizing.
const AVAIL_RSS_HEADROOM_NUMERATOR: u64 = 115;
/// Denominator (`100`) paired with [`AVAIL_RSS_HEADROOM_NUMERATOR`].
const AVAIL_RSS_HEADROOM_DENOMINATOR: u64 = 100;
/// Share (`22%`) of currently available physical RAM reserved as safety headroom in coexist mode.
const COEXIST_SAFETY_RESERVE_PERCENT: u64 = 22;
/// Minimum default coexist safety reserve (`512 MiB`) when available RAM is at least `2 GiB`.
const COEXIST_MIN_SAFETY_RESERVE_BYTES: u64 = 512 * flm_common::MIB;
/// Maximum default coexist safety reserve (`1 GiB`) so low-RAM hosts keep usable inference headroom.
const COEXIST_MAX_SAFETY_RESERVE_BYTES: u64 = flm_common::policy::GIB_BYTES;
/// Available-RAM floor (`2 GiB`) above which [`COEXIST_MIN_SAFETY_RESERVE_BYTES`] applies.
const COEXIST_MIN_RESERVE_AVAIL_FLOOR_BYTES: u64 = 2 * flm_common::policy::GIB_BYTES;
/// Minimum non-mmap reserve (`256 MiB`) on tiny `< 2 GiB` available-RAM hosts.
const COEXIST_TINY_SAFETY_RESERVE_BYTES: u64 = 256 * flm_common::MIB;

#[derive(serde::Deserialize)]
struct DsaIndexHeadDimWire {
    #[serde(default)]
    index_head_dim: Option<usize>,
}

/// Clamps `target` context bounds to the device's single-buffer storage limit (`CRITICAL-2`).
///
/// Ensures no local attention layer's GPU KV or DSA indexer buffer exceeds
/// `min_nonzero(max_storage_buffer_binding_size, max_buffer_size)`.
pub fn clamp_context_to_gpu_buffer_limits(
    spec: &flm_common::ModelSpec,
    caps: &flm_common::HostCapabilities,
    target: &mut FitTarget,
    dsa_index_head_dim: Option<usize>,
) {
    let max_single_buf = caps.effective_single_buffer_limit_bytes();
    if max_single_buf == 0 {
        return;
    }
    let total_layers = spec.layers.len();
    let local_layers = total_layers.saturating_sub(target.remote_layers);
    if local_layers == 0 {
        return;
    }
    // Use the full model layer range when a sparse worker's exact `start..end` slice is unknown,
    // so hybrid models whose early layers are KV-free recurrent/KDA still clamp KV-bearing workers.
    let max_kv_bytes_per_tok = flm_common::max_single_kv_buffer_bytes_per_token(
        spec,
        target.target_kv_precision,
        dsa_index_head_dim,
        None,
    );
    let Some(binding_ctx_u64) = max_single_buf.checked_div(max_kv_bytes_per_tok) else {
        return;
    };
    let raw_binding_ctx = match usize::try_from(binding_ctx_u64) {
        Ok(ctx) => ctx,
        Err(_overflow) => return,
    };
    if raw_binding_ctx == 0 {
        return;
    }
    let aligned_ctx = raw_binding_ctx
        .div_euclid(BINDING_CTX_PAGE_ALIGN)
        .saturating_mul(BINDING_CTX_PAGE_ALIGN);
    let binding_ctx = if aligned_ctx > 0 {
        aligned_ctx
    } else {
        let page_aligned = raw_binding_ctx
            .div_euclid(FALLBACK_KV_PAGE_TOKENS)
            .saturating_mul(FALLBACK_KV_PAGE_TOKENS);
        if page_aligned > 0 {
            page_aligned
        } else {
            raw_binding_ctx
        }
    };
    let pre_clamp_ctx = target.target_context_len;
    let floor_ctx = flm_common::memory_budget::FIT_MIN_CONTEXT_LEN
        .min(binding_ctx)
        .min(pre_clamp_ctx);
    target.target_context_len = pre_clamp_ctx.min(binding_ctx).max(floor_ctx);
    target.min_context_len = target.min_context_len.min(target.target_context_len);
}

/// Explicit overrides for memory fit planning (`L140.A.3`, `L181.A`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliFitOverrides {
    /// Explicit target context length in tokens (`--ctx-size`, `[backends.local].max_context`).
    pub explicit_context: Option<usize>,
    /// Explicit prefill chunk / batch size in tokens (`--batch-size`).
    pub explicit_batch: Option<usize>,
    /// Maximum total RAM budget for inference (`--max-ram`, `[memory].max_total_bytes`).
    pub memory_ceiling: Option<String>,
    /// Minimum host RAM kept free (`--leave-free-ram`, `[memory].host_reserve_bytes`).
    pub leave_free_ram: Option<String>,
    /// Memory coexistence policy (`--memory-mode`, `[memory].mode`).
    pub memory_mode: Option<MemoryCoexistenceMode>,
    /// Optional companion draft model path (`--model-draft`, `[speculative].draft_model`).
    pub draft_model: Option<PathBuf>,
    /// Transformer layers served by remote layer-range peers, counted as zero local bytes (`L148.B.1`).
    pub remote_layers: usize,
}

impl CliFitOverrides {
    /// Projects these CLI/environment overrides onto canonical [`CanonicalFitSettings`] layered over `base_config` (`L181.A`).
    ///
    /// # Errors
    /// Returns [`flm_config::ConfigError`] if any non-empty byte-size override string is malformed.
    pub fn resolve_canonical(
        &self,
        base_config: &FlmConfig,
    ) -> std::result::Result<CanonicalFitSettings, flm_config::ConfigError> {
        CanonicalFitSettings::resolve(
            base_config,
            self.explicit_context,
            self.explicit_batch,
            self.memory_ceiling.as_deref(),
            self.leave_free_ram.as_deref(),
            self.memory_mode,
            self.draft_model.as_deref(),
        )
    }
}

static CURRENT_FIT_OVERRIDES: std::sync::RwLock<Option<CliFitOverrides>> =
    std::sync::RwLock::new(None);
static LAST_FIT_PLAN: std::sync::RwLock<Option<FitPlan>> = std::sync::RwLock::new(None);

/// Set process-wide explicit fit overrides for subsequent engine loads (`L140.A.3`).
pub fn set_cli_fit_overrides(overrides: Option<CliFitOverrides>) {
    match CURRENT_FIT_OVERRIDES.write() {
        Ok(mut g) => *g = overrides,
        Err(poisoned) => *poisoned.into_inner() = overrides,
    }
}

/// Retrieve the active fit overrides or detect them from CLI argv and environment (`L140.A.3`).
#[must_use]
pub fn active_fit_overrides() -> CliFitOverrides {
    let explicit = match CURRENT_FIT_OVERRIDES.read() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    explicit.unwrap_or_else(detect_cli_fit_overrides)
}

/// Last resolved [`FitPlan`] during model load (`L140.A.3`).
#[must_use]
pub fn last_load_fit_plan() -> Option<FitPlan> {
    match LAST_FIT_PLAN.read() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Rendered summary string of the last resolved [`FitPlan`] (`L140.A.3`).
#[must_use]
pub fn last_load_fit_plan_summary() -> Option<String> {
    last_load_fit_plan().map(|p| crate::cmd::doctor::format_doctor_fit_plan(&p))
}

/// Context length in tokens of the last resolved [`FitPlan`] (`L140.A.3`).
#[must_use]
pub fn last_load_context_len() -> Option<usize> {
    last_load_fit_plan().map(|p| p.context_len)
}

/// Seeds [`CliFitOverrides`] from the single canonical `FLM_*` environment variable per setting (`L181.A`).
#[must_use]
pub fn seed_fit_overrides_from_env_lookup<F>(mut lookup: F) -> CliFitOverrides
where
    F: FnMut(&str) -> Option<String>,
{
    let explicit_context = lookup(ENV_FIT_MAX_CONTEXT).and_then(|val| match val.trim().parse() {
        Ok(parsed) => Some(parsed),
        Err(err) => {
            tracing::debug!(error = %err, key = ENV_FIT_MAX_CONTEXT, "Failed parsing context from env");
            None
        }
    });
    let explicit_batch = lookup(ENV_FIT_BATCH_SIZE).and_then(|val| match val.trim().parse() {
        Ok(parsed) => Some(parsed),
        Err(err) => {
            tracing::debug!(error = %err, key = ENV_FIT_BATCH_SIZE, "Failed parsing batch from env");
            None
        }
    });
    let memory_ceiling = lookup(ENV_FIT_MAX_RAM).filter(|s| !s.trim().is_empty());
    let leave_free_ram = lookup(ENV_FIT_LEAVE_FREE_RAM).filter(|s| !s.trim().is_empty());
    let memory_mode = lookup(ENV_FIT_MEMORY_MODE).and_then(|val| {
        match val.trim().parse::<MemoryCoexistenceMode>() {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::debug!(error = %err, key = ENV_FIT_MEMORY_MODE, "Failed parsing memory mode from env");
                None
            }
        }
    });
    let draft_model = lookup(ENV_FIT_MODEL_DRAFT)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    CliFitOverrides {
        explicit_context,
        explicit_batch,
        memory_ceiling,
        leave_free_ram,
        memory_mode,
        draft_model,
        remote_layers: 0,
    }
}

fn seed_fit_overrides_from_env() -> CliFitOverrides {
    seed_fit_overrides_from_env_lookup(|key| match std::env::var(key) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::trace!(key, error = %err, "Canonical fit env var unset or non-UTF8");
            None
        }
    })
}

/// Seeds [`CliFitOverrides`] from workspace `agent.toml` (`[backends.local]`, `[memory]`,
/// `[speculative]`) layered underneath canonical `FLM_*` environment variables (`L181.A`).
#[must_use]
pub fn seed_fit_overrides_from_config_and_env() -> CliFitOverrides {
    let mut overrides = CliFitOverrides::default();
    match std::env::current_dir() {
        Ok(cwd) => match flm_config::ConfigLoader::new().with_workdir(&cwd).load() {
            Ok(loaded) => {
                overrides.explicit_context = loaded.config.backends.local.max_context;
                overrides.memory_ceiling = loaded
                    .config
                    .memory
                    .max_total_bytes
                    .map(|b| b.as_bytes().to_string());
                overrides.leave_free_ram = loaded
                    .config
                    .memory
                    .host_reserve_bytes
                    .map(|b| b.as_bytes().to_string());
                overrides.memory_mode = loaded.config.memory.mode;
                overrides.draft_model = loaded.config.speculative.draft_model.map(PathBuf::from);
            }
            Err(err) => {
                tracing::trace!(error = %err, "Skipping FlmConfig seed in fit_planner");
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, "current_dir unavailable in fit_planner");
        }
    }

    let env_overrides = seed_fit_overrides_from_env();
    if env_overrides.explicit_context.is_some() {
        overrides.explicit_context = env_overrides.explicit_context;
    }
    if env_overrides.explicit_batch.is_some() {
        overrides.explicit_batch = env_overrides.explicit_batch;
    }
    if env_overrides.memory_ceiling.is_some() {
        overrides.memory_ceiling = env_overrides.memory_ceiling;
    }
    if env_overrides.leave_free_ram.is_some() {
        overrides.leave_free_ram = env_overrides.leave_free_ram;
    }
    if env_overrides.memory_mode.is_some() {
        overrides.memory_mode = env_overrides.memory_mode;
    }
    if env_overrides.draft_model.is_some() {
        overrides.draft_model = env_overrides.draft_model;
    }

    overrides
}

fn match_canonical_flag<'a>(
    args: &'a [String],
    idx: usize,
    flag: &str,
    flag_eq: &str,
) -> Option<(&'a str, usize)> {
    let arg = args.get(idx)?;
    if arg == flag {
        let next = args.get(idx + 1)?;
        return Some((next.as_str(), 2));
    }
    arg.strip_prefix(flag_eq).map(|val| (val, 1))
}

/// Applies single-canonical command-line argument overrides onto `overrides` (`L140.A.3`, `L181.A`).
pub fn apply_cli_fit_args_onto(overrides: &mut CliFitOverrides, args: &[String]) {
    let mut i = 0usize;
    while i < args.len() {
        if i > 0
            && args
                .get(i)
                .is_some_and(|arg| matches!(arg.as_str(), "--" | "box" | "flm-box"))
        {
            break;
        }
        if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_CTX_SIZE, FLAG_FIT_CTX_SIZE_EQ)
        {
            match raw.parse::<usize>() {
                Ok(parsed) if parsed > 0 => overrides.explicit_context = Some(parsed),
                Ok(_) => {
                    tracing::debug!(
                        "Ignoring non-positive --ctx-size arg in apply_cli_fit_args_onto"
                    );
                }
                Err(err) => tracing::debug!(error = %err, "Failed parsing --ctx-size arg"),
            }
            i += step;
        } else if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_BATCH_SIZE, FLAG_FIT_BATCH_SIZE_EQ)
        {
            match raw.parse::<usize>() {
                Ok(parsed) if parsed > 0 => overrides.explicit_batch = Some(parsed),
                Ok(_) => {
                    tracing::debug!(
                        "Ignoring non-positive --batch-size arg in apply_cli_fit_args_onto"
                    );
                }
                Err(err) => tracing::debug!(error = %err, "Failed parsing --batch-size arg"),
            }
            i += step;
        } else if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_MAX_RAM, FLAG_FIT_MAX_RAM_EQ)
        {
            overrides.memory_ceiling = Some(raw.to_owned());
            i += step;
        } else if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_LEAVE_FREE_RAM, FLAG_FIT_LEAVE_FREE_RAM_EQ)
        {
            overrides.leave_free_ram = Some(raw.to_owned());
            i += step;
        } else if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_MEMORY_MODE, FLAG_FIT_MEMORY_MODE_EQ)
        {
            match raw.parse::<MemoryCoexistenceMode>() {
                Ok(parsed) => overrides.memory_mode = Some(parsed),
                Err(err) => tracing::debug!(error = %err, "Failed parsing --memory-mode arg"),
            }
            i += step;
        } else if let Some((raw, step)) =
            match_canonical_flag(args, i, FLAG_FIT_MODEL_DRAFT, FLAG_FIT_MODEL_DRAFT_EQ)
        {
            overrides.draft_model = Some(PathBuf::from(raw));
            i += step;
        } else {
            i += 1;
        }
    }
}

/// Scans command-line arguments and environment variables for memory fit overrides (`L140.A.3`, `L181.A`).
#[must_use]
pub fn detect_cli_fit_overrides() -> CliFitOverrides {
    let mut overrides = seed_fit_overrides_from_config_and_env();
    let args: Vec<String> = std::env::args().collect();
    apply_cli_fit_args_onto(&mut overrides, &args);
    overrides
}

fn gguf_meta_u64(store: &GgufMappedStore, key: &str) -> Option<u64> {
    match store.metadata().get(key)? {
        GgufMetadataValue::U32(v) => Some(u64::from(*v)),
        GgufMetadataValue::U64(v) => Some(*v),
        GgufMetadataValue::I32(v) => match u64::try_from(*v) {
            Ok(u) => Some(u),
            Err(err) => {
                tracing::trace!(key, error = %err, "Negative I32 GGUF metadata value ignored");
                None
            }
        },
        GgufMetadataValue::I64(v) => match u64::try_from(*v) {
            Ok(u) => Some(u),
            Err(err) => {
                tracing::trace!(key, error = %err, "Negative I64 GGUF metadata value ignored");
                None
            }
        },
        _ => None,
    }
}

fn infer_gguf_draft_kv_bytes_per_token(path: &Path) -> Option<(u64, u64)> {
    let store = match GgufMappedStore::open(path) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "Failed opening GGUF draft model for KV inspection");
            return None;
        }
    };
    let weight_bytes: u64 = store.tensors().values().map(|d| d.byte_len as u64).sum();
    let arch = store.architecture().unwrap_or("llama");
    let layers = gguf_meta_u64(&store, &format!("{arch}.block_count"))?;
    let embd = gguf_meta_u64(&store, &format!("{arch}.embedding_length"))?;
    let q_heads = gguf_meta_u64(&store, &format!("{arch}.attention.head_count")).unwrap_or(1);
    let kv_heads =
        gguf_meta_u64(&store, &format!("{arch}.attention.head_count_kv")).unwrap_or(q_heads);
    let head_dim = embd.checked_div(q_heads.max(1)).unwrap_or(64);
    let kv_bytes = layers
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(BF16_KV_ELEM_BYTES);
    Some((weight_bytes.max(1), kv_bytes.max(1)))
}

/// Resolves extra model memory consumption for draft model lookaheads (`L140.A.3`, `L181.A`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the model path or config is invalid.
pub fn resolve_draft_extra_model(path: &Path) -> Result<ExtraModel> {
    if !path.exists() {
        return Err(flm_common::Error::Config(format!(
            "Configured draft model path does not exist: {}",
            path.display()
        )));
    }
    let config_path = path.join(FILE_CONFIG_JSON);
    if config_path.exists() {
        let config_bytes = std::fs::read(&config_path)?;
        let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
        let resolved = ArchRegistry::resolve(None, &config_json)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        let spec = resolved
            .spec(&config_json)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        let weight_bytes = u64::try_from(spec.non_expert_resident_bytes()).map_err(|e| {
            flm_common::Error::Config(format!("draft model weight bytes overflowed u64: {e}"))
        })?;
        let kv_bytes_per_token =
            spec.kv_cache_bytes_per_token(flm_common::policy::KvPrecision::Bf16) as u64;
        return Ok(ExtraModel {
            weight_bytes,
            kv_bytes_per_token,
            shares_model: false,
        });
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
        && let Some((weight_bytes, kv_bytes_per_token)) = infer_gguf_draft_kv_bytes_per_token(path)
    {
        return Ok(ExtraModel {
            weight_bytes,
            kv_bytes_per_token,
            shares_model: false,
        });
    }
    let meta = std::fs::metadata(path)?;
    Ok(ExtraModel {
        weight_bytes: meta.len(),
        kv_bytes_per_token: FALLBACK_DRAFT_KV_BYTES_PER_TOKEN,
        shares_model: false,
    })
}

/// Parses a human-readable memory ceiling string (`16GiB`, `32GB`, bytes integer) via canonical [`ByteSize::from_str`].
#[must_use]
pub fn parse_memory_ceiling_str(raw: &str) -> Option<u64> {
    match ByteSize::from_str(raw.trim()) {
        Ok(bs) => Some(bs.as_bytes()),
        Err(err) => {
            tracing::debug!(error = %err, "Failed parsing ByteSize memory ceiling");
            None
        }
    }
}

/// Solves a [`FitPlan`] for `model_dir` using pre-measured [`flm_common::HostCapabilities`] (`L140.A.3`, `L181.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration cannot be parsed.
pub fn compute_fit_plan_for_model_with_caps(
    model_dir: &Path,
    arch: Option<&str>,
    caps: &flm_common::HostCapabilities,
    (explicit_context, explicit_batch): (Option<usize>, Option<usize>),
    memory_ceiling: Option<&str>,
    draft_model_path: Option<&Path>,
) -> Result<(FitPlan, flm_common::ModelSpec)> {
    compute_fit_plan_for_model_with_caps_and_remote_layers(
        model_dir,
        arch,
        caps,
        (explicit_context, explicit_batch),
        memory_ceiling,
        draft_model_path,
        None,
    )
}

fn u64_to_f64_fit(val: u64) -> f64 {
    const U32_MODULUS: f64 = 4_294_967_296.0;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(U32_MODULUS, f64::from(low))
}

fn infer_gguf_quant_scheme(store: &GgufMappedStore) -> flm_common::spec::QuantScheme {
    let mut total_bytes = 0u64;
    let mut total_elems = 0u64;
    for desc in store.tensors().values() {
        total_bytes = total_bytes.saturating_add(desc.byte_len as u64);
        let mut elems = 1u64;
        for &dim in &desc.dimensions {
            elems = elems.saturating_mul(dim);
        }
        total_elems = total_elems.saturating_add(elems);
    }
    if total_bytes == 0 || total_elems == 0 {
        return flm_common::spec::QuantScheme::Q4K;
    }
    let bpw = (u64_to_f64_fit(total_bytes) * GGUF_BITS_PER_BYTE_F64) / u64_to_f64_fit(total_elems);
    if bpw <= GGUF_Q2K_MAX_BPW {
        flm_common::spec::QuantScheme::Q2K
    } else if bpw <= GGUF_Q3K_MAX_BPW {
        flm_common::spec::QuantScheme::Q3K
    } else if bpw <= GGUF_MXFP4_MAX_BPW {
        flm_common::spec::QuantScheme::Mxfp4
    } else if bpw <= GGUF_Q4K_MAX_BPW {
        flm_common::spec::QuantScheme::Q4K
    } else if bpw <= GGUF_Q5K_MAX_BPW {
        flm_common::spec::QuantScheme::Q5K
    } else if bpw <= GGUF_Q6K_MAX_BPW {
        flm_common::spec::QuantScheme::Q6K
    } else if bpw <= GGUF_Q8_MAX_BPW {
        flm_common::spec::QuantScheme::Affine8Bit {
            group_size: GGUF_DEFAULT_AFFINE8_GROUP_SIZE,
        }
    } else {
        flm_common::spec::QuantScheme::Plain {
            dtype: flm_common::DType::BF16,
        }
    }
}

/// Builds a text-only [`flm_common::ModelSpec`] directly from a primary `.gguf` file without
/// counting optional lazy `mmproj-*.gguf` vision projectors toward text-inference RAM budgets.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the GGUF file cannot be opened or its architecture is unsupported.
pub(crate) fn resolve_primary_gguf_model_spec(
    gguf_path: &Path,
    arch: Option<&str>,
) -> Result<flm_common::ModelSpec> {
    let store = GgufMappedStore::open(gguf_path).map_err(|err| {
        flm_common::Error::Config(format!(
            "failed opening primary GGUF checkpoint '{}': {err}",
            gguf_path.display()
        ))
    })?;
    let raw_arch = store.architecture().ok_or_else(|| {
        flm_common::Error::Config(format!(
            "GGUF checkpoint '{}' is missing required 'general.architecture' metadata",
            gguf_path.display()
        ))
    })?;
    let requested = arch.unwrap_or(raw_arch);
    let adapter = ArchRegistry::resolve_gguf(requested)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let canonical_prefix =
        ArchRegistry::gguf_arch_for_id(adapter.id()).unwrap_or_else(|| adapter.id().0);
    let meta_arch = if store
        .metadata()
        .contains_key(&format!("{raw_arch}.{GGUF_META_EMBEDDING_LEN_SUFFIX}"))
    {
        raw_arch
    } else {
        canonical_prefix
    };
    let mut dims = ArchRegistry::extract_dims_from_gguf_metadata(meta_arch, store.metadata())
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let trailing_mtp =
        flm_model::loader::gguf::count_trailing_gguf_nextn_blocks(&store, dims.num_hidden_layers);
    dims.num_hidden_layers = dims.num_hidden_layers.saturating_sub(trailing_mtp);
    if dims.vocab_size == 0
        && let Some(tokens) = store.vocabulary_tokens()
    {
        dims.vocab_size = tokens.len();
    }
    let mut spec = flm_model::loader::gguf::build_gguf_model_spec(
        adapter,
        meta_arch,
        &dims,
        store.metadata(),
    )?;
    // Weights that are expanded at load need more memory than their bits per weight on disk suggest.
    spec.quant = flm_model::loader::gguf::gguf_transcoded_quant_scheme(&store)
        .unwrap_or_else(|| infer_gguf_quant_scheme(&store));
    Ok(spec)
}

/// Inputs describing host memory and policy constraints for fit-budget bounding.
#[derive(Debug, Clone, Copy)]
pub struct HostFitBudgetInputs {
    /// Measured or synthetic device capabilities.
    pub caps: flm_common::HostCapabilities,
    /// Total physical host RAM in bytes.
    pub total_ram_bytes: u64,
    /// Currently available physical host RAM (`MemAvailable` / `ullAvailPhys`) in bytes.
    pub available_ram_bytes: u64,
    /// Optional explicit `--max-ram` / `[memory].max_total_bytes` ceiling.
    pub ceiling_bytes: Option<u64>,
    /// Optional explicit `--leave-free-ram` / `[memory].host_reserve_bytes` reserve.
    pub reserve_bytes: Option<u64>,
    /// Optional explicit `--memory-mode` CLI/env override.
    pub explicit_mode: Option<MemoryCoexistenceMode>,
    /// Configured `[memory].mode` from global/workspace `agent.toml`.
    pub configured_mode: MemoryCoexistenceMode,
    /// Conservative pre-solve RSS estimate (`resident + min_slots + kv + staging`).
    pub predicted_rss_bytes: u64,
}

/// Computes the default live physical-RAM safety reserve for coexist sizing.
#[must_use]
pub const fn compute_coexist_safety_reserve_bytes(available_ram_bytes: u64) -> u64 {
    let pct_reserve = available_ram_bytes
        .saturating_mul(COEXIST_SAFETY_RESERVE_PERCENT)
        .div_euclid(AVAIL_RSS_HEADROOM_DENOMINATOR);
    let min_floor = if available_ram_bytes >= COEXIST_MIN_RESERVE_AVAIL_FLOOR_BYTES {
        COEXIST_MIN_SAFETY_RESERVE_BYTES
    } else {
        COEXIST_TINY_SAFETY_RESERVE_BYTES
    };
    let bounded = if pct_reserve < min_floor {
        min_floor
    } else {
        pct_reserve
    };
    if bounded > COEXIST_MAX_SAFETY_RESERVE_BYTES {
        COEXIST_MAX_SAFETY_RESERVE_BYTES
    } else {
        bounded
    }
}

/// Resolves `(effective_caps, available_mem, coexist_active)` bounded against live available RAM.
///
/// Bounding against `available_ram_bytes` prevents private committed allocations (`ExpertCache`,
/// KV cache, and Vulkan staging buffers) from triggering global-allocator OOM aborts on
/// constrained hosts.
#[must_use]
pub fn resolve_host_bounded_fit_budget(
    inputs: HostFitBudgetInputs,
) -> (flm_common::HostCapabilities, u64, bool) {
    let mut available_mem = match inputs.ceiling_bytes {
        Some(ceiling) => inputs.caps.device_memory_bytes.min(ceiling),
        None => inputs.caps.device_memory_bytes,
    };
    let tight_avail_vs_rss = inputs
        .available_ram_bytes
        .saturating_mul(AVAIL_RSS_HEADROOM_DENOMINATOR)
        < inputs
            .predicted_rss_bytes
            .saturating_mul(AVAIL_RSS_HEADROOM_NUMERATOR);
    let low_ram_host = inputs.total_ram_bytes <= LOW_RAM_COEXIST_THRESHOLD_BYTES;
    let coexist_active = match inputs.explicit_mode {
        Some(MemoryCoexistenceMode::CoexistFriendly) => true,
        Some(MemoryCoexistenceMode::MaxPerformance) => false,
        Some(MemoryCoexistenceMode::BalancedAuto) => low_ram_host || tight_avail_vs_rss,
        None => {
            inputs.configured_mode == MemoryCoexistenceMode::CoexistFriendly
                || (inputs.configured_mode != MemoryCoexistenceMode::MaxPerformance
                    && (low_ram_host || tight_avail_vs_rss))
        }
    };

    if let Some(reserve) = inputs.reserve_bytes {
        available_mem = available_mem.min(inputs.available_ram_bytes.saturating_sub(reserve));
    } else if coexist_active {
        let safety_reserve = compute_coexist_safety_reserve_bytes(inputs.available_ram_bytes);
        available_mem =
            available_mem.min(inputs.available_ram_bytes.saturating_sub(safety_reserve));
    } else {
        // Even in balanced/max modes, never budget more committed host/staging memory than
        // currently available physical RAM minus minimal headroom.
        let min_headroom = flm_common::memory_budget::live_headroom_bytes(
            inputs.available_ram_bytes,
            inputs.total_ram_bytes,
        )
        .min(compute_coexist_safety_reserve_bytes(
            inputs.available_ram_bytes,
        ));
        available_mem = available_mem.min(inputs.available_ram_bytes.saturating_sub(min_headroom));
    }

    let mut effective_caps = inputs.caps;
    effective_caps.device_memory_bytes = available_mem;
    (effective_caps, available_mem, coexist_active)
}

fn load_effective_flm_config_for_fit(config_dir: &Path) -> FlmConfig {
    let loader = if config_dir.join(CONFIG_FILE_NAME).is_file() {
        flm_config::ConfigLoader::new().with_workdir(config_dir)
    } else {
        flm_config::ConfigLoader::new()
    };
    match loader.load() {
        Ok(resolved) => resolved.config,
        Err(err) => {
            tracing::debug!(
                error = %err,
                path = %config_dir.display(),
                "ConfigLoader failed during fit planning; falling back to default FlmConfig"
            );
            FlmConfig::default()
        }
    }
}

/// Solves a [`FitPlan`] for `model_dir` with an optional `remote_layers_override`.
///
/// Used by distributed `flm serve` worker and head nodes so fit planning sizes strictly the
/// layers executed in this process. Supports `SafeTensors` directories (`config.json`) as well as
/// standalone `.gguf` checkpoints and GGUF directories (strictly excluding lazy `mmproj-*.gguf`
/// from text-only RAM sizing).
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration cannot be parsed.
pub fn compute_fit_plan_for_model_with_caps_and_remote_layers(
    model_dir: &Path,
    arch: Option<&str>,
    caps: &flm_common::HostCapabilities,
    (explicit_context, explicit_batch): (Option<usize>, Option<usize>),
    memory_ceiling: Option<&str>,
    draft_model_path: Option<&Path>,
    remote_layers_override: Option<usize>,
) -> Result<(FitPlan, flm_common::ModelSpec)> {
    let resolved_model_dir = resolve_model_dir(model_dir);
    validate_not_unsupported_gguf(model_dir, &resolved_model_dir)?;
    let requested_model_dir = model_dir;
    let model_dir = resolved_model_dir.as_path();

    let (spec, dsa_index_head_dim, config_dir): (flm_common::ModelSpec, Option<usize>, PathBuf) =
        if let Some(gguf_path) = super::gguf::resolve_gguf_entry(model_dir) {
            let gguf_spec = resolve_primary_gguf_model_spec(&gguf_path, arch)?;
            let parent_dir = gguf_path
                .parent()
                .map_or_else(|| model_dir.to_path_buf(), Path::to_path_buf);
            (gguf_spec, None, parent_dir)
        } else {
            let config_path = model_dir.join(FILE_CONFIG_JSON);
            if !config_path.exists() {
                return Err(flm_common::Error::Config(
                    super::format_missing_model_config_error(requested_model_dir, model_dir),
                ));
            }
            let config_bytes = std::fs::read(&config_path)?;
            let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
            let resolved = ArchRegistry::resolve(arch, &config_json)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            let parsed_spec = resolved
                .spec(&config_json)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            let dsa_dim = match serde_json::from_slice::<DsaIndexHeadDimWire>(&config_bytes) {
                Ok(wire) => wire.index_head_dim.filter(|&d| d > 0),
                Err(err) => {
                    tracing::debug!(error = %err, "failed parsing optional index_head_dim from config.json");
                    None
                }
            };
            (parsed_spec, dsa_dim, model_dir.to_path_buf())
        };

    let loaded_flm_cfg = load_effective_flm_config_for_fit(&config_dir);
    let mem_cfg = flm_engine::load_memory_config_from_dir(&config_dir);
    let fit_overrides = active_fit_overrides();
    let effective_overrides = CliFitOverrides {
        explicit_context: explicit_context.or(fit_overrides.explicit_context),
        explicit_batch: explicit_batch.or(fit_overrides.explicit_batch),
        memory_ceiling: memory_ceiling
            .map(str::to_owned)
            .or(fit_overrides.memory_ceiling),
        leave_free_ram: fit_overrides.leave_free_ram,
        memory_mode: fit_overrides.memory_mode,
        draft_model: draft_model_path
            .map(Path::to_path_buf)
            .or(fit_overrides.draft_model),
        remote_layers: fit_overrides.remote_layers,
    };
    let explicit_ctx = effective_overrides.explicit_context;
    let canonical = effective_overrides
        .resolve_canonical(&loaded_flm_cfg)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let ceiling_bytes = canonical
        .max_total_bytes
        .map(ByteSize::as_bytes)
        .or_else(|| mem_cfg.max_total_bytes.map(ByteSize::as_bytes));

    let measured_total_ram = match flm_stream::read_mem_total_bytes() {
        Ok(total) => total,
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading total host RAM");
            caps.device_memory_bytes
                .max(16 * flm_common::policy::GIB_BYTES)
        }
    };
    // Preserve deterministic behavior for unit tests passing synthetic `HostCapabilities` larger
    // than the CI runner's physical RAM, while enforcing live host RAM bounds on all real hosts.
    let synthetic_larger_caps = caps.device_memory_bytes > measured_total_ram;
    let total_ram = measured_total_ram.max(caps.device_memory_bytes);
    let available_ram = if let Some(sim_avail) = flm_common::sys_mem::simulated_mem_available() {
        sim_avail
    } else if synthetic_larger_caps {
        caps.device_memory_bytes
    } else {
        match flm_stream::read_mem_available_bytes() {
            Ok(avail) if avail > 0 => avail.min(total_ram),
            Ok(_) => total_ram,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading available host RAM");
                total_ram
            }
        }
    };
    let reserve_bytes = canonical
        .host_reserve_bytes
        .map(ByteSize::as_bytes)
        .or_else(|| mem_cfg.host_reserve_bytes.map(ByteSize::as_bytes));

    let mut target = FitTarget::for_model(&spec);
    target.remote_layers = remote_layers_override.unwrap_or(fit_overrides.remote_layers);
    if let Some(cfg_kv) = loaded_flm_cfg.engine.kv_cache_type {
        target.target_kv_precision = cfg_kv.into();
    }
    if let Some(cli_kv) = super::cli_kv_precision_override() {
        target.target_kv_precision = cli_kv;
    }
    if let Some(ctx) = explicit_ctx {
        target.target_context_len = ctx;
        target.min_context_len = ctx;
    } else {
        if let Some(cfg_ctx) = canonical.max_context {
            target.target_context_len = target.target_context_len.min(cfg_ctx);
        }
        clamp_context_to_gpu_buffer_limits(&spec, caps, &mut target, dsa_index_head_dim);
    }
    if let Some(batch) = canonical.batch_size {
        target.target_prefill_chunk = batch;
        target.min_prefill_chunk = batch;
    }
    if let Some(ref draft_path) = canonical.draft_model {
        let extra = resolve_draft_extra_model(draft_path)?;
        target.extra_models.push(extra);
    }

    let prelim_profile = build_device_profile(caps, caps.device_memory_bytes, total_ram);
    let prelim_plan = FitPlan::solve(&prelim_profile, &spec, &target);
    let (effective_caps, available_mem, _coexist_active) =
        resolve_host_bounded_fit_budget(HostFitBudgetInputs {
            caps: *caps,
            total_ram_bytes: total_ram,
            available_ram_bytes: available_ram,
            ceiling_bytes,
            reserve_bytes,
            explicit_mode: effective_overrides.memory_mode,
            configured_mode: canonical.mode,
            predicted_rss_bytes: prelim_plan.total_planned_bytes,
        });

    let profile = build_device_profile(&effective_caps, available_mem, total_ram);
    let plan = FitPlan::solve(&profile, &spec, &target);
    Ok((plan, spec))
}

/// Solves a [`FitPlan`] for `model_dir` and active device profile (`L140.A.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration cannot be parsed or device capabilities cannot be measured.
pub fn compute_fit_plan_for_model(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    explicit_context: Option<usize>,
    explicit_batch: Option<usize>,
    memory_ceiling: Option<&str>,
    draft_model_path: Option<&Path>,
) -> Result<(FitPlan, flm_common::ModelSpec)> {
    let resolved_model_dir = resolve_model_dir(model_dir);
    validate_not_unsupported_gguf(model_dir, &resolved_model_dir)?;
    let has_primary_gguf = super::gguf::resolve_gguf_entry(&resolved_model_dir).is_some();
    let config_path = resolved_model_dir.join(FILE_CONFIG_JSON);
    if !has_primary_gguf && !config_path.exists() {
        return Err(flm_common::Error::Config(
            super::format_missing_model_config_error(model_dir, &resolved_model_dir),
        ));
    }
    let context = init_context(backend)?;
    let caps = flm_common::host_capabilities(context.as_ref());
    compute_fit_plan_for_model_with_caps(
        model_dir,
        arch,
        &caps,
        (explicit_context, explicit_batch),
        memory_ceiling,
        draft_model_path,
    )
}

/// Records the resolved fit plan for global telemetry and doctor queries.
pub fn record_last_fit_plan(plan: FitPlan) {
    match LAST_FIT_PLAN.write() {
        Ok(mut g) => *g = Some(plan),
        Err(poisoned) => *poisoned.into_inner() = Some(plan),
    }
}

#[cfg(test)]
mod gpu_buffer_limit_tests {
    use flm_common::{
        ArchId, HostCapabilities, ModelSpec,
        memory_budget::FitTarget,
        plan::{AttentionKind, LayerPlan, MlpKind},
        policy::KvPrecision,
        spec::{
            ActKind, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaRopeMode, GqaSpec,
            KdaSpec, MlaSpec, MlpSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
            RopeScaling, RopeSpec, RopeStyle,
        },
        types::{HeadCount, LayerIdx},
    };

    use super::clamp_context_to_gpu_buffer_limits;

    const MIB_128: u64 = 128 * 1024 * 1024;
    const MIB_256: u64 = 256 * 1024 * 1024;
    const GIB_12: u64 = 12 * 1024 * 1024 * 1024;

    fn make_spec(
        attn_cfgs: Vec<AttentionSpec>,
        layer_attn_specs: &[(AttentionKind, u16)],
    ) -> ModelSpec {
        let layers = layer_attn_specs
            .iter()
            .enumerate()
            .map(|(i, &(kind, cfg_idx))| {
                LayerPlan::new(
                    LayerIdx::new(i),
                    kind,
                    CfgIdx::new(cfg_idx),
                    MlpKind::Dense,
                    CfgIdx::new(0),
                )
            })
            .collect();
        ModelSpec {
            arch: ArchId::new("test_arch"),
            dims: Dims {
                hidden_size: 2_560,
                vocab_size: 128_256,
                num_hidden_layers: layer_attn_specs.len(),
                max_position_embeddings: 1_048_576,
                tie_word_embeddings: false,
            },
            layers,
            attn_cfgs,
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: 8_192,
                act: ActKind::Swiglu,
            })],
            rope: RopeSpec {
                theta: 100_000.0,
                style: RopeStyle::Interleaved,
                partial_rotary_factor: 1.0,
                scaling: RopeScaling::None,
            },
            norm: NormSpec {
                eps: 1e-6,
                kind: NormKind::RmsNorm,
            },
            quant: QuantScheme::Affine4Bit { group_size: 64 },
            residency: ResidencyPolicy::Resident,
            quirks: ArchQuirks::default(),
        }
    }

    fn gigachat4_hybrid_spec() -> ModelSpec {
        let kda = AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(32),
            head_dim: 128,
            conv_kernel_size: 4,
            conv_dim: 4_096,
        });
        let mla = AttentionSpec::Mla(MlaSpec {
            q_lora_rank: 1_536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            num_heads: HeadCount::new(32),
        });
        // Layers 0..3 are KDA, layer 3 is MLA (matching GigaChat4 3:1 hybrid cadence).
        make_spec(
            vec![kda, mla],
            &[
                (AttentionKind::Kda, 0),
                (AttentionKind::Kda, 0),
                (AttentionKind::Kda, 0),
                (AttentionKind::Mla, 1),
            ],
        )
    }

    fn gqa_spec() -> ModelSpec {
        let gqa = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(32),
            kv_heads: HeadCount::new(8),
            head_dim: 128,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        });
        make_spec(
            vec![gqa],
            &[(AttentionKind::Gqa, 0), (AttentionKind::Gqa, 0)],
        )
    }

    #[test]
    fn clamps_mla_plus_dsa_across_wht_kv4_bf16_f32_and_mobile_limits() {
        let spec = gigachat4_hybrid_spec();
        let cases = [
            // MLA WhtKv4 (416 B/tok) vs DSA index_head_dim=128 (512 B/tok) -> 512 B/tok dominates.
            (MIB_128, MIB_128, KvPrecision::WhtKv4, Some(128), 262_144),
            (MIB_256, MIB_256, KvPrecision::WhtKv4, Some(128), 524_288),
            // Without DSA, MLA WhtKv4 uses 416 B/tok -> floor(128 MiB / 416) aligned to 256 = 322_560.
            (MIB_128, MIB_128, KvPrecision::WhtKv4, None, 322_560),
            // MLA non-WhtKv4 (Bf16/F32) allocates F32 latent (512+64)*4 = 2304 B/tok.
            (MIB_128, MIB_128, KvPrecision::Bf16, Some(128), 58_112),
            (MIB_256, MIB_256, KvPrecision::Bf16, Some(128), 116_480),
            (MIB_256, MIB_256, KvPrecision::F32, Some(128), 116_480),
            // max_buffer_size tighter than max_storage_buffer_binding_size must win.
            (MIB_256, MIB_128, KvPrecision::Bf16, Some(128), 58_112),
        ];
        for (binding, max_buf, precision, dsa_dim, expected_ctx) in cases {
            let caps = HostCapabilities::new(GIB_12, binding, max_buf, true);
            let mut target = FitTarget::for_model(&spec);
            target.target_context_len = 1_048_576;
            target.target_kv_precision = precision;
            clamp_context_to_gpu_buffer_limits(&spec, &caps, &mut target, dsa_dim);
            assert_eq!(
                target.target_context_len, expected_ctx,
                "binding={binding} max_buf={max_buf} precision={precision:?} dsa={dsa_dim:?}"
            );
        }
    }

    #[test]
    fn clamps_gqa_combined_kv_and_scopes_to_local_layers_when_remote_layers_cover_mla() {
        let gqa = gqa_spec();
        for (limit, precision, expected_ctx) in [
            (MIB_128, KvPrecision::F32, 16_384),
            (MIB_256, KvPrecision::F32, 32_768),
            (MIB_128, KvPrecision::Bf16, 32_768),
            (MIB_256, KvPrecision::Bf16, 65_536),
            (MIB_128, KvPrecision::WhtKv4, 116_480),
        ] {
            let caps = HostCapabilities::new(GIB_12, limit, limit, true);
            let mut target = FitTarget::for_model(&gqa);
            target.target_context_len = 1_048_576;
            target.target_kv_precision = precision;
            clamp_context_to_gpu_buffer_limits(&gqa, &caps, &mut target, None);
            assert_eq!(
                target.target_context_len, expected_ctx,
                "gqa limit={limit} precision={precision:?}"
            );
        }

        // When a sparse worker's exact `start..end` layer slice is unknown, clamping uses the full
        // model layer range so KV-bearing workers in hybrid KDA/MLA models stay within GPU buffer limits.
        let hybrid = gigachat4_hybrid_spec();
        let caps = HostCapabilities::new(GIB_12, MIB_128, MIB_128, true);
        let mut target = FitTarget::for_model(&hybrid);
        target.target_context_len = 1_048_576;
        target.target_kv_precision = KvPrecision::F32;
        target.remote_layers = 1;
        clamp_context_to_gpu_buffer_limits(&hybrid, &caps, &mut target, Some(128));
        assert_eq!(target.target_context_len, 58_112);
    }
}
