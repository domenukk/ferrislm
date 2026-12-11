//! Speculative decoding runtime dispatch, generator selection, and verification counters (`L140.C.1`, `L158.C.3`).

use flm_common::Result;

use super::{
    Drafter, ExternalDraftConfig, ExternalModelDrafter, MtpDrafter, SpeculativeOptions,
    SpeculativeTokenGenerator, Tier0PromptNgramDrafter, cascade::StaticNgramCache,
    tier0_depth_controller,
};
use crate::state::SessionState;

static SPECULATIVE_BATCHED_VERIFY_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

static EXPLICIT_SPECULATIVE_OVERRIDE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Increment the total number of batched speculative verification forward passes (`L158.C.3`).
pub fn inc_speculative_batched_verify_calls() {
    SPECULATIVE_BATCHED_VERIFY_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Reset the batched speculative verification forward pass counter to zero (`L158.C.3`).
pub fn reset_speculative_batched_verify_calls() {
    SPECULATIVE_BATCHED_VERIFY_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Return the total number of batched speculative verification forward passes (`L158.C.3`).
#[must_use]
pub fn speculative_batched_verify_calls() -> u64 {
    SPECULATIVE_BATCHED_VERIFY_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Enable or disable explicit speculative generator attachment in [`select_speculative_generator`]
/// when `[speculative].enabled = true` (`L158.C.3`, `L190.C`).
///
/// Note that [`crate::Engine::generate_stream_constrained`] / [`crate::Engine::generate`] already
/// enable zero-VRAM Tier-0 speculative decoding by default unless opted out via
/// [`super::set_tier0_speculative_default_enabled`] (`false`), `FLM_NO_SPECULATIVE=1`, or
/// `FLM_SPECULATIVE_ENABLED=0`.
pub fn set_speculative_enabled(enabled: bool) {
    EXPLICIT_SPECULATIVE_OVERRIDE.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

const ENV_SPECULATIVE_MTP: &str = "FLM_SPECULATIVE_MTP";
const ENV_VAL_ONE: &str = "1";
const ENV_VAL_TRUE: &str = "true";
const MTP_SAFETENSORS_FILENAME: &str = "mtp.safetensors";
const CONFIG_JSON_FILENAME: &str = "config.json";
const FIELD_NUM_NEXTN_PREDICT_LAYERS: &str = "num_nextn_predict_layers";
const FIELD_TEXT_CONFIG: &str = "text_config";
const DEFAULT_MTP_RMS_EPS: f32 = 1e-6;
const ERR_NO_MTP_WEIGHTS: &str =
    "FLM_SPECULATIVE_MTP=1 requested, but checkpoint contains no mtp.safetensors weights";

fn read_checkpoint_config_map(
    model_dir: &std::path::Path,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
    let config_path = model_dir.join(CONFIG_JSON_FILENAME);
    if !config_path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&config_path).map_err(flm_common::Error::Io)?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(flm_common::Error::Json)?;
    match val {
        serde_json::Value::Object(map) => Ok(Some(map)),
        other => Err(flm_common::Error::Config(format!(
            "Expected JSON object in '{}', got {other}",
            config_path.display()
        ))),
    }
}

fn read_nextn_layers_from_map(map: &serde_json::Map<String, serde_json::Value>) -> Option<usize> {
    let from_text = map
        .get(FIELD_TEXT_CONFIG)
        .and_then(serde_json::Value::as_object)
        .and_then(|tc| tc.get(FIELD_NUM_NEXTN_PREDICT_LAYERS))
        .and_then(serde_json::Value::as_u64);
    let raw = from_text.or_else(|| {
        map.get(FIELD_NUM_NEXTN_PREDICT_LAYERS)
            .and_then(serde_json::Value::as_u64)
    })?;
    match usize::try_from(raw) {
        Ok(n) => Some(n),
        Err(err) => {
            tracing::warn!(raw, error = %err, "num_nextn_predict_layers overflows usize");
            None
        }
    }
}

/// Alias for [`resolve_checkpoint_mtp_drafter`] (`L179.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if no MTP weights exist or any required MTP tensor is missing/mis-sized.
pub fn load_checkpoint_mtp_drafter(model: &flm_model::model::Model) -> Result<MtpDrafter> {
    resolve_checkpoint_mtp_drafter(model)
}

/// Resolve and construct a validated [`MtpDrafter`] from `model`'s checkpoint directory (`L179.C`).
///
/// Dispatches config-declared Qwen3-Next `mtp.*` heads through
/// [`flm_model::arch::extract_qwen_mtp_module`] and Bailing/DeepSeek `nextn.*` heads through
/// [`flm_model::BailingConfig::build_mtp_module`], falling back to standalone `mtp.safetensors`
/// layout probing when the checkpoint ships a dedicated MTP sidecar without config layer counts.
///
/// # Errors
/// Returns [`flm_common::Error`] if no MTP weights exist or any required MTP tensor is missing/mis-sized.
pub fn resolve_checkpoint_mtp_drafter(model: &flm_model::model::Model) -> Result<MtpDrafter> {
    let model_dir = model
        .model_dir()
        .ok_or_else(|| flm_common::Error::Config(ERR_NO_MTP_WEIGHTS.to_owned()))?;
    let cfg_map = read_checkpoint_config_map(model_dir)?;
    let mtp_sidecar = model_dir.join(MTP_SAFETENSORS_FILENAME);

    let qwen_names = flm_model::modules::mtp::MtpTensorNames::for_qwen_mtp();
    let nextn_names =
        flm_model::modules::mtp::MtpTensorNames::for_nextn_layer(model.config.num_hidden_layers);

    let st = if mtp_sidecar.is_file() {
        let bytes = std::fs::read(&mtp_sidecar).map_err(flm_common::Error::Io)?;
        flm_safetensors::SafeTensors::from_bytes(&bytes)?
    } else if flm_safetensors::SafeTensors::has_weights_in_dir(model_dir) {
        flm_safetensors::SafeTensors::open(model_dir)?
    } else {
        return Err(flm_common::Error::Config(ERR_NO_MTP_WEIGHTS.to_owned()));
    };

    let mut tensors = flm_model::modules::mtp::MtpModule::collect_safetensors_tensors(
        &st,
        &[&qwen_names, &nextn_names],
    )?;
    if mtp_sidecar.is_file() && flm_safetensors::SafeTensors::has_weights_in_dir(model_dir) {
        let base_st = flm_safetensors::SafeTensors::open(model_dir)?;
        let base_tensors = flm_model::modules::mtp::MtpModule::collect_safetensors_tensors(
            &base_st,
            &[&qwen_names, &nextn_names],
        )?;
        for (key, value) in base_tensors {
            tensors.entry(key).or_insert(value);
        }
    }

    if let Some(ref map) = cfg_map
        && let Some(qwen_module) = flm_model::arch::extract_qwen_mtp_module(map, &tensors)?
    {
        return Ok(MtpDrafter::from_module(qwen_module));
    }

    let mut bailing_cfg = model.config.clone();
    if bailing_cfg.num_nextn_predict_layers.is_none()
        && let Some(n) = cfg_map.as_ref().and_then(read_nextn_layers_from_map)
    {
        bailing_cfg.num_nextn_predict_layers = Some(n);
    }
    if let Some(nextn_module) = bailing_cfg.build_mtp_module(&tensors)? {
        return Ok(MtpDrafter::from_module(nextn_module));
    }

    if !mtp_sidecar.is_file() {
        return Err(flm_common::Error::Config(ERR_NO_MTP_WEIGHTS.to_owned()));
    }

    let mtp_cfg = flm_model::modules::mtp::MtpConfig {
        d_model: model.config.hidden_size.max(1),
        vocab_size: model.config.vocab_size.max(1),
        num_heads: model.config.num_attention_heads.max(1),
        intermediate_size: model.config.intermediate_size.max(1),
        rms_norm_eps: flm_common::sampling::f64_to_f32_lossy(
            model.config.rms_norm_eps,
            DEFAULT_MTP_RMS_EPS,
        ),
        rope_theta: flm_common::sampling::f64_to_f32_lossy(
            model.config.rope_theta,
            flm_model::modules::mtp::DEFAULT_MTP_ROPE_THETA,
        ),
    };
    match MtpDrafter::from_checkpoint_tensors(mtp_cfg, &qwen_names, &tensors) {
        Ok(drafter) => Ok(drafter),
        Err(qwen_err) => {
            tracing::debug!(
                error = %qwen_err,
                "mtp.safetensors did not match Qwen MTP layout; retrying nextn layout"
            );
            MtpDrafter::from_checkpoint_tensors(mtp_cfg, &nextn_names, &tensors)
        }
    }
}

/// Returns `true` if explicit speculative dispatch override is active (`L158.C.3`, `L190.C`).
///
/// Enabled via [`set_speculative_enabled`] (`true`) or `FLM_SPECULATIVE_ENABLED=1`, unless opted
/// out via `FLM_NO_SPECULATIVE=1`, `FLM_SPECULATIVE_ENABLED=0`, or
/// [`super::set_tier0_speculative_default_enabled`] (`false`).
#[must_use]
pub fn is_speculative_enabled() -> bool {
    if !super::is_tier0_speculative_default_enabled() {
        return false;
    }
    EXPLICIT_SPECULATIVE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
        || super::tier0::is_speculative_env_explicitly_enabled()
}

/// Synchronize `state.model_state` back to the GPU device buffers after a batched speculative
/// verification pass (`L158.C.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if device state upload fails.
pub fn sync_gpu_session_after_batched_verify(
    state: &mut SessionState,
    saved_prev_topk: Vec<Option<Vec<usize>>>,
    saved_prev_prev_topk: Vec<Option<Vec<usize>>>,
) -> Result<()> {
    state.model_state.sync_to_device()?;
    for layer in &mut state.model_state.layers {
        if let flm_model::LayerState::Mla(cache) = layer
            && cache.device_buffer().is_some()
            && cache.prefix_pages().is_empty()
        {
            std::sync::Arc::make_mut(&mut cache.tail_entries).clear();
            cache.release_host_shadow();
        }
    }
    if !state.is_streaming_active() {
        state.model_state.prev_topk = saved_prev_topk;
        state.model_state.prev_prev_topk = saved_prev_prev_topk;
    }
    Ok(())
}

/// Helper to select an explicit speculative generator based on draft model, static n-gram cache,
/// or `[speculative].enabled = true` override (`L140.C.1`, `L158.C.3`, `L190.C`).
///
/// Returns:
/// - `speculative_cascade_generator` when a draft model and n-gram tiers are both enabled,
/// - `speculative_external_model_generator` when only a draft model is enabled,
/// - `speculative_cascade_generator` with static cache when only n-gram tier is enabled,
/// - `MtpDrafter` or [`Tier0PromptNgramDrafter`] when [`is_speculative_enabled()`] is `true`,
/// - `None` when none of those explicit overrides are active (callers falling through to
///   [`crate::Engine::generate_stream_constrained`] still run default-on zero-VRAM Tier-0 unless
///   opted out via `FLM_NO_SPECULATIVE=1`, `FLM_SPECULATIVE_ENABLED=0`, or
///   [`super::set_tier0_speculative_default_enabled`] (`false`)).
///
/// # Errors
/// Returns [`flm_common::Error`] if verification or generator creation fails.
pub fn select_speculative_generator<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    draft_engine: Option<&'a crate::Engine>,
    static_cache: Option<StaticNgramCache>,
    draft_cfg: ExternalDraftConfig,
    options: SpeculativeOptions<'_>,
) -> Result<Option<SpeculativeTokenGenerator<'a>>> {
    select_speculative_generator_with_enabled(
        target_engine,
        prompt_tokens,
        draft_engine,
        static_cache,
        draft_cfg,
        options,
        is_speculative_enabled(),
    )
}

#[inline(never)]
fn build_draft_engine_generator<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    draft: &'a crate::Engine,
    static_cache: Option<StaticNgramCache>,
    draft_cfg: ExternalDraftConfig,
    options: SpeculativeOptions<'_>,
) -> Result<SpeculativeTokenGenerator<'a>> {
    if static_cache.is_some() {
        let ext = ExternalModelDrafter::from_engines(
            target_engine,
            draft,
            draft_cfg.draft_k,
            draft_cfg.draft_min,
            draft_cfg.draft_p_min,
        )?;
        target_engine.speculative_cascade_generator(
            prompt_tokens,
            static_cache,
            Some(ext),
            draft_cfg.draft_k,
            options,
        )
    } else {
        target_engine.speculative_external_model_generator(prompt_tokens, draft, draft_cfg, options)
    }
}

#[inline(never)]
fn build_static_cache_generator<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    cache: StaticNgramCache,
    max_k: usize,
    options: SpeculativeOptions<'_>,
) -> Result<SpeculativeTokenGenerator<'a>> {
    target_engine.speculative_cascade_generator(prompt_tokens, Some(cache), None, max_k, options)
}

#[inline(never)]
fn build_mtp_generator<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    max_k: usize,
    options: SpeculativeOptions<'_>,
) -> Result<SpeculativeTokenGenerator<'a>> {
    let drafter: Box<dyn Drafter> = Box::new(resolve_checkpoint_mtp_drafter(&target_engine.model)?);
    target_engine.speculative_generator(prompt_tokens, drafter, max_k, options)
}

#[inline(never)]
fn build_tier0_generator<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    max_k: usize,
    options: SpeculativeOptions<'_>,
) -> Result<SpeculativeTokenGenerator<'a>> {
    let drafter: Box<dyn Drafter> = Box::new(Tier0PromptNgramDrafter::default());
    let mut generator =
        target_engine.speculative_generator(prompt_tokens, drafter, max_k, options)?;
    generator = generator.with_depth_controller(tier0_depth_controller(max_k));
    Ok(generator)
}

/// Select an appropriate speculative generator with an explicit `speculative_enabled` flag (`L158.C.3`, `L190.C`).
///
/// When `speculative_enabled` is `true` and neither an external `draft_engine` nor `static_cache`
/// is supplied, attaches [`MtpDrafter`] (when `FLM_SPECULATIVE_MTP=1` is set) or
/// [`Tier0PromptNgramDrafter`], unless opted out via `FLM_NO_SPECULATIVE=1`,
/// `FLM_SPECULATIVE_ENABLED=0`, or [`super::set_tier0_speculative_default_enabled`] (`false`).
///
/// # Errors
/// Returns [`flm_common::Error`] if verification or generator creation fails.
pub fn select_speculative_generator_with_enabled<'a>(
    target_engine: &'a crate::Engine,
    prompt_tokens: &[u32],
    draft_engine: Option<&'a crate::Engine>,
    static_cache: Option<StaticNgramCache>,
    draft_cfg: ExternalDraftConfig,
    options: SpeculativeOptions<'_>,
    speculative_enabled: bool,
) -> Result<Option<SpeculativeTokenGenerator<'a>>> {
    if let Some(draft) = draft_engine {
        return build_draft_engine_generator(
            target_engine,
            prompt_tokens,
            draft,
            static_cache,
            draft_cfg,
            options,
        )
        .map(Some);
    }
    if let Some(cache) = static_cache {
        return build_static_cache_generator(
            target_engine,
            prompt_tokens,
            cache,
            draft_cfg.draft_k,
            options,
        )
        .map(Some);
    }
    if !speculative_enabled || super::tier0::is_speculative_env_disabled() {
        return Ok(None);
    }
    let max_k = draft_cfg.draft_k.max(1);
    let use_mtp = std::env::var_os(ENV_SPECULATIVE_MTP)
        .is_some_and(|v| v == ENV_VAL_ONE || v.eq_ignore_ascii_case(ENV_VAL_TRUE));
    if use_mtp {
        return build_mtp_generator(target_engine, prompt_tokens, max_k, options).map(Some);
    }
    if super::is_tier0_speculative_default_enabled() {
        return build_tier0_generator(target_engine, prompt_tokens, max_k, options).map(Some);
    }
    Ok(None)
}
