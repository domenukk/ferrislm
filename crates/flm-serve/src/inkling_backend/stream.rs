//! Step execution, KV state dispatch, token sampling, and UTF-8 streaming helpers for
//! [`super::InklingBackend`].

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{
    Error, GenerationConfig, KvPrecision, Result,
    policy::SparseKvPolicy,
    sampling::{FLOAT_IDENTITY_EPSILON, LogitSamplerPipeline, SamplerConfig, f64_to_f32_lossy},
};
use flm_model::{
    arch::inkling::{GGUF_ARCH_INKLING2_LOOP, InklingLoopConfig},
    modules::looped_core::{
        InklingGgufRunner, InklingGgufState, InklingGpuRunner, InklingGpuState,
        InklingStageProfile, InklingStreamedCacheStats,
    },
};

use crate::api::tool_dto::Platform;

pub(super) const ZERO_TEMP_EPS: f32 = 1.0e-6;
pub(super) const EXECUTION_PATH_WEBGPU: &str = "webgpu_compute";
const REP_PENALTY_IDENTITY_F64: f64 = 1.0;
const REP_PENALTY_IDENTITY_F32: f32 = 1.0;
const REP_PENALTY_EPS_F64: f64 = 1.0e-6;
const DEFAULT_SEED: u64 = 0x5EED_1A2B_3C4D_5E6F;

/// Measured timing and memory breakdown returned by [`super::InklingBackend::benchmark_tokens`].
#[derive(Debug, Clone)]
pub struct InklingBenchStats {
    /// Prompt token count after tokenization.
    pub prompt_tokens: usize,
    /// Prompt prefill latency in milliseconds.
    pub prefill_ms: f64,
    /// Per-token decode latencies in milliseconds (`len == timed_tokens`).
    pub decode_latencies_ms: Vec<f64>,
    /// Decoded greedy text from the timed decode tokens.
    pub generated_text: String,
    /// Static weight bytes allocated on GPU (`0` for CPU mode).
    pub gpu_weight_bytes: u64,
    /// Device KV cache bytes allocated (`0` for CPU mode).
    pub gpu_kv_bytes: u64,
    /// Device streamed-expert LRU slot pool bytes allocated (`0` in `AllResident` / CPU modes).
    pub gpu_pool_bytes: u64,
    /// Total GPU state bytes allocated (`KV + conv + scratch + streamed slot pool`, `0` for CPU mode).
    pub gpu_state_bytes: u64,
    /// Device allocator peak allocated bytes if reported by the GPU backend.
    pub device_peak_allocated_bytes: Option<u64>,
    /// Resolved per-pool slot capacity in `StreamedExperts` mode (`0` in `AllResident` / CPU modes).
    pub slot_pool_capacity: usize,
    /// Residency mode label (`AllResident`, `StreamedExperts`, or `cpu`).
    pub residency: &'static str,
    /// Optional single-submit GPU stage breakdown captured on the last timed token.
    pub stage_profile: Option<InklingStageProfile>,
    /// Optional decode-only LRU diagnostics in `StreamedExperts` mode.
    pub streamed_stats: Option<InklingStreamedCacheStats>,
}

#[derive(Debug)]
pub(super) enum InklingRunnerKind {
    Cpu(Arc<InklingGgufRunner>),
    Gpu(Arc<InklingGpuRunner>),
}

impl InklingRunnerKind {
    pub(super) fn config(&self) -> &InklingLoopConfig {
        match self {
            Self::Cpu(r) => r.config(),
            Self::Gpu(r) => r.config(),
        }
    }

    pub(super) fn unpadded_vocab_size(&self) -> usize {
        match self {
            Self::Cpu(r) => r.unpadded_vocab_size(),
            Self::Gpu(r) => r.unpadded_vocab_size(),
        }
    }
}

#[derive(Debug)]
pub(super) enum InklingStateKind {
    Cpu(InklingGgufState),
    Gpu(Box<InklingGpuState>),
}

impl InklingStateKind {
    pub(super) fn reset(&mut self) -> Result<()> {
        match self {
            Self::Cpu(s) => s.reset(),
            Self::Gpu(s) => s.reset(),
        }
    }
}

pub(super) fn unsupported_kv_precision_err(kv_precision: KvPrecision) -> Error {
    Error::Config(format!(
        "Unsupported --kv-precision '{}': {GGUF_ARCH_INKLING2_LOOP} supports only 'f32' and 'wht-kv4' KV caches",
        kv_precision.as_str()
    ))
}

/// Validates that `kv_precision` is supported by the `inkling2_loop` backend (`f32` or `wht-kv4`).
///
/// # Errors
/// Returns [`Error::Config`] for unsupported precisions (`bf16`, `fp8_e4m3`) instead of silently
/// downgrading them to `f32`.
pub fn validate_inkling_kv_precision(kv_precision: KvPrecision) -> Result<()> {
    match kv_precision {
        KvPrecision::F32 | KvPrecision::WhtKv4 => Ok(()),
        KvPrecision::Bf16 | KvPrecision::Fp8E4m3 => Err(unsupported_kv_precision_err(kv_precision)),
    }
}

pub(super) fn has_active_repetition_penalty(config: Option<&GenerationConfig>) -> bool {
    config.is_some_and(|cfg| {
        cfg.repetition_penalty
            .is_some_and(|p| (p - REP_PENALTY_IDENTITY_F64).abs() > REP_PENALTY_EPS_F64)
    })
}

pub(super) const fn execution_path_for_platform(platform: Platform) -> &'static str {
    match platform {
        Platform::Webgpu => EXECUTION_PATH_WEBGPU,
        Platform::Vulkan | Platform::Metal | Platform::Cuda => crate::names::EXECUTION_PATH_VULKAN,
        Platform::Cpu => crate::names::EXECUTION_PATH_CPU_REF,
    }
}

pub(super) fn step_prefill_greedy(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    prompt_ids: &[u32],
) -> Result<u32> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => {
            r.prefill_prompt_argmax(prompt_ids, s)
        }
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => {
            let logits = r.prefill_prompt(prompt_ids, s)?;
            InklingGgufRunner::argmax_token(&logits)
        }
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn step_next_greedy(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    token_id: u32,
) -> Result<u32> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => r.step_token_argmax(token_id, s),
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => {
            let logits = r.step_token(token_id, s)?;
            InklingGgufRunner::argmax_token(&logits)
        }
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn step_prefill_logits(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    prompt_ids: &[u32],
) -> Result<Vec<f32>> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => r.prefill_prompt(prompt_ids, s),
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => r.prefill_prompt(prompt_ids, s),
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn step_prefill_with_embeddings_greedy(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    prompt_ids: &[u32],
    visual_embeddings: &[&[f32]],
    image_token_id: Option<u32>,
) -> Result<u32> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => {
            r.prefill_with_embeddings_argmax(prompt_ids, visual_embeddings, image_token_id, s)
        }
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => {
            let logits =
                r.prefill_with_embeddings(prompt_ids, visual_embeddings, image_token_id, s)?;
            InklingGgufRunner::argmax_token(&logits)
        }
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn step_prefill_with_embeddings_logits(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    prompt_ids: &[u32],
    visual_embeddings: &[&[f32]],
    image_token_id: Option<u32>,
) -> Result<Vec<f32>> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => {
            r.prefill_with_embeddings(prompt_ids, visual_embeddings, image_token_id, s)
        }
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => {
            r.prefill_with_embeddings(prompt_ids, visual_embeddings, image_token_id, s)
        }
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn step_next_logits(
    runner: &InklingRunnerKind,
    state: &mut InklingStateKind,
    token_id: u32,
) -> Result<Vec<f32>> {
    match (runner, state) {
        (InklingRunnerKind::Gpu(r), InklingStateKind::Gpu(s)) => r.step_token(token_id, s),
        (InklingRunnerKind::Cpu(r), InklingStateKind::Cpu(s)) => r.step_token(token_id, s),
        _ => Err(Error::Compute(
            "Inkling runner/state variant mismatch".to_owned(),
        )),
    }
}

pub(super) fn allocate_cpu_state(
    runner: &InklingGgufRunner,
    kv_precision: KvPrecision,
) -> Result<InklingGgufState> {
    match kv_precision {
        KvPrecision::WhtKv4 => runner.new_wht_kv4_state(SparseKvPolicy::default()),
        KvPrecision::F32 => runner.new_f32_state(),
        KvPrecision::Bf16 | KvPrecision::Fp8E4m3 => Err(unsupported_kv_precision_err(kv_precision)),
    }
}

pub(super) fn allocate_gpu_state(
    runner: &InklingGpuRunner,
    kv_precision: KvPrecision,
) -> Result<InklingGpuState> {
    match kv_precision {
        KvPrecision::WhtKv4 => runner.new_wht_kv4_state(SparseKvPolicy::default()),
        KvPrecision::F32 => runner.new_f32_state(),
        KvPrecision::Bf16 | KvPrecision::Fp8E4m3 => Err(unsupported_kv_precision_err(kv_precision)),
    }
}

pub(super) fn select_token(
    logits: &mut [f32],
    history: &[u32],
    config: Option<&GenerationConfig>,
    seed: Option<u64>,
    greedy: bool,
    step_index: u64,
) -> std::result::Result<u32, String> {
    let temp = config.map_or(0.0_f32, |cfg| f64_to_f32_lossy(cfg.temperature, 0.0));
    let rep_pen = config
        .and_then(|cfg| cfg.repetition_penalty)
        .map(|p| f64_to_f32_lossy(p, REP_PENALTY_IDENTITY_F32))
        .filter(|&p| (p - REP_PENALTY_IDENTITY_F32).abs() > FLOAT_IDENTITY_EPSILON);
    let mut sampler = if rep_pen.is_some() || (!greedy && temp > ZERO_TEMP_EPS) {
        Some(LogitSamplerPipeline::new(logits.len()))
    } else {
        None
    };
    if let (Some(penalty), Some(pipe)) = (rep_pen, sampler.as_mut()) {
        pipe.apply_repetition_penalty(logits, history, penalty);
    }
    if greedy || temp <= ZERO_TEMP_EPS {
        return InklingGgufRunner::argmax_token(logits).map_err(|err| err.to_string());
    }
    let top_p = config.map(|cfg| f64_to_f32_lossy(cfg.top_p, 1.0));
    let top_k = config.map(|cfg| cfg.top_k).filter(|&k| k > 0);
    let step_seed = seed.unwrap_or(DEFAULT_SEED).wrapping_add(step_index);
    let sampler_cfg = SamplerConfig {
        temperature: temp,
        top_k,
        top_p,
        repetition_penalty: None,
        seed: Some(step_seed),
        ..SamplerConfig::default()
    };
    let mut fallback_sampler;
    let pipe = if let Some(existing) = sampler.as_mut() {
        existing
    } else {
        fallback_sampler = LogitSamplerPipeline::new(logits.len());
        &mut fallback_sampler
    };
    pipe.sample(logits, history, None, &sampler_cfg)
        .map_err(|err| err.to_string())
}

pub(super) fn emit_streamed_token_bytes(
    stream_decoder: &mut flm_tokenizer::Utf8StreamDecoder,
    token_bytes: &[u8],
    next_id: u32,
    emitted_text: &mut String,
    callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
) -> std::result::Result<bool, String> {
    let piece = stream_decoder.push_bytes(token_bytes);
    if piece.is_empty() {
        return Ok(true);
    }
    let keep = callback(&piece, next_id)?;
    if keep {
        emitted_text.push_str(&piece);
    }
    Ok(keep)
}
