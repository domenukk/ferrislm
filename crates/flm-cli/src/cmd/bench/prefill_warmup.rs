//! Multi-token (`M >= 2`) prefill pipeline pre-warming and honest cold/warm compile accounting
//! for `flm bench` (`L192.C`, `TODO_benchmarks.md` §Q.3).

use flm_common::Result;
use flm_engine::{
    Engine, SessionState, StreamedPrefillMode, compute_session_resident_ratio,
    prefill_intermediate_step_native, prefill_with_streamed_mode,
    should_use_ondemand_streamed_prefill,
};

use super::types::PipelineCompileTelemetry;

/// Maximum prompt tokens executed in the untimed prefill warm-up on dense and fully-resident models.
pub(crate) const RESIDENT_PREFILL_WARMUP_CAP: usize = 64;
/// Maximum synthetic prompt tokens executed in the untimed prefill warm-up on streamed-MoE models
/// (spans `M > 8` so tiled GEMM / `IntegerMmq`, batched router, MLA/GQA/KDA batch, and wave/CSR
/// kernels all compile and submit before timed prefill, while keeping warm-up expert I/O tiny).
pub(crate) const STREAMED_PREFILL_WARMUP_CAP: usize = 16;
/// Minimum prompt length that enters the multi-token (`M >= 2`) batched prefill path.
pub(crate) const MIN_BATCHED_PREFILL_WARMUP_TOKENS: usize = 2;
/// Single-token warm-up length used when the measured prompt itself has length `1`.
const SINGLE_TOKEN_WARMUP_LEN: usize = 1;
/// Neutral token ID repeated during streamed-MoE pipeline warm-up so prompt experts are not biased.
const WARMUP_NEUTRAL_TOKEN_ID: u32 = 1;

/// Read the current per-device compiled pipeline counter as `u64`.
#[must_use]
pub(crate) fn sample_device_compile_count(engine: &Engine) -> u64 {
    engine.model.context.compile_count() as u64
}

fn resolve_target_warmup_mode(
    engine: &Engine,
    session: &SessionState,
    prompt_len: usize,
) -> StreamedPrefillMode {
    let configured = engine.streamed_prefill_mode();
    if configured != StreamedPrefillMode::Auto {
        return configured;
    }
    let ratio = compute_session_resident_ratio(&engine.model, session);
    let n_experts = engine.model.config.num_experts;
    let top_k = engine.model.config.num_experts_per_tok;
    if should_use_ondemand_streamed_prefill(configured, prompt_len, n_experts, top_k, ratio) {
        StreamedPrefillMode::OnDemand
    } else {
        StreamedPrefillMode::WholeLayer
    }
}

/// Choose the exact untimed warm-up token slice/vector and execution mode for `prompt_tokens`.
#[must_use]
pub(crate) fn plan_prefill_warmup_tokens(
    prompt_tokens: &[u32],
    vocab_size: usize,
    is_streamed_moe: bool,
    cold_cache: bool,
) -> Vec<u32> {
    if prompt_tokens.is_empty() || (is_streamed_moe && cold_cache) {
        return Vec::new();
    }
    if prompt_tokens.len() < MIN_BATCHED_PREFILL_WARMUP_TOKENS {
        return prompt_tokens
            .first()
            .copied()
            .map_or_else(Vec::new, |tok| vec![tok]);
    }
    if !is_streamed_moe {
        let cap = prompt_tokens.len().min(RESIDENT_PREFILL_WARMUP_CAP);
        return prompt_tokens.get(..cap).unwrap_or(prompt_tokens).to_vec();
    }
    let warm_len = prompt_tokens.len().clamp(
        MIN_BATCHED_PREFILL_WARMUP_TOKENS,
        STREAMED_PREFILL_WARMUP_CAP,
    );
    let neutral = if vocab_size > 1 {
        WARMUP_NEUTRAL_TOKEN_ID
    } else {
        0
    };
    vec![neutral; warm_len]
}

/// Execute untimed GPU prefill pipeline warm-up (covering `M >= 2` batched prefill kernels) and
/// cleanly restore `session`'s KV cache, recurrent state, prerouter history, and streamed slot
/// residency template before timed measurement begins (`L192.C`).
///
/// Returns the number of untimed prefill warm-up tokens executed (`0` if skipped).
///
/// # Errors
/// Returns [`flm_common::Error`] if restoring displaced template slots after warm-up fails.
pub(crate) fn warm_prefill_pipelines_and_reset(
    engine: &Engine,
    session: &mut SessionState,
    prompt_tokens: &[u32],
    logits: &mut [f32],
    cold_cache: bool,
) -> Result<usize> {
    let is_streamed_moe = engine.model.expert_store.is_some()
        && (!session.is_fully_resident || session.is_streaming_active());
    let warmup_tokens = plan_prefill_warmup_tokens(
        prompt_tokens,
        engine.model.config.vocab_size,
        is_streamed_moe,
        cold_cache,
    );
    let Some(&first_tok) = warmup_tokens.first() else {
        return Ok(0);
    };

    let executed = if warmup_tokens.len() >= MIN_BATCHED_PREFILL_WARMUP_TOKENS {
        let target_mode = resolve_target_warmup_mode(engine, session, prompt_tokens.len());
        match prefill_with_streamed_mode(
            &engine.model,
            &warmup_tokens,
            session,
            Some(engine.prefill_chunk_size),
            target_mode,
            logits,
        ) {
            Ok(()) => warmup_tokens.len(),
            Err(err) => {
                tracing::debug!(error = %err, "Optional multi-token GPU prefill warmup skipped");
                0
            }
        }
    } else {
        match prefill_intermediate_step_native(&engine.model, first_tok, session) {
            Ok(()) => SINGLE_TOKEN_WARMUP_LEN,
            Err(err) => {
                tracing::debug!(error = %err, "Optional 1-token GPU shader warmup skipped");
                0
            }
        }
    };

    let restored_slots = engine.reset_session_and_residency_to_template(session)?;
    logits.fill(0.0);
    tracing::debug!(
        executed_warmup_tokens = executed,
        restored_slots,
        is_streamed_moe,
        "completed untimed prefill pipeline warmup and restored initial session state"
    );
    Ok(executed)
}

/// Assemble [`PipelineCompileTelemetry`] from monotonic per-device compile counter snapshots.
#[must_use]
pub(crate) const fn build_pipeline_compile_telemetry(
    before_timed_prefill: u64,
    after_timed_prefill: u64,
    before_measured_decode: u64,
    after_measured_decode: u64,
    prefill_warmup_tokens: usize,
) -> PipelineCompileTelemetry {
    let warm_prefill_compiles = after_timed_prefill.saturating_sub(before_timed_prefill);
    let warm_decode_compiles = after_measured_decode.saturating_sub(before_measured_decode);
    PipelineCompileTelemetry {
        cold_pipeline_compiles: before_timed_prefill,
        warm_pipeline_compiles: warm_prefill_compiles.saturating_add(warm_decode_compiles),
        warm_prefill_compiles,
        warm_decode_compiles,
        prefill_warmup_tokens,
    }
}
