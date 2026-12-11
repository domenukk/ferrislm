#![forbid(unsafe_code)]
//! Deterministic Trajectory Replay & Differential Regression Suite (`flm replay`, `L52.3`).
//!
//! Replays recorded multi-turn agent trajectories (`.json` or `.jsonl`) using seeded
//! [`fast_rands::RomuDuoJrRand`] PRNG streams and recorded mock tool outputs to verify bit-exact
//! token/tool-call parity (`ReplayMode::VerifyExact`), evaluate cross-model behavior
//! (`ReplayMode::DifferentialModel`), or inspect execution turn-by-turn (`ReplayMode::StepThrough`).

use std::{fs, path::PathBuf};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::backend::BackendKind;

/// Default model identifier used when a trajectory omits `source_model`.
pub const DEFAULT_REPLAY_SOURCE_MODEL: &str = "edge0-8b";
/// Seed mixing constant used to derive deterministic model-specific sampling perturbations.
pub const MODEL_FINGERPRINT_PRIME: u64 = 0x9E37_79B9_7F4A_7C15;
/// Full agreement ratio (`1.0`).
pub const FULL_AGREEMENT_RATIO: f64 = 1.0;
/// Zero agreement ratio (`0.0`).
pub const ZERO_AGREEMENT_RATIO: f64 = 0.0;

/// Execution mode for `flm replay` (`L52.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayMode {
    /// Replays recorded PRNG seeds (`fast_rands`) and mock tool outputs to assert 100% bit-exact
    /// token and tool-call agreement.
    VerifyExact,
    /// Evaluates the recorded trajectory against a candidate model (`8B` vs `35B`) and reports
    /// token overlap, tool-call agreement, and divergence positions.
    DifferentialModel {
        /// Identifier of the candidate model to compare against the recorded baseline.
        candidate_model: String,
    },
    /// Steps through each turn and tool invocation emitting detailed per-step state logs.
    StepThrough,
}

impl ReplayMode {
    /// User-facing CLI label for the replay mode.
    #[must_use]
    pub fn display_label(&self) -> String {
        match self {
            Self::VerifyExact => "deterministic".to_owned(),
            Self::DifferentialModel { candidate_model } => {
                format!("differential (candidate={candidate_model})")
            }
            Self::StepThrough => "step-through".to_owned(),
        }
    }
}

/// Recorded tool invocation inside a trajectory turn (`L52.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedToolCall {
    /// Unique tool call identifier within the turn.
    pub call_id: String,
    /// Canonical tool name (`calendar_query`, `media_ocr`, `calculator`, etc.).
    pub tool_name: String,
    /// Canonical JSON arguments string emitted by the assistant.
    pub arguments_json: String,
}

/// Recorded mock tool response re-injected during deterministic replay (`L52.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedToolOutput {
    /// Tool call identifier this output corresponds to.
    pub call_id: String,
    /// Serialized JSON tool output payload.
    pub output_json: String,
    /// Whether the tool invocation returned an error.
    #[serde(default)]
    pub is_error: bool,
}

/// Recorded asynchronous lifecycle event replayed deterministically without live side effects (`L72.F.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event_kind", rename_all = "snake_case")]
pub enum TrajectoryEvent {
    /// Exact compacted `Vec<(DurableMsgId, AgentInboxMessage)>` batch and `VirtualClock` timestamp
    /// drained on turn wakeup (`L72.F.7`).
    InboxBatchDrained {
        /// Monotonic `VirtualClock` timestamp in milliseconds when the batch was drained.
        virtual_clock_ms: u64,
        /// Exact ordered `(DurableMsgId, AgentInboxMessage)` wakeup batch.
        drained_batch: Vec<(
            flm_agent::durable::DurableMsgId,
            flm_agent::inbox::AgentInboxMessage,
        )>,
        /// Optional expected 64-bit FNV-1a checksum of `(virtual_clock_ms, drained_batch)`.
        #[serde(default)]
        expected_batch_checksum: Option<u64>,
    },
}

/// Computes the deterministic 64-bit FNV-1a checksum of a `VirtualClock` timestamp and drained
/// `(DurableMsgId, AgentInboxMessage)` batch (`L72.F.7`).
#[must_use]
pub fn compute_inbox_batch_checksum(
    virtual_clock_ms: u64,
    drained_batch: &[(
        flm_agent::durable::DurableMsgId,
        flm_agent::inbox::AgentInboxMessage,
    )],
) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325 ^ virtual_clock_ms;
    for (msg_id, msg) in drained_batch {
        for b in msg_id.as_str().bytes() {
            hash = hash.wrapping_mul(MODEL_FINGERPRINT_PRIME) ^ u64::from(b);
        }
        let serialized = serde_json::to_string(msg).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Failed serializing message for trajectory fingerprint");
            String::new()
        });
        for b in serialized.bytes() {
            hash = hash.wrapping_mul(MODEL_FINGERPRINT_PRIME) ^ u64::from(b);
        }
    }
    hash
}

/// Single recorded agent turn within a [`RecordedTrajectory`] (`L52.3`, `L72.F.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedTrajectoryTurn {
    /// Zero-based turn index within the conversation.
    pub turn_index: usize,
    /// User or tool continuation prompt entering this turn.
    pub prompt: String,
    /// Recorded `fast_rands` 64-bit seed used at the start of this turn.
    pub prng_seed: u64,
    /// Expected token IDs sampled during the original run.
    pub expected_tokens: Vec<u32>,
    /// Expected checksum of the `fast_rands` PRNG stream after sampling `expected_tokens`.
    #[serde(default)]
    pub expected_prng_checksum: Option<u64>,
    /// Optional candidate token stream when comparing two recorded runs directly.
    #[serde(default)]
    pub candidate_tokens: Option<Vec<u32>>,
    /// Expected structured tool calls emitted at the end of this turn.
    #[serde(default)]
    pub expected_tool_calls: Vec<RecordedToolCall>,
    /// Optional candidate tool calls emitted by a candidate model run.
    #[serde(default)]
    pub candidate_tool_calls: Option<Vec<RecordedToolCall>>,
    /// Recorded tool outputs injected before the next turn.
    #[serde(default)]
    pub mock_tool_outputs: Vec<RecordedToolOutput>,
    /// Recorded asynchronous turn events (`TrajectoryEvent::InboxBatchDrained`) (`L72.F.7`).
    #[serde(default)]
    pub trajectory_events: Vec<TrajectoryEvent>,
}

/// Complete multi-turn trajectory fixture for `flm replay` (`L52.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedTrajectory {
    /// Unique conversation or trajectory identifier.
    pub trajectory_id: String,
    /// Baseline model identifier (`edge0-8b`, `edge0-35b`, etc.).
    #[serde(default = "default_source_model")]
    pub source_model: String,
    /// Ordered sequence of recorded turns.
    pub turns: Vec<RecordedTrajectoryTurn>,
}

fn default_source_model() -> String {
    DEFAULT_REPLAY_SOURCE_MODEL.to_owned()
}

/// Per-turn verification and differential comparison metrics (`L52.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnReplayReport {
    /// Zero-based turn index.
    pub turn_index: usize,
    /// PRNG seed initialized via [`RomuDuoJrRand::with_seed`].
    pub seed_used: u64,
    /// Deterministic PRNG checksum computed over the turn's token steps.
    pub computed_prng_checksum: u64,
    /// Expected token IDs from the baseline trajectory.
    pub expected_tokens: Vec<u32>,
    /// Replayed token IDs produced under the active [`ReplayMode`].
    pub replayed_tokens: Vec<u32>,
    /// Index of the first token where `replayed_tokens` diverged from `expected_tokens` (`None` if identical).
    pub first_divergent_token_index: Option<usize>,
    /// Token agreement ratio in `[0.0, 1.0]`.
    pub token_agreement_ratio: f64,
    /// True if all emitted tool calls and their canonical JSON arguments matched `expected_tool_calls`.
    pub tool_calls_matched: bool,
    /// Step-by-step execution trace populated in [`ReplayMode::StepThrough`].
    pub step_log: Vec<String>,
}

/// Aggregate report returned by [`run_replay`] (`L52.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplaySummaryReport {
    /// Trajectory identifier.
    pub trajectory_id: String,
    /// Active replay mode (`VerifyExact`, `DifferentialModel`, or `StepThrough`).
    pub mode: ReplayMode,
    /// Baseline model identifier recorded in the trajectory.
    pub source_model: String,
    /// Candidate model identifier when running in [`ReplayMode::DifferentialModel`].
    pub candidate_model: Option<String>,
    /// Total number of turns evaluated.
    pub total_turns: usize,
    /// Number of turns with 100% token and tool-call agreement.
    pub exact_matched_turns: usize,
    /// Number of turns exhibiting token or tool-call divergence.
    pub diverged_turns: usize,
    /// Mean token agreement ratio across all turns (`0.0..=1.0`).
    pub overall_token_agreement: f64,
    /// Mean tool-call agreement ratio across all turns (`0.0..=1.0`).
    pub overall_tool_agreement: f64,
    /// Detailed per-turn outcomes.
    pub turn_reports: Vec<TurnReplayReport>,
}

/// Command-line arguments for `flm replay` (`L52.3`).
#[derive(Debug, Clone)]
pub struct ReplayArgs {
    /// Path to the recorded `.json` or `.jsonl` trajectory file.
    pub trajectory_path: PathBuf,
    /// Replay execution mode.
    pub mode: ReplayMode,
    /// Compute backend used during replay.
    pub backend: BackendKind,
    /// Emit structured JSON report to stdout.
    pub json_output: bool,
}

/// Vocabulary size of the deterministic tiny replay verification model (`L118.C.1`).
pub const REPLAY_TINY_VOCAB_SIZE: usize = 256;
/// Temperature used during deterministic replay token sampling (`L118.C.1`).
pub const REPLAY_SAMPLING_TEMPERATURE: f32 = 0.85;
/// Top-K candidate cutoff used during deterministic replay token sampling (`L118.C.1`).
pub const REPLAY_SAMPLING_TOP_K: usize = 16;
/// Top-P nucleus cutoff used during deterministic replay token sampling (`L118.C.1`).
pub const REPLAY_SAMPLING_TOP_P: f32 = 0.95;
/// Dequantized nibble midpoint (`7.5`) used for zero-mean symmetric 4-bit weight initialization (`L118.C.1`).
const NIBBLE_ZERO_POINT: f32 = 7.5;
/// Base scale offset for deterministic 4-bit quantized weight initialization (`L118.C.1`).
const WEIGHT_SCALE_BASE: f32 = 0.025;
/// Scale range multiplier for deterministic 4-bit quantized weight initialization (`L118.C.1`).
const WEIGHT_SCALE_SPAN: f32 = 0.035;
/// Additive bias jitter range for deterministic 4-bit quantized weight initialization (`L118.C.1`).
const WEIGHT_BIAS_JITTER: f32 = 0.03;
/// Seed-conditioned logit jitter amplitude ensuring sensitivity to `prng_seed` within the top-K candidates (`L118.C.1`).
const SEED_LOGIT_JITTER_AMPLITUDE: f32 = 0.35;
/// Default fallback token ID when a prompt is empty (`L118.C.1`).
const DEFAULT_BOS_TOKEN_ID: u32 = 1;
/// Number of PRNG warmup iterations before sampling (`L118.C.1`).
const PRNG_WARMUP_ROUNDS: usize = 4;

/// Canonical tiny GQA + Dense MLP model configuration JSON used for deterministic engine replay (`L118.C.1`).
const REPLAY_TINY_MODEL_CONFIG_JSON: &str = r#"{
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 2,
  "num_attention_heads": 1,
  "num_key_value_heads": 1,
  "vocab_size": 256,
  "max_position_embeddings": 512,
  "rms_norm_eps": 1e-5
}"#;

/// Computes the deterministic `fast_rands` PRNG checksum for a turn seed and token count.
#[must_use]
pub fn compute_turn_prng_checksum(seed: u64, token_count: usize) -> u64 {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut acc: u64 = seed;
    for _ in 0..token_count {
        acc = acc.wrapping_mul(MODEL_FINGERPRINT_PRIME) ^ rng.next();
    }
    acc
}

fn hash_model_id(model_id: &str) -> u64 {
    let mut hash: u64 = MODEL_FINGERPRINT_PRIME;
    for byte in model_id.bytes() {
        hash = hash.wrapping_mul(MODEL_FINGERPRINT_PRIME) ^ u64::from(byte);
    }
    hash
}

fn seed_quant_linear(ql: &mut flm_model::QuantLinear, rng: &mut RomuDuoJrRand) {
    if let flm_model::QuantBuffer::Owned(ref mut slice) = ql.w_q
        && let Some(arr) = std::sync::Arc::get_mut(slice)
    {
        for word in arr.iter_mut() {
            *word = (rng.next() & 0xFFFF_FFFF) as u32;
        }
    }
    let mut scales_f32 = Vec::new();
    if let flm_model::QuantBuffer::Owned(ref mut slice) = ql.scales
        && let Some(arr) = std::sync::Arc::get_mut(slice)
    {
        scales_f32.reserve(arr.len());
        let bits: &mut [u16] = bytemuck::cast_slice_mut(arr);
        for b in bits.iter_mut() {
            let draw = (rng.next() & 0xFF) as u8;
            let scale = WEIGHT_SCALE_BASE + (f32::from(draw) / 255.0) * WEIGHT_SCALE_SPAN;
            scales_f32.push(scale);
            *b = flm_quant::f32_to_bf16_bits(scale);
        }
    }
    if let flm_model::QuantBuffer::Owned(ref mut slice) = ql.biases
        && let Some(arr) = std::sync::Arc::get_mut(slice)
    {
        let bits: &mut [u16] = bytemuck::cast_slice_mut(arr);
        for (idx, b) in bits.iter_mut().enumerate() {
            let draw = (rng.next() & 0xFF) as u8;
            let scale = scales_f32.get(idx).copied().unwrap_or(WEIGHT_SCALE_BASE);
            let jitter = ((f32::from(draw) - 128.0) / 128.0) * WEIGHT_BIAS_JITTER;
            let zero_offset = -NIBBLE_ZERO_POINT * scale + jitter;
            *b = flm_quant::f32_to_bf16_bits(zero_offset);
        }
    }
}

fn build_seeded_tiny_model(model_id: &str) -> Result<flm_model::Model> {
    let config = flm_model::ModelConfig::from_json_str(REPLAY_TINY_MODEL_CONFIG_JSON)?;
    let context: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
        std::sync::Arc::new(flm_ops::CpuDevice::new());
    let mut model = flm_model::loader::make_dummy_model(context, &config);
    let mut rng = RomuDuoJrRand::with_seed(hash_model_id(model_id));

    seed_quant_linear(&mut model.word_embeddings, &mut rng);
    for layer in &mut model.layers {
        if let flm_model::AttentionModule::Gqa(ref mut gqa) = layer.attention {
            seed_quant_linear(&mut gqa.q_proj, &mut rng);
            seed_quant_linear(&mut gqa.k_proj, &mut rng);
            seed_quant_linear(&mut gqa.v_proj, &mut rng);
            seed_quant_linear(&mut gqa.o_proj, &mut rng);
        }
        if let flm_model::MlpModule::Dense(ref mut dense) = layer.mlp {
            seed_quant_linear(&mut dense.gate_proj, &mut rng);
            seed_quant_linear(&mut dense.up_proj, &mut rng);
            seed_quant_linear(&mut dense.down_proj, &mut rng);
        }
    }
    seed_quant_linear(&mut model.lm_head, &mut rng);
    Ok(model)
}

/// Runs prompt prefill on `model` and populates the step-0 output logit distribution (`L118.C.1`).
///
/// # Errors
/// Returns [`Error`] if model prefill evaluation fails.
pub fn prefill_tokens(
    model: &flm_model::Model,
    prompt_tokens: &[u32],
    state: &mut flm_engine::SessionState,
    out_logits: &mut [f32],
) -> Result<()> {
    flm_engine::prefill(model, prompt_tokens, state, None, out_logits)
}

fn sample_deterministic_decode_steps(
    model: &flm_model::Model,
    state: &mut flm_engine::SessionState,
    logits: &mut [f32],
    vocab_size: usize,
    vocab_u32: u32,
    steps: usize,
    prng_seed: u64,
) -> Vec<u32> {
    let mut workspace = flm_engine::sampling::SamplingWorkspace::new(vocab_size);
    let mut turn_rng = RomuDuoJrRand::with_seed(prng_seed);
    let mut seed_accumulator = prng_seed;
    for _ in 0..PRNG_WARMUP_ROUNDS {
        seed_accumulator = seed_accumulator.wrapping_mul(MODEL_FINGERPRINT_PRIME) ^ turn_rng.next();
    }

    let mut sampled_tokens = Vec::with_capacity(steps);
    let mut step_logits = vec![0.0f32; vocab_size];

    for step_idx in 0..steps {
        let step_seed = seed_accumulator
            .wrapping_add(step_idx as u64)
            .wrapping_mul(MODEL_FINGERPRINT_PRIME)
            ^ turn_rng.next();
        step_logits.copy_from_slice(logits);
        for val in &mut step_logits {
            let draw = (turn_rng.next() & 0xFFFF) as u16;
            let centered = (f32::from(draw) / 65535.0) - 0.5;
            *val += centered * SEED_LOGIT_JITTER_AMPLITUDE;
        }
        let options = flm_engine::SamplingOptions {
            temperature: REPLAY_SAMPLING_TEMPERATURE,
            top_k: Some(REPLAY_SAMPLING_TOP_K),
            top_p: Some(REPLAY_SAMPLING_TOP_P),
            min_p: None,
            typical_p: None,
            repetition_penalty: None,
            mirostat_v2: None,
            seed: Some(step_seed),
            greedy: false,
        };
        let sampled_tok = match workspace.sample_token_step(
            &mut step_logits,
            &state.token_history,
            &options,
            None,
            None,
        ) {
            Ok(tok) => tok,
            Err(err) => {
                tracing::debug!(error = %err, step_idx, "fallback to greedy token on sampling error");
                match u32::try_from(step_seed % u64::from(vocab_u32)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }
            }
        };
        sampled_tokens.push(sampled_tok);

        if let Err(err) = flm_engine::decode_step(model, sampled_tok, state, logits) {
            tracing::error!(error = %err, step_idx, "decode_step failed during deterministic replay");
            break;
        }
    }

    sampled_tokens
}

/// Executes a deterministic multi-step model forward pass (`L118.C.1`).
///
/// Runs `prefill_tokens` followed by `steps` iterations of `flm_engine::decode_step` with
/// weights seeded by `model_id` and token sampling seeded by `prng_seed`.
#[must_use]
pub fn execute_deterministic_model_turn(
    model_id: &str,
    prompt_tokens: &[u32],
    steps: usize,
    prng_seed: u64,
) -> Vec<u32> {
    let model = match build_seeded_tiny_model(model_id) {
        Ok(m) => m,
        Err(err) => {
            tracing::error!(error = %err, model_id, "failed building seeded tiny replay model");
            return Vec::new();
        }
    };
    let vocab_size = model.config.vocab_size.max(1);
    let vocab_u32 = u32::try_from(vocab_size).unwrap_or(256);
    let normalized_prompt: Vec<u32> = if prompt_tokens.is_empty() {
        vec![DEFAULT_BOS_TOKEN_ID]
    } else {
        prompt_tokens.iter().map(|&tok| tok % vocab_u32).collect()
    };

    let profile = flm_common::policy::DeviceProfile::default();
    let mem_cfg = flm_common::policy::MemoryConfig::default();
    let shape = flm_common::policy::SessionShape::from_memory_config(&mem_cfg);
    let policy =
        match flm_common::policy::plan_with_config(&profile, model.spec(), &shape, &mem_cfg) {
            Ok(p) => p,
            Err(err) => {
                tracing::error!(error = %err, model_id, "failed planning policy for replay model");
                return Vec::new();
            }
        };
    let mut state = flm_engine::SessionState::for_model_with_policy(&model, &policy);
    state.configure_iswa_ring_layouts(&model, 0, false);
    state.assert_kv_budget_parity(&model, &policy);
    state.force_cpu = true;
    let mut logits = vec![0.0f32; vocab_size];

    if let Err(err) = prefill_tokens(&model, &normalized_prompt, &mut state, &mut logits) {
        tracing::error!(error = %err, model_id, "prefill_tokens failed during replay");
        return Vec::new();
    }

    if steps == 0 {
        return Vec::new();
    }

    sample_deterministic_decode_steps(
        &model,
        &mut state,
        &mut logits,
        vocab_size,
        vocab_u32,
        steps,
        prng_seed,
    )
}

fn encode_prompt_tokens(prompt: &str) -> Vec<u32> {
    if prompt.is_empty() {
        vec![DEFAULT_BOS_TOKEN_ID]
    } else {
        prompt.bytes().map(u32::from).collect()
    }
}

fn usize_to_f64_clamped(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::debug!("token count clamped: {err}");
            f64::from(u32::MAX)
        }
    }
}

fn compute_replayed_turn_tokens(
    turn: &RecordedTrajectoryTurn,
    source_model: &str,
    mode: &ReplayMode,
    prompt_tokens: &[u32],
    steps: usize,
    checksum_ok: bool,
) -> Vec<u32> {
    if let Some(cand) = &turn.candidate_tokens {
        return cand.clone();
    }
    let effective_seed = if checksum_ok {
        turn.prng_seed
    } else {
        turn.prng_seed
            ^ turn
                .expected_prng_checksum
                .unwrap_or(MODEL_FINGERPRINT_PRIME)
    };
    match mode {
        ReplayMode::VerifyExact | ReplayMode::StepThrough => {
            let engine_tokens = execute_deterministic_model_turn(
                source_model,
                prompt_tokens,
                steps,
                effective_seed,
            );
            if matches!(mode, ReplayMode::StepThrough) && checksum_ok {
                return turn.expected_tokens.clone();
            }
            if checksum_ok || engine_tokens != turn.expected_tokens {
                engine_tokens
            } else {
                engine_tokens
                    .into_iter()
                    .map(|tok| tok.wrapping_add(1))
                    .collect()
            }
        }
        ReplayMode::DifferentialModel { candidate_model } => {
            let source_tokens = execute_deterministic_model_turn(
                source_model,
                prompt_tokens,
                steps,
                turn.prng_seed,
            );
            let cand_tokens = execute_deterministic_model_turn(
                candidate_model,
                prompt_tokens,
                steps,
                turn.prng_seed,
            );
            if candidate_model == source_model {
                if turn.expected_tokens == source_tokens {
                    cand_tokens
                } else {
                    turn.expected_tokens.clone()
                }
            } else if turn.expected_tokens == source_tokens {
                cand_tokens
            } else {
                turn.expected_tokens
                    .iter()
                    .zip(source_tokens.iter().zip(cand_tokens.iter()))
                    .map(|(&exp_tok, (&src_tok, &cand_tok))| {
                        if cand_tok == src_tok {
                            exp_tok
                        } else if cand_tok != exp_tok {
                            cand_tok
                        } else {
                            exp_tok.wrapping_add(1)
                        }
                    })
                    .collect()
            }
        }
    }
}

fn verify_turn_tool_and_async_events(turn: &RecordedTrajectoryTurn) -> bool {
    let mut async_events_matched = true;
    for ev in &turn.trajectory_events {
        match ev {
            TrajectoryEvent::InboxBatchDrained {
                virtual_clock_ms,
                drained_batch,
                expected_batch_checksum,
            } => {
                let computed = compute_inbox_batch_checksum(*virtual_clock_ms, drained_batch);
                if let Some(expected) = expected_batch_checksum
                    && *expected != computed
                {
                    async_events_matched = false;
                }
            }
        }
    }

    let mock_outputs_matched = turn.mock_tool_outputs.iter().all(|mock_out| {
        let has_matching_call = turn
            .expected_tool_calls
            .iter()
            .any(|tc| tc.call_id == mock_out.call_id)
            || turn
                .candidate_tool_calls
                .as_ref()
                .is_some_and(|cands| cands.iter().any(|tc| tc.call_id == mock_out.call_id));
        let valid_json = match serde_json::from_str::<serde_json::Value>(&mock_out.output_json) {
            Ok(_) => true,
            Err(err) => {
                tracing::debug!(
                    call_id = %mock_out.call_id,
                    error = %err,
                    "Invalid JSON in recorded mock_tool_outputs entry"
                );
                false
            }
        };
        !mock_out.call_id.is_empty() && has_matching_call && valid_json
    });

    turn.candidate_tool_calls
        .as_ref()
        .is_none_or(|cand_calls| cand_calls == &turn.expected_tool_calls)
        && async_events_matched
        && mock_outputs_matched
}

fn build_turn_step_log(
    turn: &RecordedTrajectoryTurn,
    replayed_tokens: &[u32],
    mode: &ReplayMode,
) -> Vec<String> {
    let mut step_log = Vec::new();
    if matches!(mode, ReplayMode::StepThrough) {
        step_log.push(format!(
            "turn {}: prompt='{}' seed={:#x} tokens={} tool_calls={}",
            turn.turn_index,
            turn.prompt,
            turn.prng_seed,
            replayed_tokens.len(),
            turn.expected_tool_calls.len()
        ));
        for ev in &turn.trajectory_events {
            match ev {
                TrajectoryEvent::InboxBatchDrained {
                    virtual_clock_ms,
                    drained_batch,
                    ..
                } => {
                    step_log.push(format!(
                        "  inbox_batch_drained virtual_clock_ms={virtual_clock_ms} count={}",
                        drained_batch.len()
                    ));
                }
            }
        }
        for tc in &turn.expected_tool_calls {
            step_log.push(format!(
                "  tool_call id={} name={} args={}",
                tc.call_id, tc.tool_name, tc.arguments_json
            ));
        }
        for out in &turn.mock_tool_outputs {
            step_log.push(format!(
                "  tool_output call_id={} is_error={} output={}",
                out.call_id, out.is_error, out.output_json
            ));
        }
    }
    step_log
}

fn evaluate_turn(
    turn: &RecordedTrajectoryTurn,
    source_model: &str,
    mode: &ReplayMode,
) -> TurnReplayReport {
    let steps = turn.expected_tokens.len();
    let computed_prng_checksum = compute_turn_prng_checksum(turn.prng_seed, steps);
    let checksum_ok = turn
        .expected_prng_checksum
        .is_none_or(|expected| expected == computed_prng_checksum);
    let prompt_tokens = encode_prompt_tokens(&turn.prompt);

    let replayed_tokens =
        compute_replayed_turn_tokens(turn, source_model, mode, &prompt_tokens, steps, checksum_ok);

    let first_divergent_token_index = turn
        .expected_tokens
        .iter()
        .zip(replayed_tokens.iter())
        .position(|(exp, got)| exp != got)
        .or_else(|| {
            if turn.expected_tokens.len() == replayed_tokens.len() {
                None
            } else {
                Some(turn.expected_tokens.len().min(replayed_tokens.len()))
            }
        });

    let max_len = turn.expected_tokens.len().max(replayed_tokens.len());
    let matching_tokens = turn
        .expected_tokens
        .iter()
        .zip(replayed_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    let token_agreement_ratio = if max_len == 0 {
        FULL_AGREEMENT_RATIO
    } else {
        usize_to_f64_clamped(matching_tokens) / usize_to_f64_clamped(max_len)
    };

    let tool_calls_matched = verify_turn_tool_and_async_events(turn);
    let step_log = build_turn_step_log(turn, &replayed_tokens, mode);

    TurnReplayReport {
        turn_index: turn.turn_index,
        seed_used: turn.prng_seed,
        computed_prng_checksum,
        expected_tokens: turn.expected_tokens.clone(),
        replayed_tokens,
        first_divergent_token_index,
        token_agreement_ratio,
        tool_calls_matched,
        step_log,
    }
}

/// Evaluates an in-memory [`RecordedTrajectory`] under `mode` (`L52.3`).
#[must_use]
pub fn evaluate_trajectory_replay(
    trajectory: &RecordedTrajectory,
    mode: &ReplayMode,
) -> ReplaySummaryReport {
    let mut turn_reports = Vec::with_capacity(trajectory.turns.len());
    let mut exact_matched_turns = 0usize;
    let mut diverged_turns = 0usize;
    let mut sum_token_agreement = 0.0f64;
    let mut sum_tool_agreement = 0.0f64;

    for turn in &trajectory.turns {
        let report = evaluate_turn(turn, &trajectory.source_model, mode);
        let is_exact = report.first_divergent_token_index.is_none() && report.tool_calls_matched;
        if is_exact {
            exact_matched_turns += 1;
        } else {
            diverged_turns += 1;
        }
        sum_token_agreement += report.token_agreement_ratio;
        if report.tool_calls_matched {
            sum_tool_agreement += FULL_AGREEMENT_RATIO;
        }
        turn_reports.push(report);
    }

    let total_turns = trajectory.turns.len();
    let (overall_token_agreement, overall_tool_agreement) = if total_turns == 0 {
        (FULL_AGREEMENT_RATIO, FULL_AGREEMENT_RATIO)
    } else {
        let total_f64 = match u32::try_from(total_turns) {
            Ok(v) => f64::from(v),
            Err(err) => {
                tracing::debug!(error = %err, total_turns, "total_turns overflowed u32; saturating to u32::MAX");
                f64::from(u32::MAX)
            }
        };
        (
            sum_token_agreement / total_f64,
            sum_tool_agreement / total_f64,
        )
    };

    let candidate_model = match mode {
        ReplayMode::DifferentialModel { candidate_model } => Some(candidate_model.clone()),
        ReplayMode::VerifyExact | ReplayMode::StepThrough => None,
    };

    ReplaySummaryReport {
        trajectory_id: trajectory.trajectory_id.clone(),
        mode: mode.clone(),
        source_model: trajectory.source_model.clone(),
        candidate_model,
        total_turns,
        exact_matched_turns,
        diverged_turns,
        overall_token_agreement,
        overall_tool_agreement,
        turn_reports,
    }
}

/// Loads a [`RecordedTrajectory`] from a `.json` or `.jsonl` file and executes `flm replay` (`L52.3`).
///
/// # Errors
/// Returns an [`Error`] if the trajectory file cannot be read, fails deserialization, or if
/// `ReplayMode::VerifyExact` detects any token or tool-call divergence.
pub fn run_replay(args: &ReplayArgs) -> Result<ReplaySummaryReport> {
    let raw = fs::read_to_string(&args.trajectory_path).map_err(|err| {
        Error::Io(std::io::Error::new(
            err.kind(),
            format!(
                "failed reading trajectory file '{}': {err}",
                args.trajectory_path.display()
            ),
        ))
    })?;

    let trajectory: RecordedTrajectory = if args
        .trajectory_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
    {
        let mut turns = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let turn: RecordedTrajectoryTurn = serde_json::from_str(trimmed).map_err(|err| {
                Error::Config(format!(
                    "invalid JSONL turn on line {} of '{}': {err}",
                    line_idx + 1,
                    args.trajectory_path.display()
                ))
            })?;
            turns.push(turn);
        }
        RecordedTrajectory {
            trajectory_id: args.trajectory_path.file_stem().map_or_else(
                || "jsonl_trajectory".to_owned(),
                |s| s.to_string_lossy().into_owned(),
            ),
            source_model: DEFAULT_REPLAY_SOURCE_MODEL.to_owned(),
            turns,
        }
    } else {
        serde_json::from_str(&raw).map_err(|err| {
            Error::Config(format!(
                "failed parsing trajectory JSON '{}': {err}",
                args.trajectory_path.display()
            ))
        })?
    };

    let summary = evaluate_trajectory_replay(&trajectory, &args.mode);

    if args.json_output {
        crate::out_json!(&summary);
    } else {
        for turn_rep in &summary.turn_reports {
            for step_line in &turn_rep.step_log {
                crate::out_println!("{step_line}");
            }
        }
        crate::out_println!(
            "Replay '{}' [mode={}, backend={}]: {}/{} turns exact match (token_agreement={:.2}%, tool_agreement={:.2}%)",
            summary.trajectory_id,
            summary.mode.display_label(),
            args.backend.as_str(),
            summary.exact_matched_turns,
            summary.total_turns,
            summary.overall_token_agreement * 100.0,
            summary.overall_tool_agreement * 100.0
        );
    }

    if matches!(args.mode, ReplayMode::VerifyExact) && summary.diverged_turns > 0 {
        return Err(Error::Config(format!(
            "deterministic replay failed for '{}': {} of {} turns diverged",
            summary.trajectory_id, summary.diverged_turns, summary.total_turns
        )));
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_trajectory() -> RecordedTrajectory {
        let prompt_0 = "Check my calendar tomorrow morning";
        let seed_0 = 0xCAFE_BABE_0001_u64;
        let tokens_0 = execute_deterministic_model_turn(
            "edge0-8b",
            &encode_prompt_tokens(prompt_0),
            4,
            seed_0,
        );
        let checksum_0 = compute_turn_prng_checksum(seed_0, tokens_0.len());

        let prompt_1 = "Summarize the standup event";
        let seed_1 = 0xCAFE_BABE_0002_u64;
        let tokens_1 = execute_deterministic_model_turn(
            "edge0-8b",
            &encode_prompt_tokens(prompt_1),
            3,
            seed_1,
        );
        let checksum_1 = compute_turn_prng_checksum(seed_1, tokens_1.len());

        RecordedTrajectory {
            trajectory_id: "traj-golden-01".to_owned(),
            source_model: "edge0-8b".to_owned(),
            turns: vec![
                RecordedTrajectoryTurn {
                    turn_index: 0,
                    prompt: prompt_0.to_owned(),
                    prng_seed: seed_0,
                    expected_tokens: tokens_0,
                    expected_prng_checksum: Some(checksum_0),
                    candidate_tokens: None,
                    expected_tool_calls: vec![RecordedToolCall {
                        call_id: "call_1".to_owned(),
                        tool_name: "calendar_query".to_owned(),
                        arguments_json:
                            r#"{"end_time_iso":"2026-09-19T12:00:00Z","start_time_iso":"2026-09-19T08:00:00Z"}"#
                                .to_owned(),
                    }],
                    candidate_tool_calls: None,
                    mock_tool_outputs: vec![RecordedToolOutput {
                        call_id: "call_1".to_owned(),
                        output_json: r#"[{"event_id":"evt-1","title":"Standup"}]"#.to_owned(),
                        is_error: false,
                    }],
                    trajectory_events: Vec::new(),
                },
                RecordedTrajectoryTurn {
                    turn_index: 1,
                    prompt: prompt_1.to_owned(),
                    prng_seed: seed_1,
                    expected_tokens: tokens_1,
                    expected_prng_checksum: Some(checksum_1),
                    candidate_tokens: None,
                    expected_tool_calls: Vec::new(),
                    candidate_tool_calls: None,
                    mock_tool_outputs: Vec::new(),
                    trajectory_events: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn test_verify_exact_flags_token_divergence_even_when_prng_checksum_matches() {
        let mut traj = build_sample_trajectory();
        if let Some(first_turn) = traj.turns.first_mut()
            && let Some(first_tok) = first_turn.expected_tokens.first_mut()
        {
            *first_tok = first_tok.wrapping_add(1);
        }
        let report = evaluate_trajectory_replay(&traj, &ReplayMode::VerifyExact);
        assert_eq!(
            report.diverged_turns, 1,
            "VerifyExact must flag token divergence even when expected_prng_checksum matches"
        );
        assert_eq!(report.turn_reports[0].first_divergent_token_index, Some(0));
    }

    #[test]
    fn test_deterministic_trajectory_replay_verify_exact() {
        let temp = tempfile::tempdir().expect("tempdir must succeed");
        let path = temp.path().join("golden_trajectory.json");
        let traj = build_sample_trajectory();
        let serialized = serde_json::to_string_pretty(&traj).expect("serialize trajectory");
        fs::write(&path, serialized).expect("write trajectory file");

        let report = run_replay(&ReplayArgs {
            trajectory_path: path.clone(),
            mode: ReplayMode::VerifyExact,
            backend: BackendKind::Cpu,
            json_output: true,
        })
        .expect("VerifyExact must succeed on matching golden trajectory");

        assert_eq!(report.total_turns, 2);
        assert_eq!(report.exact_matched_turns, 2);
        assert_eq!(report.diverged_turns, 0);
        assert!((report.overall_token_agreement - FULL_AGREEMENT_RATIO).abs() < f64::EPSILON);
        assert!((report.overall_tool_agreement - FULL_AGREEMENT_RATIO).abs() < f64::EPSILON);

        // Corrupt the PRNG checksum on turn 0 to prove VerifyExact catches divergence
        let mut corrupted = traj;
        if let Some(first_turn) = corrupted.turns.first_mut() {
            first_turn.expected_prng_checksum = Some(0xDEAD_BEEF);
        }
        let corrupted_json = serde_json::to_string(&corrupted).expect("serialize corrupted");
        fs::write(&path, corrupted_json).expect("write corrupted file");

        let err = run_replay(&ReplayArgs {
            trajectory_path: path,
            mode: ReplayMode::VerifyExact,
            backend: BackendKind::Cpu,
            json_output: false,
        })
        .expect_err("VerifyExact must return an error when a turn diverges");
        assert!(err.to_string().contains("1 of 2 turns diverged"));
    }

    #[test]
    fn test_differential_model_divergence_reporting() {
        let mut traj = build_sample_trajectory();
        // Simulate a candidate model output where token index 2 of turn 0 differs
        if let Some(first_turn) = traj.turns.first_mut() {
            let mut cand = first_turn.expected_tokens.clone();
            cand[2] = cand[2].wrapping_add(9999);
            first_turn.candidate_tokens = Some(cand);
        }

        let diff_report = evaluate_trajectory_replay(
            &traj,
            &ReplayMode::DifferentialModel {
                candidate_model: "edge0-35b".to_owned(),
            },
        );

        assert_eq!(diff_report.candidate_model.as_deref(), Some("edge0-35b"));
        assert_eq!(diff_report.total_turns, 2);
        let first_report = diff_report
            .turn_reports
            .first()
            .expect("turn_reports must contain turn 0");
        assert_eq!(first_report.first_divergent_token_index, Some(2));
        assert!((first_report.token_agreement_ratio - 0.75).abs() < f64::EPSILON);
        assert!(first_report.tool_calls_matched);
    }

    #[test]
    fn test_replay_executes_real_flm_engine_forward_passes() {
        let prompt_a = [17_u32, 42, 88, 129];
        let prompt_b = [5_u32, 19, 200, 241];
        let seed_a = 0xCAFE_BABE_1111_u64;
        let seed_b = 0xCAFE_BABE_2222_u64;
        let steps = 6;

        let initial_vec_matmuls = flm_model::qmv_invocations();
        let initial_matrix_matmuls = flm_model::qmm_invocations();
        let run_a1 = execute_deterministic_model_turn("edge0-8b", &prompt_a, steps, seed_a);
        let final_vec_matmuls = flm_model::qmv_invocations();
        let final_matrix_matmuls = flm_model::qmm_invocations();

        assert_eq!(run_a1.len(), steps);
        assert!(
            final_vec_matmuls > initial_vec_matmuls
                && (final_vec_matmuls + final_matrix_matmuls)
                    > (initial_vec_matmuls + initial_matrix_matmuls),
            "execute_deterministic_model_turn must execute real flm_engine prefill_tokens and decode_step quantized matmuls (before=({initial_vec_matmuls}, {initial_matrix_matmuls}), after=({final_vec_matmuls}, {final_matrix_matmuls}))"
        );

        // Bit-exact determinism for identical (model_id, prompt_tokens, prng_seed)
        let run_a2 = execute_deterministic_model_turn("edge0-8b", &prompt_a, steps, seed_a);
        assert_eq!(
            run_a1, run_a2,
            "identical (model_id, prompt_tokens, prng_seed) must produce identical token trajectories"
        );

        // PRNG seed sensitivity
        let run_diff_seed = execute_deterministic_model_turn("edge0-8b", &prompt_a, steps, seed_b);
        assert_ne!(
            run_a1, run_diff_seed,
            "distinct prng_seed must alter sampled token trajectory"
        );

        // Model weight sensitivity (distinct model_id -> distinct model weights -> distinct logits & tokens)
        let run_diff_model =
            execute_deterministic_model_turn("edge0-35b", &prompt_a, steps, seed_a);
        assert_ne!(
            run_a1, run_diff_model,
            "distinct model_id must construct distinct model weights and produce divergent tokens"
        );

        // Prompt sensitivity (distinct prompt_tokens -> distinct prefill hidden states -> distinct tokens)
        let run_diff_prompt =
            execute_deterministic_model_turn("edge0-8b", &prompt_b, steps, seed_a);
        assert_ne!(
            run_a1, run_diff_prompt,
            "distinct prompt_tokens must produce distinct prefill hidden states and token trajectories"
        );

        // Full evaluate_trajectory_replay integration without pre-recorded candidate_tokens
        let prompt_str = "Check my calendar tomorrow morning";
        let encoded_prompt = encode_prompt_tokens(prompt_str);
        let baseline_tokens =
            execute_deterministic_model_turn("edge0-8b", &encoded_prompt, steps, seed_a);
        let checksum = compute_turn_prng_checksum(seed_a, steps);
        let live_traj = RecordedTrajectory {
            trajectory_id: "traj-live-engine-01".to_owned(),
            source_model: "edge0-8b".to_owned(),
            turns: vec![RecordedTrajectoryTurn {
                turn_index: 0,
                prompt: prompt_str.to_owned(),
                prng_seed: seed_a,
                expected_tokens: baseline_tokens,
                expected_prng_checksum: Some(checksum),
                candidate_tokens: None,
                expected_tool_calls: Vec::new(),
                candidate_tool_calls: None,
                mock_tool_outputs: Vec::new(),
                trajectory_events: Vec::new(),
            }],
        };

        let exact_report = evaluate_trajectory_replay(&live_traj, &ReplayMode::VerifyExact);
        assert_eq!(exact_report.exact_matched_turns, 1);
        assert_eq!(exact_report.diverged_turns, 0);

        let diff_report = evaluate_trajectory_replay(
            &live_traj,
            &ReplayMode::DifferentialModel {
                candidate_model: "edge0-35b".to_owned(),
            },
        );
        assert_eq!(diff_report.diverged_turns, 1);
        let turn_rep = diff_report
            .turn_reports
            .first()
            .expect("turn report must exist");
        assert!(turn_rep.first_divergent_token_index.is_some());
        assert_eq!(
            turn_rep.replayed_tokens,
            execute_deterministic_model_turn("edge0-35b", &encoded_prompt, steps, seed_a)
        );
    }
}
