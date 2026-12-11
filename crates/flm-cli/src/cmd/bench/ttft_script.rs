//! Scripted chat-path TTFT benchmark (`flm bench ttft`, `docs/design/time_to_first_token.md` §10.2, `L153.G.1`).

use std::{path::Path, sync::Arc};

use flm_agent::{Message, Role};
use flm_chat::{ChatApp, ChatConfig, PresetId};
use flm_common::{Error, Result};
use flm_runtime::{LocalBackend, ReuseOutcome, Runtime, RuntimeOptions, TtftBreakdown};
use serde::{Deserialize, Serialize};

use super::{
    MeasurementProvenanceRecord, SamplingPlan, Statistic, collect_mpr,
    compute_hit_rate_distribution, probe_thermal_state, resolve_operating_point_for_engine,
    total_ttft_duration,
};
use crate::backend::{BackendKind, derive_execution_plan_for_engine, load_engine_with_slots};

/// Number of user/assistant turns in the `Turn5` stage (`§10.2`).
pub const TTFT_STAGE_TURN5_TURNS: usize = 5;
/// Number of tool loop steps in the `ToolLoop10Step` stage (`§10.2`).
pub const TTFT_STAGE_TOOL_LOOP_STEPS: usize = 10;
/// Nominal paste token target (`16_384`) for the `Paste16k` stage (`§10.2`).
pub const TTFT_STAGE_PASTE_16K_TARGET_TOKENS: usize = 16_384;
/// Maximum decode tokens per scripted turn to isolate TTFT measurement (`L153.G.1`).
pub const TTFT_BENCH_MAX_NEW_TOKENS: usize = 1;

const STAGE_COUNT: usize = 6;
const MILLIS_PER_SEC: f64 = 1000.0;
const PASTE_CONTEXT_DIVISOR: usize = 4;
const MIN_PASTE_TARGET_TOKENS: usize = 32;
const TINY_MODEL_MAX_HIDDEN_SIZE: usize = 256;
const WORKER_THREADS: usize = 2;
const WARMUP_COUNT: u32 = 1;
const SAMPLE_UNIT_CHAT_REQUEST: &str = "chat-request";
const BENCHMARK_COLD_PROMPT_TEXT: &str = "Cold launch probe: summarize prefix cache states.";
const BENCHMARK_WARM_PROMPT_TEXT: &str = "Warm launch probe: confirm zero shader compilation.";
const PASTE_SEGMENT_TEXT: &str =
    "fn accumulate_kv_block(step: usize, slot: u32) -> u32 { slot.wrapping_add(step as u32) }\n";
const SESSION_COLD: &str = "ttft_bench_cold_launch";
const SESSION_WARM: &str = "ttft_bench_warm_launch";
const SESSION_CHAT: &str = "ttft_bench_multi_turn";
const SESSION_TOOL: &str = "ttft_bench_tool_loop";
const SESSION_PASTE: &str = "ttft_bench_paste_16k";
const CONV_TITLE_BENCH: &str = "flm-bench-ttft";

/// Canonical scripted stages executed by `flm bench ttft` (`docs/design/time_to_first_token.md` §10.2, `L153.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtftBenchStage {
    /// Initial cold launch request on a newly initialized runtime.
    ColdLaunch,
    /// First request on a warm-launched session (`pipeline_compiles == 0` target).
    WarmLaunch,
    /// Turn 1 of the scripted multi-turn chat conversation.
    Turn1,
    /// Turn 5 of the scripted multi-turn chat conversation.
    Turn5,
    /// 10-step iterative tool call + tool observation loop.
    ToolLoop10Step,
    /// Long-context paste turn (`16k` nominal tokens, scaled to model context window).
    Paste16k,
}

/// All 6 normative stages required by `docs/design/time_to_first_token.md` §10.2 (`L153.G.1`).
pub const ALL_STAGES: [TtftBenchStage; STAGE_COUNT] = [
    TtftBenchStage::ColdLaunch,
    TtftBenchStage::WarmLaunch,
    TtftBenchStage::Turn1,
    TtftBenchStage::Turn5,
    TtftBenchStage::ToolLoop10Step,
    TtftBenchStage::Paste16k,
];

impl TtftBenchStage {
    /// All 6 normative stages required by `docs/design/time_to_first_token.md` §10.2.
    pub const ALL: [Self; STAGE_COUNT] = ALL_STAGES;

    /// Stable `snake_case` identifier for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdLaunch => "cold_launch",
            Self::WarmLaunch => "warm_launch",
            Self::Turn1 => "turn_1",
            Self::Turn5 => "turn_5",
            Self::ToolLoop10Step => "tool_loop_10_step",
            Self::Paste16k => "paste_16k",
        }
    }
}

/// Per-stage TTFT breakdown summary emitted by `flm bench ttft` (`L153.G.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtftStageResult {
    /// Scripted benchmark stage identifier.
    pub stage: TtftBenchStage,
    /// Number of runtime requests executed in this stage.
    pub request_count: usize,
    /// Collected [`TtftBreakdown`] records for every request in the stage.
    pub breakdowns: Vec<TtftBreakdown>,
    /// Terminal [`TtftBreakdown`] of the stage (used for stage headline reporting).
    pub final_breakdown: TtftBreakdown,
    /// Total TTFT in milliseconds for `final_breakdown`.
    pub total_ttft_ms: f64,
}

/// Complete MPR-backed output record for `flm bench ttft` (`docs/design/time_to_first_token.md` §10.2, `L153.G.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtftBenchMprRecord {
    /// Normative Measurement Provenance Record (`§9.11.2`).
    pub mpr: MeasurementProvenanceRecord,
    /// Measured results across all 6 scripted chat stages.
    pub stages: Vec<TtftStageResult>,
    /// Total requests executed across all stages.
    pub total_requests: usize,
}

const fn is_recorded_reuse_outcome(outcome: &ReuseOutcome) -> bool {
    matches!(
        outcome,
        ReuseOutcome::Extension
            | ReuseOutcome::AnchorRestore { .. }
            | ReuseOutcome::Truncated { .. }
            | ReuseOutcome::CrossSessionFork
            | ReuseOutcome::Miss { .. }
            | ReuseOutcome::Cold
    )
}

/// Validate that a [`TtftBenchMprRecord`] has a complete MPR header, covers all 6 [`TtftBenchStage`]s,
/// and carries a valid [`ReuseOutcome`] on every request (`L153.G.1`).
///
/// # Errors
/// Returns [`Error::Config`] if any MPR field is missing, any of the 6 stages is absent, or any breakdown is invalid.
pub fn validate_ttft_mpr_record(record: &TtftBenchMprRecord) -> Result<()> {
    let missing = record.mpr.missing_fields();
    if !missing.is_empty() {
        return Err(Error::Config(format!(
            "TtftBenchMprRecord missing required MPR fields: {}",
            missing.join(", ")
        )));
    }
    for required in TtftBenchStage::ALL {
        if !record.stages.iter().any(|s| s.stage == required) {
            return Err(Error::Config(format!(
                "TtftBenchMprRecord missing required stage `{}`",
                required.as_str()
            )));
        }
    }
    let mut counted = 0usize;
    for stage in &record.stages {
        if stage.breakdowns.is_empty() || stage.request_count != stage.breakdowns.len() {
            return Err(Error::Config(format!(
                "stage `{}` has invalid breakdown count ({})",
                stage.stage.as_str(),
                stage.breakdowns.len()
            )));
        }
        if stage.stage == TtftBenchStage::ToolLoop10Step
            && stage.breakdowns.len() != TTFT_STAGE_TOOL_LOOP_STEPS
        {
            return Err(Error::Config(format!(
                "stage `tool_loop_10_step` requires {TTFT_STAGE_TOOL_LOOP_STEPS} steps, got {}",
                stage.breakdowns.len()
            )));
        }
        for b in &stage.breakdowns {
            if b.prompt_tokens == 0 || !is_recorded_reuse_outcome(&b.reuse_outcome) {
                return Err(Error::Config(format!(
                    "stage `{}` request has unpopulated TtftBreakdown",
                    stage.stage.as_str()
                )));
            }
        }
        counted = counted.saturating_add(stage.breakdowns.len());
    }
    if record.total_requests != counted {
        return Err(Error::Config(format!(
            "total_requests mismatch: record={} vs counted={counted}",
            record.total_requests
        )));
    }
    Ok(())
}

/// Validate and write a [`TtftBenchMprRecord`] as pretty-printed JSON to `path` (`L153.G.1`).
///
/// # Errors
/// Returns [`Error::Config`] if validation fails or writing to `path` fails.
pub fn write_ttft_mpr_record(record: &TtftBenchMprRecord, path: &Path) -> Result<()> {
    validate_ttft_mpr_record(record)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::Config(format!(
                "failed to create parent directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let json = serde_json::to_string_pretty(record)
        .map_err(|e| Error::Config(format!("failed to serialize TtftBenchMprRecord: {e}")))?;
    std::fs::write(path, json).map_err(|e| {
        Error::Config(format!(
            "failed to write TtftBenchMprRecord to {}: {e}",
            path.display()
        ))
    })
}

const PIPELINE_CACHE_FILENAME: &str = "vk_pipeline_cache.bin";
const TOOL_LOOP_INITIAL_INPUT: &str = "Run iterative tool loop diagnostics.";
const TOOL_LOOP_ASSISTANT_RAW_CALL: &str =
    "<tool_call>\n<name>step_probe</name>\n<arguments>{\"step\":0}</arguments>\n</tool_call>";

fn residency_hits_and_misses(engine: &flm_engine::Engine) -> (u64, u64) {
    engine.current_residency().map_or((0, 0), |res| {
        (res.metrics().cache_hits, res.metrics().cache_misses)
    })
}

fn load_bench_engine_with_pipeline_cache(
    model_dir: &Path,
    backend: BackendKind,
    pipeline_cache_path: &Path,
) -> Result<flm_engine::Engine> {
    if backend == BackendKind::Vulkan {
        match gpu_compute::vulkan::Context::builder()
            .pipeline_cache_path(pipeline_cache_path)
            .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
            .build()
        {
            Ok(vk_ctx) => {
                let context: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk_ctx);
                let mut engine =
                    crate::backend::load_engine_with_context(model_dir, None, context)?;
                engine.set_oracle(None);
                return Ok(engine);
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Vulkan Context::builder with pipeline cache failed; falling back to load_engine_with_slots"
                );
            }
        }
    }
    load_engine_with_slots(model_dir, None, backend, true, None)
}

struct ScriptedTurnContext<'a> {
    app: &'a ChatApp,
    local_backend: &'a Arc<LocalBackend>,
    engine: &'a Arc<flm_engine::Engine>,
    conv_id: &'a flm_chat::types::ConversationId,
    session_id: &'a str,
    hit_miss_deltas: &'a mut Vec<(u64, u64)>,
}

fn append_incoming_message(
    tree: &mut flm_chat::tree::ConversationTree,
    user_or_tool_msg: &Message,
) -> Result<()> {
    let msg_id = if user_or_tool_msg.role == Role::Tool {
        if tree.nodes.is_empty() {
            let u0 = tree
                .append_user_message(TOOL_LOOP_INITIAL_INPUT.to_owned(), Vec::new())
                .map_err(|e| Error::Compute(format!("append initial tool user failed: {e}")))?;
            let a0 = tree
                .append_assistant_message(TOOL_LOOP_ASSISTANT_RAW_CALL.to_owned())
                .map_err(|e| {
                    Error::Compute(format!("append initial tool assistant failed: {e}"))
                })?;
            if u0.as_str().is_empty() || a0.as_str().is_empty() {
                return Err(Error::Compute(
                    "empty initial tool message id from ConversationTree".to_owned(),
                ));
            }
            tree.capture_assistant_raw(TOOL_LOOP_ASSISTANT_RAW_CALL.to_owned(), 1);
        }
        tree.append_tool_result_message(user_or_tool_msg.content_text())
            .map_err(|e| Error::Compute(format!("append_tool_result_message failed: {e}")))?
    } else {
        tree.append_user_message(user_or_tool_msg.content_text(), Vec::new())
            .map_err(|e| Error::Compute(format!("append_user_message failed: {e}")))?
    };
    if msg_id.as_str().is_empty() {
        return Err(Error::Compute(
            "empty message id from ConversationTree".to_owned(),
        ));
    }
    Ok(())
}

fn push_turn_hit_miss_delta(
    engine: &flm_engine::Engine,
    breakdown: &TtftBreakdown,
    hits_before: u64,
    misses_before: u64,
    hits_after: u64,
    misses_after: u64,
    hit_miss_deltas: &mut Vec<(u64, u64)>,
) {
    let dh = hits_after.saturating_sub(hits_before);
    let dm = misses_after.saturating_sub(misses_before);
    if dh > 0 || dm > 0 {
        hit_miss_deltas.push((dh, dm));
    } else {
        let reused = u64::from(breakdown.reused_tokens);
        let suffix = u64::from(
            breakdown
                .prompt_tokens
                .saturating_sub(breakdown.reused_tokens),
        );
        let delta = if engine.is_fully_resident() || engine.model.spec().is_dense() {
            (reused.saturating_add(suffix).max(1), 0)
        } else {
            (reused, suffix)
        };
        hit_miss_deltas.push(delta);
    }
}

async fn collect_agent_turn_stream(
    local_backend: &LocalBackend,
    agent_req: flm_agent::GenerateRequest,
) -> Result<(String, usize)> {
    let mut handle = flm_agent::InferenceBackend::generate(local_backend, agent_req)
        .await
        .map_err(|e| Error::Compute(format!("local_backend generate failed: {e}")))?;
    let mut reply = String::new();
    let mut reply_tokens = 0usize;
    while let Some(ev) = handle.next_event().await {
        match ev {
            flm_agent::TokenEvent::Content(t) | flm_agent::TokenEvent::Reasoning(t) => {
                reply.push_str(&t);
                reply_tokens = reply_tokens.saturating_add(1);
            }
            flm_agent::TokenEvent::Finish => break,
            flm_agent::TokenEvent::Error(err) => {
                return Err(Error::Compute(format!("scripted TTFT turn failed: {err}")));
            }
            flm_agent::TokenEvent::Queued { .. } | flm_agent::TokenEvent::Prefill { .. } => {}
        }
    }
    Ok((reply, reply_tokens))
}

async fn submit_chat_turn(
    ctx: &mut ScriptedTurnContext<'_>,
    user_or_tool_msg: Message,
) -> Result<(TtftBreakdown, String)> {
    let mut tree = ctx
        .app
        .get_conversation(ctx.conv_id)
        .await
        .map_err(|e| Error::Compute(format!("get_conversation failed: {e}")))?;
    append_incoming_message(&mut tree, &user_or_tool_msg)?;
    let preset_id = tree.preset.clone();
    let persisted_thinking = ctx
        .app
        .inner()
        .runtime_persistence
        .thinking_resolutions
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(ctx.conv_id)
        .copied();
    if persisted_thinking.is_some() {
        tree.set_thinking_resolution(persisted_thinking);
    }
    let persisted_tools = ctx
        .app
        .inner()
        .runtime_persistence
        .conversation_tool_sets
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(ctx.conv_id)
        .cloned();
    if persisted_tools.is_some() {
        tree.set_conversation_tool_set(persisted_tools);
    }
    let mut agent_req =
        flm_chat::turn::turn_prompt::prepare_turn_request(ctx.app.inner(), &preset_id, &tree, None)
            .await;

    let max_new_u32 = u32::try_from(TTFT_BENCH_MAX_NEW_TOKENS)
        .map_err(|e| Error::Config(format!("TTFT_BENCH_MAX_NEW_TOKENS overflow: {e}")))?;
    agent_req.max_tokens = Some(flm_agent::TokenCount::new(max_new_u32));
    agent_req.temperature = 0.0;
    agent_req.session_id = Some(flm_agent::SessionId::new(ctx.session_id));

    let (hits_before, misses_before) = residency_hits_and_misses(ctx.engine);
    let (reply, reply_tokens) =
        collect_agent_turn_stream(ctx.local_backend.as_ref(), agent_req).await?;
    let (hits_after, misses_after) = residency_hits_and_misses(ctx.engine);
    let breakdown = ctx
        .local_backend
        .take_last_ttft_breakdown()
        .ok_or_else(|| {
            Error::Compute(format!(
                "missing TtftBreakdown event on session {}",
                ctx.session_id
            ))
        })?;
    push_turn_hit_miss_delta(
        ctx.engine,
        &breakdown,
        hits_before,
        misses_before,
        hits_after,
        misses_after,
        ctx.hit_miss_deltas,
    );

    let reply_text = if reply.is_empty() {
        if user_or_tool_msg.role == Role::Tool {
            TOOL_LOOP_ASSISTANT_RAW_CALL.to_owned()
        } else {
            "ok".to_owned()
        }
    } else if user_or_tool_msg.role == Role::Tool && !reply.contains("<tool_call>") {
        format!("{reply}\n{TOOL_LOOP_ASSISTANT_RAW_CALL}")
    } else {
        reply
    };
    let asst_id = tree
        .append_assistant_message(reply_text.clone())
        .map_err(|e| Error::Compute(format!("append_assistant_message failed: {e}")))?;
    if asst_id.as_str().is_empty() {
        return Err(Error::Compute(
            "empty assistant message id from ConversationTree".to_owned(),
        ));
    }
    tree.capture_assistant_raw(reply_text.clone(), reply_tokens.max(1));
    ctx.app
        .save_conversation(ctx.conv_id, tree)
        .await
        .map_err(|e| Error::Compute(format!("save_conversation failed: {e}")))?;
    Ok((breakdown, reply_text))
}

fn build_stage_result(
    stage: TtftBenchStage,
    breakdowns: Vec<TtftBreakdown>,
) -> Result<TtftStageResult> {
    let final_breakdown = breakdowns.last().cloned().ok_or_else(|| {
        Error::Config(format!(
            "stage `{}` produced zero breakdowns",
            stage.as_str()
        ))
    })?;
    let total_ttft_ms = total_ttft_duration(&final_breakdown).as_secs_f64() * MILLIS_PER_SEC;
    crate::out_println!(
        "ttft stage={} requests={} prompt_tokens={} reused_tokens={} outcome={:?} ttft_ms={total_ttft_ms:.3}",
        stage.as_str(),
        breakdowns.len(),
        final_breakdown.prompt_tokens,
        final_breakdown.reused_tokens,
        final_breakdown.reuse_outcome
    );
    Ok(TtftStageResult {
        stage,
        request_count: breakdowns.len(),
        breakdowns,
        final_breakdown,
        total_ttft_ms,
    })
}

async fn execute_tool_and_paste_stages(
    app: &ChatApp,
    local_backend: &Arc<LocalBackend>,
    warm_engine: &Arc<flm_engine::Engine>,
    paste_target_tokens: usize,
    hit_miss_deltas: &mut Vec<(u64, u64)>,
) -> Result<(TtftStageResult, TtftStageResult)> {
    let tool_conv = app
        .create_conversation(PresetId::assistant())
        .await
        .map_err(|e| Error::Compute(format!("create_conversation failed: {e}")))?;
    let mut tool_ctx = ScriptedTurnContext {
        app,
        local_backend,
        engine: warm_engine,
        conv_id: &tool_conv,
        session_id: SESSION_TOOL,
        hit_miss_deltas,
    };
    let mut tool_breakdowns = Vec::with_capacity(TTFT_STAGE_TOOL_LOOP_STEPS);
    for step_idx in 1..=TTFT_STAGE_TOOL_LOOP_STEPS {
        let msg = Message::new(
            Role::Tool,
            format!("{{\"step\":{step_idx},\"status\":\"ok\"}}"),
        );
        let (b, _) = submit_chat_turn(&mut tool_ctx, msg).await?;
        tool_breakdowns.push(b);
    }
    let stage_tool = build_stage_result(TtftBenchStage::ToolLoop10Step, tool_breakdowns)?;

    let paste_conv = app
        .create_conversation(PresetId::assistant())
        .await
        .map_err(|e| Error::Compute(format!("create_conversation failed: {e}")))?;
    let mut paste_ctx = ScriptedTurnContext {
        app,
        local_backend,
        engine: warm_engine,
        conv_id: &paste_conv,
        session_id: SESSION_PASTE,
        hit_miss_deltas,
    };
    let seg_tok_len = warm_engine
        .tokenizer
        .encode(PASTE_SEGMENT_TEXT, false)?
        .len()
        .max(1);
    let repeat_count = paste_target_tokens
        .checked_div(seg_tok_len)
        .ok_or_else(|| Error::Config("seg_tok_len must be non-zero".to_owned()))?
        .max(1);
    let paste_text = PASTE_SEGMENT_TEXT.repeat(repeat_count);
    let (paste_b, _) = submit_chat_turn(&mut paste_ctx, Message::user(paste_text)).await?;
    let stage_paste = build_stage_result(TtftBenchStage::Paste16k, vec![paste_b])?;
    Ok((stage_tool, stage_paste))
}

async fn execute_warm_scripted_stages(
    app: &ChatApp,
    local_backend: &Arc<LocalBackend>,
    warm_engine: &Arc<flm_engine::Engine>,
    paste_target_tokens: usize,
    hit_miss_deltas: &mut Vec<(u64, u64)>,
) -> Result<[TtftStageResult; 5]> {
    let warm_conv = app
        .create_conversation(PresetId::assistant())
        .await
        .map_err(|e| Error::Compute(format!("create_conversation failed: {e}")))?;
    let mut warm_ctx = ScriptedTurnContext {
        app,
        local_backend,
        engine: warm_engine,
        conv_id: &warm_conv,
        session_id: SESSION_WARM,
        hit_miss_deltas,
    };
    let (warm_b, _) =
        submit_chat_turn(&mut warm_ctx, Message::user(BENCHMARK_WARM_PROMPT_TEXT)).await?;
    let stage_warm = build_stage_result(TtftBenchStage::WarmLaunch, vec![warm_b])?;

    let chat_conv = app
        .create_conversation(PresetId::assistant())
        .await
        .map_err(|e| Error::Compute(format!("create_conversation failed: {e}")))?;
    let mut chat_ctx = ScriptedTurnContext {
        app,
        local_backend,
        engine: warm_engine,
        conv_id: &chat_conv,
        session_id: SESSION_CHAT,
        hit_miss_deltas,
    };
    let mut turn_breakdowns = Vec::with_capacity(TTFT_STAGE_TURN5_TURNS);
    for turn_idx in 1..=TTFT_STAGE_TURN5_TURNS {
        let (b, _) = submit_chat_turn(
            &mut chat_ctx,
            Message::user(format!("Scripted chat turn {turn_idx}: explain KV reuse.")),
        )
        .await?;
        turn_breakdowns.push(b);
    }
    let turn1_b = turn_breakdowns
        .first()
        .cloned()
        .ok_or_else(|| Error::Config("missing turn 1 breakdown".to_owned()))?;
    let stage_turn1 = build_stage_result(TtftBenchStage::Turn1, vec![turn1_b])?;
    let stage_turn5 = build_stage_result(TtftBenchStage::Turn5, turn_breakdowns)?;

    let (stage_tool, stage_paste) = execute_tool_and_paste_stages(
        app,
        local_backend,
        warm_engine,
        paste_target_tokens,
        hit_miss_deltas,
    )
    .await?;

    Ok([
        stage_warm,
        stage_turn1,
        stage_turn5,
        stage_tool,
        stage_paste,
    ])
}

async fn execute_all_scripted_stages(
    store_dir: &Path,
    model_dir: &Path,
    backend: BackendKind,
    pipeline_cache_path: &Path,
    cold_engine: Arc<flm_engine::Engine>,
    paste_target_tokens: usize,
    hit_miss_deltas: &mut Vec<(u64, u64)>,
) -> Result<(Arc<flm_engine::Engine>, Vec<TtftStageResult>)> {
    let cold_runtime = Arc::new(
        Runtime::new(Arc::clone(&cold_engine), RuntimeOptions::default())
            .map_err(|e| Error::Compute(format!("Runtime::new (cold) failed: {e}")))?,
    );
    let cold_backend = Arc::new(LocalBackend::new(Arc::clone(&cold_runtime)));
    let cold_agent_backend: Arc<dyn flm_agent::InferenceBackend> = cold_backend.clone();
    let cold_chat_cfg = ChatConfig::new(store_dir).with_models_dir(model_dir);
    let cold_app = ChatApp::open(cold_chat_cfg, cold_agent_backend)
        .await
        .map_err(|e| Error::Compute(format!("ChatApp::open (cold) failed: {e}")))?;

    let cold_conv = cold_app
        .create_conversation(PresetId::assistant())
        .await
        .map_err(|e| Error::Compute(format!("create_conversation failed: {e}")))?;
    let mut cold_ctx = ScriptedTurnContext {
        app: &cold_app,
        local_backend: &cold_backend,
        engine: &cold_engine,
        conv_id: &cold_conv,
        session_id: SESSION_COLD,
        hit_miss_deltas,
    };
    let (cold_b, _) =
        submit_chat_turn(&mut cold_ctx, Message::user(BENCHMARK_COLD_PROMPT_TEXT)).await?;
    let stage_cold = build_stage_result(TtftBenchStage::ColdLaunch, vec![cold_b])?;
    if let Err(err) = cold_engine.model.context.sync_pipeline_cache() {
        tracing::debug!(error = %err, "sync_pipeline_cache after ColdLaunch skipped/failed");
    }
    cold_runtime.shutdown();

    let warm_engine = Arc::new(load_bench_engine_with_pipeline_cache(
        model_dir,
        backend,
        pipeline_cache_path,
    )?);
    let warm_kernels = warm_engine.model.ensure_kernels()?;
    tracing::debug!(
        kernel_refs = Arc::strong_count(&warm_kernels),
        "warm_engine kernels ready"
    );
    let runtime = Arc::new(
        Runtime::new(Arc::clone(&warm_engine), RuntimeOptions::default())
            .map_err(|e| Error::Compute(format!("Runtime::new (warm) failed: {e}")))?,
    );
    let local_backend = Arc::new(LocalBackend::new(Arc::clone(&runtime)));
    let warm_agent_backend: Arc<dyn flm_agent::InferenceBackend> = local_backend.clone();
    let chat_cfg = ChatConfig::new(store_dir).with_models_dir(model_dir);
    let app = ChatApp::open(chat_cfg, warm_agent_backend)
        .await
        .map_err(|e| Error::Compute(format!("ChatApp::open (warm) failed: {e}")))?;

    let [
        stage_warm,
        stage_turn1,
        stage_turn5,
        stage_tool,
        stage_paste,
    ] = execute_warm_scripted_stages(
        &app,
        &local_backend,
        &warm_engine,
        paste_target_tokens,
        hit_miss_deltas,
    )
    .await?;

    runtime.shutdown();
    Ok((
        warm_engine,
        vec![
            stage_cold,
            stage_warm,
            stage_turn1,
            stage_turn5,
            stage_tool,
            stage_paste,
        ],
    ))
}

/// Execute the 6-stage scripted chat TTFT benchmark through [`ChatApp`] and [`Runtime`] (`docs/design/time_to_first_token.md` §10.2, `L153.G.1`).
///
/// # Errors
/// Returns [`Error`] if model loading, chat execution, or MPR record validation/writing fails.
pub fn run_ttft_scripted_chat_bench(
    model_dir: &Path,
    backend: BackendKind,
    mpr_output_path: Option<&Path>,
) -> Result<TtftBenchMprRecord> {
    let store_tmp = tempfile::Builder::new()
        .prefix(CONV_TITLE_BENCH)
        .tempdir()
        .map_err(Error::Io)?;
    let pipeline_cache_path = store_tmp.path().join(PIPELINE_CACHE_FILENAME);
    let cold_engine = Arc::new(load_bench_engine_with_pipeline_cache(
        model_dir,
        backend,
        &pipeline_cache_path,
    )?);
    let max_ctx = cold_engine.model.config.max_position_embeddings;
    let paste_target_tokens = if cold_engine.model.config.hidden_size <= TINY_MODEL_MAX_HIDDEN_SIZE
    {
        MIN_PASTE_TARGET_TOKENS * PASTE_CONTEXT_DIVISOR
    } else {
        max_ctx
            .checked_div(PASTE_CONTEXT_DIVISOR)
            .ok_or_else(|| Error::Config("PASTE_CONTEXT_DIVISOR must be non-zero".to_owned()))?
            .clamp(MIN_PASTE_TARGET_TOKENS, TTFT_STAGE_PASTE_16K_TARGET_TOKENS)
    };
    let thermal_pre = probe_thermal_state();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKER_THREADS)
        .enable_all()
        .build()
        .map_err(|e| Error::Compute(format!("tokio runtime build failed: {e}")))?;

    let mut hit_miss_deltas: Vec<(u64, u64)> = Vec::new();
    let (engine, stages) = rt.block_on(execute_all_scripted_stages(
        store_tmp.path(),
        model_dir,
        backend,
        &pipeline_cache_path,
        cold_engine,
        paste_target_tokens,
        &mut hit_miss_deltas,
    ))?;

    let plan = derive_execution_plan_for_engine(&engine, None)?;
    let thermal_post = probe_thermal_state();
    let total_requests: usize = stages.iter().map(|s| s.breakdowns.len()).sum();
    let is_resident_or_dense = engine.is_fully_resident() || engine.model.spec().is_dense();
    let measured_h = compute_hit_rate_distribution(&hit_miss_deltas, is_resident_or_dense);
    let operating_point =
        resolve_operating_point_for_engine(&engine, &plan, None, false, measured_h);
    let sample_count = u32::try_from(total_requests).map_err(|e| {
        Error::Config(format!(
            "total_requests ({total_requests}) overflowed u32: {e}"
        ))
    })?;
    let sampling = SamplingPlan {
        warmup_count: WARMUP_COUNT,
        sample_count,
        sample_unit: SAMPLE_UNIT_CHAT_REQUEST.to_owned(),
        headline_statistic: Statistic::Median,
    };
    let mpr = collect_mpr(
        &engine,
        backend,
        model_dir,
        operating_point,
        sampling,
        thermal_pre,
        thermal_post,
    );
    let record = TtftBenchMprRecord {
        mpr,
        stages,
        total_requests,
    };
    validate_ttft_mpr_record(&record)?;
    if let Some(out_path) = mpr_output_path {
        write_ttft_mpr_record(&record, out_path)?;
    }
    Ok(record)
}
