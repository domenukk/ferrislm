#![forbid(unsafe_code)]
//! Pre-Agent Triage Executor, Bounded Repair Retry Loop, and Unified Model Tier Turn Router (`tier_router`).

use std::sync::Arc;

use flm_agent::{
    GenerateRequest, InferenceBackend, Message, Role, SessionId, TokenCount, TokenEvent,
    prompts::{render_tier_router_triage_system_prompt, render_tier_router_triage_user_prompt},
};
use flm_config::{
    ModelTiersConfig,
    tiers::{
        ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
        TurnRoutingDirective, build_triage_retry_repair_prompt, parse_triage_decision_json,
    },
};
use flm_runtime::{
    FinalTurnExecutionPlan, InitialAdmissionPlan, SchedulerRuntimeSnapshot, SmartTierScheduler,
};

use crate::{
    app::{ChatApp, ChatAppInner},
    error::ChatError,
};

mod catalogue;
mod snapshot;
pub mod triage_cache;

pub use snapshot::auto_populate_local_tier_slots;
pub use triage_cache::{
    MAX_CACHED_TRIAGE_KEYS, MAX_TRIAGE_CALIBRATION_EXAMPLES, PreparedTriageSession,
    TRIAGE_ZONE0_CONVERSATION_ID, TriagePrefixCache, TriagePrefixCacheKey,
    format_triage_calibration_examples, global_triage_prefix_cache, is_local_triage_backend,
    supports_local_triage_zone0_warmup, triage_zone0_hash16, triage_zone0_session_id,
};

fn snapshot_config_or_default(app: &ChatAppInner) -> flm_config::FlmConfig {
    let def = flm_config::FlmConfig::default();
    match app.config_service.snapshot() {
        Ok(s) => {
            let mut cfg = s.config;
            let caller_tiers = &app.config.agent_config.model_tiers;
            let def_tiers = &def.model_tiers;
            if cfg.model_tiers == *def_tiers && caller_tiers != def_tiers {
                cfg.model_tiers = caller_tiers.clone();
            } else {
                if cfg.model_tiers.coalesce_in_flight_prefill
                    == def_tiers.coalesce_in_flight_prefill
                    && caller_tiers.coalesce_in_flight_prefill
                        != def_tiers.coalesce_in_flight_prefill
                {
                    cfg.model_tiers.coalesce_in_flight_prefill =
                        caller_tiers.coalesce_in_flight_prefill;
                }
                if cfg.model_tiers.dynamic_free_prefill_upgrade
                    == def_tiers.dynamic_free_prefill_upgrade
                    && caller_tiers.dynamic_free_prefill_upgrade
                        != def_tiers.dynamic_free_prefill_upgrade
                {
                    cfg.model_tiers.dynamic_free_prefill_upgrade =
                        caller_tiers.dynamic_free_prefill_upgrade;
                }
                if cfg.model_tiers.reuse_resident_model == def_tiers.reuse_resident_model
                    && caller_tiers.reuse_resident_model != def_tiers.reuse_resident_model
                {
                    cfg.model_tiers.reuse_resident_model = caller_tiers.reuse_resident_model;
                }
            }
            cfg
        }
        Err(err) => {
            tracing::debug!(error = %err, "config_service.snapshot failed; falling back to app.config.agent_config");
            app.config.agent_config.clone()
        }
    }
}

/// Maximum tokens generated during a single pre-agent structured triage step.
pub const MAX_TRIAGE_OUTPUT_TOKENS: u32 = 384;

/// Repetition penalty for triage generation. Structured JSON repeats `"`, `:` and `,` by design;
/// the default `1.1` penalty pushes small models off the schema (model ids written as
/// `target_tier`, `continue_with_tools` chosen for trivial questions).
pub(super) const TRIAGE_REPETITION_PENALTY: f32 = 1.0;

/// Characters of the final unparseable triage output kept in the fallback log line.
const TRIAGE_LOG_PREVIEW_CHARS: usize = 240;

/// Re-parses `raw_output` after replacing quoted model ids from `higher_tiers` with their tier
/// slot names. Small models often copy the `model` column (`"edge0-8b"`) into `target_tier`.
fn parse_with_model_ids_as_tiers(
    raw_output: &str,
    higher_tiers: &[(ModelTierSlot, String)],
    permitted_slots: &[ModelTierSlot],
) -> Option<TriageDecision> {
    let mut patched = raw_output.to_owned();
    let mut changed = false;
    for (slot, model_id) in higher_tiers {
        let quoted = format!("\"{model_id}\"");
        if patched.contains(&quoted) {
            patched = patched.replace(&quoted, &format!("\"{}\"", slot.as_str()));
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    match parse_triage_decision_json(&patched, permitted_slots) {
        Ok(decision) => Some(decision),
        Err(err) => {
            tracing::trace!(error = %err, "model-id-as-tier triage candidate did not validate");
            None
        }
    }
}

const LOCAL_STATE_ACTIVE_FREE_PREFILL: &str = "active on GPU (free prefill, 0ms swap, $0; ";
const LOCAL_STATE_ACTIVE: &str = "active on GPU (0ms swap, $0; ";
const LOCAL_STATE_COLD_SWAP: &str = "local on-device (~300-700ms weight swap, $0; ";
const UNKNOWN_CONTEXT_LABEL: &str = "unknown";
const BINARY_KIB_TOKENS: usize = 1024;
const DECIMAL_K_TOKENS: usize = 1000;

fn format_local_probed_context(model_id: &str) -> String {
    let Some(ctx) = crate::catalogue::ModelCard::lookup_probed_max_context(model_id) else {
        return UNKNOWN_CONTEXT_LABEL.to_owned();
    };
    if ctx >= BINARY_KIB_TOKENS && ctx.is_multiple_of(BINARY_KIB_TOKENS) {
        format!("{}k", ctx.div_euclid(BINARY_KIB_TOKENS))
    } else if ctx >= DECIMAL_K_TOKENS {
        format!("{}k", ctx.div_euclid(DECIMAL_K_TOKENS))
    } else {
        ctx.to_string()
    }
}

/// Formats the Markdown table of available higher tiers (`tier | model_id | locality | cost/tradeoff | ctx`).
#[must_use]
pub fn format_available_higher_tiers_table(
    higher_tiers: &[(ModelTierSlot, String)],
    tiers_cfg: &ModelTiersConfig,
    active_local_model_id: Option<&str>,
    has_free_prefill_space: bool,
) -> String {
    let mut out = String::from("| tier | model | state / cost | context |\n");
    for (slot, model_id) in higher_tiers {
        if let Some(os_entry) = tiers_cfg.find_os_system_model(model_id) {
            let ctx_k: u32 = os_entry.resolved_context_window().div_euclid(1000);
            let ctx_k_str = ctx_k.to_string();
            out.push_str("| ");
            out.push_str(slot.as_str());
            out.push_str(" | ");
            out.push_str(model_id);
            out.push_str(" | on-device OS NPU/ANE (0 MB app RAM, 0ms swap, $0) | ");
            out.push_str(&ctx_k_str);
            out.push_str("k |\n");
        } else if slot.is_local() {
            let is_active = active_local_model_id.is_some_and(|a| a.eq_ignore_ascii_case(model_id));
            let state_prefix = if is_active && has_free_prefill_space {
                LOCAL_STATE_ACTIVE_FREE_PREFILL
            } else if is_active {
                LOCAL_STATE_ACTIVE
            } else {
                LOCAL_STATE_COLD_SWAP
            };
            let ctx_str = format_local_probed_context(model_id);
            out.push_str("| ");
            out.push_str(slot.as_str());
            out.push_str(" | ");
            out.push_str(model_id);
            out.push_str(" | ");
            let desc = slot.descriptor();
            out.push_str(state_prefix);
            out.push_str(desc.best_for);
            if !desc.triage_guardrail.is_empty() {
                out.push_str("; ");
                out.push_str(desc.triage_guardrail);
            }
            out.push(')');
            out.push_str(" | ");
            out.push_str(&ctx_str);
            out.push_str(" |\n");
        } else {
            let (cost_str, ctx_str) =
                if let Some(remote_entry) = tiers_cfg.find_remote_model(model_id) {
                    let cost_desc = match (
                        remote_entry.cost_per_m_input_usd,
                        remote_entry.cost_per_m_output_usd,
                    ) {
                        (Some(in_cost), Some(out_cost)) => {
                            format!("cloud API (${in_cost:.2}/${out_cost:.2} per 1M tok)")
                        }
                        _ => "cloud API (cost n/a)".to_owned(),
                    };
                    let ctx_desc = match remote_entry.context_window {
                        Some(ctx) if ctx > 0 => format!("{}k", ctx.div_euclid(1000)),
                        _ => "n/a".to_owned(),
                    };
                    (cost_desc, ctx_desc)
                } else {
                    ("cloud API (cost n/a)".to_owned(), "unknown".to_owned())
                };
            out.push_str("| ");
            out.push_str(slot.as_str());
            out.push_str(" | ");
            out.push_str(model_id);
            out.push_str(" | ");
            out.push_str(&cost_str);
            out.push_str(" | ");
            out.push_str(&ctx_str);
            out.push_str(" |\n");
        }
    }
    out
}

/// Prompt and generated token counts plus wall-clock timings of pre-agent triage call(s).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TriageUsage {
    /// Prompt tokens, summed over attempts.
    pub prompt_tokens: u32,
    /// Prompt tokens restored from the prefix cache across attempts (`L194.A`).
    pub reused_tokens: u32,
    /// Generated tokens, summed over attempts.
    pub completion_tokens: u32,
    /// Microseconds from triage start to the first token of the answering attempt.
    pub ttft_us: u64,
    /// Microseconds elapsed decoding after the first token (`0` if single-chunk).
    pub decode_duration_us: u64,
    /// Total wall-clock microseconds across the triage call(s).
    pub total_duration_us: u64,
}

impl TriageUsage {
    const fn add(self, other: Self) -> Self {
        Self {
            prompt_tokens: self.prompt_tokens.saturating_add(other.prompt_tokens),
            reused_tokens: self.reused_tokens.saturating_add(other.reused_tokens),
            completion_tokens: self
                .completion_tokens
                .saturating_add(other.completion_tokens),
            ttft_us: self.total_duration_us.saturating_add(other.ttft_us),
            decode_duration_us: other.decode_duration_us,
            total_duration_us: self
                .total_duration_us
                .saturating_add(other.total_duration_us),
        }
    }
}

fn duration_to_micros_u64(dur: std::time::Duration) -> u64 {
    match u64::try_from(dur.as_micros()) {
        Ok(us) => us,
        Err(err) => {
            tracing::debug!(error = %err, "clamping triage duration_us to u64::MAX");
            u64::MAX
        }
    }
}

async fn collect_backend_text_response(
    backend: &Arc<dyn InferenceBackend>,
    messages: Vec<Message>,
    session_id: Option<SessionId>,
) -> Result<(String, TriageUsage), ChatError> {
    let req = GenerateRequest {
        messages,
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: Some(TRIAGE_REPETITION_PENALTY),
        top_k: None,
        min_p: None,
        max_tokens: Some(TokenCount::new(MAX_TRIAGE_OUTPUT_TOKENS)),
        session_id,
        priority: flm_config::RunPriority::Interactive,
        mode: flm_config::SessionExecutionMode::Standard,
        enable_thinking: Some(false),
        reasoning_budget: None,
        seed: None,
        partial_token_ids: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    let call_start = std::time::Instant::now();
    let mut first_token_at: Option<std::time::Instant> = None;
    let mut last_token_at: Option<std::time::Instant> = None;
    let mut handle = backend
        .generate(req)
        .await
        .map_err(|err| ChatError::Internal {
            details: format!("pre-agent triage generation failed: {err}"),
        })?;

    let mut text = String::new();
    let mut usage = TriageUsage::default();
    while let Some(evt) = handle.next_event().await {
        match evt {
            TokenEvent::Prefill {
                cached_tokens,
                total_tokens,
                ..
            } => {
                usage.prompt_tokens = usage.prompt_tokens.max(total_tokens);
                usage.reused_tokens = usage.reused_tokens.max(cached_tokens);
            }
            TokenEvent::Content(tok) => {
                let now = std::time::Instant::now();
                if first_token_at.is_none() {
                    first_token_at = Some(now);
                }
                last_token_at = Some(now);
                usage.completion_tokens = usage.completion_tokens.saturating_add(1);
                text.push_str(&tok);
                if tok.contains('}')
                    && !matches!(
                        parse_triage_decision_json(&text, &[]),
                        Err(flm_config::tiers::TriageParseError::MissingJsonObject
                            | flm_config::tiers::TriageParseError::InvalidJsonSchema(_))
                    )
                {
                    handle.abort();
                    break;
                }
            }
            TokenEvent::Reasoning(thought) => {
                let now = std::time::Instant::now();
                if first_token_at.is_none() {
                    first_token_at = Some(now);
                }
                last_token_at = Some(now);
                usage.completion_tokens = usage.completion_tokens.saturating_add(1);
                if !text.contains(flm_agent::TAG_THINK_START) {
                    text.push_str(flm_agent::TAG_THINK_START);
                }
                text.push_str(&thought);
            }
            TokenEvent::Error(err) => {
                return Err(ChatError::Internal {
                    details: format!("pre-agent triage stream error: {err}"),
                });
            }
            _ => {}
        }
    }
    let finished_at = std::time::Instant::now();
    let total_duration_us =
        duration_to_micros_u64(finished_at.saturating_duration_since(call_start));
    let (ttft_us, decode_duration_us) = match first_token_at {
        Some(first_at) => {
            let decode_end = last_token_at.unwrap_or(finished_at);
            (
                duration_to_micros_u64(first_at.saturating_duration_since(call_start)),
                duration_to_micros_u64(decode_end.saturating_duration_since(first_at)),
            )
        }
        None => (total_duration_us, 0),
    };
    usage.ttft_us = ttft_us;
    usage.decode_duration_us = decode_duration_us;
    usage.total_duration_us = total_duration_us;
    if text.contains(flm_agent::TAG_THINK_START) && !text.contains(flm_agent::TAG_THINK_END) {
        text.push_str(flm_agent::TAG_THINK_END);
    }
    Ok((text, usage))
}

/// Input parameters for [`execute_pre_agent_triage_with_retries`].
pub struct PreAgentTriageRequest<'a> {
    /// Inference backend running the tiny/small pre-agent triage model.
    pub pre_agent_backend: &'a Arc<dyn InferenceBackend>,
    /// Tier slot executing the triage prompt.
    pub current_tier: ModelTierSlot,
    /// Model identifier executing the triage prompt.
    pub current_model_id: &'a str,
    /// Higher-capacity tiers available for escalation.
    pub available_higher_tiers: &'a [(ModelTierSlot, String)],
    /// Configured model tier roster and cloud catalogue metadata.
    pub tiers_cfg: &'a ModelTiersConfig,
    /// Currently resident local model on the GPU/CPU backend, if any.
    pub active_local_model_id: Option<&'a str>,
    /// Whether the active local model has free prefill budget for zero-cost promotion.
    pub has_free_prefill_space: bool,
    /// User turn prompt to triage.
    pub user_request: &'a str,
    /// Maximum bounded repair retries if structured output fails JSON validation.
    pub max_retries: u8,
}

impl std::fmt::Debug for PreAgentTriageRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreAgentTriageRequest")
            .field("current_tier", &self.current_tier)
            .field("current_model_id", &self.current_model_id)
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

/// Builds the radix-page-aligned (`256 B`) static `Role::System` Zone 0 prompt and minimal
/// per-turn `Role::User` prompt for cached-Zone-0 pre-agent tier triage (`L194.A`).
#[must_use]
pub fn build_cached_triage_messages(
    current_tier: ModelTierSlot,
    current_model_id: &str,
    available_higher_tiers: &[(ModelTierSlot, String)],
    tiers_cfg: &ModelTiersConfig,
    active_local_model_id: Option<&str>,
    has_free_prefill_space: bool,
    user_request: &str,
) -> (String, String) {
    let table = format_available_higher_tiers_table(
        available_higher_tiers,
        tiers_cfg,
        active_local_model_id,
        has_free_prefill_space,
    );
    let candidate_slots: Vec<ModelTierSlot> = available_higher_tiers
        .iter()
        .map(|(slot, _)| *slot)
        .collect();
    let rubric = flm_config::tiers::format_tier_routing_rubric(&candidate_slots);
    let examples = format_triage_calibration_examples(available_higher_tiers);
    let raw_system = render_tier_router_triage_system_prompt(
        current_tier.as_str(),
        current_model_id,
        &table,
        &rubric,
        &examples,
    )
    .unwrap_or_else(|err| {
        tracing::warn!(
            error = %err,
            "failed to render tier_router_triage_system template; using structured fallback"
        );
        let safe_model_id = flm_agent::prompts::sanitize_prompt_interpolation(current_model_id);
        let safe_table = flm_agent::prompts::sanitize_prompt_interpolation(&table);
        format!(
            "Role: {} ({})\nAvailable higher tiers:\n{}\nOutput JSON action (direct_reply, continue_with_tools, or route_to_tier).",
            current_tier.as_str(),
            safe_model_id,
            safe_table
        )
    });
    let user_prompt = render_tier_router_triage_user_prompt(user_request).unwrap_or_else(|err| {
        tracing::warn!(
            error = %err,
            "failed to render tier_router_triage_user template; using structured fallback"
        );
        let safe_user_request = flm_agent::prompts::sanitize_prompt_interpolation(user_request);
        format!("<user_request>{safe_user_request}</user_request>\nOutput JSON only:")
    });
    (raw_system, user_prompt)
}

/// Executes the Pre-Agent Triage prompt on `req.pre_agent_backend` using the shared process
/// [`TriagePrefixCache`] with bounded structured-output repair retries (`req.max_retries`).
pub async fn execute_pre_agent_triage_with_retries(
    req: &PreAgentTriageRequest<'_>,
) -> (TriageDecision, u8, TriageUsage) {
    execute_pre_agent_triage_with_cache(req, global_triage_prefix_cache()).await
}

/// Executes pre-agent triage on `req.pre_agent_backend` using an explicit [`TriagePrefixCache`] (`L194.A`).
///
/// Warms the static `Role::System` Zone 0 ONCE via `max_tokens = 0`, forks into a unique
/// `tcall_<seq>` session per turn, and reuses that `call_sid` across bounded repair retries.
pub async fn execute_pre_agent_triage_with_cache(
    req: &PreAgentTriageRequest<'_>,
    cache: &TriagePrefixCache,
) -> (TriageDecision, u8, TriageUsage) {
    let permitted_slots: Vec<ModelTierSlot> = req
        .available_higher_tiers
        .iter()
        .map(|(slot, _)| *slot)
        .collect();
    let (aligned_system, user_prompt) = build_cached_triage_messages(
        req.current_tier,
        req.current_model_id,
        req.available_higher_tiers,
        req.tiers_cfg,
        req.active_local_model_id,
        req.has_free_prefill_space,
        req.user_request,
    );

    let prepared = cache
        .prepare_call_session(req.pre_agent_backend, req.current_model_id, &aligned_system)
        .await;

    let mut messages = vec![
        Message::new(Role::System, aligned_system),
        Message::new(Role::User, user_prompt),
    ];
    let total_allowed_attempts = req.max_retries.saturating_add(1).max(1);
    let mut last_raw_output = String::new();
    let mut usage = TriageUsage::default();

    for attempt in 1..=total_allowed_attempts {
        match collect_backend_text_response(
            req.pre_agent_backend,
            messages.clone(),
            Some(prepared.call_session_id.clone()),
        )
        .await
        {
            Ok((raw_output, attempt_usage)) => {
                if attempt == 1
                    && !prepared.warmed_now
                    && !prepared.forked_from_zone0
                    && prepared.warmup_capable_backend
                    && attempt_usage.prompt_tokens > 0
                    && attempt_usage.reused_tokens == 0
                {
                    cache.invalidate(req.current_model_id, &prepared.zone0_hash16);
                }
                usage = usage.add(attempt_usage);
                match parse_triage_decision_json(&raw_output, &permitted_slots) {
                    Ok(decision) => return (decision, attempt, usage),
                    Err(parse_err) => {
                        if let Some(decision) = parse_with_model_ids_as_tiers(
                            &raw_output,
                            req.available_higher_tiers,
                            &permitted_slots,
                        ) {
                            return (decision, attempt, usage);
                        }
                        if let flm_config::tiers::TriageParseError::DisallowedTargetTier {
                            requested,
                            ..
                        } = &parse_err
                            && requested.is_local()
                            && let Some(&closest_local) = permitted_slots
                                .iter()
                                .filter(|s| s.is_local())
                                .min_by_key(|s| s.rank().abs_diff(requested.rank()))
                        {
                            let patched = raw_output.replace(
                                &format!("\"{}\"", requested.as_str()),
                                &format!("\"{}\"", closest_local.as_str()),
                            );
                            match parse_triage_decision_json(&patched, &permitted_slots) {
                                Ok(decision) => return (decision, attempt, usage),
                                Err(patched_err) => {
                                    tracing::trace!(
                                        error = %patched_err,
                                        "patched local-slot triage candidate did not validate"
                                    );
                                }
                            }
                        }
                        tracing::debug!(
                            attempt,
                            model = %req.current_model_id,
                            error = %parse_err,
                            "pre-agent triage output failed schema validation; scheduling repair retry"
                        );
                        if attempt < total_allowed_attempts {
                            messages.push(Message::new(Role::Assistant, raw_output));
                            let repair_msg =
                                build_triage_retry_repair_prompt(&parse_err, &permitted_slots);
                            messages.push(Message::new(Role::User, repair_msg));
                        } else {
                            last_raw_output = raw_output;
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    attempt,
                    model = %req.current_model_id,
                    error = %err,
                    "pre-agent backend call failed during triage"
                );
                break;
            }
        }
    }

    tracing::info!(
        model = %req.current_model_id,
        attempts = total_allowed_attempts,
        last_output = %last_raw_output.chars().take(TRIAGE_LOG_PREVIEW_CHARS).collect::<String>(),
        "pre-agent triage produced no valid decision; continuing on the triage tier"
    );
    let fallback = TriageDecision::ContinueWithTools {
        complexity: TaskComplexity::Moderate,
        thinking_mode: RecommendedThinkingMode::Normal,
        reason: "fallback after structured triage format retries".to_owned(),
    };
    (fallback, total_allowed_attempts, usage)
}

/// Prevents small pre-agent models from hallucinating `direct_reply` on workspace file lookups or
/// stranding file-mutation, webview-testing, server, or subagent workflows below a coding-capable tier.
#[must_use]
pub fn enforce_tool_intent_triage_floor(
    user_request: &str,
    decision: TriageDecision,
    available_higher_tiers: &[(ModelTierSlot, String)],
) -> TriageDecision {
    use flm_agent::{
        ToolName, ToolSpec,
        names::{
            TOOL_NAME_EDIT_FILE, TOOL_NAME_FILE_READ, TOOL_NAME_FILE_WRITE, TOOL_NAME_LIST_DIR,
            TOOL_NAME_SHELL, TOOL_NAME_WEBVIEW_INSPECT,
        },
        tools::spawn_subagent::TOOL_NAME_SPAWN_SUBAGENT,
    };

    const PROBE_PYTHON: &str = "python";
    const PROBE_TOOL_NAMES: [&str; 8] = [
        TOOL_NAME_FILE_READ,
        TOOL_NAME_LIST_DIR,
        TOOL_NAME_FILE_WRITE,
        TOOL_NAME_EDIT_FILE,
        TOOL_NAME_WEBVIEW_INSPECT,
        PROBE_PYTHON,
        TOOL_NAME_SHELL,
        TOOL_NAME_SPAWN_SUBAGENT,
    ];
    const CODING_TIER_PREFERENCE: [ModelTierSlot; 5] = [
        ModelTierSlot::Medium,
        ModelTierSlot::Large,
        ModelTierSlot::SmallCloud,
        ModelTierSlot::XLarge,
        ModelTierSlot::LargeCloud,
    ];
    const SUBAGENT_TIER_PREFERENCE: [ModelTierSlot; 4] = [
        ModelTierSlot::Large,
        ModelTierSlot::SmallCloud,
        ModelTierSlot::Medium,
        ModelTierSlot::LargeCloud,
    ];

    #[derive(schemars::JsonSchema)]
    struct TriageToolProbeArgs {}

    static PROBE_SPECS: std::sync::OnceLock<Vec<ToolSpec>> = std::sync::OnceLock::new();
    let probe_specs = PROBE_SPECS.get_or_init(|| {
        PROBE_TOOL_NAMES
            .iter()
            .map(|name| ToolSpec::from_schema::<TriageToolProbeArgs>(ToolName::new(*name), *name))
            .collect()
    });
    let probe_msgs = [Message::new(Role::User, user_request.to_owned())];
    let matched = crate::turn_prompt::keyword_select_tools(&probe_msgs, probe_specs);
    if matched.is_empty() {
        return decision;
    }

    let has_subagent = matched
        .iter()
        .any(|s| s.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT);
    let has_agentic_coding = has_subagent
        || matched.iter().any(|s| {
            matches!(
                s.name.as_str(),
                TOOL_NAME_FILE_WRITE
                    | TOOL_NAME_EDIT_FILE
                    | TOOL_NAME_WEBVIEW_INSPECT
                    | PROBE_PYTHON
                    | TOOL_NAME_SHELL
            )
        });
    let pick_first_available = |prefs: &[ModelTierSlot]| -> Option<ModelTierSlot> {
        prefs.iter().copied().find(|candidate| {
            available_higher_tiers
                .iter()
                .any(|(slot, _)| *slot == *candidate)
        })
    };

    if has_subagent {
        let already_high = matches!(
            decision,
            TriageDecision::RouteToTier {
                target_tier: ModelTierSlot::Large
                    | ModelTierSlot::XLarge
                    | ModelTierSlot::SmallCloud
                    | ModelTierSlot::LargeCloud,
                ..
            }
        );
        if !already_high && let Some(target_tier) = pick_first_available(&SUBAGENT_TIER_PREFERENCE)
        {
            return TriageDecision::RouteToTier {
                complexity: TaskComplexity::High,
                target_tier,
                thinking_mode: RecommendedThinkingMode::Deep,
                reason: "subagent delegation floor".to_owned(),
            };
        }
    }

    if has_agentic_coding {
        let under_routed = matches!(
            decision,
            TriageDecision::DirectReply { .. }
                | TriageDecision::ContinueWithTools { .. }
                | TriageDecision::RouteToTier {
                    target_tier: ModelTierSlot::Tiny | ModelTierSlot::Small,
                    ..
                }
        );
        if under_routed {
            if let Some(target_tier) = pick_first_available(&CODING_TIER_PREFERENCE) {
                return TriageDecision::RouteToTier {
                    complexity: TaskComplexity::Moderate,
                    target_tier,
                    thinking_mode: RecommendedThinkingMode::Normal,
                    reason: "agentic coding/web/server tool floor".to_owned(),
                };
            }
            if matches!(decision, TriageDecision::DirectReply { .. }) {
                return TriageDecision::ContinueWithTools {
                    complexity: TaskComplexity::Moderate,
                    thinking_mode: RecommendedThinkingMode::Normal,
                    reason: "tool execution required".to_owned(),
                };
            }
        }
        return decision;
    }

    if matches!(
        decision,
        TriageDecision::DirectReply { .. }
            | TriageDecision::RouteToTier {
                target_tier: ModelTierSlot::Small,
                ..
            }
    ) {
        return TriageDecision::ContinueWithTools {
            complexity: TaskComplexity::Low,
            thinking_mode: RecommendedThinkingMode::Light,
            reason: "workspace read tool lookup required".to_owned(),
        };
    }
    decision
}

impl ChatApp {
    /// Plans and executes the full two-stage Smart Tier Scheduling + Pre-Agent Triage workflow for a [`crate::types::UserInput`],
    /// inspecting attachments and voice/output requirements (`requires_vision`, `requires_audio`, `requires_video`, `requires_speech_output`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if no model is available in any permitted tier slot.
    pub async fn schedule_turn_with_pre_agent_for_input(
        &self,
        input: &crate::types::UserInput,
        directive: TurnRoutingDirective,
        estimated_prompt_tokens: usize,
    ) -> Result<FinalTurnExecutionPlan, ChatError> {
        self.schedule_conversation_turn_with_pre_agent(
            input,
            None,
            directive,
            estimated_prompt_tokens,
        )
        .await
    }

    /// Like [`Self::schedule_turn_with_pre_agent_for_input`], for a turn that continues a
    /// conversation whose last assistant turn ran on `conversation_last_model_id`.
    ///
    /// The mounted larger model only serves an untriaged turn when it already served the
    /// conversation's previous turn (warm KV prefix, no double swap). Fresh conversations are
    /// triaged on the smallest tier so trivial prompts are answered there.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if no model is available in any permitted tier slot.
    pub async fn schedule_conversation_turn_with_pre_agent(
        &self,
        input: &crate::types::UserInput,
        conversation_last_model_id: Option<&str>,
        directive: TurnRoutingDirective,
        estimated_prompt_tokens: usize,
    ) -> Result<FinalTurnExecutionPlan, ChatError> {
        let mut snapshot = self.capture_scheduler_runtime_snapshot().await;
        snapshot.conversation_last_local_model_id = conversation_last_model_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToOwned::to_owned);
        let cfg = snapshot_config_or_default(&self.inner);
        snapshot.requires_vision = input
            .attachments
            .iter()
            .any(|a| a.is_image() || a.is_video());
        snapshot.requires_video = input
            .attachments
            .iter()
            .any(crate::types::AttachmentRef::is_video);
        snapshot.requires_audio = input
            .attachments
            .iter()
            .any(crate::types::AttachmentRef::is_audio)
            || matches!(
                input.input_provenance,
                crate::types::InputProvenance::NativeMultimodalAudio
            );
        snapshot.requires_speech_output = matches!(
            cfg.voice.tts_response_mode,
            flm_config::TtsResponseMode::AlwaysEnabled
        ) || (matches!(
            cfg.voice.tts_response_mode,
            flm_config::TtsResponseMode::WhenInputWasStt
        ) && matches!(
            input.input_provenance,
            crate::types::InputProvenance::SpeechToText
                | crate::types::InputProvenance::NativeMultimodalAudio
        ));
        self.execute_schedule_turn_with_snapshot(
            &input.text,
            directive,
            estimated_prompt_tokens,
            snapshot,
            &cfg,
        )
        .await
    }

    /// Resolves the backend that runs pre-agent triage for `model_id`.
    ///
    /// Local triage models that are not resident are mounted through the host
    /// [`crate::app::LocalModelMounter`] first. Without this, [`ChatApp::backend_for_model`] falls back
    /// to whichever model is currently mounted, so triage for the tiny tier would silently run on a
    /// far larger (possibly disk-streamed) checkpoint. Returns `None` when the triage model cannot be
    /// made resident without evicting the weights of in-flight turns, or when mounting fails.
    async fn resolve_pre_agent_backend(
        &self,
        model_id: &str,
        keep_mounted_model: bool,
    ) -> Option<Arc<dyn InferenceBackend>> {
        let router = &self.inner.backend_router;
        let is_resident = || {
            router.registered_backend_for_model(model_id).is_some()
                || router
                    .model_id()
                    .trim()
                    .eq_ignore_ascii_case(model_id.trim())
        };
        let is_non_local = flm_config::is_os_system_model_id(model_id)
            || self.resolve_remote_or_peer_backend(model_id).is_some();
        if is_non_local || is_resident() {
            return Some(self.resolve_turn_tier_backend(model_id));
        }
        let Some(mounter) = self.local_model_mounter() else {
            return Some(self.resolve_turn_tier_backend(model_id));
        };
        if !self.inner.active_turns.lock().await.is_empty() {
            return None;
        }
        if keep_mounted_model && router.mounted_local_model_id().is_some() {
            tracing::debug!(
                requested_triage_model = model_id,
                mounted_local_model = ?router.mounted_local_model_id(),
                "keeping the mounted local model for the untriaged turn instead of cold-mounting the triage model"
            );
            return None;
        }
        match mounter.mount_local_model(self, model_id).await {
            Ok(true) => Some(self.resolve_turn_tier_backend(model_id)),
            Ok(false) => {
                tracing::debug!(
                    model = model_id,
                    "host mounter declined triage mount; using shared backend"
                );
                Some(self.resolve_turn_tier_backend(model_id))
            }
            Err(err) => {
                tracing::warn!(error = %err, model = model_id, "failed to mount pre-agent triage model");
                None
            }
        }
    }

    /// Plans and executes the full two-stage Smart Tier Scheduling + Pre-Agent Triage workflow for a user prompt.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if no model is available in any permitted tier slot.
    pub async fn schedule_turn_with_pre_agent(
        &self,
        user_request: &str,
        directive: TurnRoutingDirective,
        estimated_prompt_tokens: usize,
    ) -> Result<FinalTurnExecutionPlan, ChatError> {
        let snapshot = self.capture_scheduler_runtime_snapshot().await;
        let cfg = snapshot_config_or_default(&self.inner);
        self.execute_schedule_turn_with_snapshot(
            user_request,
            directive,
            estimated_prompt_tokens,
            snapshot,
            &cfg,
        )
        .await
    }

    async fn execute_schedule_turn_with_snapshot(
        &self,
        user_request: &str,
        directive: TurnRoutingDirective,
        estimated_prompt_tokens: usize,
        mut snapshot: SchedulerRuntimeSnapshot,
        cfg: &flm_config::FlmConfig,
    ) -> Result<FinalTurnExecutionPlan, ChatError> {
        let admission: InitialAdmissionPlan = SmartTierScheduler::plan_initial_admission(
            &snapshot,
            directive,
            estimated_prompt_tokens,
        )
        .map_err(|reason| ChatError::InvalidArgument { reason })?;

        if !admission.needs_pre_agent_triage {
            return Ok(SmartTierScheduler::finalize_execution_plan(
                &snapshot,
                &admission,
                None,
                0,
                estimated_prompt_tokens,
            ));
        }

        let initial_tier = admission.initial_tier.unwrap_or(ModelTierSlot::Tiny);
        let has_free_prefill = snapshot.remaining_prefill_tokens() >= estimated_prompt_tokens;
        let keep_mounted_model = SmartTierScheduler::serves_untriaged_turn_on_active_model(
            &snapshot,
            &admission,
            estimated_prompt_tokens,
        );
        let Some(pre_agent_backend) = self
            .resolve_pre_agent_backend(&admission.initial_model_id, keep_mounted_model)
            .await
        else {
            tracing::info!(
                triage_model = %admission.initial_model_id,
                serving_model = ?keep_mounted_model.then_some(snapshot.active_local_model_id.as_deref()).flatten(),
                "skipping pre-agent triage: the triage model is not resident and mounting it would evict the mounted model or disturb in-flight turns"
            );
            return Ok(SmartTierScheduler::finalize_execution_plan(
                &snapshot,
                &admission,
                None,
                0,
                estimated_prompt_tokens,
            ));
        };

        if self.local_model_mounter().is_some()
            && let Some(mounted_id) = self.inner.backend_router.mounted_local_model_id()
            && mounted_id.eq_ignore_ascii_case(&admission.initial_model_id)
            && snapshot
                .active_local_model_id
                .as_deref()
                .is_none_or(|prev| !prev.eq_ignore_ascii_case(&mounted_id))
        {
            snapshot.active_local_model_id = Some(mounted_id);
            snapshot.active_local_model_is_partially_loaded = false;
        }

        let (raw_decision, attempts, usage) =
            execute_pre_agent_triage_with_retries(&PreAgentTriageRequest {
                pre_agent_backend: &pre_agent_backend,
                current_tier: initial_tier,
                current_model_id: &admission.initial_model_id,
                available_higher_tiers: &admission.available_higher_tiers,
                tiers_cfg: &cfg.model_tiers,
                active_local_model_id: snapshot.active_local_model_id.as_deref(),
                has_free_prefill_space: has_free_prefill,
                user_request,
                max_retries: cfg.model_tiers.max_triage_retries,
            })
            .await;
        let decision = enforce_tool_intent_triage_floor(
            user_request,
            raw_decision,
            &admission.available_higher_tiers,
        );

        let mut plan = SmartTierScheduler::finalize_execution_plan(
            &snapshot,
            &admission,
            Some(decision),
            attempts,
            estimated_prompt_tokens,
        );
        if let Some(shortcut) = plan.direct_reply_shortcut.take() {
            let mut updated = shortcut.with_timings_us(
                usage.ttft_us,
                usage.decode_duration_us,
                usage.total_duration_us,
            );
            updated.prompt_tokens = usage.prompt_tokens;
            updated.completion_tokens = usage.completion_tokens;
            plan.direct_reply_shortcut = Some(updated);
        }
        Ok(plan)
    }
}
