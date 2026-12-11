//! Strongly-typed wire turn events and conversions for Dart FFI (`L75.C.3`).

use flm_chat::ChatEvent;

use crate::state::{get_local_backend, get_mounted_model_dir};

/// Strongly-typed JSON wire representation of [`ChatEvent`] for Dart FFI decoding.
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WireTurnEvent {
    /// Event discriminator tag.
    pub event_type: String,
    /// Turn identifier (`TurnStarted`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Message identifier (`TurnStarted`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    /// Queue position (`Queued`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<u32>,
    /// Text payload (`Delta`, `Reasoning`, `Title`, `Error`, `ToolResult`, `TerminalOutputDelta`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Tool call or approval identifier (`ToolCall`, `ApprovalRequest`, `ToolResult`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Tool name (`ToolCall`, `ApprovalRequest`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Arguments JSON or formatted string (`ToolCall`, `ApprovalRequest`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments_json: Option<String>,
    /// Optional configuration change diff preview (`ApprovalRequest`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_preview: Option<flm_agent::ConfigChangePreview>,
    /// Tool execution success flag (`ToolResult`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub succeeded: Option<bool>,
    /// Tool execution duration in milliseconds (`ToolResult`, `TerminalBlockFinished`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Removed message count (`ContextCompacted`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub removed_messages: Option<u32>,
    /// Prompt tokens (`Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    /// Completion tokens (`Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u32>,
    /// Tokens per second (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f32>,
    /// Time to first token in milliseconds (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f32>,
    /// Inter-token latency in milliseconds (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_token_latency_ms: Option<f32>,
    /// Peak resident set size in bytes (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    /// Peak GPU VRAM allocated in bytes (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_bytes: Option<u64>,
    /// Active mounted model directory name (`Stats`, `Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Number of tool calls executed in the turn (`Done`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls_count: Option<u32>,
    /// Exact count of events a bounded transport dropped (`EventLoss`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dropped_events: Option<u32>,
    /// Monotonic event sequence number of the first dropped event (`EventLoss`, `ToolStream`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub since_seq: Option<u64>,
    /// True when the tool was promoted to background async execution (`PendingAsync`, `L81.G`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_async: Option<bool>,
    /// Background task ID (`task_0001`) when `pending_async == Some(true)` or `AsyncToolCompleted` (`L81.G`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub async_task_id: Option<String>,
    /// Permission category label (`ApprovalRequest`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permission: Option<String>,
    /// Selectable choice options (`UserQuestionRequested`, `L85.D.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// Whether multiple options can be selected (`UserQuestionRequested`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_multiple: Option<bool>,
    /// Alias for `allow_multiple` (`UserQuestionRequested`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_multi_select: Option<bool>,
    /// Whether free-text input is permitted (`UserQuestionRequested`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_free_text: Option<bool>,
    /// Optional question timeout in milliseconds (`UserQuestionRequested`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// Optional context explaining why the question is asked (`UserQuestionRequested`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_why: Option<String>,
    /// Summary node message ID or summary text (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Preview of the rolling compaction summary (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_preview: Option<String>,
    /// Token count before compaction (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_tokens: Option<usize>,
    /// Token count after compaction (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_tokens: Option<usize>,
    /// Estimated prompt bytes reclaimed (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reclaimed_bytes: Option<usize>,
    /// Number of evicted turns (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evicted_turns: Option<usize>,
    /// Count of bookmarks preserved in the summary (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_bookmarks_count: Option<usize>,
    /// Count of key user prompts preserved in the summary (`ContextCompacted`, `L85.D.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_user_prompts_count: Option<usize>,
    /// Paths with conflicting edits (`ConflictResolutionRequired`, `L85.D.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicted_paths: Vec<String>,
    /// Whether the tool or terminal stream chunk originated from stderr (`ToolStream`, `TerminalOutputDelta`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_stderr: Option<bool>,
    /// Command block identifier (`TerminalBlockStarted`, `TerminalOutputDelta`, `TerminalBlockFinished`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_id: Option<u64>,
    /// Terminal execution origin (`TerminalBlockStarted`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<flm_agent::TerminalExecutionOrigin>,
    /// Terminal command string or script snippet (`TerminalBlockStarted`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Working directory when the terminal block started (`TerminalBlockStarted`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Monotonic sequence number within the terminal session (`TerminalOutputDelta`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    /// Terminal block completion status (`TerminalBlockFinished`, `L92.B.2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<flm_agent::TerminalBlockStatus>,
    /// Extracted traceback / compiler diagnostic slices (`TerminalBlockFinished`, `L92.B.2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostic_slices: Vec<flm_agent::DiagnosticSlice>,
    /// Unified runtime family slug (`os_system`, `local_weights`, `cloud_api`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_family: Option<String>,
    /// Human-readable runtime family badge (`On-Device OS (ANE/NPU)`, `Local Weights`, `Cloud API`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family_badge_label: Option<String>,
    /// Machine-readable phase kind discriminator (`LivePhaseChanged`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase_kind: Option<String>,
    /// Compact badge label (`Retry 2/6`, `Prefilling`, `OS NPU`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub badge_label: Option<String>,
    /// Combined family + phase badge label (`Cloud API · Retry 2/6`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composite_badge_label: Option<String>,
    /// Canonical Rust-formatted CLI line (`⚠ [cloud_api · Retry 2/6] ...`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cli_line: Option<String>,
    /// Whether the runtime is in a backoff retry, rate-limit wait, or degraded state (`§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_degraded_or_retrying: Option<bool>,
    /// Current retry attempt number (`1..=max_retry_attempts`, `§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_attempt: Option<u32>,
    /// Maximum retry attempts allowed by policy (`§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_retry_attempts: Option<u32>,
    /// Milliseconds until the next retry attempt (`§12.5`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_retry_in_ms: Option<u64>,
}

const MILLIS_PER_SEC_F64: f64 = 1_000.0;
const MILLIS_PER_SEC_F32: f32 = 1_000.0;
const HALF_MILLI_IN_SECS_F64: f64 = 0.000_5;

fn nonneg_rate_f64_to_f32(val: f64) -> f32 {
    if !val.is_finite() || val <= 0.0 {
        return 0.0;
    }
    match std::time::Duration::try_from_secs_f64(val) {
        Ok(dur) => dur.as_secs_f32(),
        Err(err) => {
            tracing::trace!(error = %err, val, "telemetry rate f64->f32 out of range");
            0.0
        }
    }
}

fn nonneg_ms_f64_to_f32(ms: f64) -> f32 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0.0;
    }
    match std::time::Duration::try_from_secs_f64(ms / MILLIS_PER_SEC_F64) {
        Ok(dur) => dur.as_secs_f32() * MILLIS_PER_SEC_F32,
        Err(err) => {
            tracing::trace!(error = %err, ms, "telemetry ms f64->f32 out of range");
            0.0
        }
    }
}

fn nonneg_ms_f32_to_u64(ms: f32) -> u64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0;
    }
    let secs = (f64::from(ms) / MILLIS_PER_SEC_F64) + HALF_MILLI_IN_SECS_F64;
    match std::time::Duration::try_from_secs_f64(secs) {
        Ok(dur) => match u64::try_from(dur.as_millis()) {
            Ok(millis) => millis,
            Err(err) => {
                tracing::warn!(error = %err, ms, "duration_ms exceeded u64 range");
                u64::MAX
            }
        },
        Err(err) => {
            tracing::warn!(error = %err, ms, "invalid total_duration_ms conversion");
            0
        }
    }
}

fn query_live_memory_telemetry() -> (Option<u64>, Option<u64>, Option<String>) {
    let rss_val = flm_agent::execution_control::probe_process_rss_bytes() as u64;
    let rss = (rss_val > 0).then_some(rss_val);
    match crate::state::get_app() {
        Ok(app) => {
            let active_backend_id = app.backend().model_id().trim().to_owned();
            if flm_config::is_os_system_model_id(&active_backend_id) {
                return (rss, None, Some(active_backend_id));
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "query_live_memory_telemetry skipped uninitialized app");
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    let vram = get_local_backend().and_then(|lb| {
        let total = lb.engine().device_bytes();
        (total > 0).then_some(total)
    });
    #[cfg(target_arch = "wasm32")]
    let vram = None;
    let model_id = get_mounted_model_dir()
        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()));
    (rss, vram, model_id)
}

fn extract_pending_async_task_id(preview: &str) -> Option<String> {
    let val: serde_json::Value = match serde_json::from_str(preview) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "tool output preview is not JSON in extract_pending_async_task_id");
            return None;
        }
    };
    let is_pending = val.get("status").and_then(serde_json::Value::as_str) == Some("PendingAsync")
        || val.get("outcome").and_then(serde_json::Value::as_str) == Some("PendingAsync");
    if !is_pending {
        return None;
    }
    Some(
        val.get("task_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("pending_async")
            .to_owned(),
    )
}

impl WireTurnEvent {
    fn empty_for_event(ev: &ChatEvent) -> Self {
        Self {
            event_type: ev.event_type().to_owned(),
            turn_id: None,
            message_id: None,
            position: None,
            text: None,
            call_id: None,
            tool_name: None,
            arguments_json: None,
            config_preview: None,
            succeeded: None,
            duration_ms: None,
            removed_messages: None,
            prompt_tokens: None,
            completion_tokens: None,
            tokens_per_second: None,
            ttft_ms: None,
            inter_token_latency_ms: None,
            peak_rss_bytes: None,
            peak_vram_bytes: None,
            model_id: None,
            tool_calls_count: None,
            dropped_events: None,
            since_seq: None,
            pending_async: None,
            async_task_id: None,
            permission: None,
            options: Vec::new(),
            allow_multiple: None,
            is_multi_select: None,
            allow_free_text: None,
            timeout_ms: None,
            context_why: None,
            summary: None,
            summary_preview: None,
            before_tokens: None,
            after_tokens: None,
            reclaimed_bytes: None,
            evicted_turns: None,
            preserved_bookmarks_count: None,
            preserved_user_prompts_count: None,
            conflicted_paths: Vec::new(),
            is_stderr: None,
            block_id: None,
            origin: None,
            command: None,
            cwd: None,
            seq: None,
            status: None,
            diagnostic_slices: Vec::new(),
            runtime_family: None,
            phase_kind: None,
            badge_label: None,
            family_badge_label: None,
            composite_badge_label: None,
            cli_line: None,
            is_degraded_or_retrying: None,
            retry_attempt: None,
            max_retry_attempts: None,
            next_retry_in_ms: None,
        }
    }

    fn populate_ensemble_or_phase(&mut self, ev: &ChatEvent) -> bool {
        match ev {
            ChatEvent::EnsembleTurnCreated {
                turn_id,
                base_message_id,
                branch_count,
            } => {
                self.turn_id = Some(turn_id.as_str().to_owned());
                self.message_id = Some(base_message_id.as_str().to_owned());
                self.position = Some(*branch_count);
                true
            }
            ChatEvent::EnsembleBranchUpdated {
                turn_id,
                branch_id,
                tok_per_sec,
                is_complete,
            } => {
                self.turn_id = Some(turn_id.as_str().to_owned());
                self.call_id = Some(branch_id.as_str().to_owned());
                self.tokens_per_second = Some(*tok_per_sec);
                self.summary = if *is_complete {
                    Some(format!("{tok_per_sec:.1} tok/s (completed)"))
                } else {
                    Some(format!("{tok_per_sec:.1} tok/s"))
                };
                true
            }
            ChatEvent::EnsembleTurnResolved {
                turn_id,
                resolution_kind,
            } => {
                self.turn_id = Some(turn_id.as_str().to_owned());
                self.text = Some(resolution_kind.clone());
                true
            }
            ChatEvent::UserNotice(notice) => {
                self.call_id = Some(notice.id.clone());
                self.tool_name = Some(notice.dedup_key.clone());
                self.text = Some(notice.title.clone());
                self.summary.clone_from(&notice.detail);
                self.position = Some(notice.occurrence_count);
                self.since_seq = Some(notice.timestamp_ms);
                self.arguments_json = match serde_json::to_string(notice) {
                    Ok(json_str) => Some(json_str),
                    Err(err) => {
                        tracing::debug!(error = %err, "failed serializing UserNotice in WireTurnEvent");
                        None
                    }
                };
                true
            }
            ChatEvent::LivePhaseChanged(snap) => {
                self.model_id = Some(snap.model_id.clone());
                self.runtime_family = Some(snap.runtime_family.as_str().to_owned());
                self.phase_kind = Some(snap.phase_kind.clone());
                self.badge_label = Some(snap.badge_label.clone());
                self.family_badge_label = Some(snap.family_badge_label.clone());
                self.composite_badge_label = Some(snap.composite_badge_label.clone());
                self.cli_line = Some(snap.cli_line.clone());
                self.text = Some(snap.status_line.clone());
                self.summary.clone_from(&snap.detail);
                self.is_degraded_or_retrying = Some(snap.is_degraded_or_retrying);
                self.retry_attempt = snap.attempt;
                self.max_retry_attempts = snap.max_attempts;
                self.next_retry_in_ms = snap.next_retry_in_ms;
                self.arguments_json = match serde_json::to_string(snap) {
                    Ok(json_str) => Some(json_str),
                    Err(err) => {
                        tracing::debug!(error = %err, "failed serializing LivePhaseSnapshot in WireTurnEvent");
                        None
                    }
                };
                true
            }
            _ => false,
        }
    }

    fn populate_telemetry_or_terminal(&mut self, ev: &ChatEvent) -> bool {
        match ev {
            ChatEvent::Stats(f) => {
                self.tokens_per_second = Some(f.tokens_per_second);
                self.prompt_tokens = Some(f.turn_tokens_in);
                self.completion_tokens = Some(f.turn_tokens_out);
                self.ttft_ms = Some(f.ttft_ms);
                self.inter_token_latency_ms = Some(f.inter_token_latency_ms);
                let (rss, vram, model_id) = query_live_memory_telemetry();
                self.peak_rss_bytes = rss;
                self.peak_vram_bytes = vram;
                self.model_id = model_id;
                true
            }
            ChatEvent::InferenceTelemetry(f) => {
                self.tokens_per_second = Some(nonneg_rate_f64_to_f32(f.decode_tokens_per_sec));
                self.prompt_tokens = Some(f.prompt_tokens);
                self.completion_tokens = Some(f.generated_tokens);
                self.ttft_ms = Some(nonneg_ms_f64_to_f32(f.time_to_first_token_ms));
                self.inter_token_latency_ms = Some(nonneg_ms_f64_to_f32(f.ms_per_token));
                self.peak_rss_bytes = Some(f.ram_used_bytes);
                self.peak_vram_bytes = Some(f.vram_used_bytes);
                true
            }
            ChatEvent::Done { stats, .. } => {
                self.prompt_tokens = Some(stats.prompt_tokens);
                self.completion_tokens = Some(stats.tokens_generated);
                self.tokens_per_second = Some(stats.decode_tok_s);
                self.ttft_ms = Some(stats.ttft_ms);
                self.duration_ms = Some(nonneg_ms_f32_to_u64(stats.total_duration_ms));
                self.tool_calls_count = Some(stats.tool_call_count);
                let (rss, vram, model_id) = query_live_memory_telemetry();
                self.peak_rss_bytes = rss;
                self.peak_vram_bytes = vram;
                self.model_id = model_id;
                true
            }
            ChatEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                evicted_turns,
                removed_messages,
                preserved_bookmarks_count,
                preserved_user_prompts_count,
                summary_preview,
                summary,
            } => {
                const KV_BYTES_PER_COMPACTED_TOKEN: usize = 6912;
                let u32_to_usize_or_zero = |val: u32| match usize::try_from(val).as_ref() {
                    Ok(&v) => v,
                    Err(_overflow) => 0,
                };
                let reclaimed_tokens =
                    u32_to_usize_or_zero(before_tokens.saturating_sub(*after_tokens));
                self.message_id = Some(summary.as_str().to_owned());
                self.removed_messages = Some(*removed_messages);
                self.reclaimed_bytes =
                    Some(reclaimed_tokens.saturating_mul(KV_BYTES_PER_COMPACTED_TOKEN));
                self.before_tokens = Some(u32_to_usize_or_zero(*before_tokens));
                self.after_tokens = Some(u32_to_usize_or_zero(*after_tokens));
                self.evicted_turns = Some(u32_to_usize_or_zero(*evicted_turns));
                self.preserved_bookmarks_count =
                    Some(u32_to_usize_or_zero(*preserved_bookmarks_count));
                self.preserved_user_prompts_count =
                    Some(u32_to_usize_or_zero(*preserved_user_prompts_count));
                self.summary = Some(summary_preview.clone());
                self.summary_preview = Some(summary_preview.clone());
                true
            }
            other => self.populate_terminal_or_ensemble(other),
        }
    }

    fn populate_terminal_or_ensemble(&mut self, ev: &ChatEvent) -> bool {
        match ev {
            ChatEvent::TerminalBlockStarted {
                block_id,
                origin,
                command,
                cwd,
            } => {
                self.block_id = Some(block_id.0);
                self.origin = Some(origin.clone());
                self.command = Some(command.clone());
                self.cwd = Some(cwd.to_string_lossy().into_owned());
                true
            }
            ChatEvent::TerminalOutputDelta {
                block_id,
                text,
                seq,
                is_stderr,
            } => {
                self.block_id = Some(block_id.0);
                self.text = Some(text.clone());
                self.seq = Some(*seq);
                self.is_stderr = Some(*is_stderr);
                true
            }
            ChatEvent::TerminalBlockFinished {
                block_id,
                status,
                duration_ms,
                diagnostic_slices,
            } => {
                self.block_id = Some(block_id.0);
                self.status = Some(*status);
                self.duration_ms = *duration_ms;
                self.diagnostic_slices.clone_from(diagnostic_slices);
                true
            }
            other => self.populate_ensemble_or_phase(other),
        }
    }

    fn populate_tool_or_question_event(&mut self, ev: &ChatEvent) -> bool {
        match ev {
            ChatEvent::ToolCall {
                id,
                name,
                args_delta,
            } => {
                self.call_id = Some(id.as_str().to_owned());
                self.tool_name = Some(name.as_str().to_owned());
                self.arguments_json = Some(args_delta.clone());
                true
            }
            ChatEvent::ApprovalRequest {
                id,
                tool,
                args,
                permission,
                config_preview,
            } => {
                self.call_id = Some(id.as_str().to_owned());
                self.tool_name = Some(tool.as_str().to_owned());
                self.arguments_json = Some(args.to_string());
                self.permission = Some(permission.as_str().to_owned());
                self.config_preview.clone_from(config_preview);
                true
            }
            ChatEvent::ApprovalWithdrawn { id, .. } => {
                self.call_id = Some(id.as_str().to_owned());
                true
            }
            ChatEvent::UserQuestionRequested {
                question_id,
                question,
                options,
                allow_multiple,
                context_why,
                ..
            } => {
                self.call_id = Some(question_id.clone());
                self.text = Some(question.clone());
                self.options.clone_from(options);
                self.allow_multiple = Some(*allow_multiple);
                self.is_multi_select = Some(*allow_multiple);
                self.context_why.clone_from(context_why);
                true
            }
            ChatEvent::ToolResult {
                id,
                ok,
                preview,
                duration,
            } => {
                self.call_id = Some(id.as_str().to_owned());
                self.succeeded = Some(*ok);
                self.text = Some(preview.clone());
                self.duration_ms = Some(match u64::try_from(duration.as_millis()).as_ref() {
                    Ok(&v) => v,
                    Err(_overflow) => u64::MAX,
                });
                self.async_task_id = extract_pending_async_task_id(preview);
                self.pending_async = Some(self.async_task_id.is_some());
                true
            }
            ChatEvent::ToolStream {
                call_id,
                seq,
                event,
                ..
            } => {
                self.call_id = Some(call_id.as_str().to_owned());
                self.since_seq = Some(*seq);
                match event {
                    flm_agent::ToolStreamEvent::Stdout { line, .. } => {
                        self.text = Some(line.clone());
                        self.is_stderr = Some(false);
                    }
                    flm_agent::ToolStreamEvent::Stderr { line, .. } => {
                        self.text = Some(line.clone());
                        self.is_stderr = Some(true);
                    }
                    flm_agent::ToolStreamEvent::Progress { message, .. } => {
                        self.text = Some(message.clone());
                        self.is_stderr = Some(false);
                    }
                }
                true
            }
            ChatEvent::OperationProgress {
                op,
                done,
                total,
                stage,
            } => {
                self.tool_name = Some(op.as_str().to_owned());
                self.since_seq = Some(*done);
                self.duration_ms = Some(*total);
                self.summary = Some(stage.as_str().to_owned());
                true
            }
            _ => false,
        }
    }

    /// Converts a [`ChatEvent`] into its flat wire JSON representation.
    #[must_use]
    pub fn from_chat_event(ev: &ChatEvent) -> Self {
        let mut w = Self::empty_for_event(ev);
        if w.populate_telemetry_or_terminal(ev) || w.populate_tool_or_question_event(ev) {
            return w;
        }
        match ev {
            ChatEvent::TurnStarted { turn, message } | ChatEvent::Resumed { turn, message, .. } => {
                w.turn_id = Some(turn.as_str().to_owned());
                w.message_id = Some(message.as_str().to_owned());
            }
            ChatEvent::Queued { position } => {
                w.position = Some(*position);
            }
            ChatEvent::Delta { text }
            | ChatEvent::Reasoning { text }
            | ChatEvent::Title { text } => {
                w.text = Some(text.clone());
            }
            ChatEvent::AssistantDelta { turn_id, text, .. }
            | ChatEvent::ThinkingDelta { turn_id, text, .. } => {
                w.turn_id = Some(turn_id.as_str().to_owned());
                w.text = Some(text.clone());
            }
            ChatEvent::TurnCommitted { turn_id } => {
                w.turn_id = Some(turn_id.as_str().to_owned());
            }
            ChatEvent::Error(err) => {
                w.text = Some(err.to_string());
            }
            ChatEvent::ConflictResolutionRequired(report) => {
                w.text = Some(format!("conflict: {}", report.conflicted_paths.join(", ")));
                w.conflicted_paths.clone_from(&report.conflicted_paths);
            }
            ChatEvent::EventLoss { dropped, since_seq } => {
                w.dropped_events = Some(*dropped);
                w.since_seq = Some(*since_seq);
            }
            ChatEvent::BtwStreamDelta { seq, text } => {
                w.text = Some(text.clone());
                w.since_seq = Some(*seq);
            }
            ChatEvent::ConversationSummaryUpdated { summary } => {
                w.text = Some(summary.title.clone());
                w.summary_preview.clone_from(&summary.last_message_preview);
                w.arguments_json =
                    match serde_json::to_string(&summary.to_overview_json_value_now()) {
                        Ok(json) => Some(json),
                        Err(err) => {
                            tracing::warn!(
                                ?err,
                                "failed serializing ConversationSummaryUpdated payload"
                            );
                            None
                        }
                    };
            }
            ChatEvent::AttentionAlert { alert } => {
                w.text = Some(alert.preview.clone());
            }
            ChatEvent::ToolCall { .. }
            | ChatEvent::ApprovalRequest { .. }
            | ChatEvent::ApprovalWithdrawn { .. }
            | ChatEvent::UserQuestionRequested { .. }
            | ChatEvent::ToolResult { .. }
            | ChatEvent::ToolStream { .. }
            | ChatEvent::OperationProgress { .. }
            | ChatEvent::Stats(_)
            | ChatEvent::InferenceTelemetry(_)
            | ChatEvent::Done { .. }
            | ChatEvent::ContextCompacted { .. }
            | ChatEvent::TerminalBlockStarted { .. }
            | ChatEvent::TerminalOutputDelta { .. }
            | ChatEvent::TerminalBlockFinished { .. }
            | ChatEvent::EnsembleTurnCreated { .. }
            | ChatEvent::EnsembleBranchUpdated { .. }
            | ChatEvent::EnsembleTurnResolved { .. }
            | ChatEvent::UserNotice(_)
            | ChatEvent::LivePhaseChanged(_) => {}
        }
        w
    }

    /// Converts an [`flm_agent::inbox::AgentInboxMessage`] (such as `AsyncToolCompleted`) into a
    /// [`WireTurnEvent`] without marking the active turn failed (`L81.G`).
    #[must_use]
    pub fn from_inbox_message(msg: &flm_agent::inbox::AgentInboxMessage) -> Option<Self> {
        match msg {
            flm_agent::inbox::AgentInboxMessage::AsyncToolCompleted {
                task_id,
                tool_name,
                is_error,
                output_text,
                ..
            } => Some(Self {
                event_type: String::from("async_tool_completed"),
                turn_id: None,
                message_id: None,
                position: None,
                text: Some(output_text.clone()),
                call_id: Some(task_id.as_str().to_owned()),
                tool_name: Some(tool_name.clone()),
                arguments_json: None,
                config_preview: None,
                succeeded: Some(!*is_error),
                duration_ms: Some(0),
                removed_messages: None,
                prompt_tokens: None,
                completion_tokens: None,
                tokens_per_second: None,
                ttft_ms: None,
                inter_token_latency_ms: None,
                peak_rss_bytes: None,
                peak_vram_bytes: None,
                model_id: None,
                tool_calls_count: None,
                dropped_events: None,
                since_seq: None,
                pending_async: Some(false),
                async_task_id: Some(task_id.as_str().to_owned()),
                permission: None,
                options: Vec::new(),
                allow_multiple: None,
                is_multi_select: None,
                allow_free_text: None,
                timeout_ms: None,
                context_why: None,
                summary: None,
                summary_preview: None,
                before_tokens: None,
                after_tokens: None,
                reclaimed_bytes: None,
                evicted_turns: None,
                preserved_bookmarks_count: None,
                preserved_user_prompts_count: None,
                conflicted_paths: Vec::new(),
                is_stderr: None,
                block_id: None,
                origin: None,
                command: None,
                cwd: None,
                seq: None,
                status: None,
                diagnostic_slices: Vec::new(),
                runtime_family: None,
                phase_kind: None,
                badge_label: None,
                family_badge_label: None,
                composite_badge_label: None,
                cli_line: None,
                is_degraded_or_retrying: None,
                retry_attempt: None,
                max_retry_attempts: None,
                next_retry_in_ms: None,
            }),
            _ => None,
        }
    }

    /// Wire JSON that one turn-stream item carries to Dart for `ev`.
    ///
    /// `None` only if serialization fails; the stream then skips that event with a warning.
    #[must_use]
    pub fn json_for(ev: &ChatEvent) -> Option<String> {
        Self::json_for_with_model(ev, None)
    }

    /// Wire JSON for `ev`, overriding `Stats`/`Done` `model_id` (and zeroing GPU VRAM for
    /// OS-system / cloud turns) when the active turn reported an explicit `turn_model_id`.
    #[must_use]
    pub fn json_for_with_model(ev: &ChatEvent, turn_model_id: Option<&str>) -> Option<String> {
        let mut wire = Self::from_chat_event(ev);
        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Stats(_))
            && let Some(mid) = turn_model_id.map(str::trim).filter(|m| !m.is_empty())
        {
            wire.model_id = Some(mid.to_owned());
            if flm_config::is_os_system_model_id(mid) || flm_config::has_cloud_model_prefix(mid) {
                wire.peak_vram_bytes = None;
            }
        }
        match serde_json::to_string(&wire) {
            Ok(json) => Some(json),
            Err(err) => {
                tracing::warn!(
                    target: crate::names::TARGET_FLM_FFI,
                    event_type = wire.event_type,
                    "failed to serialize WireTurnEvent to JSON: {err}"
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use flm_chat::{
        BranchId, ConversationId, ConversationLiveState, ConversationSummary, PresetId,
        UnreadBadgeKind,
    };

    use super::*;

    #[test]
    fn test_wire_turn_event_conversation_summary_updated_includes_enriched_json() {
        let summary = ConversationSummary {
            id: ConversationId::new("c_wire_1"),
            title: "Subagent Swarm Run".to_owned(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_100,
            message_count: 6,
            active_branch: BranchId::new("main"),
            preset: PresetId::new("default"),
            last_activity_at_ms: 1_700_000_100_000,
            is_pinned: false,
            is_archived: false,
            live_state: ConversationLiveState::Waiting {
                reason: "Waiting for 3 subagents".to_owned(),
                subagents_running: 3,
            },
            unread_badge: UnreadBadgeKind::None,
            unread_turn_count: 0,
            last_read_at_ms: 0,
            last_message_preview: Some("Dispatched 3 parallel auditors".to_owned()),
            last_read_message_id: None,
            total_prompt_tokens: 512,
            total_completion_tokens: 128,
            tokens_per_second: 45,
            ttft_ms: 90,
        };

        let wire = WireTurnEvent::from_chat_event(&ChatEvent::ConversationSummaryUpdated {
            summary: Box::new(summary),
        });

        assert_eq!(wire.event_type, "conversation_summary_updated");
        assert_eq!(wire.text.as_deref(), Some("Subagent Swarm Run"));
        assert_eq!(
            wire.summary_preview.as_deref(),
            Some("Dispatched 3 parallel auditors")
        );
        let parsed: serde_json::Value = serde_json::from_str(
            wire.arguments_json
                .as_deref()
                .expect("enriched summary json"),
        )
        .expect("valid json");
        assert_eq!(
            parsed
                .get("live_status_label")
                .and_then(serde_json::Value::as_str),
            Some("Waiting for 3 subagents")
        );
        assert!(
            parsed
                .get("last_message_ago")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|s| !s.is_empty())
        );
    }
}
