//! Two-Stage `HEARTBEAT.md` Proactive Loop (`Stage 0` `Monty` / `Tiny` Gatekeeper -> `Stage 1` `AgentInbox`) (`Track L138.B.1`).
//!
//! Enforces `docs/design/personal_assistant_and_channels.md` §1.1 and §3.1:
//! - Respects `HeartbeatConfig::enabled`, `interval_secs`, and `quiet_hours_utc` (suppressing ticks during quiet hours).
//! - **Stage 0A (`gatekeeper_script`, `.flm/heartbeat.py`)**: Executes inside the `< 2 MiB` `Monty` Python sandbox
//!   (`flm_agent::tools::PythonTool`) with **0 LLM tokens** (`main_model_calls == 0`, `tiny_model_calls == 0`).
//! - **Stage 0B (`checklist_path`, `.flm/HEARTBEAT.md`)**: Routes through `SmartTierScheduler` onto
//!   `ModelTierSlot::Tiny` (`max_tokens = 64`) with **0 main-model calls** (`main_model_calls == 0`).
//! - **Stage 1 (`AgentInbox` Escalation)**: Wakes `AgentInbox` **only** when Stage 0 returns `status == "wake"` or `action == "wake"`.

use std::path::{Path, PathBuf};

use flm_agent::{
    AgentInbox, AgentInboxMessage, ExecutionControlHandle, GenerateRequest, InferenceBackend,
    Message, SteerMode, TokenCount, TokenEvent, Tool as _,
    tools::{FsSandbox, MemoryValue, PythonTool, PythonToolArgs, PythonToolResult},
};
use flm_common::tiers::ModelTierSlot;
#[cfg(feature = "local-inference")]
use flm_common::tiers::{ActiveTierRoster, RecommendedThinkingMode, TurnRoutingDirective};
pub(super) use flm_config::{
    HeartbeatAction, HeartbeatConfig, HeartbeatStage0Mode, HeartbeatStage0Output,
    HeartbeatTickOutcome, InboxMessage, InboxPriority,
};
#[cfg(feature = "local-inference")]
use flm_runtime::tier_scheduler::{SchedulerRuntimeSnapshot, SmartTierScheduler};

use super::{SCHEDULED_SCRIPTS_OWNER_RUN_ID, ScriptScheduler};
use crate::{ChatApp, ChatError};

/// Sender identifier used when Stage 1 pushes a wakeup into [`AgentInbox`].
pub(super) const HEARTBEAT_INBOX_SENDER: &str = "heartbeat";
/// Subject / model identifier used when Stage 1 pushes a wakeup into [`AgentInbox`].
pub(super) const HEARTBEAT_INBOX_SUBJECT: &str = "heartbeat_wake";
/// Hard token generation cap for Stage 0B `ModelTierSlot::Tiny` checklist triage (`64` tokens).
pub(super) const HEARTBEAT_TINY_MAX_TOKENS: u32 = 64;

#[cfg(all(feature = "local-inference", target_os = "macos"))]
const HEARTBEAT_PLATFORM_TINY_FALLBACK_ID: &str = flm_config::OS_MODEL_ID_APPLE_MACOS;
#[cfg(all(feature = "local-inference", target_os = "ios"))]
const HEARTBEAT_PLATFORM_TINY_FALLBACK_ID: &str = flm_config::OS_MODEL_ID_APPLE_IOS;
#[cfg(all(feature = "local-inference", target_os = "android"))]
const HEARTBEAT_PLATFORM_TINY_FALLBACK_ID: &str = flm_config::OS_MODEL_ID_ANDROID_GEMINI_NANO;
#[cfg(all(
    feature = "local-inference",
    not(any(target_os = "macos", target_os = "ios", target_os = "android"))
))]
const HEARTBEAT_PLATFORM_TINY_FALLBACK_ID: &str = "tiny-checklist";
/// Maximum `< 2 MiB` RAM ceiling enforced for Stage 0A `Monty` Python gatekeeper scripts (`2,097,152` bytes).
pub(super) const HEARTBEAT_PYTHON_HEAP_CAP_BYTES: usize = 2 * 1024 * 1024;
/// Default escalation reason when Stage 0 returns `"wake"` without an explicit `"reason"` field.
pub(super) const DEFAULT_HEARTBEAT_WAKE_REASON: &str = "proactive heartbeat check requested wake";

/// Resolves a relative path against `workspace_root`, rejecting any path containing
/// `Component::ParentDir`, `Component::RootDir`, or `Component::Prefix(_)` so `gatekeeper_script`
/// and `checklist_path` remain confined to `workspace_root`.
#[must_use]
pub(super) fn resolve_heartbeat_asset_path(
    workspace_root: &Path,
    candidate: &Path,
) -> Option<PathBuf> {
    if candidate.as_os_str().is_empty() {
        return None;
    }
    for comp in candidate.components() {
        match comp {
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return None,
            std::path::Component::CurDir | std::path::Component::Normal(_) => {}
        }
    }
    Some(workspace_root.join(candidate))
}

/// Parses structured Stage 0 JSON (`{"action": "wake", "reason": "..."}`) or `WAKE:` prefix output
/// emitted by a scheduled Python gatekeeper script.
#[must_use]
pub fn parse_stage0_wakeup_output(raw: &str) -> (HeartbeatAction, String, Option<String>) {
    parse_heartbeat_stage0_json(raw, HeartbeatAction::Ok)
}

/// Parses a JSON string or value emitted by Stage 0A (Python) or Stage 0B (`Tiny` LLM) into `(HeartbeatAction, status_str, Option<reason>)`.
#[must_use]
pub(super) fn parse_heartbeat_stage0_json(
    raw: &str,
    default_non_wake: HeartbeatAction,
) -> (HeartbeatAction, String, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        let status = default_non_wake.as_str().to_owned();
        return (default_non_wake, status, None);
    }

    let json_slice = if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
    {
        &trimmed[start..=end]
    } else {
        trimmed
    };

    match serde_json::from_str::<serde_json::Value>(json_slice) {
        Ok(val) => return parse_heartbeat_stage0_value(&val, default_non_wake),
        Err(err) => {
            tracing::trace!(error = %err, "Stage 0 heartbeat output is plain text rather than JSON");
        }
    }

    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("\"wake\"") || lower.starts_with("wake:") {
        let reason = trimmed
            .strip_prefix("wake:")
            .or_else(|| trimmed.strip_prefix("WAKE:"))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| Some(trimmed.to_owned()));
        (HeartbeatAction::Wake, "wake".to_owned(), reason)
    } else {
        let status = default_non_wake.as_str().to_owned();
        (default_non_wake, status, None)
    }
}

fn parse_heartbeat_stage0_value(
    val: &serde_json::Value,
    default_non_wake: HeartbeatAction,
) -> (HeartbeatAction, String, Option<String>) {
    let action_or_status = val
        .get("action")
        .or_else(|| val.get("status"))
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());

    let reason = val
        .get("reason")
        .or_else(|| val.get("message"))
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    match action_or_status.as_deref() {
        Some("wake" | "alert" | "escalate") => (
            HeartbeatAction::Wake,
            "wake".to_owned(),
            Some(reason.unwrap_or_else(|| DEFAULT_HEARTBEAT_WAKE_REASON.to_owned())),
        ),
        Some("none") => (HeartbeatAction::None, "none".to_owned(), reason),
        Some("ok") => (HeartbeatAction::Ok, "ok".to_owned(), reason),
        Some(other) => (default_non_wake, other.to_owned(), reason),
        None => {
            let status = default_non_wake.as_str().to_owned();
            (default_non_wake, status, reason)
        }
    }
}

/// Executes Stage 0A (`.flm/heartbeat.py`) inside the `< 2 MiB` `Monty` Python sandbox (`0` LLM tokens).
///
/// # Errors
/// Returns [`ChatError`] if the Python sandbox execution fails or exceeds [`HEARTBEAT_PYTHON_HEAP_CAP_BYTES`].
pub(super) async fn run_stage0_python_gatekeeper(
    script_source: &str,
    workspace_root: Option<&Path>,
) -> Result<HeartbeatStage0Output, ChatError> {
    if script_source.len() > HEARTBEAT_PYTHON_HEAP_CAP_BYTES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "heartbeat Stage 0A Monty gatekeeper script exceeded 2 MiB ceiling ({} > {})",
                script_source.len(),
                HEARTBEAT_PYTHON_HEAP_CAP_BYTES
            ),
        });
    }

    let exec_ctrl = ExecutionControlHandle::new(HEARTBEAT_PYTHON_HEAP_CAP_BYTES);
    let mut py_tool = PythonTool::new()
        .with_execution_control(exec_ctrl)
        .with_session_store(flm_agent::tools::python::PythonSessionStore::new_isolated());
    if let Some(root) = workspace_root
        && root.is_dir()
    {
        match FsSandbox::new(root) {
            Ok(sandbox) => {
                py_tool = py_tool.with_sandbox(sandbox);
            }
            Err(err) => {
                tracing::warn!(
                    root = %root.display(),
                    error = %err,
                    "failed initializing FsSandbox for Stage 0A heartbeat gatekeeper"
                );
            }
        }
    }

    let args = PythonToolArgs::new(script_source.to_owned());
    let args_json = serde_json::to_value(&args)?;
    let raw_out = py_tool
        .execute(&args_json)
        .await
        .map_err(|err| ChatError::InvalidArgument {
            reason: format!("heartbeat Stage 0A Monty gatekeeper failed: {err}"),
        })?;
    let py_res: PythonToolResult = serde_json::from_value(raw_out)?;
    if py_res.peak_memory_bytes > HEARTBEAT_PYTHON_HEAP_CAP_BYTES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "heartbeat Stage 0A Monty gatekeeper exceeded 2 MiB heap ceiling ({} > {})",
                py_res.peak_memory_bytes, HEARTBEAT_PYTHON_HEAP_CAP_BYTES
            ),
        });
    }

    let (action, status, reason) = if matches!(py_res.result, MemoryValue::Null) {
        parse_heartbeat_stage0_json(&py_res.stdout, HeartbeatAction::Ok)
    } else {
        let result_val = serde_json::Value::from(py_res.result);
        if result_val.is_object() {
            parse_heartbeat_stage0_value(&result_val, HeartbeatAction::Ok)
        } else if let Some(s) = result_val.as_str() {
            parse_heartbeat_stage0_json(s, HeartbeatAction::Ok)
        } else {
            parse_heartbeat_stage0_json(&py_res.stdout, HeartbeatAction::Ok)
        }
    };

    Ok(HeartbeatStage0Output {
        action,
        status,
        reason,
        mode: HeartbeatStage0Mode::PythonGatekeeper,
        tiny_model_calls: 0,
        main_model_calls: 0,
        peak_memory_bytes: py_res.peak_memory_bytes,
    })
}

/// Plans `ModelTierSlot::Tiny` admission via [`SmartTierScheduler`] and evaluates the `HEARTBEAT.md` checklist (`max_tokens = 64`).
///
/// Consumes **0 main-model calls** (`main_model_calls == 0`).
///
/// # Errors
/// Returns [`ChatError`] if `SmartTierScheduler` admission planning or `Tiny` backend generation fails.
pub(super) async fn run_stage0_tiny_checklist(
    checklist_markdown: &str,
    tiny_backend: Option<&dyn InferenceBackend>,
) -> Result<HeartbeatStage0Output, ChatError> {
    let sanitized_checklist = flm_agent::sanitize_project_instructions(checklist_markdown);
    #[cfg(feature = "local-inference")]
    {
        let est_tokens = sanitized_checklist.len().div_euclid(4).max(1);

        let tiny_model_id = tiny_backend
            .map(InferenceBackend::model_id)
            .filter(|id| !id.trim().is_empty())
            .unwrap_or(HEARTBEAT_PLATFORM_TINY_FALLBACK_ID);
        let roster = ActiveTierRoster {
            tiny: Some(tiny_model_id.to_owned()),
            ..ActiveTierRoster::default()
        };
        let snapshot = SchedulerRuntimeSnapshot {
            roster,
            smart_scheduler_enabled: true,
            ..SchedulerRuntimeSnapshot::default()
        };
        let admission = SmartTierScheduler::plan_initial_admission(
            &snapshot,
            TurnRoutingDirective::PinTier {
                tier: ModelTierSlot::Tiny,
                thinking_override: Some(RecommendedThinkingMode::Off),
            },
            est_tokens,
        )
        .map_err(|reason| ChatError::InvalidArgument {
            reason: format!("SmartTierScheduler Tiny admission failed: {reason}"),
        })?;

        if admission.initial_tier != Some(ModelTierSlot::Tiny) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "expected ModelTierSlot::Tiny for Stage 0B checklist triage, got {:?}",
                    admission.initial_tier
                ),
            });
        }
    }

    if let Some(backend) = tiny_backend {
        return generate_stage0_tiny_from_backend(backend, &sanitized_checklist).await;
    }

    let (action, status, reason) =
        evaluate_deterministic_heartbeat_checklist(checklist_markdown.trim());
    Ok(HeartbeatStage0Output {
        action,
        status,
        reason,
        mode: HeartbeatStage0Mode::TinyChecklist,
        tiny_model_calls: 0,
        main_model_calls: 0,
        peak_memory_bytes: 0,
    })
}

async fn generate_stage0_tiny_from_backend(
    backend: &dyn InferenceBackend,
    sanitized_checklist: &str,
) -> Result<HeartbeatStage0Output, ChatError> {
    let prompt_text = format!(
        "Evaluate the following heartbeat checklist and respond ONLY with compact JSON \
         {{\"action\": \"none\" | \"wake\", \"reason\": \"...\"}}.\n\n{sanitized_checklist}"
    );
    let req = GenerateRequest {
        messages: vec![Message::user(prompt_text)],
        temperature: 0.0,
        max_tokens: Some(TokenCount::new(HEARTBEAT_TINY_MAX_TOKENS)),
        tool_choice: Some(flm_agent::ToolChoice::None),
        ..GenerateRequest::default()
    };
    let mut handle = backend
        .generate(req)
        .await
        .map_err(|err| ChatError::BackendError {
            details: format!("Stage 0B Tiny checklist backend error: {err}"),
        })?;
    let mut output_text = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(tok) => output_text.push_str(&tok),
            TokenEvent::Finish => break,
            TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } | TokenEvent::Reasoning(_) => {}
            TokenEvent::Error(err) => {
                return Err(ChatError::BackendError {
                    details: format!("Stage 0B Tiny checklist stream error: {err}"),
                });
            }
        }
    }
    let (action, status, reason) = parse_heartbeat_stage0_json(&output_text, HeartbeatAction::None);
    Ok(HeartbeatStage0Output {
        action,
        status,
        reason,
        mode: HeartbeatStage0Mode::TinyChecklist,
        tiny_model_calls: 1,
        main_model_calls: 0,
        peak_memory_bytes: 0,
    })
}

/// Deterministically evaluates a `HEARTBEAT.md` checklist when no `Tiny` model backend is attached (`0` model calls, `L138.G.2`).
///
/// - Returns `HeartbeatAction::Wake` when the checklist contains a JSON `{"action": "wake", "reason": "..."}` directive,
///   an unchecked `- [ ]` / `* [ ]` item containing `WAKE:`, `URGENT`, `ALERT`, or `ESCALATE`, or a standalone `WAKE:` / `URGENT:` / `ALERT:` line.
/// - Returns `HeartbeatAction::None` when all items are completed (`- [x]`), `HEARTBEAT_OK`, or non-urgent.
#[must_use]
fn evaluate_deterministic_heartbeat_checklist(
    checklist_markdown: &str,
) -> (HeartbeatAction, String, Option<String>) {
    let trimmed_all = checklist_markdown.trim();
    if trimmed_all.is_empty() || trimmed_all.eq_ignore_ascii_case("HEARTBEAT_OK") {
        return (HeartbeatAction::None, "none".to_owned(), None);
    }

    if trimmed_all.contains('{') && trimmed_all.contains('}') {
        let (act, st, rsn) = parse_heartbeat_stage0_json(trimmed_all, HeartbeatAction::None);
        if act.should_wake() {
            return (act, st, rsn);
        }
    }

    for line in trimmed_all.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.eq_ignore_ascii_case("HEARTBEAT_OK")
            || trimmed.starts_with("- [x]")
            || trimmed.starts_with("- [X]")
            || trimmed.starts_with("* [x]")
            || trimmed.starts_with("* [X]")
        {
            continue;
        }

        if let Some(unchecked_item) = trimmed
            .strip_prefix("- [ ]")
            .or_else(|| trimmed.strip_prefix("* [ ]"))
            .map(str::trim)
        {
            if unchecked_item.is_empty() {
                continue;
            }
            if unchecked_item.contains('{') && unchecked_item.contains('}') {
                let (act, st, rsn) =
                    parse_heartbeat_stage0_json(unchecked_item, HeartbeatAction::None);
                if act.should_wake() {
                    return (act, st, rsn);
                }
            }
            let lower_item = unchecked_item.to_ascii_lowercase();
            if lower_item.contains("wake:")
                || lower_item.starts_with("wake ")
                || lower_item.contains("urgent")
                || lower_item.contains("alert")
                || lower_item.contains("escalate")
            {
                return (
                    HeartbeatAction::Wake,
                    "wake".to_owned(),
                    Some(unchecked_item.to_owned()),
                );
            }
            continue;
        }

        let lower_line = trimmed.to_ascii_lowercase();
        if lower_line.starts_with("wake:")
            || lower_line.starts_with("urgent:")
            || lower_line.starts_with("alert:")
        {
            return (
                HeartbeatAction::Wake,
                "wake".to_owned(),
                Some(trimmed.to_owned()),
            );
        }
    }

    (HeartbeatAction::None, "none".to_owned(), None)
}

fn resolve_effective_heartbeat_workspace_root(
    app: &ChatApp,
    config: &HeartbeatConfig,
    workspace_root: &Path,
) -> PathBuf {
    let has_heartbeat_asset = |root: &Path| -> bool {
        let gk = config
            .gatekeeper_script
            .as_deref()
            .and_then(|p| resolve_heartbeat_asset_path(root, p))
            .is_some_and(|p| p.is_file());
        let cl = config
            .checklist_path
            .as_deref()
            .and_then(|p| resolve_heartbeat_asset_path(root, p))
            .is_some_and(|p| p.is_file());
        gk || cl
    };

    if has_heartbeat_asset(workspace_root) {
        return workspace_root.to_path_buf();
    }
    let workdir = app.workdir();
    if has_heartbeat_asset(&workdir) {
        return workdir;
    }
    if let Some(vault_dir) = app.memory_store().vault_dir()
        && let Some(flm_dir) = vault_dir.parent()
        && let Some(ws_parent) = flm_dir.parent()
        && has_heartbeat_asset(ws_parent)
    {
        return ws_parent.to_path_buf();
    }
    workspace_root.to_path_buf()
}

/// Pushes a high-priority Stage 1 escalation [`InboxMessage`] into `inbox` (`from: "heartbeat"`, `subject: "heartbeat_wake"`).
#[must_use]
pub(super) fn escalate_stage1_to_inbox(
    inbox: &AgentInbox,
    target_conversation_id: &str,
    reason: &str,
    now_ms: u64,
) -> (InboxMessage, String) {
    let target = if target_conversation_id.trim().is_empty() {
        flm_config::DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID
    } else {
        target_conversation_id.trim()
    };
    let clean_reason = if reason.trim().is_empty() {
        DEFAULT_HEARTBEAT_WAKE_REASON.to_owned()
    } else {
        reason.trim().to_owned()
    };

    let structured = InboxMessage {
        from: HEARTBEAT_INBOX_SENDER.to_owned(),
        subject: HEARTBEAT_INBOX_SUBJECT.to_owned(),
        body: clean_reason.clone(),
        priority: InboxPriority::High,
        target_conversation_id: target.to_owned(),
    };

    let agent_msg = AgentInboxMessage::PeerAgentMessage {
        sender_id: HEARTBEAT_INBOX_SENDER.to_owned(),
        sender_model_id: HEARTBEAT_INBOX_SUBJECT.to_owned(),
        mode: SteerMode::Interrupt,
        interrupt: true,
        content: clean_reason,
    };

    let durable_id = inbox.deliver(target.to_owned(), agent_msg.clone(), now_ms);
    if target != SCHEDULED_SCRIPTS_OWNER_RUN_ID {
        let owner_msg_id = inbox.deliver(SCHEDULED_SCRIPTS_OWNER_RUN_ID, agent_msg, now_ms);
        tracing::trace!(%owner_msg_id, "mirrored scheduled script notification to owner inbox");
    }

    (structured, durable_id)
}

async fn run_stage0_for_workspace(
    config: &HeartbeatConfig,
    workspace_root: &Path,
    tiny_backend: Option<&dyn InferenceBackend>,
) -> Result<HeartbeatStage0Output, ChatError> {
    let gatekeeper_file = config
        .gatekeeper_script
        .as_deref()
        .and_then(|p| resolve_heartbeat_asset_path(workspace_root, p))
        .filter(|p| p.is_file());

    let checklist_file = config
        .checklist_path
        .as_deref()
        .and_then(|p| resolve_heartbeat_asset_path(workspace_root, p))
        .filter(|p| p.is_file());

    if let Some(script_path) = gatekeeper_file {
        let source = std::fs::read_to_string(&script_path)?;
        run_stage0_python_gatekeeper(&source, Some(workspace_root)).await
    } else if let Some(md_path) = checklist_file {
        let markdown = std::fs::read_to_string(&md_path)?;
        run_stage0_tiny_checklist(&markdown, tiny_backend).await
    } else {
        Ok(HeartbeatStage0Output {
            action: HeartbeatAction::Ok,
            status: "ok".to_owned(),
            reason: None,
            mode: HeartbeatStage0Mode::NoOp,
            tiny_model_calls: 0,
            main_model_calls: 0,
            peak_memory_bytes: 0,
        })
    }
}

impl ScriptScheduler {
    /// Evaluates a single two-stage heartbeat tick at `now_ms` against `workspace_root` (`L138.B.1`).
    ///
    /// - Returns immediately with `0` model calls when `!config.enabled` or when `now_ms` falls inside `config.quiet_hours_utc`.
    /// - Executes Mode A (`gatekeeper_script` in `< 2 MiB` `Monty` Python sandbox) if the script exists on disk.
    /// - Otherwise executes Mode B (`checklist_path` on `ModelTierSlot::Tiny` via `SmartTierScheduler`) if the checklist exists on disk.
    /// - Escalates to `self.inbox()` **only** when Stage 0 returns `HeartbeatAction::Wake`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or executing the gatekeeper script / checklist fails.
    pub async fn evaluate_heartbeat_tick(
        &self,
        config: &HeartbeatConfig,
        workspace_root: &Path,
        now_ms: u64,
        tiny_backend: Option<&dyn InferenceBackend>,
    ) -> Result<HeartbeatTickOutcome, ChatError> {
        if !config.enabled {
            return Ok(HeartbeatTickOutcome {
                enabled: false,
                suppressed_by_quiet_hours: false,
                stage0: None,
                escalated_to_inbox: false,
                inbox_message: None,
                durable_msg_id: None,
                tiny_model_calls: 0,
                main_model_calls: 0,
            });
        }

        if config.is_quiet_at_unix_ms(now_ms) {
            return Ok(HeartbeatTickOutcome {
                enabled: true,
                suppressed_by_quiet_hours: true,
                stage0: None,
                escalated_to_inbox: false,
                inbox_message: None,
                durable_msg_id: None,
                tiny_model_calls: 0,
                main_model_calls: 0,
            });
        }

        let stage0 = run_stage0_for_workspace(config, workspace_root, tiny_backend).await?;
        let tiny_model_calls = stage0.tiny_model_calls;
        let main_model_calls = stage0.main_model_calls;

        if stage0.action.should_wake() {
            let reason = stage0
                .reason
                .as_deref()
                .unwrap_or(DEFAULT_HEARTBEAT_WAKE_REASON);
            let (inbox_msg, durable_id) = escalate_stage1_to_inbox(
                self.inbox(),
                &config.target_conversation_id,
                reason,
                now_ms,
            );
            Ok(HeartbeatTickOutcome {
                enabled: true,
                suppressed_by_quiet_hours: false,
                stage0: Some(stage0),
                escalated_to_inbox: true,
                inbox_message: Some(inbox_msg),
                durable_msg_id: Some(durable_id),
                tiny_model_calls,
                main_model_calls,
            })
        } else {
            Ok(HeartbeatTickOutcome {
                enabled: true,
                suppressed_by_quiet_hours: false,
                stage0: Some(stage0),
                escalated_to_inbox: false,
                inbox_message: None,
                durable_msg_id: None,
                tiny_model_calls,
                main_model_calls,
            })
        }
    }

    /// Evaluates a periodic heartbeat tick for `app` only when `interval_secs` has elapsed since
    /// `last_heartbeat_ms` (preventing 1 Hz floods in the scheduler ticker loop).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `ProtectedConfigSnapshot` verification or Stage 0 evaluation fails.
    pub async fn evaluate_heartbeat_if_due_for_app(
        &self,
        app: &ChatApp,
        workspace_root: &Path,
        now_ms: u64,
    ) -> Result<HeartbeatTickOutcome, ChatError> {
        let mut cfg = app.config_snapshot();
        if !cfg.heartbeat.enabled && app.inner().config.agent_config.heartbeat.enabled {
            cfg.heartbeat = app.inner().config.agent_config.heartbeat.clone();
        }
        if !cfg.heartbeat.enabled {
            return Ok(HeartbeatTickOutcome {
                enabled: false,
                suppressed_by_quiet_hours: false,
                stage0: None,
                escalated_to_inbox: false,
                inbox_message: None,
                durable_msg_id: None,
                tiny_model_calls: 0,
                main_model_calls: 0,
            });
        }
        let interval_ms = cfg
            .heartbeat
            .interval_secs
            .saturating_mul(super::MS_PER_SECOND);
        if let Some(last_ms) = *super::lock_ignoring_poison(&self.last_heartbeat_ms)
            && now_ms < last_ms.saturating_add(interval_ms)
        {
            return Ok(HeartbeatTickOutcome {
                enabled: true,
                suppressed_by_quiet_hours: false,
                stage0: None,
                escalated_to_inbox: false,
                inbox_message: None,
                durable_msg_id: None,
                tiny_model_calls: 0,
                main_model_calls: 0,
            });
        }
        match self
            .evaluate_heartbeat_for_app(app, workspace_root, now_ms)
            .await
        {
            Ok(outcome) => {
                if !outcome.suppressed_by_quiet_hours {
                    *super::lock_ignoring_poison(&self.last_heartbeat_ms) = Some(now_ms);
                }
                Ok(outcome)
            }
            Err(err) => {
                *super::lock_ignoring_poison(&self.last_heartbeat_ms) = Some(now_ms);
                tracing::warn!(
                    now_ms,
                    interval_secs = cfg.heartbeat.interval_secs,
                    error = %err,
                    "Heartbeat Stage 0 evaluation failed; advancing last_heartbeat_ms to enforce interval backoff"
                );
                Err(err)
            }
        }
    }

    /// Evaluates a two-stage heartbeat tick for `app`, capturing [`flm_agent::security::ProtectedConfigSnapshot`]
    /// before execution and verifying immutability after execution, and mirroring any Stage 1 wakeup
    /// into `app.agent_inbox()` (`L138.B.1`, `L138.G.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `ProtectedConfigSnapshot` verification or Stage 0 evaluation fails.
    pub async fn evaluate_heartbeat_for_app(
        &self,
        app: &ChatApp,
        workspace_root: &Path,
        now_ms: u64,
    ) -> Result<HeartbeatTickOutcome, ChatError> {
        let live_cfg_before = app.config_snapshot();
        let protected = flm_agent::security::ProtectedConfigSnapshot::from_config(&live_cfg_before);
        let mut cfg = live_cfg_before;
        if !cfg.heartbeat.enabled && app.inner().config.agent_config.heartbeat.enabled {
            cfg.heartbeat = app.inner().config.agent_config.heartbeat.clone();
        }

        let effective_root =
            resolve_effective_heartbeat_workspace_root(app, &cfg.heartbeat, workspace_root);
        let tiny_backend = cfg
            .model_tiers
            .active
            .get(ModelTierSlot::Tiny)
            .and_then(|tiny_id| {
                app.inner()
                    .backend_router
                    .registered_backend_for_model(tiny_id)
            })
            .filter(|backend| {
                let mid = backend.model_id().trim();
                !mid.is_empty() && mid != crate::names::MODEL_ID_UNCONFIGURED
            });
        let outcome = self
            .evaluate_heartbeat_tick(
                &cfg.heartbeat,
                &effective_root,
                now_ms,
                tiny_backend.as_deref(),
            )
            .await?;

        let live_cfg_after = app.config_snapshot();
        protected
            .verify_unmodified(&live_cfg_after)
            .map_err(|err| ChatError::InvalidArgument {
                reason: err.to_string(),
            })?;

        if outcome.escalated_to_inbox
            && let Some(ref msg) = outcome.inbox_message
            && !std::ptr::eq(self.inbox(), app.agent_inbox())
        {
            let (_structured, _app_msg_id) = escalate_stage1_to_inbox(
                app.agent_inbox(),
                &msg.target_conversation_id,
                &msg.body,
                now_ms,
            );
            if msg.target_conversation_id != flm_config::DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID {
                let (_default_structured, _default_msg_id) = escalate_stage1_to_inbox(
                    app.agent_inbox(),
                    flm_config::DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
                    &msg.body,
                    now_ms,
                );
            }
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_heartbeat_asset_path_rejects_traversal_and_root_paths() {
        let root = Path::new("/tmp/workspace");
        assert_eq!(
            resolve_heartbeat_asset_path(root, Path::new(".flm/heartbeat.py")),
            Some(PathBuf::from("/tmp/workspace/.flm/heartbeat.py"))
        );
        assert_eq!(
            resolve_heartbeat_asset_path(root, Path::new("./.flm/HEARTBEAT.md")),
            Some(PathBuf::from("/tmp/workspace/./.flm/HEARTBEAT.md"))
        );
        assert_eq!(resolve_heartbeat_asset_path(root, Path::new("")), None);
        assert_eq!(
            resolve_heartbeat_asset_path(root, Path::new("../outside.py")),
            None
        );
        assert_eq!(
            resolve_heartbeat_asset_path(root, Path::new(".flm/../../etc/passwd")),
            None
        );
        assert_eq!(
            resolve_heartbeat_asset_path(root, Path::new("/etc/passwd")),
            None
        );
    }
}
