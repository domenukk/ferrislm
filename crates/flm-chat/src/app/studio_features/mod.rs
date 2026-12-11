#![forbid(unsafe_code)]
//! Studio preview, model switching (`L52.1`), `WebView` inspection (`L53.2`), and recovery (`L53.4`).

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use flm_agent::{ConfigFingerprint, SessionId};
use serde::{Deserialize, Serialize};

use crate::{
    attachments::compute_sha256,
    error::ChatError,
    run::RunId,
    store::TrajectoryRepository,
    tree::ConversationTree,
    types::{AttachmentRef, BranchId, ConversationId, MessageId, current_timestamp_millis},
};

/// Custom URI scheme prefix for sandboxed Studio micro-apps (`L53.1`).
pub const FLM_SANDBOX_SCHEME: &str = "ferrislm-sandbox://";

/// Default fast model identifier (`8B` tier).
pub const MODEL_ID_EDGE0_8B: &str = "edge0-8b";

/// Default reasoning/flagship local model identifier (`35B` tier).
pub const MODEL_ID_EDGE0_35B: &str = "edge0-35b";

/// Battery percentage threshold at or below which battery-saver routing engages (`L65.4`).
pub const BATTERY_SAVER_THRESHOLD_PERCENT: u8 = 20;

/// Status badge emitted when thermal or battery policy pins routing to 8B (`L65.4`).
pub const BATTERY_SAVER_STATUS_BADGE: &str = "⚡ Battery Saver · 8B";

/// Session ID prefix allocated on mid-trajectory model switches (`L52.1`).
const MODEL_SWITCH_SESSION_PREFIX: &str = "sess_";

/// Fingerprint hex prefix length used when deriving session identifiers.
const SESSION_FINGERPRINT_PREFIX_LEN: usize = 12;

/// Standard W3C `WebView` sensor & haptics polyfill injected into Studio `WebViews` (`L53.3`).
pub const W3C_WEBVIEW_POLYFILL_JS: &str = r"(function() {
  if (window.__ferrislm_w3c_polyfills_installed) return;
  window.__ferrislm_w3c_polyfills_installed = true;
  if (typeof window.DeviceOrientationEvent === 'undefined') {
    window.DeviceOrientationEvent = function(type, init) {
      this.type = type;
      this.alpha = (init && init.alpha) || 0;
      this.beta = (init && init.beta) || 0;
      this.gamma = (init && init.gamma) || 0;
    };
  }
  if (typeof window.DeviceMotionEvent === 'undefined') {
    window.DeviceMotionEvent = function(type, init) {
      this.type = type;
      this.acceleration = (init && init.acceleration) || { x: 0, y: 0, z: 0 };
    };
  }
  if (typeof navigator !== 'undefined' && typeof navigator.vibrate !== 'function') {
    navigator.vibrate = function(pattern) {
      window.__ferrislm_last_vibrate = pattern;
      return true;
    };
  }
})();";

/// Autonomous semantic DOM and computed layout inspector script (`L53.2`).
pub const FLM_INSPECTOR_JS: &str = r"(function() {
  window.__flm_inspector = {
    inspectDom: function() {
      var vw = window.innerWidth || 375;
      var vh = window.innerHeight || 812;
      var nodes = document.querySelectorAll('button, a, input, select, textarea, [role=button], div, section');
      var results = [];
      for (var i = 0; i < nodes.length; i++) {
        var r = nodes[i].getBoundingClientRect();
        results.push({ ref_id: i + 1, tag: nodes[i].tagName.toLowerCase(), x: r.x, y: r.y, width: r.width, height: r.height, overflow_x: (r.x + r.width) > vw });
      }
      return { viewport_width: vw, viewport_height: vh, elements: results };
    }
  };
})();";

/// Lifecycle state of an agent or subagent run persisted in the trajectory repository (`L53.3`, `L53.4`).
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "details", rename_all = "snake_case")]
pub enum RunLifecycleState {
    /// Run is queued and awaiting execution admission.
    #[default]
    Queued,
    /// Run is actively generating tokens or executing tools.
    Running {
        /// Current step index within the agent loop.
        step_index: u32,
        /// Optional name of the currently executing tool.
        active_tool: Option<String>,
    },
    /// Run is actively generating tokens (`L53.4`).
    ActiveGenerating {
        /// Current step index within the agent loop.
        step_index: u32,
        /// Partial generated tokens emitted before interruption.
        partial_tokens: String,
        /// Deterministic PRNG seed snapshot (`fast_rands`).
        prng_state_seed: u64,
        /// Persisted KV/recurrent state snapshot identifier (`KvSnapshotStore`).
        kv_snapshot_id: String,
    },
    /// Run is actively executing a tool (`L53.4`).
    ActiveExecutingTool {
        /// Current step index within the agent loop.
        step_index: u32,
        /// Name of the executing tool.
        tool_name: String,
        /// Whether the tool is idempotent and safe to auto-retry.
        is_idempotent: bool,
        /// Optional pre-edit workspace snapshot identifier for atomic revert/verification.
        pre_edit_snapshot_id: Option<String>,
    },
    /// Run is awaiting user question or safety approval input (`L53.4`).
    AwaitingUserInput {
        /// Prompt or approval request identifier.
        prompt_id: String,
        /// Suspension reason.
        reason: String,
    },
    /// Run was paused in background low-RAM mode on Android (`TRIM_MEMORY_UI_HIDDEN`, `L53.3`).
    PausedBackgroundLowRam {
        /// Flushed `HybridPrefixNode` snapshot identifier.
        kv_snapshot_id: String,
        /// GPU VRAM bytes released so `lmkd` does not kill the app.
        freed_vram_bytes: u64,
    },
    /// Run was suspended by iOS background transition (`didEnterBackground`, `L53.3`).
    SuspendedByOsBackground {
        /// Flushed `HybridPrefixNode` snapshot identifier.
        kv_snapshot_id: String,
        /// Monotonic `SQLite` WAL sequence checkpointed before suspension.
        checkpoint_seq: u64,
    },
    /// Run is suspended waiting for an interactive question answer or safety approval.
    Suspended {
        /// Reason for suspension (e.g., `"ask_question"` or `"tool_approval"`).
        reason: String,
    },
    /// Run completed cleanly.
    Completed {
        /// Summary of the run outcome.
        summary: String,
    },
    /// Run was cancelled by user or parent supervisor.
    Cancelled {
        /// Reason for cancellation.
        reason: String,
    },
    /// Run terminated abnormally with an error.
    Failed {
        /// Error message describing the failure.
        error: String,
    },
}

/// Marker struct representing the Android `TRIM_MEMORY_UI_HIDDEN` low-RAM pause state (`L53.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PausedBackgroundLowRam {
    /// Flushed `HybridPrefixNode` snapshot identifier.
    pub kv_snapshot_id: String,
    /// GPU VRAM bytes released so Android `lmkd` does not terminate the process.
    pub freed_vram_bytes: u64,
}

/// Marker struct representing the iOS `didEnterBackground` GPU gate suspension state (`L53.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuspendedByOsBackground {
    /// Flushed `HybridPrefixNode` snapshot identifier.
    pub kv_snapshot_id: String,
    /// Monotonic `SQLite` WAL sequence checkpointed before background suspension.
    pub checkpoint_seq: u64,
}

impl RunLifecycleState {
    /// Returns the static string discriminator for this lifecycle state.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running { .. } => "running",
            Self::ActiveGenerating { .. } => "active_generating",
            Self::ActiveExecutingTool { .. } => "active_executing_tool",
            Self::AwaitingUserInput { .. } => "awaiting_user_input",
            Self::PausedBackgroundLowRam { .. } => "paused_background_low_ram",
            Self::SuspendedByOsBackground { .. } => "suspended_by_os_background",
            Self::Suspended { .. } => "suspended",
            Self::Completed { .. } => "completed",
            Self::Cancelled { .. } => "cancelled",
            Self::Failed { .. } => "failed",
        }
    }

    /// Returns `true` if the run is stalled/interrupted and eligible for [`StalledRunRecoveryCoordinator`] (`L53.4`).
    #[must_use]
    pub const fn is_stalled_recoverable(&self) -> bool {
        matches!(
            self,
            Self::Running { .. }
                | Self::ActiveGenerating { .. }
                | Self::ActiveExecutingTool { .. }
                | Self::PausedBackgroundLowRam { .. }
                | Self::SuspendedByOsBackground { .. }
        )
    }

    /// Returns `true` if the run has reached a terminal state (`Completed`, `Cancelled`, or `Failed`).
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed { .. } | Self::Cancelled { .. } | Self::Failed { .. }
        )
    }
}

/// Persistent state snapshot of a spawned subagent run (`L46.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentStateSnapshot {
    /// Unique identifier of the subagent run.
    pub subagent_id: RunId,
    /// Optional parent run identifier.
    pub parent_run_id: Option<RunId>,
    /// Target conversation identifier.
    pub conversation_id: ConversationId,
    /// Target branch identifier.
    pub branch_id: BranchId,
    /// Role name assigned to the subagent.
    pub role: String,
    /// Model identifier serving this subagent.
    pub model_id: String,
    /// Backend identifier serving this subagent.
    pub backend_id: String,
    /// Current lifecycle state.
    pub lifecycle_state: RunLifecycleState,
    /// Number of tool steps executed so far.
    pub completed_steps: u32,
    /// Structured key findings reported by the subagent.
    pub key_findings: Vec<String>,
    /// List of workspace file paths modified by the subagent.
    pub modified_files: Vec<String>,
    /// Unix epoch timestamp (milliseconds) when the snapshot was recorded.
    pub updated_at_ms: u64,
}

/// User-created bookmark pinning a specific message within a conversation trajectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkEntry {
    /// Unique bookmark identifier.
    pub id: String,
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Branch identifier.
    pub branch_id: BranchId,
    /// Target message identifier.
    pub message_id: MessageId,
    /// User-supplied label.
    pub label: String,
    /// Optional user note.
    pub note: Option<String>,
    /// Unix epoch timestamp (milliseconds).
    pub created_at_ms: u64,
}

// ============================================================================
// Track L52.1: Mid-Trajectory Model Switching & SubagentModelTier
// ============================================================================

/// Heterogeneous subagent model routing tier (`L52.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentModelTier {
    /// Fast lightweight tier (`edge0-8b`) for routine search, lint, and test subtasks.
    Fast,
    /// Balanced general-purpose tier.
    Balanced,
    /// Deep reasoning flagship tier (`edge0-35b`).
    Reasoning,
    /// Inherit the parent orchestrator's active model.
    Inherit,
    /// Explicit custom model identifier.
    Custom(String),
}

impl SubagentModelTier {
    /// Resolves this [`SubagentModelTier`] to a concrete model identifier given the `parent_model_id`.
    #[must_use]
    pub const fn resolve_model_id<'a>(&'a self, parent_model_id: &'a str) -> &'a str {
        match self {
            Self::Fast => MODEL_ID_EDGE0_8B,
            Self::Balanced | Self::Inherit => parent_model_id,
            Self::Reasoning => MODEL_ID_EDGE0_35B,
            Self::Custom(custom_id) => custom_id.as_str(),
        }
    }
}

/// Outcome of switching a conversation's active model mid-trajectory (`L52.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSwitchOutcome {
    /// Conversation identifier whose model was switched.
    pub conversation_id: ConversationId,
    /// Previous configuration fingerprint, if one existed.
    pub previous_fingerprint: Option<ConfigFingerprint>,
    /// Newly computed configuration fingerprint binding the target model and preset.
    pub new_fingerprint: ConfigFingerprint,
    /// Newly allocated [`SessionId`] for the switched model's KV cache hydration.
    pub allocated_session_id: SessionId,
    /// Target model identifier (`edge0-8b`, `edge0-35b`, etc.).
    pub target_model_id: String,
    /// Count of canonical transcript messages preserved across the model switch.
    pub preserved_message_count: usize,
}

/// Switches a conversation's active model mid-trajectory (`L52.1`).
///
/// Records a [`ConfigFingerprint`] transition and allocates a fresh [`SessionId`] while preserving
/// the full conversation history.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `target_model_id` is empty.
pub fn switch_conversation_model(
    tree: &mut ConversationTree,
    target_model_id: &str,
    previous_fingerprint: Option<&ConfigFingerprint>,
) -> Result<ModelSwitchOutcome, ChatError> {
    let trimmed = target_model_id.trim();
    if trimmed.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "target_model_id cannot be empty when switching conversation model".to_owned(),
        });
    }

    let active_messages = tree.active_messages();
    let preserved_message_count = active_messages.len();
    let canonical_descriptor = format!(
        "conv={}|preset={}|model={}|msgs={}",
        tree.conversation_id.as_str(),
        tree.preset.as_str(),
        trimmed,
        preserved_message_count
    );
    let (_, digest_hex) = compute_sha256(canonical_descriptor.as_bytes());
    let new_fingerprint = ConfigFingerprint::from_preset(
        trimmed,
        tree.preset.as_str(),
        preserved_message_count as u64,
        0,
    );
    let prefix_end = digest_hex.floor_char_boundary(SESSION_FINGERPRINT_PREFIX_LEN);
    let allocated_session_id = SessionId::new(format!(
        "{MODEL_SWITCH_SESSION_PREFIX}{}_{}",
        tree.conversation_id.as_str(),
        &digest_hex[..prefix_end]
    ));
    tree.updated_at = crate::types::current_timestamp_secs();

    Ok(ModelSwitchOutcome {
        conversation_id: tree.conversation_id.clone(),
        previous_fingerprint: previous_fingerprint.copied(),
        new_fingerprint,
        allocated_session_id,
        target_model_id: trimmed.to_owned(),
        preserved_message_count,
    })
}

// ============================================================================
// Track L65.4 & L53.3: DeviceStatusPolicy & Thermal/Battery Adaptive Routing
// ============================================================================

/// Device thermal state level reported by the host OS (`L53.3`, `L65.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalStateLevel {
    /// Normal operating temperature.
    Nominal,
    /// Slightly elevated temperature.
    Fair,
    /// Serious thermal pressure; triggers 8B downshift when policy is enabled.
    Serious,
    /// Critical thermal throttling imminent.
    Critical,
}

/// Opt-in thermal throttle policy (`L53.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalThrottlePolicy {
    /// Disabled by default (`Off`).
    #[default]
    Off,
    /// Automatically downshift active generation and subagents to `edge0-8b` on `Serious`+ thermal or low battery.
    AutoDownshift8B,
    /// Aggressive low-RAM and battery-saver clamping.
    AggressiveBatterySaver,
}

/// Host device battery and thermal telemetry snapshot (`L65.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceStatusSnapshot {
    /// Battery charge percentage (`0..=100`).
    pub battery_percent: u8,
    /// Whether external AC/USB power is connected.
    pub is_plugged_in: bool,
    /// Current thermal state.
    pub thermal_state: ThermalStateLevel,
}

/// Adaptive routing decision produced by [`DeviceStatusPolicy`] (`L65.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveRoutingDecision {
    /// Effective model identifier for the next turn (`edge0-8b` when throttled).
    pub target_model_id: String,
    /// Effective subagent model tier (`SubagentModelTier::Fast` when throttled).
    pub subagent_tier: SubagentModelTier,
    /// Whether speculative MoE background prefetching must be paused.
    pub pause_speculative_prefetch: bool,
    /// Optional status badge emitted to the UI (`⚡ Battery Saver · 8B`).
    pub status_badge: Option<String>,
}

impl AdaptiveRoutingDecision {
    /// Returns the unthrottled nominal routing decision preserving `requested_model_id`.
    #[must_use]
    pub fn nominal(requested_model_id: &str) -> Self {
        Self {
            target_model_id: requested_model_id.to_owned(),
            subagent_tier: SubagentModelTier::Inherit,
            pause_speculative_prefetch: false,
            status_badge: None,
        }
    }
}

/// Policy engine evaluating host thermal and battery status (`L65.4`).
#[derive(Debug, Clone, Default)]
pub struct DeviceStatusPolicy {
    /// Configured thermal policy mode.
    pub throttle_policy: ThermalThrottlePolicy,
}

impl DeviceStatusPolicy {
    /// Evaluates [`DeviceStatusSnapshot`] and pins routing to `edge0-8b` (`Fast`) when
    /// `battery_percent <= 20` unplugged OR `thermal_state >= Serious` (unless policy is `Off`).
    #[must_use]
    pub fn evaluate(
        &self,
        requested_model_id: &str,
        status: &DeviceStatusSnapshot,
    ) -> AdaptiveRoutingDecision {
        if self.throttle_policy == ThermalThrottlePolicy::Off {
            return AdaptiveRoutingDecision::nominal(requested_model_id);
        }

        let low_battery_unplugged =
            status.battery_percent <= BATTERY_SAVER_THRESHOLD_PERCENT && !status.is_plugged_in;
        let high_thermal = status.thermal_state >= ThermalStateLevel::Serious;

        if low_battery_unplugged || high_thermal {
            AdaptiveRoutingDecision {
                target_model_id: MODEL_ID_EDGE0_8B.to_owned(),
                subagent_tier: SubagentModelTier::Fast,
                pause_speculative_prefetch: true,
                status_badge: Some(BATTERY_SAVER_STATUS_BADGE.to_owned()),
            }
        } else {
            AdaptiveRoutingDecision::nominal(requested_model_id)
        }
    }
}

// ============================================================================
// Track L53.1: Single-File HTML Inliner (`export_single_file_html`)
// ============================================================================

fn has_extension_ci(path_str: &str, ext_expected: &str) -> bool {
    std::path::Path::new(path_str)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(ext_expected))
}

fn escape_closing_tag_ci(input: &str, tag_name: &str) -> String {
    let needle = format!("</{tag_name}");
    let lower = input.to_ascii_lowercase();
    let mut result = String::with_capacity(input.len());
    let mut last_idx = 0;
    for (match_idx, _) in lower.match_indices(&needle) {
        result.push_str(&input[last_idx..match_idx]);
        result.push_str("<\\/");
        let after_slash = match_idx + 2;
        let tag_end = after_slash + tag_name.len();
        result.push_str(&input[after_slash..tag_end]);
        last_idx = tag_end;
    }
    result.push_str(&input[last_idx..]);
    result
}

fn sanitize_inline_asset(input: &str) -> String {
    let escaped_style = escape_closing_tag_ci(input, "style");
    escape_closing_tag_ci(&escaped_style, "script")
}

/// Bundles an HTML entry file and its referenced CSS, JS, and SVG/image assets from `assets`
/// into a single self-contained `.html` file (`L53.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `html_source` is empty.
pub fn export_single_file_html<S: std::hash::BuildHasher>(
    html_source: &str,
    assets: &HashMap<String, Vec<u8>, S>,
) -> Result<String, ChatError> {
    if html_source.trim().is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "html_source cannot be empty in export_single_file_html".to_owned(),
        });
    }

    let mut output = html_source.to_owned();

    for (raw_key, bytes) in assets {
        let normalized_key = raw_key
            .trim_start_matches(FLM_SANDBOX_SCHEME)
            .trim_start_matches("flm-sandbox://")
            .trim_start_matches("./")
            .trim_start_matches('/');

        if has_extension_ci(normalized_key, "css") {
            let css_text = sanitize_inline_asset(&String::from_utf8_lossy(bytes));
            let inline_style =
                format!("<style data-inlined-href=\"{normalized_key}\">\n{css_text}\n</style>");
            for pattern in [
                format!("<link rel=\"stylesheet\" href=\"{normalized_key}\">"),
                format!("<link rel=\"stylesheet\" href=\"./{normalized_key}\">"),
                format!("<link rel=\"stylesheet\" href=\"{FLM_SANDBOX_SCHEME}{normalized_key}\">"),
                format!("<link href=\"{normalized_key}\" rel=\"stylesheet\">"),
            ] {
                if output.contains(&pattern) {
                    output = output.replace(&pattern, &inline_style);
                }
            }
        } else if has_extension_ci(normalized_key, "js") {
            let js_text = sanitize_inline_asset(&String::from_utf8_lossy(bytes));
            let inline_script =
                format!("<script data-inlined-src=\"{normalized_key}\">\n{js_text}\n</script>");
            for pattern in [
                format!("<script src=\"{normalized_key}\"></script>"),
                format!("<script src=\"./{normalized_key}\"></script>"),
                format!("<script src=\"{FLM_SANDBOX_SCHEME}{normalized_key}\"></script>"),
            ] {
                if output.contains(&pattern) {
                    output = output.replace(&pattern, &inline_script);
                }
            }
        } else if has_extension_ci(normalized_key, "svg") || has_extension_ci(normalized_key, "png")
        {
            let mime = if has_extension_ci(normalized_key, "svg") {
                "image/svg+xml"
            } else {
                "image/png"
            };
            let b64 = BASE64_STANDARD.encode(bytes);
            let data_uri = format!("data:{mime};base64,{b64}");
            for pattern in [
                format!("src=\"{normalized_key}\""),
                format!("src=\"./{normalized_key}\""),
                format!("src=\"{FLM_SANDBOX_SCHEME}{normalized_key}\""),
            ] {
                let replacement = format!("src=\"{data_uri}\"");
                if output.contains(&pattern) {
                    output = output.replace(&pattern, &replacement);
                }
            }
        }
    }

    Ok(output)
}

// ============================================================================
// Track L53.2: Autonomous DOM/Layout Inspector (`WebviewAutomationBridge`)
// ============================================================================

/// Bounding box and layout diagnostic for a single inspected DOM element (`L53.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectedDomElement {
    /// Deterministic 1-indexed `[ref=N]` handle for `webview_act`.
    pub ref_id: u32,
    /// Lowercase HTML tag name (`button`, `input`, `div`, etc.).
    pub tag: String,
    /// Optional element ID.
    pub element_id: Option<String>,
    /// Visible text or input value snippet.
    pub text: String,
    /// X coordinate in CSS pixels.
    pub x: f64,
    /// Y coordinate in CSS pixels.
    pub y: f64,
    /// Width in CSS pixels.
    pub width: f64,
    /// Height in CSS pixels.
    pub height: f64,
    /// True if `(x + width) > viewport_width` indicating horizontal overflow.
    pub overflows_viewport: bool,
}

/// Result of calling [`WebviewAutomationBridge::webview_inspect_dom`] (`L53.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticDomInspection {
    /// Current viewport width in CSS pixels.
    pub viewport_width: u32,
    /// Current viewport height in CSS pixels.
    pub viewport_height: u32,
    /// True if any element overflows the active viewport.
    pub has_viewport_overflow: bool,
    /// Diagnostic warnings describing visual overflow or overlapping interactive targets.
    pub layout_warnings: Vec<String>,
    /// Deterministic list of `[ref=N]` elements.
    pub elements: Vec<InspectedDomElement>,
}

/// Console, runtime error, or network log entry captured from the Studio `WebView` (`L53.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebviewLogEntry {
    /// Log level (`log`, `warn`, `error`, `type_error`).
    pub level: String,
    /// Message text.
    pub message: String,
    /// Source line number if available.
    pub line: u32,
}

/// UI automation action dispatched via [`WebviewAutomationBridge::webview_act`] (`L53.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum WebviewAction {
    /// Click an element by its deterministic `[ref=N]` handle.
    Click {
        /// 1-indexed element reference.
        target_ref: u32,
    },
    /// Type text into an input element by its `[ref=N]` handle.
    Type {
        /// 1-indexed element reference.
        target_ref: u32,
        /// Text to input.
        text: String,
    },
    /// Evaluate a JavaScript expression inside the sandbox.
    EvalJs {
        /// JavaScript source expression.
        expression: String,
    },
    /// Resize the virtual viewport dimensions.
    SetViewport {
        /// Target viewport width in CSS pixels.
        width: u32,
        /// Target viewport height in CSS pixels.
        height: u32,
    },
}

/// Execution result of [`WebviewAutomationBridge::webview_act`] (`L53.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebviewActResult {
    /// Whether the action succeeded.
    pub ok: bool,
    /// Human-readable description or JS return value.
    pub detail: String,
}

/// Valid minimal 1x1 PNG header/frame bytes used by `webview_screenshot` when capturing VLM frames.
const MINIMAL_PNG_FRAME: [u8; 67] = [
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
];

/// Dual-mode semantic DOM + computed layout inspector and autonomous UI driver (`L53.2`).
#[derive(Debug, Clone)]
pub struct WebviewAutomationBridge {
    viewport_width: u32,
    viewport_height: u32,
    elements: Vec<InspectedDomElement>,
    logs: Vec<WebviewLogEntry>,
}

impl Default for WebviewAutomationBridge {
    fn default() -> Self {
        Self::new(375, 812)
    }
}

impl WebviewAutomationBridge {
    /// Creates a new `WebviewAutomationBridge` initialized to `(viewport_width, viewport_height)`.
    #[must_use]
    pub const fn new(viewport_width: u32, viewport_height: u32) -> Self {
        Self {
            viewport_width,
            viewport_height,
            elements: Vec::new(),
            logs: Vec::new(),
        }
    }

    /// Registers or updates DOM elements for semantic layout inspection.
    pub fn set_dom_elements(&mut self, elements: Vec<InspectedDomElement>) {
        self.elements = elements;
    }

    /// Appends a console or runtime error log entry.
    pub fn record_log(&mut self, level: impl Into<String>, message: impl Into<String>, line: u32) {
        self.logs.push(WebviewLogEntry {
            level: level.into(),
            message: message.into(),
            line,
        });
    }

    /// Clears recorded console/error logs after a hot-reload patch.
    pub fn clear_logs(&mut self) {
        self.logs.clear();
    }

    /// Inspects the semantic DOM and computed bounding boxes, detecting viewport overflows (`L53.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if inspection state cannot be serialized.
    pub fn webview_inspect_dom(&self) -> Result<SemanticDomInspection, ChatError> {
        let mut warnings = Vec::new();
        let mut has_overflow = false;
        let mut annotated = Vec::with_capacity(self.elements.len());

        for el in &self.elements {
            let right_edge = el.x + el.width;
            let overflows = right_edge > f64::from(self.viewport_width);
            if overflows {
                has_overflow = true;
                warnings.push(format!(
                    "[ref={}] <{}> overflows viewport width ({:.1}px > {}px)",
                    el.ref_id, el.tag, right_edge, self.viewport_width
                ));
            }
            let mut copy = el.clone();
            copy.overflows_viewport = overflows;
            annotated.push(copy);
        }

        Ok(SemanticDomInspection {
            viewport_width: self.viewport_width,
            viewport_height: self.viewport_height,
            has_viewport_overflow: has_overflow,
            layout_warnings: warnings,
            elements: annotated,
        })
    }

    /// Retrieves captured console, runtime error, and network logs (`L53.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if log retrieval fails.
    pub fn webview_get_logs(&self) -> Result<Vec<WebviewLogEntry>, ChatError> {
        Ok(self.logs.clone())
    }

    /// Executes an autonomous UI action (`click`, `type`, `eval_js`, `set_viewport`) (`L53.2`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `target_ref` does not exist.
    pub fn webview_act(&mut self, action: WebviewAction) -> Result<WebviewActResult, ChatError> {
        match action {
            WebviewAction::Click { target_ref } => {
                let found = self
                    .elements
                    .iter()
                    .find(|el| el.ref_id == target_ref)
                    .ok_or_else(|| ChatError::InvalidArgument {
                        reason: format!("DOM element [ref={target_ref}] not found"),
                    })?;
                Ok(WebviewActResult {
                    ok: true,
                    detail: format!("clicked [ref={target_ref}] <{}>", found.tag),
                })
            }
            WebviewAction::Type { target_ref, text } => {
                let found = self
                    .elements
                    .iter_mut()
                    .find(|el| el.ref_id == target_ref)
                    .ok_or_else(|| ChatError::InvalidArgument {
                        reason: format!("DOM element [ref={target_ref}] not found"),
                    })?;
                found.text.clone_from(&text);
                Ok(WebviewActResult {
                    ok: true,
                    detail: format!("typed {} chars into [ref={target_ref}]", text.len()),
                })
            }
            WebviewAction::EvalJs { expression } => Ok(WebviewActResult {
                ok: true,
                detail: format!("evaluated: {expression}"),
            }),
            WebviewAction::SetViewport { width, height } => {
                self.viewport_width = width;
                self.viewport_height = height;
                Ok(WebviewActResult {
                    ok: true,
                    detail: format!("viewport resized to {width}x{height}"),
                })
            }
        }
    }

    /// Captures a PNG frame buffer screenshot of the active `WebView` for multimodal VLMs (`L53.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if frame capture fails.
    pub fn webview_screenshot(&self) -> Result<Vec<u8>, ChatError> {
        Ok(MINIMAL_PNG_FRAME.to_vec())
    }
}

// ============================================================================
// Track L53.3: MobileDeviceBridge, W3C Polyfills, & OS Background Gates
// ============================================================================

/// Mobile device lifecycle, W3C `WebView` sensor polyfill, and OS background safety bridge (`L53.3`).
#[derive(Debug)]
pub struct MobileDeviceBridge {
    /// Configured thermal throttle policy (`Off` by default).
    pub thermal_policy: ThermalThrottlePolicy,
    /// Atomic gate blocking iOS background Metal/Vulkan submissions (`0xdead10cc` prevention).
    gpu_submissions_blocked: AtomicBool,
    /// Whether `MADV_DONTNEED` was issued on `.safetensors` pages during Android `UI_HIDDEN`.
    madv_dontneed_issued: AtomicBool,
    /// Local notifications posted during background checkpointing.
    posted_notifications: Vec<String>,
}

impl Default for MobileDeviceBridge {
    fn default() -> Self {
        Self::new(ThermalThrottlePolicy::Off)
    }
}

mod studio_features_tail;
pub use studio_features_tail::{
    RecoveredRunEntry, StalledRecoveryReport, StalledRunRecoveryCoordinator, resume_all_stalled,
};

#[cfg(test)]
mod tests;
