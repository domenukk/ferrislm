#![forbid(unsafe_code)]

use std::{cmp::Ordering, future::Future};

use flm_config::hooks::HookErrorPolicy;
use serde::{Deserialize, Serialize};

/// Hook event payload for [`HookEvent::SessionStart`].
///
/// Dispatched at session startup or resumption (`docs/design/persistence_and_resume.md §4.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStartPayload {
    /// Whether this session was resumed from an in-flight turn or previous session state.
    pub resumed: bool,
    /// Resumption action chosen by the degradation ladder, or `None` if starting a fresh session.
    #[serde(default)]
    pub action: Option<String>,
}

/// Type alias for [`SessionStartPayload`] matching design notation `SessionStart { resumed, action }`.
pub type SessionStart = SessionStartPayload;

impl SessionStartPayload {
    /// Constructs a hook payload for a fresh, unresumed session (`{ "resumed": false, "action": null }`).
    #[must_use]
    pub const fn fresh() -> Self {
        Self {
            resumed: false,
            action: None,
        }
    }

    /// Constructs a hook payload for a resumed session with the given action string.
    #[must_use]
    pub fn resumed(action: impl Into<String>) -> Self {
        Self {
            resumed: true,
            action: Some(action.into()),
        }
    }
}

/// A lifecycle event where hooks may intervene.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookEvent {
    /// Start
    SessionStart,
    /// Prompt
    UserPromptSubmit,
    /// Pre
    PreModelRequest,
    /// Post
    PostModelResponse,
    /// Pre tool
    PreToolUse,
    /// Post tool
    PostToolUse,
    /// Post tool failure
    PostToolUseFailure,
    /// Permission request
    PermissionRequest,
    /// Instructions loaded
    InstructionsLoaded,
    /// Sub start
    SubagentStart,
    /// Sub stop
    SubagentStop,
    /// Worktree created
    WorktreeCreate,
    /// Worktree removed
    WorktreeRemove,
    /// Configuration changed
    ConfigChange,
    /// End
    TurnEnd,
    /// Compcat
    PreCompact,
    /// Notify
    Notification,
    /// Stop
    Stop,
    /// Session end
    SessionEnd,
}

impl HookEvent {
    /// Return the static string identifier for this hook event.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SessionStart => "SessionStart",
            Self::UserPromptSubmit => "UserPromptSubmit",
            Self::PreModelRequest => "PreModelRequest",
            Self::PostModelResponse => "PostModelResponse",
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolUseFailure => "PostToolUseFailure",
            Self::PermissionRequest => "PermissionRequest",
            Self::InstructionsLoaded => "InstructionsLoaded",
            Self::SubagentStart => "SubagentStart",
            Self::SubagentStop => "SubagentStop",
            Self::WorktreeCreate => "WorktreeCreate",
            Self::WorktreeRemove => "WorktreeRemove",
            Self::ConfigChange => "ConfigChange",
            Self::TurnEnd => "TurnEnd",
            Self::PreCompact => "PreCompact",
            Self::Notification => "Notification",
            Self::Stop => "Stop",
            Self::SessionEnd => "SessionEnd",
        }
    }
}

/// The decision rendered by a hook. Cannot widen permissions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookOutcome {
    /// Continue
    Continue,
    /// Block
    Block {
        /// Reason
        reason: String,
    },
    /// Modify
    Modify {
        /// Updated payload
        updated_payload: String,
    },
    /// Ask
    Ask {
        /// Prompt
        prompt: String,
    },
    /// Inject
    Inject {
        /// Msg
        message: String,
    },
    /// Stop
    StopRun {
        /// Reason
        reason: String,
    },
    /// Internal Error
    Error {
        /// msg
        message: String,
    },
}

impl std::fmt::Display for HookOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Continue => f.write_str("continue"),
            Self::Block { reason } => write!(f, "block: {reason}"),
            Self::Modify { updated_payload } => write!(f, "modify: {updated_payload}"),
            Self::Ask { prompt } => write!(f, "ask: {prompt}"),
            Self::Inject { message } => write!(f, "inject: {message}"),
            Self::StopRun { reason } => write!(f, "stop_run: {reason}"),
            Self::Error { message } => write!(f, "error: {message}"),
        }
    }
}

impl std::error::Error for HookOutcome {}

/// The origin of a hook, which drives deterministic ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HookSource {
    /// Builtin
    Builtin,
    /// Project
    Project,
    /// User
    User,
    /// Skill
    Skill,
}

/// A hook implementation.
pub trait HookHandler: Send + Sync {
    /// Get source
    fn source(&self) -> HookSource;
    /// Get priority
    fn priority(&self) -> i32;
    /// Get id
    fn id(&self) -> &str;
    /// Handle hook
    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>>;
    /// Get error policy
    fn error_policy(&self) -> HookErrorPolicy;
    /// Timeout limit
    fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(10)
    }
}

/// Evaluates Prompt Hooks.
pub trait PromptHookEvaluator: Send + Sync {
    /// Evaluate template
    fn evaluate<'a>(
        &'a self,
        template: &'a str,
        payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>>;
}

/// Builtin hook
#[derive(Debug)]
pub struct BuiltinHook {
    /// Name
    pub name: String,
}

/// Engine to run hooks
pub struct HookEngine {
    /// handlers
    handlers: Vec<Box<dyn HookHandler>>,
    /// hook timeouts
    hook_timeouts: std::sync::RwLock<std::collections::HashMap<String, usize>>,
}

impl std::fmt::Debug for dyn HookHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HookHandler({})", self.id())
    }
}

impl std::fmt::Debug for dyn PromptHookEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PromptHookEvaluator")
    }
}

impl std::fmt::Debug for HookEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookEngine").finish()
    }
}

const MAX_CONSECUTIVE_TIMEOUTS: usize = 3;

/// Canonical alias for [`HookEngine`] (`L79.B.1`).
pub type HookRegistry = HookEngine;

impl Default for HookEngine {
    fn default() -> Self {
        Self::empty()
    }
}

impl HookEngine {
    /// Create an empty [`HookRegistry`] with no registered handlers.
    #[must_use]
    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    /// Returns `true` when no hook handlers are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.handlers.is_empty()
    }

    /// Create new
    #[must_use]
    pub fn new(mut handlers: Vec<Box<dyn HookHandler>>) -> Self {
        Self::sort_handlers(&mut handlers);
        Self {
            handlers,
            hook_timeouts: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }

    /// Register a [`HookHandler`] and maintain deterministic `(priority, source, id)` ordering (`L79.B.1`).
    pub fn register(&mut self, handler: Box<dyn HookHandler>) {
        self.handlers.push(handler);
        Self::sort_handlers(&mut self.handlers);
    }

    /// Extract a rewritten tool input JSON object from a `PreToolUse` `HookOutcome::Modify` payload (`L79.B.1`).
    #[must_use]
    pub fn extract_updated_input_json(payload: &str) -> Option<serde_json::Value> {
        let parsed: serde_json::Value = match serde_json::from_str(payload) {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(error = %err, "hook Modify payload is not valid JSON");
                return None;
            }
        };
        if let Some(updated) = parsed
            .get("updatedInput")
            .or_else(|| parsed.get("updated_input"))
        {
            return Some(updated.clone());
        }
        if parsed.is_object() {
            return Some(parsed);
        }
        None
    }

    fn sort_handlers(handlers: &mut [Box<dyn HookHandler>]) {
        handlers.sort_by(|a, b| {
            let p_cmp = a.priority().cmp(&b.priority());
            if p_cmp != Ordering::Equal {
                return p_cmp;
            }
            let s_cmp = a.source().cmp(&b.source());
            if s_cmp != Ordering::Equal {
                return s_cmp;
            }
            a.id().cmp(b.id())
        });
    }

    /// Evaluates all hooks for an event in deterministic order.
    /// # Errors
    /// Returns error outcome
    pub async fn dispatch(
        &self,
        event: &HookEvent,
        initial_payload: String,
    ) -> Result<HookOutcome, HookOutcome> {
        let mut current_payload = initial_payload.clone();
        let mut injected_messages = Vec::new();
        let mut ask_prompt = None;
        let mut was_modified = false;

        let handlers_meta = {
            self.handlers
                .iter()
                .map(|hdlr| (hdlr.id().to_owned(), hdlr.error_policy(), hdlr.timeout()))
                .collect::<Vec<_>>()
        };

        for (id, policy, timeout_val) in handlers_meta {
            let consecutive_timeouts = *self
                .hook_timeouts
                .read()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "hook_timeouts read lock poisoned; recovering");
                    poisoned.into_inner()
                })
                .get(&id)
                .unwrap_or(&0);
            if consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS {
                continue; // Auto-disabled
            }

            // Find the handler reference
            let outcome_opt = {
                let Some(handler) = self.handlers.iter().find(|h| h.id() == id) else {
                    continue;
                };
                let fut = handler.handle(event, &current_payload);
                tokio::time::timeout(timeout_val, fut).await
            };

            let raw_outcome = match outcome_opt {
                Ok(res) => {
                    self.hook_timeouts
                        .write()
                        .unwrap_or_else(|poisoned| {
                            tracing::warn!(error = %poisoned, "hook_timeouts write lock poisoned; recovering");
                            poisoned.into_inner()
                        })
                        .insert(id.clone(), 0); // Reset timeouts
                    res
                }
                Err(elapsed) => {
                    tracing::warn!(error = %elapsed, hook_id = %id, "hook execution timed out");
                    let count_val = *self
                        .hook_timeouts
                        .write()
                        .unwrap_or_else(|poisoned| {
                            tracing::warn!(error = %poisoned, "hook_timeouts write lock poisoned; recovering");
                            poisoned.into_inner()
                        })
                        .entry(id.clone())
                        .and_modify(|c| *c += 1)
                        .or_insert(1);
                    if count_val == MAX_CONSECUTIVE_TIMEOUTS {
                        injected_messages.push(format!("Hook '{id}' auto-disabled after {MAX_CONSECUTIVE_TIMEOUTS} consecutive timeouts."));
                        HookOutcome::Continue
                    } else {
                        HookOutcome::Error {
                            message: format!("Timeout exceeded for hook {id}"),
                        }
                    }
                }
            };

            let outcome = match raw_outcome {
                HookOutcome::Error { message } => match policy {
                    HookErrorPolicy::Ask => HookOutcome::Ask { prompt: message },
                    HookErrorPolicy::Skip => HookOutcome::Continue,
                    HookErrorPolicy::FailTurn => {
                        return Err(HookOutcome::Block { reason: message });
                    }
                },
                other => other,
            };

            match outcome {
                HookOutcome::Block { reason } => return Ok(HookOutcome::Block { reason }),
                HookOutcome::StopRun { reason } => return Ok(HookOutcome::StopRun { reason }),
                HookOutcome::Modify { updated_payload } => {
                    current_payload = updated_payload;
                    was_modified = true;
                }
                HookOutcome::Ask { prompt } => {
                    if ask_prompt.is_none() {
                        ask_prompt = Some(prompt);
                    }
                }
                HookOutcome::Inject { message } => {
                    injected_messages.push(message);
                }
                HookOutcome::Continue | HookOutcome::Error { .. } => {}
            }
        }

        if let Some(prompt) = ask_prompt {
            return Ok(HookOutcome::Ask { prompt });
        }

        if !injected_messages.is_empty() {
            return Ok(HookOutcome::Inject {
                message: injected_messages.join("\n"),
            });
        }

        if was_modified {
            return Ok(HookOutcome::Modify {
                updated_payload: current_payload,
            });
        }

        Ok(HookOutcome::Continue)
    }
}

/// A hook configured by a user's prompt `prompts/hooks/*.tmpl.md`.
#[derive(Debug)]
pub struct PromptHook {
    /// Id
    pub id: String,
    /// Priority
    pub priority: i32,
    /// Source
    pub source: HookSource,
    /// Template
    pub template: String,
    /// Evaluator
    pub evaluator: std::sync::Arc<dyn PromptHookEvaluator>,
}

impl HookHandler for PromptHook {
    fn source(&self) -> HookSource {
        self.source
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn id(&self) -> &str {
        &self.id
    }
    fn handle<'a>(
        &'a self,
        _event: &'a HookEvent,
        payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move { self.evaluator.evaluate(&self.template, payload).await })
    }
    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::Ask
    }
}

/// Command hook spec
#[derive(Debug)]
pub struct CommandHookSpec {
    /// Id
    pub id: String,
    /// Priority
    pub priority: i32,
    /// Source
    pub source: HookSource,
    /// Command
    pub command: String,
    /// Timeout
    pub timeout: std::time::Duration,
    /// Consent
    pub consent_granted: bool,
}

impl HookHandler for CommandHookSpec {
    fn source(&self) -> HookSource {
        self.source
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn id(&self) -> &str {
        &self.id
    }
    fn timeout(&self) -> std::time::Duration {
        self.timeout
    }

    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move {
            if !self.consent_granted {
                return HookOutcome::Error {
                    message: "ConsentRequired".to_owned(),
                };
            }
            #[cfg(target_arch = "wasm32")]
            {
                HookOutcome::Error {
                    message: format!(
                        "Process hooks are not supported on wasm32: {} (payload: {} bytes)",
                        event.as_str(),
                        payload.len()
                    ),
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mut cmd = if cfg!(target_os = "windows") {
                    let mut c = tokio::process::Command::new("cmd.exe");
                    c.args(["/C", &self.command]);
                    c
                } else {
                    let mut c = tokio::process::Command::new("bash");
                    c.args(["-c", &self.command]);
                    c
                };
                let output_res = cmd
                    .env("FLM_HOOK_EVENT", event.as_str())
                    .env("FLM_HOOK_PAYLOAD", payload)
                    .output()
                    .await;

                let output = match output_res {
                    Ok(o) => o,
                    Err(e) => {
                        return HookOutcome::Error {
                            message: e.to_string(),
                        };
                    }
                };

                if output.status.code() == Some(2) {
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
                    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                    let detail = if stderr.is_empty() { stdout } else { stderr };
                    return HookOutcome::Block {
                        reason: format!("Blocked by hook '{}' (exit code 2): {detail}", self.id),
                    };
                }

                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                    return HookOutcome::Block {
                        reason: format!("Command failed: {stderr}"),
                    };
                }

                let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                if stdout.is_empty() {
                    return HookOutcome::Continue;
                }
                if stdout.starts_with('{') {
                    return crate::hooks_extended::parse_structured_hook_output(&stdout);
                }
                if matches!(
                    event,
                    HookEvent::PreToolUse
                        | HookEvent::PostToolUse
                        | HookEvent::PostToolUseFailure
                        | HookEvent::PermissionRequest
                ) {
                    return HookOutcome::Continue;
                }
                HookOutcome::Modify {
                    updated_payload: stdout,
                }
            }
        })
    }

    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::Ask
    }
}

/// Goal evaluation result
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalEvaluation {
    /// Met
    Met,
    /// Not yet met
    NotYetMet {
        /// Reason
        reason: String,
    },
    /// Impossible
    Impossible {
        /// Reason
        reason: String,
    },
}

/// Goal criterion
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCriterion {
    /// Exit zero
    CommandExitZero(String),
    /// Model judge
    ModelJudgement,
}

/// Goal spec
#[derive(Debug, Clone)]
pub struct GoalSpec {
    /// Statement
    pub statement: String,
    /// Criteria
    pub criteria: Vec<GoalCriterion>,
    /// Max turns
    pub max_turns: usize,
    /// Checklist
    pub checklist_items: Vec<String>,
    /// Completed
    pub checklist_completed: Vec<String>,
    /// Backoff
    pub backoff_ms: u64,
    /// Require clean workspace
    pub require_clean_workspace: bool,
    /// Is clean
    pub workspace_is_clean: bool,
}

/// Goal turn end hook
#[derive(Debug)]
pub struct GoalTurnEndHook {
    /// Spec
    pub spec: GoalSpec,
    /// Turns elapsed
    pub turns_elapsed: usize,
    /// Repeated fail
    pub repeated_failures: usize,
}

impl HookHandler for GoalTurnEndHook {
    fn source(&self) -> HookSource {
        HookSource::Builtin
    }
    fn priority(&self) -> i32 {
        100
    }
    fn id(&self) -> &'static str {
        "goal_turn_end"
    }
    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        _payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move {
            if !matches!(event, HookEvent::TurnEnd) {
                return HookOutcome::Continue;
            }

            if self.turns_elapsed >= self.spec.max_turns {
                return HookOutcome::StopRun {
                    reason: "exhausted budget".to_owned(),
                };
            }

            if self.repeated_failures >= 3 {
                return HookOutcome::StopRun {
                    reason: "repeated identical failure".to_owned(),
                };
            }

            if self.spec.require_clean_workspace && !self.spec.workspace_is_clean {
                return HookOutcome::Inject {
                    message: "Workspace must be clean before goal is met.".to_owned(),
                };
            }

            let mut all_completed = true;
            let mut missing = Vec::new();

            for item in &self.spec.checklist_items {
                if !self.spec.checklist_completed.contains(item) {
                    all_completed = false;
                    missing.push(item.clone());
                }
            }

            if all_completed && !self.spec.checklist_items.is_empty() {
                return HookOutcome::StopRun {
                    reason: "All checklist items complete".to_owned(),
                };
            } else if !all_completed {
                return HookOutcome::Inject {
                    message: format!("Remaining incomplete items:\n- {}", missing.join("\n- ")),
                };
            }

            HookOutcome::Inject {
                message: "No progress detected. Continue.".to_owned(),
            }
        })
    }

    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::FailTurn
    }
}

/// Hook execution record
#[derive(Debug, Clone)]
pub struct HookExecutionRecord {
    /// Id
    pub hook_id: String,
    /// Event
    pub event: String,
    /// Outcome
    pub outcome: String,
    /// Duration
    pub duration_ms: u64,
}
