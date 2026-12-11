//! Policy rules and lifecycle middleware hook types (`flm_agent::sdk::middleware`).

use std::{future::Future, path::PathBuf, pin::Pin, sync::Arc, time::SystemTime};

use serde::{Deserialize, Serialize};

use super::types::{Error, StopReason};

/// Policy decision returned when evaluating a [`PolicySet`] or tool invocation (`Allow`, `Deny`, `AskUser`, `NeedsConfirmation`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyDecision {
    /// Allow the tool invocation to proceed unconditionally.
    Allow,
    /// Deny the tool invocation unconditionally.
    Deny,
    /// Prompt the interactive `AskUserHandler` / `ApprovalProvider`.
    AskUser,
    /// Require user confirmation via the named `handler_id` (`agy-bridge` compatibility).
    NeedsConfirmation {
        /// Confirmation handler identifier.
        handler_id: String,
    },
}

impl PolicyDecision {
    /// Returns `true` only if the decision is [`Self::Allow`].
    #[must_use]
    pub const fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow)
    }

    /// Returns `true` if the decision is [`Self::Deny`].
    #[must_use]
    pub const fn is_denied(&self) -> bool {
        matches!(self, Self::Deny)
    }

    /// Returns `true` if the decision requires interactive confirmation (`AskUser` or `NeedsConfirmation`).
    #[must_use]
    pub const fn needs_confirmation(&self) -> bool {
        matches!(self, Self::AskUser | Self::NeedsConfirmation { .. })
    }
}

/// Declarative policy rule governing tool execution (`agy-bridge` `PolicyRule` drop-in compatible).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyRule {
    /// Allow a specific tool by name (`PolicyRule::Allow("view_file")`).
    Allow(String),
    /// Deny a specific tool by name (`PolicyRule::Deny("run_command")`).
    Deny(String),
    /// Allow all tool executions without prompting.
    AllowAll,
    /// Deny all non-pure tool executions unless explicitly allowed.
    DenyAll,
    /// Require user confirmation via `AskUserHandler` for `tool` (`agy-bridge` struct variant).
    AskUser {
        /// Tool name requiring confirmation.
        tool: String,
        /// Confirmation handler identifier.
        handler_id: String,
    },
    /// Restrict file operations to the configured workspace roots (`WorkspaceOnly(vec![...])`).
    WorkspaceOnly(Vec<PathBuf>),
    /// Explicitly allow a named tool.
    AllowTool(String),
    /// Explicitly deny a named tool.
    DenyTool(String),
    /// Require user confirmation via `AskUserHandler` for a named tool.
    AskUserForTool(String),
}

impl PolicyRule {
    /// Creates an [`Allow`](Self::Allow) rule for `tool_name`.
    #[must_use]
    pub fn allow(tool_name: impl Into<String>) -> Self {
        Self::Allow(tool_name.into())
    }

    /// Creates a [`Deny`](Self::Deny) rule for `tool_name`.
    #[must_use]
    pub fn deny(tool_name: impl Into<String>) -> Self {
        Self::Deny(tool_name.into())
    }

    /// Creates an [`AllowTool`](Self::AllowTool) rule for `tool_name`.
    #[must_use]
    pub fn allow_tool(tool_name: impl Into<String>) -> Self {
        Self::AllowTool(tool_name.into())
    }

    /// Creates a [`DenyTool`](Self::DenyTool) rule for `tool_name`.
    #[must_use]
    pub fn deny_tool(tool_name: impl Into<String>) -> Self {
        Self::DenyTool(tool_name.into())
    }

    /// Creates an [`AskUserForTool`](Self::AskUserForTool) rule for `tool_name`.
    #[must_use]
    pub fn ask_user_for_tool(tool_name: impl Into<String>) -> Self {
        Self::AskUserForTool(tool_name.into())
    }

    /// Creates an [`AllowAll`](Self::AllowAll) rule.
    #[must_use]
    pub const fn allow_all() -> Self {
        Self::AllowAll
    }

    /// Creates a [`DenyAll`](Self::DenyAll) rule.
    #[must_use]
    pub const fn deny_all() -> Self {
        Self::DenyAll
    }

    /// Creates a [`WorkspaceOnly`](Self::WorkspaceOnly) rule restricting file tools to `paths`.
    #[must_use]
    pub fn workspace_only(paths: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        Self::WorkspaceOnly(paths.into_iter().map(Into::into).collect())
    }

    /// Validates that the policy rule is well-formed.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if tool names or paths are empty.
    pub fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Allow(t)
            | Self::Deny(t)
            | Self::AllowTool(t)
            | Self::DenyTool(t)
            | Self::AskUserForTool(t) => {
                if t.trim().is_empty() {
                    return Err(Error::InvalidConfig {
                        message: "PolicyRule tool name must not be empty".to_owned(),
                    });
                }
            }
            Self::AskUser { tool, handler_id } => {
                if tool.trim().is_empty() || handler_id.trim().is_empty() {
                    return Err(Error::InvalidConfig {
                        message: "PolicyRule::AskUser tool and handler_id must not be empty"
                            .to_owned(),
                    });
                }
            }
            Self::WorkspaceOnly(paths) => {
                if paths.is_empty() {
                    return Err(Error::InvalidConfig {
                        message: "PolicyRule::WorkspaceOnly must contain at least one path"
                            .to_owned(),
                    });
                }
            }
            Self::AllowAll | Self::DenyAll => {}
        }
        Ok(())
    }
}

/// Creates a [`PolicyRule::AskUser`] rule for `tool` and `handler_id`.
#[must_use]
pub fn ask_user(tool: impl Into<String>, handler_id: impl Into<String>) -> PolicyRule {
    PolicyRule::AskUser {
        tool: tool.into(),
        handler_id: handler_id.into(),
    }
}

/// Creates a policy rule that prompts before running `run_command`.
#[must_use]
pub fn confirm_run_command() -> PolicyRule {
    ask_user("run_command", "confirm_run_command")
}

/// Ordered collection of [`PolicyRule`]s (`agy-bridge` `PolicySet` compatibility).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicySet {
    rules: Vec<PolicyRule>,
}

impl PolicySet {
    /// Creates an empty `PolicySet`.
    #[must_use]
    pub const fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Appends a validated [`PolicyRule`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if `rule` fails validation.
    pub fn push(&mut self, rule: PolicyRule) -> Result<(), Error> {
        rule.validate()?;
        self.rules.push(rule);
        Ok(())
    }

    /// Builder method appending `rule` onto this `PolicySet`.
    #[must_use]
    pub fn with_rule(mut self, rule: PolicyRule) -> Self {
        self.rules.push(rule);
        self
    }

    /// Evaluates the first matching rule for `tool_name`, defaulting to [`PolicyDecision::Deny`].
    #[must_use]
    pub fn evaluate(&self, tool_name: &str) -> PolicyDecision {
        for rule in &self.rules {
            match rule {
                PolicyRule::Allow(t) | PolicyRule::AllowTool(t) if t == tool_name => {
                    return PolicyDecision::Allow;
                }
                PolicyRule::Deny(t) | PolicyRule::DenyTool(t) if t == tool_name => {
                    return PolicyDecision::Deny;
                }
                PolicyRule::AskUser { tool, handler_id } if tool == tool_name => {
                    return PolicyDecision::NeedsConfirmation {
                        handler_id: handler_id.clone(),
                    };
                }
                PolicyRule::AskUserForTool(t) if t == tool_name => {
                    return PolicyDecision::NeedsConfirmation {
                        handler_id: format!("confirm_{t}"),
                    };
                }
                PolicyRule::AllowAll => return PolicyDecision::Allow,
                PolicyRule::DenyAll => return PolicyDecision::Deny,
                _ => {}
            }
        }
        PolicyDecision::Deny
    }

    /// Returns the underlying slice of [`PolicyRule`]s.
    #[must_use]
    pub fn rules(&self) -> &[PolicyRule] {
        &self.rules
    }

    /// Consumes this `PolicySet` and returns the underlying `Vec<PolicyRule>`.
    #[must_use]
    pub fn into_rules(self) -> Vec<PolicyRule> {
        self.rules
    }
}

impl IntoIterator for PolicySet {
    type Item = PolicyRule;
    type IntoIter = std::vec::IntoIter<PolicyRule>;

    fn into_iter(self) -> Self::IntoIter {
        self.rules.into_iter()
    }
}

/// Returns a safe default [`PolicySet`]: allow read tools, confirm write/command tools, deny others.
#[must_use]
pub fn safe_defaults() -> PolicySet {
    let mut set = PolicySet::new();
    for &read_tool in &["view_file", "read_file", "list_dir", "search"] {
        let _pushed = set.push(PolicyRule::Allow(read_tool.to_owned()));
    }
    for &(write_tool, handler) in &[
        ("run_command", "confirm_run_command"),
        ("write_file", "confirm_write_file"),
        ("edit_file", "confirm_edit_file"),
    ] {
        let _pushed = set.push(PolicyRule::AskUser {
            tool: write_tool.to_owned(),
            handler_id: handler.to_owned(),
        });
    }
    let _pushed = set.push(PolicyRule::DenyAll);
    set
}

/// Handler invoked when a tool call requires interactive user confirmation.
///
/// Supports both synchronous [`Self::confirm`] (`agy-bridge` parity) and asynchronous
/// [`Self::confirm_tool_call`].
pub trait AskUserHandler: Send + Sync {
    /// Synchronous confirmation check (`agy-bridge` `AskUserHandler::confirm` compatibility).
    fn confirm(&self, _tool_name: &str, _tool_args: &serde_json::Value) -> bool {
        true
    }

    /// Asynchronous confirmation check (defaults to delegating to [`Self::confirm`]).
    fn confirm_tool_call<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> {
        let allowed = self.confirm(tool_name, arguments);
        Box::pin(std::future::ready(allowed))
    }
}

impl<F, Fut> AskUserHandler for F
where
    F: Fn(&str, &serde_json::Value) -> Fut + Send + Sync,
    Fut: Future<Output = bool> + Send + 'static,
{
    fn confirm_tool_call<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> {
        Box::pin((self)(tool_name, arguments))
    }
}

/// Async handler trait for `PolicyRule::AskUser` (`agy-bridge` `AsyncAskUserHandler` compatibility).
pub trait AsyncAskUserHandler: Send + Sync {
    /// Asynchronously confirms whether `tool_name` with `tool_args` may execute.
    fn confirm<'a>(
        &'a self,
        tool_name: &'a str,
        tool_args: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>>;
}

impl<F, Fut> AsyncAskUserHandler for F
where
    F: Fn(&str, &serde_json::Value) -> Fut + Send + Sync,
    Fut: Future<Output = bool> + Send + 'static,
{
    fn confirm<'a>(
        &'a self,
        tool_name: &'a str,
        tool_args: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> {
        Box::pin((self)(tool_name, tool_args))
    }
}

pub(crate) struct AsyncAskUserHandlerBridge(pub(crate) Arc<dyn AsyncAskUserHandler>);

impl AskUserHandler for AsyncAskUserHandlerBridge {
    fn confirm_tool_call<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> {
        self.0.confirm(tool_name, arguments)
    }
}

/// Decision returned by a deciding hook (`PreTurn`, `PreToolCallDecide`, `OnInteraction`).
///
/// Mirrors `agy-bridge`'s `HookResult { pub allow: bool, pub message: String }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookResult {
    /// Whether execution should proceed.
    pub allow: bool,
    /// Optional explanation or denial reason.
    pub message: String,
}

impl HookResult {
    /// Allows execution to proceed with an empty message.
    #[must_use]
    pub const fn allow() -> Self {
        Self {
            allow: true,
            message: String::new(),
        }
    }

    /// Allows execution to proceed with an informational `message`.
    #[must_use]
    pub fn allow_with_message(message: impl Into<String>) -> Self {
        Self {
            allow: true,
            message: message.into(),
        }
    }

    /// Denies execution with `reason`.
    #[must_use]
    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            allow: false,
            message: reason.into(),
        }
    }
}

/// Persistent session metadata passed to `OnSessionStart` and `OnSessionEnd` hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionContext {
    /// Unique conversation/session identifier.
    pub session_id: String,
    /// Numeric agent identifier.
    pub agent_id: u64,
    /// Timestamp when the session started.
    #[serde(default = "default_started_at")]
    pub started_at: SystemTime,
}

const fn default_started_at() -> SystemTime {
    SystemTime::UNIX_EPOCH
}

/// Context passed to [`HookPoint::OnSessionStart`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnSessionStartContext {
    /// Session metadata.
    pub session: SessionContext,
}

/// Context passed to [`HookPoint::OnSessionEnd`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnSessionEndContext {
    /// Session metadata.
    pub session: SessionContext,
}

/// Context passed to [`HookPoint::OnCompaction`] hooks.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OnCompactionContext {}

/// Context passed to [`HookPoint::OnInteraction`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnInteractionContext {
    /// Interaction message content.
    pub message: String,
}

/// Context passed to [`HookPoint::PreTurn`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreTurnContext {
    /// User prompt for this turn.
    pub prompt: String,
    /// 1-based turn number.
    pub turn_number: u32,
}

impl PreTurnContext {
    /// Creates a new `PreTurnContext`.
    #[must_use]
    pub fn new(prompt: impl Into<String>, turn_number: u32) -> Self {
        Self {
            prompt: prompt.into(),
            turn_number,
        }
    }
}

/// Context passed to [`HookPoint::PostTurn`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostTurnContext {
    /// Final assistant response text for this turn.
    pub response_text: String,
    /// 1-based turn number.
    pub turn_number: u32,
}

/// Context passed to [`HookPoint::PreToolCallDecide`] and `TransformToolInput` hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreToolCallDecideContext {
    /// Name of the tool about to be called.
    #[serde(alias = "name")]
    pub tool_name: String,
    /// Parsed JSON arguments for the tool call (`agy-bridge` field name).
    #[serde(alias = "args", default)]
    pub tool_args: serde_json::Value,
    /// Alias for `tool_args` for direct field access (`ctx.arguments`).
    #[serde(default)]
    pub arguments: serde_json::Value,
}

impl PreToolCallDecideContext {
    /// Creates a new `PreToolCallDecideContext`.
    #[must_use]
    pub fn new(tool_name: impl Into<String>, tool_args: serde_json::Value) -> Self {
        Self {
            tool_name: tool_name.into(),
            arguments: tool_args.clone(),
            tool_args,
        }
    }
}

/// Type alias for [`PreToolCallDecideContext`].
pub type PreToolCallContext = PreToolCallDecideContext;

/// Context passed to [`HookPoint::PostToolCall`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostToolCallContext {
    /// Name of the tool that completed.
    #[serde(alias = "name")]
    pub tool_name: String,
    /// Arguments passed to the tool (`agy-bridge` field name).
    #[serde(alias = "args", default)]
    pub tool_args: serde_json::Value,
    /// Alias for `tool_args` (`ctx.arguments`).
    #[serde(default)]
    pub arguments: serde_json::Value,
    /// Formatted result string returned by the tool.
    pub result: String,
    /// Structured metadata attached to [`llm_tool::ToolOutput`], if any.
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// Context passed to [`HookPoint::OnToolError`] hooks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnToolErrorContext {
    /// Name of the tool that errored.
    #[serde(alias = "name")]
    pub tool_name: String,
    /// Arguments passed to the tool (`agy-bridge` field name).
    #[serde(alias = "args", default)]
    pub tool_args: serde_json::Value,
    /// Alias for `tool_args` (`ctx.arguments`).
    #[serde(default)]
    pub arguments: serde_json::Value,
    /// Human-readable error message.
    pub error: String,
    /// Structured metadata attached to [`llm_tool::ToolError`], if any.
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl OnToolErrorContext {
    /// Returns `true` if `metadata` marks this error as a registry lookup miss (`ToolError::not_found`).
    #[must_use]
    pub fn is_not_found(&self) -> bool {
        self.metadata
            .get(llm_tool::ToolError::ERROR_KIND_KEY)
            .and_then(serde_json::Value::as_str)
            == Some(llm_tool::ToolError::KIND_NOT_REGISTERED)
    }
}

/// Type alias for [`OnToolErrorContext`].
pub type ToolErrorContext = OnToolErrorContext;

/// Identifies the point in the agent lifecycle where a hook fires (`agy-bridge` `HookPoint` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookPoint {
    /// Before the model processes a turn.
    PreTurn,
    /// After the model completes a turn.
    PostTurn,
    /// Before a tool call is executed.
    PreToolCallDecide,
    /// After a tool call completes.
    PostToolCall,
    /// When the context window is compacted.
    OnCompaction,
    /// When a new agent session begins.
    OnSessionStart,
    /// When an agent session ends.
    OnSessionEnd,
    /// When a tool call returns an error.
    OnToolError,
    /// On each user interaction.
    OnInteraction,
    /// When the turn reaches idle to decide whether to stop or continue.
    Stop,
}

impl HookPoint {
    /// Canonical `snake_case` label for this hook point.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PreTurn => "pre_turn",
            Self::PostTurn => "post_turn",
            Self::PreToolCallDecide => "pre_tool_call_decide",
            Self::PostToolCall => "post_tool_call",
            Self::OnCompaction => "on_compaction",
            Self::OnSessionStart => "on_session_start",
            Self::OnSessionEnd => "on_session_end",
            Self::OnToolError => "on_tool_error",
            Self::OnInteraction => "on_interaction",
            Self::Stop => "stop",
        }
    }

    /// Alias for [`Self::label`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.label()
    }
}

/// Decision returned by a [`HookPoint::Stop`] hook (`AllowStop` vs `Continue`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StopDecision {
    /// Allow the turn to finish and transition to idle.
    #[default]
    #[serde(rename = "ALLOW_STOP")]
    AllowStop,
    /// Continue execution by injecting `reason` into the conversation.
    #[serde(rename = "CONTINUE")]
    Continue,
}

/// Arguments passed to a [`HookPoint::Stop`] hook when a turn finishes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StopArgs {
    /// Most recent assistant response text (`agy-bridge` field name).
    #[serde(default)]
    pub response_text: String,
    /// Alias for `response_text`.
    #[serde(default)]
    pub last_assistant_message: String,
    /// Trajectory / conversation identifier.
    #[serde(default)]
    pub trajectory_id: String,
    /// Optional conversation identifier.
    #[serde(default)]
    pub conversation_id: Option<String>,
    /// 0-based count of Stop-hook continuations in the current turn cycle.
    #[serde(default)]
    pub continuation_count: u32,
    /// Whether a Stop-hook continuation is already active in this turn.
    #[serde(default)]
    pub stop_hook_active: bool,
    /// Current 0-based turn number.
    #[serde(default)]
    pub turn_number: u32,
    /// Reason the turn stopped.
    #[serde(default)]
    pub stop_reason: StopReason,
    /// Error message if the turn stopped due to an error.
    #[serde(default)]
    pub error_message: String,
}

/// Result returned by a [`HookPoint::Stop`] hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StopHookResult {
    /// Whether to allow stop or continue.
    #[serde(default)]
    pub decision: StopDecision,
    /// Continuation prompt injected when `decision == StopDecision::Continue`.
    #[serde(default)]
    pub reason: String,
}

impl StopHookResult {
    /// Allows the turn to stop.
    #[must_use]
    pub const fn allow() -> Self {
        Self {
            decision: StopDecision::AllowStop,
            reason: String::new(),
        }
    }

    /// Requests that the agent continue with `reason` injected as a follow-up prompt.
    #[must_use]
    pub fn continue_with(reason: impl Into<String>) -> Self {
        Self {
            decision: StopDecision::Continue,
            reason: reason.into(),
        }
    }
}

/// Named hook registration entry (`agy-bridge` `HookEntry` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookEntry {
    /// Hook name.
    pub name: String,
    /// Hook lifecycle point.
    #[serde(default = "default_hook_point")]
    pub point: HookPoint,
    /// Callback identifier.
    #[serde(default)]
    pub callback_id: String,
}

const fn default_hook_point() -> HookPoint {
    HookPoint::PreToolCallDecide
}

impl HookEntry {
    /// Creates and validates a new `HookEntry`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if `name` or `callback_id` is empty.
    pub fn new(
        name: impl Into<String>,
        point: HookPoint,
        callback_id: impl Into<String>,
    ) -> Result<Self, Error> {
        let entry = Self {
            name: name.into(),
            point,
            callback_id: callback_id.into(),
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Validates that `name` and `callback_id` are non-empty.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if validation fails.
    pub fn validate(&self) -> Result<(), Error> {
        if self.name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                message: "HookEntry name must not be empty".to_owned(),
            });
        }
        if self.callback_id.trim().is_empty() {
            return Err(Error::InvalidConfig {
                message: format!("HookEntry '{}' has an empty callback_id", self.name),
            });
        }
        Ok(())
    }
}

/// Ordered collection of [`HookEntry`] metadata (`agy-bridge` `HookSet` compatibility).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HookSet {
    entries: Vec<HookEntry>,
}

impl HookSet {
    /// Creates an empty `HookSet`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Pushes a validated [`HookEntry`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if `entry` fails validation.
    pub fn push(&mut self, entry: HookEntry) -> Result<(), Error> {
        entry.validate()?;
        self.entries.push(entry);
        Ok(())
    }

    /// Returns the number of entries in this set.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this set is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub use super::hooks_runner::{HookCallback, Hooks};
