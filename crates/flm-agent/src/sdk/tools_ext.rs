//! Ergonomic tool registration extensions (`register_rust_tool`, `register_fn`, `IntoAgentTools`,
//! `AvailableTool`, `ToolSource`, `ToolExecutionTraceLog`, and `HookedToolAdapter`).

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::middleware::{Hooks, OnToolErrorContext, PostToolCallContext, PreToolCallDecideContext};
use crate::{
    permission::Permission,
    policy::Policy,
    registry::{RegistryError, ToolRegistry},
    tool::{
        ActiveCallerIdSlot, AsyncFunctionTool, ExecutionAffinity, LastToolCallMetadataSlot, Tool,
        ToolError, ToolFuture, ToolSpec,
    },
    types::ToolName,
};

/// Maps a [`llm_tool::ToolEffect`] to its default [`Permission`] classification.
#[must_use]
pub const fn permission_from_tool_effect(effect: llm_tool::ToolEffect) -> Permission {
    match effect {
        llm_tool::ToolEffect::ReadOnly => Permission::Pure,
        llm_tool::ToolEffect::Mutating => Permission::WriteLocal,
        llm_tool::ToolEffect::Destructive => Permission::Dangerous,
    }
}

/// Where a tool available to an agent originates from (`agy-bridge` `ToolSource` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSource {
    /// Built-in agent tool (e.g. `read_file`, `write_file`, `shell`).
    Builtin,
    /// Custom Rust tool registered via `ToolRegistry` or `#[llm_tool]`.
    Custom,
    /// Tool discovered from an MCP server.
    Mcp,
}

impl fmt::Display for ToolSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin => f.write_str("builtin"),
            Self::Custom => f.write_str("custom"),
            Self::Mcp => f.write_str("mcp"),
        }
    }
}

/// Metadata descriptor for a tool available to an agent (`agy-bridge` `AvailableTool` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvailableTool {
    /// Tool name as exposed to the model.
    pub name: String,
    /// Human-readable description of the tool.
    pub description: String,
    /// JSON Schema for the tool's parameters.
    pub parameter_schema: serde_json::Value,
    /// Origin of the tool (`Builtin`, `Custom`, or `Mcp`).
    pub source: ToolSource,
}

impl fmt::Display for AvailableTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", self.name, self.source)
    }
}

#[derive(Debug, Default)]
struct ToolExecutionTraceState {
    args_by_call_id: HashMap<String, String>,
    output_by_call_id: HashMap<String, String>,
    args_queue_by_tool: HashMap<String, VecDeque<String>>,
    output_queue_by_tool: HashMap<String, VecDeque<String>>,
    last_args_by_tool: HashMap<String, String>,
    last_output_by_tool: HashMap<String, String>,
}

/// Per-turn trace log correlating tool call arguments and outputs by `call_id`.
///
/// Falls back to per-tool FIFO queues when `call_id` is absent and preserves non-destructive
/// [`Self::latest_args`] and [`Self::latest_output`] observation for [`super::types::StreamChunk`].
#[derive(Clone, Debug, Default)]
pub struct ToolExecutionTraceLog {
    state: Arc<Mutex<ToolExecutionTraceState>>,
}

impl ToolExecutionTraceLog {
    /// Creates a new empty `ToolExecutionTraceLog`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ToolExecutionTraceState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Records the JSON arguments string for a tool invocation correlated by `call_id`.
    ///
    /// Updates [`Self::latest_args`] for `tool_name` and falls back to the per-tool FIFO queue
    /// only when `call_id` is absent.
    pub fn record_start_for_call(&self, call_id: Option<&str>, tool_name: &str, args_json: String) {
        let mut guard = self.lock_state();
        let _prev_latest = guard
            .last_args_by_tool
            .insert(tool_name.to_owned(), args_json.clone());
        if let Some(cid) = call_id.filter(|s| !s.is_empty()) {
            let _prev = guard.args_by_call_id.insert(cid.to_owned(), args_json);
        } else {
            guard
                .args_queue_by_tool
                .entry(tool_name.to_owned())
                .or_default()
                .push_back(args_json);
        }
    }

    /// Enqueues the JSON arguments string for a tool invocation without a `call_id` in FIFO order.
    pub fn record_start(&self, tool_name: &str, args_json: String) {
        self.record_start_for_call(None, tool_name, args_json);
    }

    /// Records the output string for a completed tool invocation correlated by `call_id`.
    ///
    /// Updates [`Self::latest_output`] for `tool_name` and falls back to the per-tool FIFO queue
    /// only when `call_id` is absent.
    pub fn record_finish_for_call(&self, call_id: Option<&str>, tool_name: &str, output: String) {
        let mut guard = self.lock_state();
        let _prev_latest = guard
            .last_output_by_tool
            .insert(tool_name.to_owned(), output.clone());
        if let Some(cid) = call_id.filter(|s| !s.is_empty()) {
            let _prev = guard.output_by_call_id.insert(cid.to_owned(), output);
        } else {
            guard
                .output_queue_by_tool
                .entry(tool_name.to_owned())
                .or_default()
                .push_back(output);
        }
    }

    /// Enqueues the output string for a completed tool invocation without a `call_id` in FIFO order.
    pub fn record_finish(&self, tool_name: &str, output: String) {
        self.record_finish_for_call(None, tool_name, output);
    }

    /// Returns the most recent JSON arguments string recorded for `tool_name`.
    #[must_use]
    pub fn latest_args(&self, tool_name: &str) -> String {
        let cloned = self.lock_state().last_args_by_tool.get(tool_name).cloned();
        let Some(val) = cloned else {
            return String::new();
        };
        val
    }

    /// Returns the most recent output string recorded for `tool_name`.
    #[must_use]
    pub fn latest_output(&self, tool_name: &str) -> String {
        let cloned = self
            .lock_state()
            .last_output_by_tool
            .get(tool_name)
            .cloned();
        let Some(val) = cloned else {
            return String::new();
        };
        val
    }

    /// Removes and returns the recorded JSON arguments string for `call_id`, falling back to FIFO order.
    #[must_use]
    pub fn take_args_for_call(&self, call_id: &str, tool_name: &str) -> String {
        let popped = {
            let mut guard = self.lock_state();
            if let Some(exact) = guard.args_by_call_id.remove(call_id) {
                return exact;
            }
            guard
                .args_queue_by_tool
                .get_mut(tool_name)
                .and_then(VecDeque::pop_front)
        };
        let Some(front) = popped else {
            return String::new();
        };
        front
    }

    /// Pops and returns the oldest queued JSON arguments string for `tool_name` in FIFO order.
    #[must_use]
    pub fn take_args(&self, tool_name: &str) -> String {
        let popped = self
            .lock_state()
            .args_queue_by_tool
            .get_mut(tool_name)
            .and_then(VecDeque::pop_front);
        let Some(front) = popped else {
            return String::new();
        };
        front
    }

    /// Removes and returns the recorded output string for `call_id`, falling back to FIFO order.
    #[must_use]
    pub fn take_output_for_call(&self, call_id: &str, tool_name: &str) -> String {
        let popped = {
            let mut guard = self.lock_state();
            if let Some(exact) = guard.output_by_call_id.remove(call_id) {
                return exact;
            }
            guard
                .output_queue_by_tool
                .get_mut(tool_name)
                .and_then(VecDeque::pop_front)
        };
        let Some(front) = popped else {
            return String::new();
        };
        front
    }

    /// Pops and returns the oldest queued output string for `tool_name` in FIFO order.
    #[must_use]
    pub fn take_output(&self, tool_name: &str) -> String {
        let popped = self
            .lock_state()
            .output_queue_by_tool
            .get_mut(tool_name)
            .and_then(VecDeque::pop_front);
        let Some(front) = popped else {
            return String::new();
        };
        front
    }

    /// Clears all recorded `call_id` entries, per-tool FIFO queues, and latest observations.
    pub fn clear(&self) {
        let mut guard = self.lock_state();
        *guard = ToolExecutionTraceState::default();
    }
}

/// Bridges a tool entry inside an [`llm_tool::ToolRegistry`] into [`crate::tool::Tool`].
pub struct LlmRegistryBridgedTool {
    shared_registry: Arc<llm_tool::ToolRegistry>,
    spec: ToolSpec,
    permission: Permission,
    provenance: llm_tool::ToolProvenance,
    output_sanitization: llm_tool::OutputSanitization,
    timeout: Duration,
    tool_context: llm_tool::ToolContext,
}

impl fmt::Debug for LlmRegistryBridgedTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmRegistryBridgedTool")
            .field("spec", &self.spec)
            .field("permission", &self.permission)
            .field("provenance", &self.provenance)
            .field("timeout", &self.timeout)
            .field("tool_context", &self.tool_context)
            .finish_non_exhaustive()
    }
}

impl LlmRegistryBridgedTool {
    /// Constructs a bridged tool from an `Arc<llm_tool::ToolRegistry>`, a [`llm_tool::ToolDefinition`],
    /// and a shared [`llm_tool::ToolContext`].
    #[must_use]
    pub fn new(
        shared_registry: Arc<llm_tool::ToolRegistry>,
        def: &llm_tool::ToolDefinition,
        tool_context: llm_tool::ToolContext,
    ) -> Self {
        let permission = permission_from_tool_effect(def.effect);
        let spec = ToolSpec::new(
            ToolName::new(def.name.clone()),
            def.description.clone(),
            def.parameter_schema.clone(),
        );
        Self {
            shared_registry,
            spec,
            permission,
            provenance: def.provenance,
            output_sanitization: def.output_sanitization,
            timeout: flm_config::AgentTunablesConfig::default().tool_timeout(),
            tool_context,
        }
    }
}

impl Tool for LlmRegistryBridgedTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.permission
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        if self.provenance.is_trusted() {
            self.permission.to_tool_provenance()
        } else {
            self.provenance
        }
    }

    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        self.output_sanitization
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let tool_name = self.spec.name.clone();
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let mut effective_ctx = if self.tool_context.conversation_id().is_some() {
                self.tool_context.clone()
            } else if let Some(slot) = self.tool_context.get_ext::<ActiveCallerIdSlot>()
                && let Some(cid) = slot.get()
            {
                self.tool_context.clone().with_caller(cid)
            } else {
                self.tool_context.clone()
            };
            if effective_ctx
                .get_ext::<llm_tool::SurrogateVault>()
                .is_none()
                && let Some(ambient_vault) = crate::tool_outcome::current_surrogate_vault()
            {
                effective_ctx = effective_ctx.with_surrogate_vault(ambient_vault);
            }
            let raw_out = match self
                .shared_registry
                .dispatch(tool_name.as_str(), args.clone(), &effective_ctx)
                .await
            {
                Ok(out) => {
                    if !out.metadata().is_empty()
                        && let Some(slot) = effective_ctx.get_ext::<LastToolCallMetadataSlot>()
                    {
                        match serde_json::to_value(out.metadata()) {
                            Ok(meta_val) => slot.store(meta_val),
                            Err(err) => {
                                tracing::warn!(error = %err, "failed serializing ToolOutput metadata");
                            }
                        }
                    }
                    out
                }
                Err(err) => {
                    if !err.metadata().is_empty()
                        && let Some(slot) = effective_ctx.get_ext::<LastToolCallMetadataSlot>()
                    {
                        match serde_json::to_value(err.metadata()) {
                            Ok(meta_val) => slot.store(meta_val),
                            Err(ser_err) => {
                                tracing::warn!(error = %ser_err, "failed serializing ToolError metadata");
                            }
                        }
                    }
                    return Err(ToolError::ExecutionFailed {
                        name: tool_name,
                        message: format!("{err}"),
                    });
                }
            };
            let sanitized = self.output_sanitization.apply(raw_out);
            let active_vault = effective_ctx.get_ext::<llm_tool::SurrogateVault>();
            let redacted = crate::tool_outcome::redact_with_surrogate_vault(
                active_vault.as_ref(),
                sanitized.content(),
            );
            serde_json::from_str::<serde_json::Value>(&redacted)
                .or_else(|_not_json| Ok(serde_json::Value::String(redacted.into_owned())))
        })
    }
}

/// Wraps any [`Tool`] with [`Hooks`] middleware (`TransformToolInput`, `PreToolCallDecide`,
/// `PostToolCall`, `OnToolError`) and optional [`ToolExecutionTraceLog`] recording.
pub struct HookedToolAdapter {
    inner: Arc<dyn Tool>,
    hooks: Option<Arc<Hooks>>,
    metadata_slot: LastToolCallMetadataSlot,
    trace_log: Option<ToolExecutionTraceLog>,
}

impl fmt::Debug for HookedToolAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookedToolAdapter")
            .field("tool", &self.inner.name())
            .field("has_hooks", &self.hooks.is_some())
            .finish_non_exhaustive()
    }
}

impl HookedToolAdapter {
    /// Creates a new `HookedToolAdapter` around `inner` and `hooks`.
    #[must_use]
    pub fn new(inner: Arc<dyn Tool>, hooks: Arc<Hooks>) -> Self {
        Self {
            inner,
            hooks: Some(hooks),
            metadata_slot: LastToolCallMetadataSlot::new(),
            trace_log: None,
        }
    }

    /// Creates a `HookedToolAdapter` with optional `hooks`, a shared `metadata_slot`, and `trace_log`.
    #[must_use]
    pub fn with_trace_and_metadata(
        inner: Arc<dyn Tool>,
        hooks: Option<Arc<Hooks>>,
        metadata_slot: LastToolCallMetadataSlot,
        trace_log: Option<ToolExecutionTraceLog>,
    ) -> Self {
        Self {
            inner,
            hooks,
            metadata_slot,
            trace_log,
        }
    }
}

impl Tool for HookedToolAdapter {
    fn spec(&self) -> &ToolSpec {
        self.inner.spec()
    }

    fn permission(&self) -> Permission {
        self.inner.permission()
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        self.inner.tool_provenance()
    }

    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        self.inner.output_sanitization()
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        self.inner.required_capabilities()
    }

    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        self.inner.replayed_provenance(output)
    }

    fn execution_affinity(&self) -> ExecutionAffinity {
        self.inner.execution_affinity()
    }

    fn timeout(&self) -> Duration {
        self.inner.timeout()
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let tool_name = self.inner.name().clone();
        Box::pin(async move {
            let call_id = crate::tool_outcome::current_tool_ctx().and_then(|ctx| ctx.tool_call_id);
            let mut effective_args: Cow<'a, serde_json::Value> = Cow::Borrowed(args);
            if let Some(ref h) = self.hooks {
                if h.has_transform_tool_input() {
                    let initial_ctx = PreToolCallDecideContext::new(
                        tool_name.as_str(),
                        effective_args.as_ref().clone(),
                    );
                    effective_args = Cow::Owned(h.run_transform_tool_input(&initial_ctx));
                }
                if h.has_pre_tool_call_decide() {
                    let decide_ctx = PreToolCallDecideContext::new(
                        tool_name.as_str(),
                        effective_args.as_ref().clone(),
                    );
                    let decision = h.run_pre_tool_call_decide(&decide_ctx);
                    if !decision.allow {
                        if let Some(ref tr) = self.trace_log {
                            tr.record_start_for_call(
                                call_id.as_deref(),
                                tool_name.as_str(),
                                effective_args.to_string(),
                            );
                            tr.record_finish_for_call(
                                call_id.as_deref(),
                                tool_name.as_str(),
                                decision.message.clone(),
                            );
                        }
                        return Err(ToolError::PermissionDenied {
                            name: tool_name,
                            permission: self.inner.permission(),
                            reason: decision.message,
                        });
                    }
                }
            }

            if let Some(ref tr) = self.trace_log {
                tr.record_start_for_call(
                    call_id.as_deref(),
                    tool_name.as_str(),
                    effective_args.to_string(),
                );
            }

            let _cleared = self.metadata_slot.take();
            match self.inner.execute(effective_args.as_ref()).await {
                Ok(val) => {
                    let has_post = self.hooks.as_ref().is_some_and(|h| h.has_post_tool_call());
                    if self.trace_log.is_some() || has_post {
                        let result_str = match &val {
                            serde_json::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        if let Some(ref tr) = self.trace_log {
                            tr.record_finish_for_call(
                                call_id.as_deref(),
                                tool_name.as_str(),
                                result_str.clone(),
                            );
                        }
                        if has_post && let Some(ref h) = self.hooks {
                            let metadata = match self.metadata_slot.take() {
                                Some(m) => m,
                                None => serde_json::Value::Null,
                            };
                            let owned_args = effective_args.into_owned();
                            h.run_post_tool_call(&PostToolCallContext {
                                tool_name: tool_name.as_str().to_owned(),
                                tool_args: owned_args.clone(),
                                arguments: owned_args,
                                result: result_str,
                                metadata,
                            });
                        }
                    }
                    Ok(val)
                }
                Err(err) => {
                    let has_err_hook = self.hooks.as_ref().is_some_and(|h| h.has_on_tool_error());
                    if self.trace_log.is_some() || has_err_hook {
                        let err_msg = match &err {
                            ToolError::ExecutionFailed { message, .. } => message.clone(),
                            other => other.to_string(),
                        };
                        if has_err_hook && let Some(ref h) = self.hooks {
                            let metadata = match self.metadata_slot.take() {
                                Some(m) => m,
                                None => serde_json::Value::Null,
                            };
                            let owned_args = effective_args.into_owned();
                            let err_ctx = OnToolErrorContext {
                                tool_name: tool_name.as_str().to_owned(),
                                tool_args: owned_args.clone(),
                                arguments: owned_args,
                                error: err_msg.clone(),
                                metadata,
                            };
                            if let Some(replacement) = h.run_on_tool_error(&err_ctx) {
                                if let Some(ref tr) = self.trace_log {
                                    tr.record_finish_for_call(
                                        call_id.as_deref(),
                                        tool_name.as_str(),
                                        replacement.clone(),
                                    );
                                }
                                return Ok(serde_json::Value::String(replacement));
                            }
                        }
                        if let Some(ref tr) = self.trace_log {
                            tr.record_finish_for_call(
                                call_id.as_deref(),
                                tool_name.as_str(),
                                err_msg,
                            );
                        }
                    }
                    Err(err)
                }
            }
        })
    }
}

/// Trait allowing [`super::AgentBuilder::tools`] to accept either [`crate::ToolRegistry`] or
/// [`llm_tool::ToolRegistry`] (`agy_bridge::tools::ToolRegistry`).
pub trait IntoAgentTools {
    /// Converts `self` into a `(ToolRegistry, HashSet<String>)` where the set contains custom tool names.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if any tool name is invalid or duplicated.
    fn into_agent_tools(self) -> Result<(ToolRegistry, HashSet<String>), RegistryError>;
}

impl IntoAgentTools for ToolRegistry {
    fn into_agent_tools(self) -> Result<(ToolRegistry, HashSet<String>), RegistryError> {
        let custom_names = self
            .tool_names()
            .into_iter()
            .map(|n| n.0)
            .collect::<HashSet<_>>();
        Ok((self, custom_names))
    }
}

impl IntoAgentTools for Arc<ToolRegistry> {
    fn into_agent_tools(self) -> Result<(ToolRegistry, HashSet<String>), RegistryError> {
        let cloned = (*self).clone();
        cloned.into_agent_tools()
    }
}

impl IntoAgentTools for llm_tool::ToolRegistry {
    fn into_agent_tools(self) -> Result<(ToolRegistry, HashSet<String>), RegistryError> {
        let mut reg = ToolRegistry::new(Policy::default_desktop());
        let custom_names = reg.merge_llm_tool_registry(self)?;
        Ok((reg, custom_names))
    }
}

impl ToolRegistry {
    /// Returns a reference to the shared [`llm_tool::ToolContext`] passed to `#[llm_tool]` invocations.
    #[must_use]
    pub const fn tool_context(&self) -> &llm_tool::ToolContext {
        &self.tool_context
    }

    /// Replaces the shared [`llm_tool::ToolContext`] on this registry.
    pub fn set_tool_context(&mut self, ctx: llm_tool::ToolContext) {
        if ctx.get_ext::<LastToolCallMetadataSlot>().is_none()
            && let Err(err) = ctx.set_ext(LastToolCallMetadataSlot::new())
        {
            tracing::warn!(error = %err, "failed attaching LastToolCallMetadataSlot to ToolContext");
        }
        if ctx.get_ext::<ActiveCallerIdSlot>().is_none()
            && let Err(err) = ctx.set_ext(ActiveCallerIdSlot::new())
        {
            tracing::warn!(error = %err, "failed attaching ActiveCallerIdSlot to ToolContext");
        }
        if ctx
            .get_ext::<crate::registry::InheritedTurnTaintSlot>()
            .is_none()
        {
            let preserved = self
                .tool_context
                .get_ext::<crate::registry::InheritedTurnTaintSlot>()
                .unwrap_or_else(crate::registry::InheritedTurnTaintSlot::new);
            if let Err(err) = ctx.set_ext(preserved) {
                tracing::warn!(error = %err, "failed attaching InheritedTurnTaintSlot to ToolContext");
            }
        }
        self.tool_context = ctx;
    }

    /// Builder method setting the shared [`llm_tool::ToolContext`] on this registry.
    #[must_use]
    pub fn with_tool_context(mut self, ctx: llm_tool::ToolContext) -> Self {
        self.set_tool_context(ctx);
        self
    }

    /// Returns a cloneable handle to this registry's [`llm_tool::SharedState`].
    #[must_use]
    pub fn shared_state(&self) -> llm_tool::SharedState {
        self.tool_context.shared_state()
    }

    /// Stores a typed extension value in this registry's [`llm_tool::ToolContext`].
    ///
    /// # Errors
    /// Returns [`llm_tool::ToolError`] if the extensions lock is poisoned.
    pub fn set_ext<T: Send + Sync + 'static>(&self, value: T) -> Result<(), llm_tool::ToolError> {
        self.tool_context.set_ext(value)
    }

    /// Retrieves a clone of a typed extension value from this registry's [`llm_tool::ToolContext`].
    #[must_use]
    pub fn get_ext<T: Clone + Send + Sync + 'static>(&self) -> Option<T> {
        self.tool_context.get_ext::<T>()
    }

    /// Registers a `#[llm_tool]` / [`llm_tool::RustTool`] directly on this registry.
    ///
    /// Infers [`Permission`] from [`llm_tool::RustTool::effect`] (`ReadOnly` -> `Pure`,
    /// `Mutating` -> `WriteLocal`, `Destructive` -> `Dangerous`).
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the tool name is invalid or already registered.
    pub fn register_rust_tool<T: llm_tool::RustTool + Send + Sync + 'static>(
        &mut self,
        tool: T,
    ) -> Result<(), RegistryError> {
        let permission = permission_from_tool_effect(tool.effect());
        self.register_inner_with_permission(crate::tool::SharedRustTool(Arc::new(tool)), permission)
    }

    /// Builder method registering a `#[llm_tool]` / [`llm_tool::RustTool`] directly.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the tool name is invalid or already registered.
    pub fn with_rust_tool<T: llm_tool::RustTool + Send + Sync + 'static>(
        mut self,
        tool: T,
    ) -> Result<Self, RegistryError> {
        self.register_rust_tool(tool)?;
        Ok(self)
    }

    /// Registers an inline strongly-typed async closure tool with automatic JSON Schema derivation from `Args`.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the tool name is invalid or already registered.
    pub fn register_fn<Args, Out, F, Fut>(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Result<(), RegistryError>
    where
        Args: DeserializeOwned + schemars::JsonSchema + Send + 'static,
        Out: Into<String> + Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, String>> + Send + 'static,
    {
        self.register_fn_with_permission(name, description, Permission::Pure, handler)
    }

    /// Registers an inline strongly-typed async closure tool with an explicit [`Permission`].
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the tool name is invalid or already registered.
    pub fn register_fn_with_permission<Args, Out, F, Fut>(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        permission: Permission,
        handler: F,
    ) -> Result<(), RegistryError>
    where
        Args: DeserializeOwned + schemars::JsonSchema + Send + 'static,
        Out: Into<String> + Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, String>> + Send + 'static,
    {
        let name_str = name.into();
        let desc_str = description.into();
        let tool_name = ToolName::new(name_str);
        let spec = ToolSpec::from_schema::<Args>(tool_name.clone(), desc_str);
        let arc_handler = Arc::new(handler);
        let fn_tool = AsyncFunctionTool::new(spec, permission, move |raw_args| {
            let h = Arc::clone(&arc_handler);
            let t_name = tool_name.clone();
            let cloned_args = raw_args.clone();
            Box::pin(async move {
                let parsed: Args =
                    serde_json::from_value(cloned_args).map_err(|err| ToolError::InvalidArgs {
                        name: t_name.clone(),
                        reason: format!("failed to deserialize tool arguments: {err}"),
                    })?;
                let out = h(parsed).await.map_err(|msg| ToolError::ExecutionFailed {
                    name: t_name,
                    message: msg,
                })?;
                let out_str: String = out.into();
                match serde_json::from_str::<serde_json::Value>(&out_str) {
                    Ok(json_val) => Ok(json_val),
                    Err(err) => {
                        tracing::trace!(error = %err, "fn tool output is plain text");
                        Ok(serde_json::Value::String(out_str))
                    }
                }
            })
        });
        self.register(fn_tool)
    }

    /// Builder method registering an inline strongly-typed async closure tool.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the tool name is invalid or already registered.
    pub fn with_fn_tool<Args, Out, F, Fut>(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Result<Self, RegistryError>
    where
        Args: DeserializeOwned + schemars::JsonSchema + Send + 'static,
        Out: Into<String> + Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, String>> + Send + 'static,
    {
        self.register_fn(name, description, handler)?;
        Ok(self)
    }

    /// Merges all tools from an [`llm_tool::ToolRegistry`] (`agy_bridge::tools::ToolRegistry`)
    /// into this [`ToolRegistry`], returning the set of imported tool names.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if any tool name is invalid.
    pub fn merge_llm_tool_registry(
        &mut self,
        llm_reg: llm_tool::ToolRegistry,
    ) -> Result<HashSet<String>, RegistryError> {
        let defs = llm_reg.definitions();
        let shared = Arc::new(llm_reg);
        if let Err(err) = self.tool_context.set_ext(Arc::clone(&shared)) {
            tracing::warn!(error = %err, "failed attaching Arc<llm_tool::ToolRegistry> to ToolContext");
        }
        let mut names = HashSet::with_capacity(defs.len());
        for def in &defs {
            let bridged =
                LlmRegistryBridgedTool::new(Arc::clone(&shared), def, self.tool_context.clone());
            let _prev = self.register_or_replace(Arc::new(bridged))?;
            names.insert(def.name.clone());
        }
        Ok(names)
    }

    /// Wraps all currently registered tools in this registry with [`HookedToolAdapter`] so
    /// [`Hooks`] middleware callbacks run on every tool invocation.
    pub fn attach_hooks(&mut self, hooks: &Arc<Hooks>) {
        self.attach_hooks_and_trace(Some(hooks), None);
    }

    /// Wraps all currently registered tools in this registry with [`HookedToolAdapter`]
    /// configured with optional [`Hooks`] and [`ToolExecutionTraceLog`].
    pub fn attach_hooks_and_trace(
        &mut self,
        hooks: Option<&Arc<Hooks>>,
        trace_log: Option<&ToolExecutionTraceLog>,
    ) {
        let tool_hooks = hooks.filter(|h| h.has_tool_callbacks());
        if tool_hooks.is_none() && trace_log.is_none() {
            return;
        }
        let metadata_slot = self
            .tool_context
            .get_ext::<LastToolCallMetadataSlot>()
            .unwrap_or_else(|| {
                let slot = LastToolCallMetadataSlot::new();
                if let Err(err) = self.tool_context.set_ext(slot.clone()) {
                    tracing::warn!(error = %err, "failed attaching LastToolCallMetadataSlot to ToolContext");
                }
                slot
            });
        let existing_keys: Vec<ToolName> = self.tools.keys().cloned().collect();
        for key in existing_keys {
            if let Some(existing_tool) = self.tools.get(&key).cloned() {
                let hooked: Arc<dyn Tool> = Arc::new(HookedToolAdapter::with_trace_and_metadata(
                    existing_tool,
                    tool_hooks.cloned(),
                    metadata_slot.clone(),
                    trace_log.cloned(),
                ));
                self.tools.insert(key, hooked);
            }
        }
    }

    /// Returns [`AvailableTool`] metadata descriptors for all currently enabled tools in this registry.
    #[must_use]
    pub fn available_tools(&self, custom_tool_names: &HashSet<String>) -> Vec<AvailableTool> {
        let specs = self.tool_specs();
        specs
            .iter()
            .map(|spec| {
                let name_str = spec.name.as_str();
                let source = if name_str.starts_with("mcp__") {
                    ToolSource::Mcp
                } else if custom_tool_names.contains(name_str) {
                    ToolSource::Custom
                } else {
                    ToolSource::Builtin
                };
                AvailableTool {
                    name: name_str.to_owned(),
                    description: spec.description.clone(),
                    parameter_schema: spec.parameters.clone(),
                    source,
                }
            })
            .collect()
    }
}
