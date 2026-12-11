#![forbid(unsafe_code)]
//! Closure, async-function, and `llm_tool::RustTool` adapters for [`crate::tool::Tool`].

use super::{Duration, ExecutionAffinity, Permission, Tool, ToolError, ToolFuture, ToolSpec, fmt};

/// A synchronous closure-backed tool.
pub struct FunctionTool<F>
where
    F: Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync,
{
    spec: ToolSpec,
    permission: Permission,
    timeout: Duration,
    handler: F,
}

impl<F> fmt::Debug for FunctionTool<F>
where
    F: Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FunctionTool")
            .field("spec", &self.spec)
            .field("permission", &self.permission)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl<F> FunctionTool<F>
where
    F: Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync,
{
    /// Creates a new synchronous function tool.
    #[must_use]
    pub const fn new(spec: ToolSpec, permission: Permission, handler: F) -> Self {
        Self {
            spec,
            permission,
            timeout: Duration::from_secs(flm_config::DEFAULT_TOOL_TIMEOUT_SECS),
            handler,
        }
    }

    /// Sets a custom timeout for this tool.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

impl<F> Tool for FunctionTool<F>
where
    F: Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync,
{
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.permission
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        (self.handler)(args)
    }
}

/// Type alias for async tool handler function closure.
pub type AsyncHandler = Box<dyn for<'a> Fn(&'a serde_json::Value) -> ToolFuture<'a> + Send + Sync>;

/// An asynchronous closure-backed tool.
pub struct AsyncFunctionTool {
    spec: ToolSpec,
    permission: Permission,
    timeout: Duration,
    affinity: ExecutionAffinity,
    handler: AsyncHandler,
}

impl fmt::Debug for AsyncFunctionTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncFunctionTool")
            .field("spec", &self.spec)
            .field("permission", &self.permission)
            .field("timeout", &self.timeout)
            .field("affinity", &self.affinity)
            .finish_non_exhaustive()
    }
}

impl AsyncFunctionTool {
    /// Creates a new asynchronous tool from a spec, permission, and async handler.
    #[must_use]
    pub fn new<H>(spec: ToolSpec, permission: Permission, handler: H) -> Self
    where
        H: for<'a> Fn(&'a serde_json::Value) -> ToolFuture<'a> + Send + Sync + 'static,
    {
        Self {
            spec,
            permission,
            timeout: flm_config::AgentTunablesConfig::default().tool_timeout(),
            affinity: ExecutionAffinity::Inline,
            handler: Box::new(handler),
        }
    }

    /// Sets a custom timeout for this tool.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the [`ExecutionAffinity`] (`Inline`, `Backgroundable`, or `AlwaysBackground`, `L72.B.4`).
    #[must_use]
    pub const fn with_execution_affinity(mut self, affinity: ExecutionAffinity) -> Self {
        self.affinity = affinity;
        self
    }
}

impl Tool for AsyncFunctionTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.permission
    }

    fn execution_affinity(&self) -> ExecutionAffinity {
        self.affinity
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        (self.handler)(args)
    }
}

/// Shared slot in [`llm_tool::ToolContext`] extensions recording the active conversation/caller ID
/// even for tools registered before the conversation ID was bound.
#[derive(Clone, Debug, Default)]
pub struct ActiveCallerIdSlot(pub std::sync::Arc<std::sync::Mutex<Option<String>>>);

impl ActiveCallerIdSlot {
    /// Creates a new empty caller ID slot.
    #[must_use]
    pub fn new() -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(None)))
    }

    /// Stores the active conversation/caller ID.
    pub fn set(&self, caller_id: impl Into<String>) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(caller_id.into());
    }

    /// Returns the currently stored conversation/caller ID, if any.
    #[must_use]
    pub fn get(&self) -> Option<String> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// Shared slot in [`llm_tool::ToolContext`] extensions recording the most recent
/// `ToolOutput::metadata()` or `ToolError::metadata()` for middleware hooks (`PostToolCall` / `OnToolError`).
#[derive(Clone, Debug, Default)]
pub struct LastToolCallMetadataSlot(
    pub std::sync::Arc<std::sync::Mutex<Option<serde_json::Value>>>,
);

impl LastToolCallMetadataSlot {
    /// Creates a new empty metadata slot.
    #[must_use]
    pub fn new() -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(None)))
    }

    /// Stores a metadata JSON value in this slot.
    pub fn store(&self, metadata: serde_json::Value) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(metadata);
    }

    /// Takes the most recently stored metadata JSON value, if any.
    #[must_use]
    pub fn take(&self) -> Option<serde_json::Value> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// Strongly-typed adapter bridging any [`llm_tool::RustTool`] (`#[llm_tool]`) into [`Tool`].
pub struct RustToolAdapter<T: llm_tool::RustTool> {
    inner: T,
    spec: ToolSpec,
    permission: Permission,
    timeout: Duration,
    tool_context: llm_tool::ToolContext,
}

impl<T: llm_tool::RustTool> fmt::Debug for RustToolAdapter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RustToolAdapter")
            .field("spec", &self.spec)
            .field("permission", &self.permission)
            .field("timeout", &self.timeout)
            .field("tool_context", &self.tool_context)
            .finish_non_exhaustive()
    }
}

impl<T: llm_tool::RustTool> RustToolAdapter<T> {
    /// Wraps a [`llm_tool::RustTool`] (`#[llm_tool]`) with the given [`Permission`].
    #[must_use]
    pub fn new(inner: T, permission: Permission) -> Self {
        let spec = ToolSpec::from_rust_tool(&inner);
        Self {
            inner,
            spec,
            permission,
            timeout: flm_config::AgentTunablesConfig::default().tool_timeout(),
            tool_context: llm_tool::ToolContext::new(),
        }
    }

    /// Binds a shared [`llm_tool::ToolContext`] (`SharedState`, `extensions`, `conversation_id`) to this adapter.
    #[must_use]
    pub fn with_tool_context(mut self, tool_context: llm_tool::ToolContext) -> Self {
        self.tool_context = tool_context;
        self
    }

    /// Overrides the tool description (for example with an `md-tmpl` rendered description).
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.spec.description = description.into();
        self
    }

    /// Sets a custom timeout for this tool.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns a reference to the underlying [`llm_tool::RustTool`].
    #[must_use]
    pub const fn inner(&self) -> &T {
        &self.inner
    }
}

impl<T: llm_tool::RustTool + 'static> Tool for RustToolAdapter<T> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.permission
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        let inner_prov = self.inner.provenance();
        if inner_prov.is_trusted() {
            self.permission.to_tool_provenance()
        } else {
            inner_prov
        }
    }

    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        <Self as llm_tool::RustTool>::output_sanitization(self)
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(&self.inner)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let tool_name = self.spec.name.clone();
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let typed_params: T::Params =
                serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!("failed to deserialize strongly-typed parameters: {err}"),
                })?;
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
            let raw_output = match self.inner.call(typed_params, &effective_ctx).await {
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
            let output = self.inner.output_sanitization().apply(raw_output);
            let active_vault = effective_ctx.get_ext::<llm_tool::SurrogateVault>();
            let redacted = crate::tool_outcome::redact_with_surrogate_vault(
                active_vault.as_ref(),
                output.content(),
            );
            serde_json::from_str::<serde_json::Value>(&redacted)
                .or_else(|_json_err| Ok(serde_json::Value::String(redacted.into_owned())))
        })
    }
}

impl<T: llm_tool::RustTool> llm_tool::RustTool for RustToolAdapter<T> {
    type Params = T::Params;
    const NAME: &'static str = T::NAME;
    const DESCRIPTION: &'static str = T::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = T::EFFECT;
    const IDEMPOTENT: bool = T::IDEMPOTENT;
    const PROVENANCE: llm_tool::ToolProvenance = T::PROVENANCE;
    const SANITIZE_OUTPUT: bool = T::SANITIZE_OUTPUT;
    const QUARANTINE_OUTPUT: bool = T::QUARANTINE_OUTPUT;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization = T::OUTPUT_SANITIZATION;

    fn effect(&self) -> llm_tool::ToolEffect {
        self.permission.to_tool_effect()
    }

    fn provenance(&self) -> llm_tool::ToolProvenance {
        let inner_prov = self.inner.provenance();
        if inner_prov.is_trusted() {
            self.permission.to_tool_provenance()
        } else {
            inner_prov
        }
    }

    fn is_idempotent(&self) -> bool {
        self.spec.idempotent || self.inner.is_idempotent()
    }

    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        let inner_san = self.inner.output_sanitization();
        if inner_san.is_none() {
            self.permission.to_output_sanitization()
        } else {
            inner_san
        }
    }

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(self.spec.description.clone())
    }

    async fn call(
        &self,
        params: Self::Params,
        ctx: &llm_tool::ToolContext,
    ) -> Result<llm_tool::ToolOutput, llm_tool::ToolError> {
        self.inner.call(params, ctx).await
    }
}

/// Shared `Arc<T>` wrapper implementing [`llm_tool::RustTool`] for any `T: llm_tool::RustTool`,
/// re-exported from [`llm_tool::SharedRustTool`].
pub use llm_tool::SharedRustTool;
