#![forbid(unsafe_code)]
//! First-class `batch` tool ([`Batch`] implementing [`llm_tool::RustTool`]) and concurrent wave
//! execution for multi-`<tool_call>` turns.

use std::{borrow::Cow, sync::Arc};

use futures::future::join_all;
use serde::{Deserialize, Serialize};

use crate::{
    parser::ParsedToolCall,
    permission::Permission,
    prompts::render_tool_batch_description,
    registry::ToolRegistry,
    tool::{Tool, ToolCtx, ToolError, ToolFuture, ToolOutcome, ToolSpec},
    types::ToolName,
};

/// Canonical tool name for the `batch` meta-tool.
pub const TOOL_NAME_BATCH: &str = "batch";

/// Execution mode for a batched set of tool calls.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum BatchExecutionMode {
    /// Execute all calls concurrently in parallel (default).
    #[default]
    #[serde(alias = "Parallel")]
    Parallel,
    /// Execute all calls in parallel including mutating/destructive tools.
    #[serde(alias = "ParallelAllowDestructive")]
    ParallelAllowDestructive,
    /// Execute calls sequentially in order and stop at the first error.
    #[serde(alias = "SequentialStopOnError", alias = "sequential")]
    SequentialStopOnError,
}

/// Specification for a single tool invocation within a `batch` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BatchToolCallSpec {
    /// Caller-supplied or positional call identifier.
    #[serde(default)]
    pub id: String,
    /// Target tool name to invoke.
    #[serde(alias = "tool")]
    pub name: String,
    /// JSON arguments object passed to the target tool.
    #[serde(default, alias = "args")]
    pub arguments: serde_json::Value,
}

/// Execution strategy applied when a `batch` call omits `mode`.
pub const DEFAULT_BATCH_EXECUTION_MODE: BatchExecutionMode = BatchExecutionMode::Parallel;

/// Static one-line fallback for [`Batch::DESCRIPTION`]; [`llm_tool::RustTool::description`]
/// renders the full `prompts/tools/batch.tmpl.md` body at runtime.
const BATCH_STATIC_DESCRIPTION: &str = "Execute multiple tool invocations concurrently in a \
                                        single batch or sequentially with stop-on-error";

/// Arguments accepted by the `batch` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BatchArgs {
    /// Ordered list of tool calls to execute in this batch.
    pub calls: Vec<BatchToolCallSpec>,
    /// Execution strategy (`"parallel"` by default or `"sequential_stop_on_error"`).
    #[serde(default, alias = "execution_mode")]
    pub mode: BatchExecutionMode,
}

/// Result record for a single tool invocation inside a batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BatchItemOutcome {
    /// Tool call identifier (`call_0`, `call_1`, or caller-supplied ID).
    pub id: String,
    /// Target tool name.
    pub name: String,
    /// Whether the tool succeeded.
    pub ok: bool,
    /// Structured JSON output on success or error description on failure.
    pub output: serde_json::Value,
    /// Optional error message string when `ok == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregated result returned by the `batch` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BatchResult {
    /// Execution strategy used.
    pub mode: BatchExecutionMode,
    /// Total calls requested.
    pub requested_count: usize,
    /// Number of calls that succeeded (`ok == true`).
    pub succeeded: usize,
    /// Number of calls that failed (`ok == false`).
    pub failed: usize,
    /// Ordered outcomes matching the input `calls` sequence.
    pub results: Vec<BatchItemOutcome>,
}

impl BatchResult {
    /// Constructs a [`BatchResult`] and computes `succeeded` and `failed` counts from `results`.
    #[must_use]
    pub fn from_outcomes(
        mode: BatchExecutionMode,
        requested_count: usize,
        results: Vec<BatchItemOutcome>,
    ) -> Self {
        let succeeded = results.iter().filter(|r| r.ok).count();
        let failed = results.len().saturating_sub(succeeded);
        Self {
            mode,
            requested_count,
            succeeded,
            failed,
            results,
        }
    }
}

/// Parameters accepted by the [`Batch`] tool (`calls` plus an optional `mode`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, schemars::JsonSchema)]
pub struct BatchParams {
    /// Ordered list of tool calls (`{ "id", "name", "arguments" }`) to execute.
    pub calls: Vec<BatchToolCallSpec>,
    /// Execution mode: `"parallel"` (default) or `"sequential_stop_on_error"`.
    #[serde(default)]
    pub mode: Option<BatchExecutionMode>,
}

/// [`llm_tool::RustTool`] implementation of the idempotent `batch` meta-tool, described by
/// `prompts/tools/batch.tmpl.md` and executed by [`batch`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Batch;

impl llm_tool::RustTool for Batch {
    type Params = BatchParams;
    const NAME: &'static str = TOOL_NAME_BATCH;
    const DESCRIPTION: &'static str = BATCH_STATIC_DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> Cow<'static, str> {
        let rendered = render_tool_batch_description();
        if rendered.is_empty() {
            Cow::Borrowed(Self::DESCRIPTION)
        } else {
            Cow::Owned(rendered)
        }
    }

    async fn call(
        &self,
        params: Self::Params,
        ctx: &llm_tool::ToolContext,
    ) -> Result<llm_tool::ToolOutput, llm_tool::ToolError> {
        let result = batch(params.calls, params.mode, ctx).await?;
        llm_tool::ToolOutput::from_metadata(&result)
    }
}

/// Executes `calls` against the [`ToolRegistry`] (or [`llm_tool::ToolRegistry`]) attached to
/// `ctx`, defaulting `mode` to [`DEFAULT_BATCH_EXECUTION_MODE`].
///
/// # Errors
/// Returns an [`llm_tool::ToolError`] when neither registry is attached to `ctx`.
pub async fn batch(
    calls: Vec<BatchToolCallSpec>,
    mode: Option<BatchExecutionMode>,
    ctx: &llm_tool::ToolContext,
) -> Result<BatchResult, llm_tool::ToolError> {
    let exec_mode = if let Some(m) = mode {
        m
    } else {
        tracing::trace!(mode = ?DEFAULT_BATCH_EXECUTION_MODE, "batch mode omitted; using default");
        DEFAULT_BATCH_EXECUTION_MODE
    };
    if let Some(registry) = ctx.get_ext::<Arc<ToolRegistry>>() {
        let results = execute_batch_specs(&registry, &calls, exec_mode, None).await;
        return Ok(BatchResult::from_outcomes(exec_mode, calls.len(), results));
    }
    if let Some(llm_reg) = ctx.get_ext::<Arc<llm_tool::ToolRegistry>>() {
        let mut results = Vec::with_capacity(calls.len());
        for (idx, call) in calls.iter().enumerate() {
            let id = if call.id.is_empty() {
                format!("batch_{idx}")
            } else {
                call.id.clone()
            };
            match llm_reg
                .dispatch(&call.name, call.arguments.clone(), ctx)
                .await
            {
                Ok(out) => results.push(BatchItemOutcome {
                    id,
                    name: call.name.clone(),
                    ok: true,
                    output: serde_json::Value::String(out.into_content()),
                    error: None,
                }),
                Err(err) => {
                    results.push(BatchItemOutcome {
                        id,
                        name: call.name.clone(),
                        ok: false,
                        output: BatchItemErrorPayload::new(err.message.clone(), None).into_value(),
                        error: Some(err.message),
                    });
                    if exec_mode == BatchExecutionMode::SequentialStopOnError {
                        break;
                    }
                }
            }
        }
        return Ok(BatchResult::from_outcomes(exec_mode, calls.len(), results));
    }
    Err(llm_tool::ToolError::new(
        "batch tool requires a ToolRegistry attached to ToolContext",
    ))
}

/// Strongly-typed error payload serialized into [`BatchItemOutcome::output`] on tool failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchItemErrorPayload {
    /// Human-readable error message.
    pub error: String,
    /// Optional structured error code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl BatchItemErrorPayload {
    /// Constructs a new [`BatchItemErrorPayload`].
    #[must_use]
    pub fn new(error: impl Into<String>, code: Option<&str>) -> Self {
        Self {
            error: error.into(),
            code: code.map(str::to_owned),
        }
    }

    fn into_value(self) -> serde_json::Value {
        match serde_json::to_value(&self) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, "Failed serializing BatchItemErrorPayload");
                serde_json::Value::String(self.error)
            }
        }
    }
}

/// Executes a slice of [`BatchToolCallSpec`] items against [`ToolRegistry`] in `Parallel` or
/// `SequentialStopOnError` mode, preserving exact call order.
pub async fn execute_batch_specs(
    registry: &ToolRegistry,
    calls: &[BatchToolCallSpec],
    mode: BatchExecutionMode,
    ctx: Option<&ToolCtx>,
) -> Vec<BatchItemOutcome> {
    let caller_conv_id = registry
        .tool_context()
        .get_ext::<crate::tool::ActiveCallerIdSlot>()
        .and_then(|slot| slot.get())
        .filter(|s| !s.is_empty())
        .map(crate::types::ConversationId::new);
    match mode {
        BatchExecutionMode::Parallel | BatchExecutionMode::ParallelAllowDestructive => {
            let allow_destructive = matches!(mode, BatchExecutionMode::ParallelAllowDestructive);
            let conv_ref = caller_conv_id.as_ref();
            let futs = calls.iter().enumerate().map(|(idx, call)| async move {
                let id = if call.id.is_empty() {
                    format!("batch_{idx}")
                } else {
                    call.id.clone()
                };
                if call.name == TOOL_NAME_BATCH {
                    let msg = "recursive batch invocation is not allowed".to_owned();
                    return BatchItemOutcome {
                        id,
                        name: call.name.clone(),
                        ok: false,
                        output: BatchItemErrorPayload::new(msg.clone(), None).into_value(),
                        error: Some(msg),
                    };
                }
                let tool_name = ToolName::new(call.name.clone());
                if !allow_destructive
                    && let Some(sub_tool) = registry.get(&tool_name)
                    && (sub_tool.permission().is_dangerous()
                        || sub_tool.permission().to_tool_effect()
                            == llm_tool::ToolEffect::Destructive)
                {
                    let msg = format!(
                        "destructive or dangerous tool '{}' cannot execute in parallel batch mode (use sequential_stop_on_error)",
                        call.name
                    );
                    return BatchItemOutcome {
                        id,
                        name: call.name.clone(),
                        ok: false,
                        output: BatchItemErrorPayload::new(msg.clone(), Some("DESTRUCTIVE_BATCH"))
                            .into_value(),
                        error: Some(msg),
                    };
                }
                let res = match ctx {
                    Some(c) => {
                        crate::tool::with_tool_ctx(
                            c.clone(),
                            registry.dispatch(&tool_name, &call.arguments, conv_ref),
                        )
                        .await
                    }
                    None => registry.dispatch(&tool_name, &call.arguments, conv_ref).await,
                };
                match res {
                    Ok(val) => BatchItemOutcome {
                        id,
                        name: call.name.clone(),
                        ok: true,
                        output: val,
                        error: None,
                    },
                    Err(err) => {
                        let msg = err.to_string();
                        BatchItemOutcome {
                            id,
                            name: call.name.clone(),
                            ok: false,
                            output: BatchItemErrorPayload::new(msg.clone(), Some(err.code()))
                                .into_value(),
                            error: Some(msg),
                        }
                    }
                }
            });
            join_all(futs).await
        }
        BatchExecutionMode::SequentialStopOnError => {
            let mut results = Vec::with_capacity(calls.len());
            for (idx, call) in calls.iter().enumerate() {
                let id = if call.id.is_empty() {
                    format!("batch_{idx}")
                } else {
                    call.id.clone()
                };
                if call.name == TOOL_NAME_BATCH {
                    let msg = "recursive batch invocation is not allowed".to_owned();
                    results.push(BatchItemOutcome {
                        id,
                        name: call.name.clone(),
                        ok: false,
                        output: BatchItemErrorPayload::new(msg.clone(), None).into_value(),
                        error: Some(msg),
                    });
                    break;
                }
                let tool_name = ToolName::new(call.name.clone());
                let res = match ctx {
                    Some(c) => {
                        crate::tool::with_tool_ctx(
                            c.clone(),
                            registry.dispatch(&tool_name, &call.arguments, caller_conv_id.as_ref()),
                        )
                        .await
                    }
                    None => {
                        registry
                            .dispatch(&tool_name, &call.arguments, caller_conv_id.as_ref())
                            .await
                    }
                };
                match res {
                    Ok(val) => {
                        results.push(BatchItemOutcome {
                            id,
                            name: call.name.clone(),
                            ok: true,
                            output: val,
                            error: None,
                        });
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        results.push(BatchItemOutcome {
                            id,
                            name: call.name.clone(),
                            ok: false,
                            output: BatchItemErrorPayload::new(msg.clone(), Some(err.code()))
                                .into_value(),
                            error: Some(msg),
                        });
                        break;
                    }
                }
            }
            results
        }
    }
}

/// Executes a wave of [`ParsedToolCall`] items concurrently.
///
/// Used when multiple `<tool_call>` blocks or a JSON-array `<tool_call>[...]</tool_call>` are
/// emitted in a single assistant turn; returns `(ParsedToolCall, ToolOutcome)` pairs in
/// deterministic call order.
pub async fn execute_tool_call_batch(
    registry: &ToolRegistry,
    calls: &[ParsedToolCall],
    ctx: &ToolCtx,
) -> Vec<(ParsedToolCall, ToolOutcome)> {
    let futs = calls.iter().map(|call| async move {
        let tool_name = ToolName::new(call.name.clone());
        let res = crate::tool::with_tool_ctx(
            ctx.clone(),
            registry.dispatch(&tool_name, &call.arguments, None),
        )
        .await;
        (call.clone(), ToolOutcome::from_tool_result(res))
    });
    join_all(futs).await
}

/// Adapter exposing the `#[llm_tool] batch` tool (`Batch`) as a native [`Tool`] backed by a [`ToolRegistry`].
pub struct BatchTool {
    spec: ToolSpec,
    registry: Arc<ToolRegistry>,
}

impl std::fmt::Debug for BatchTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl BatchTool {
    /// Creates a new [`BatchTool`] backed by `registry`, using [`ToolSpec::from_rust_tool`] on [`Batch`].
    #[must_use]
    pub fn new(registry: Arc<ToolRegistry>) -> Self {
        let mut spec = ToolSpec::from_rust_tool(&Batch);
        if spec.description.is_empty() {
            spec.description = render_tool_batch_description();
        }
        Self { spec, registry }
    }
}

pub(crate) fn normalize_batch_args(args: &serde_json::Value) -> serde_json::Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let mut normalized = obj.clone();
    if !normalized.contains_key("mode")
        && let Some(exec_mode) = normalized.remove("execution_mode")
    {
        let mapped = match exec_mode.as_str() {
            Some("sequential") => serde_json::Value::String("sequential_stop_on_error".to_owned()),
            _ => exec_mode,
        };
        normalized.insert("mode".to_owned(), mapped);
    } else if let Some(serde_json::Value::String(m)) = normalized.get("mode")
        && m == "sequential"
    {
        normalized.insert(
            "mode".to_owned(),
            serde_json::Value::String("sequential_stop_on_error".to_owned()),
        );
    }
    let _ignored = normalized.remove("continue_on_error");
    if let Some(serde_json::Value::Array(calls)) = normalized.get_mut("calls") {
        for call in calls {
            if let Some(call_obj) = call.as_object_mut() {
                if !call_obj.contains_key("name")
                    && let Some(t) = call_obj.remove("tool")
                {
                    call_obj.insert("name".to_owned(), t);
                }
                if !call_obj.contains_key("arguments")
                    && let Some(a) = call_obj.remove("args")
                {
                    call_obj.insert("arguments".to_owned(), a);
                }
            }
        }
    }
    serde_json::Value::Object(normalized)
}

const BATCH_RESULTS_KEY: &str = "results";
const BATCH_ITEM_NAME_KEY: &str = "name";
const BATCH_ITEM_OUTPUT_KEY: &str = "output";
const BATCH_PROVENANCE_PREFIX: &str = "batch://";

impl Tool for BatchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        let items = output.get(BATCH_RESULTS_KEY)?.as_array()?;
        let mut mcp_fallback: Option<crate::provenance::Provenance> = None;
        for item in items {
            let Some(sub_name_str) = item
                .get(BATCH_ITEM_NAME_KEY)
                .and_then(serde_json::Value::as_str)
            else {
                continue;
            };
            let sub_name = ToolName::new(sub_name_str);
            if let Some(sub_tool) = self.registry.get(&sub_name) {
                if let Some(item_out) = item.get(BATCH_ITEM_OUTPUT_KEY)
                    && let Some(rep) = sub_tool.replayed_provenance(item_out)
                    && rep.is_untrusted_network()
                {
                    if matches!(rep, crate::provenance::Provenance::Network { .. }) {
                        return Some(rep);
                    }
                    if mcp_fallback.is_none() {
                        mcp_fallback = Some(rep);
                    }
                }
                if sub_tool.permission() == Permission::Network
                    || sub_tool.tool_provenance() == llm_tool::ToolProvenance::UntrustedNetwork
                {
                    return Some(crate::provenance::Provenance::Network {
                        url: format!("{BATCH_PROVENANCE_PREFIX}{sub_name_str}"),
                    });
                }
                if sub_tool.tool_provenance() == llm_tool::ToolProvenance::ExternalMcp {
                    if mcp_fallback.is_none() {
                        mcp_fallback =
                            Some(crate::hardening::untrusted_mcp_provenance(sub_name_str));
                    }
                    continue;
                }
            }
            if sub_name_str.contains(crate::hardening::MCP_TOOL_NAMESPACE_SEP) {
                if mcp_fallback.is_none() {
                    mcp_fallback = Some(crate::hardening::untrusted_mcp_provenance(sub_name_str));
                }
                continue;
            }
            match self.registry.declared_provenance(&sub_name) {
                Some(llm_tool::ToolProvenance::UntrustedNetwork) => {
                    return Some(crate::provenance::Provenance::Network {
                        url: format!("{BATCH_PROVENANCE_PREFIX}{sub_name_str}"),
                    });
                }
                Some(llm_tool::ToolProvenance::ExternalMcp) if mcp_fallback.is_none() => {
                    mcp_fallback = Some(crate::hardening::untrusted_mcp_provenance(sub_name_str));
                }
                _ => {}
            }
        }
        mcp_fallback
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let normalized = normalize_batch_args(args);
            self.spec.validate_args(&normalized)?;
            let parsed: BatchArgs =
                serde_json::from_value(normalized).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid batch arguments: {err}"),
                })?;
            let results =
                execute_batch_specs(&self.registry, &parsed.calls, parsed.mode, None).await;
            let batch_res = BatchResult::from_outcomes(parsed.mode, parsed.calls.len(), results);
            serde_json::to_value(batch_res).map_err(|err| ToolError::Internal {
                name: self.name().clone(),
                message: format!("failed serializing batch result: {err}"),
            })
        })
    }

    fn execute_with_ctx<'a>(&'a self, args: &'a serde_json::Value, ctx: ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let normalized = normalize_batch_args(args);
            self.spec.validate_args(&normalized)?;
            let parsed: BatchArgs =
                serde_json::from_value(normalized).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid batch arguments: {err}"),
                })?;
            let results =
                execute_batch_specs(&self.registry, &parsed.calls, parsed.mode, Some(&ctx)).await;
            let batch_res = BatchResult::from_outcomes(parsed.mode, parsed.calls.len(), results);
            serde_json::to_value(batch_res).map_err(|err| ToolError::Internal {
                name: self.name().clone(),
                message: format!("failed serializing batch result: {err}"),
            })
        })
    }
}

crate::impl_rust_tool_for!(
    BatchTool,
    BatchArgs,
    TOOL_NAME_BATCH,
    BATCH_STATIC_DESCRIPTION,
    render_tool_batch_description
);
