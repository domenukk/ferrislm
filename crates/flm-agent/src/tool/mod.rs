//! Tool traits, specifications, errors, and functional adapters.
//!
//! Provides the core [`Tool`] interface that all executable tools must implement,
//! along with [`ToolSpec`] schema validation, execution limits, and typed error taxonomies.

use std::{fmt, future::Future, pin::Pin, time::Duration};

/// Default timeout for standard tool invocation (30 seconds).
pub use flm_config::DEFAULT_TOOL_TIMEOUT;
use serde::{Deserialize, Serialize};

pub use crate::host_capabilities::{CapabilitySet, HostCapabilities, TargetFamily};
use crate::{permission::Permission, types::ToolName};

mod local_schema;
pub use local_schema::compact_tool_specs_for_local;

/// Maximum allowed argument payload size in bytes (64 KiB).
pub const TOOL_ARGS_MAX_BYTES: usize = 64 * 1024;

/// Maximum allowed tool result payload size in bytes (32 KiB).
pub const TOOL_RESULT_MAX_BYTES: usize = 32 * 1024;

/// Maximum parallel tool calls allowed concurrently.
pub const MAX_PARALLEL_TOOL_CALLS: usize = 4;

/// Maximum tool calls permitted per agent turn.
pub const MAX_TOOL_CALLS_PER_TURN: usize = 16;

/// Machine-readable error code for an unknown tool name.
pub const TOOL_ERR_UNKNOWN_TOOL: &str = "unknown_tool";
/// Machine-readable error code for invalid arguments / schema violation.
pub const TOOL_ERR_INVALID_ARGS: &str = "invalid_args";
/// Machine-readable error code for permission denial.
pub const TOOL_ERR_PERMISSION_DENIED: &str = "permission_denied";
/// Machine-readable error code for execution timeout.
pub const TOOL_ERR_TIMEOUT: &str = "timeout";
/// Machine-readable error code for resource not found.
pub const TOOL_ERR_NOT_FOUND: &str = "not_found";
/// Machine-readable error code for payload exceeding size limit.
pub const TOOL_ERR_TOO_LARGE: &str = "too_large";
/// Machine-readable error code for temporary unavailability.
pub const TOOL_ERR_UNAVAILABLE: &str = "unavailable";
/// Machine-readable error code for internal failure.
pub const TOOL_ERR_INTERNAL: &str = "internal";
pub use crate::tool_outcome::{
    CancelActor, DEFAULT_TOOL_STREAM_CAPACITY, MAX_POST_CANCEL_STEPS, TOOL_STREAM_FLUSH_MS,
    ToolCtx, ToolOutcome, ToolStreamEvent, Visibility, current_tool_ctx, next_stream_timestamp_ms,
    with_tool_ctx,
};

/// Machine-readable error code for general execution failure.
pub const TOOL_ERR_EXECUTION_FAILED: &str = "execution_failed";
/// Machine-readable error code for user/system cancellation (`L75.B.2`).
pub const TOOL_ERR_CANCELLED: &str = "cancelled";

/// Result alias for tool execution returning JSON output or [`ToolError`].
pub type ToolResult = Result<serde_json::Value, ToolError>;

/// Strongly typed error representing failure in tool invocation or validation.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "error_type", content = "details")]
pub enum ToolError {
    /// The requested tool was not found in the registry.
    #[error("unknown tool: '{name}'")]
    UnknownTool {
        /// Name of the missing tool.
        name: ToolName,
    },

    /// Arguments failed validation against the tool's JSON schema.
    #[error("invalid arguments for tool '{name}': {reason}")]
    InvalidArgs {
        /// Name of the tool.
        name: ToolName,
        /// Details of why validation failed.
        reason: String,
    },

    /// Tool execution was denied by policy or user approval.
    #[error("permission denied for tool '{name}' ({permission}): {reason}")]
    PermissionDenied {
        /// Name of the denied tool.
        name: ToolName,
        /// Permission required by the tool.
        permission: Permission,
        /// Reason for denial.
        reason: String,
    },

    /// Tool execution exceeded its allotted timeout.
    #[error("execution of tool '{name}' timed out after {timeout_ms}ms")]
    Timeout {
        /// Name of the tool.
        name: ToolName,
        /// Timeout duration in milliseconds.
        timeout_ms: u64,
    },

    /// A required resource or path was not found.
    #[error("resource not found in tool '{name}': {detail}")]
    NotFound {
        /// Name of the tool.
        name: ToolName,
        /// Detail of missing resource.
        detail: String,
    },

    /// Input or output exceeded maximum allowed size.
    #[error("size limit exceeded in tool '{name}': {detail}")]
    TooLarge {
        /// Name of the tool.
        name: ToolName,
        /// Details of size violation.
        detail: String,
    },

    /// Upstream dependency or service unavailable.
    #[error("service unavailable for tool '{name}': {detail}")]
    Unavailable {
        /// Name of the tool.
        name: ToolName,
        /// Details of unavailability.
        detail: String,
    },

    /// Internal error occurred during tool execution.
    #[error("internal error in tool '{name}': {message}")]
    Internal {
        /// Name of the tool.
        name: ToolName,
        /// Error message.
        message: String,
    },

    /// Execution failed with custom error.
    #[error("execution error in tool '{name}': {message}")]
    ExecutionFailed {
        /// Name of the tool.
        name: ToolName,
        /// Error message.
        message: String,
    },

    /// Tool execution was rejected because `SessionExecutionMode::PlanReadOnly` is active (`L78.D.2`).
    #[error("tool '{name}' denied in PlanReadOnly mode: {guidance}")]
    DeniedInPlanMode {
        /// Name of the mutating tool rejected by the `/plan` dispatcher gate.
        name: ToolName,
        /// Guidance instructing the model to record the change in `PlanArtifact` instead.
        guidance: String,
    },
}

/// Machine-readable error code for `/plan` read-only mode rejection (`L78.D.2`).
pub const TOOL_ERR_DENIED_IN_PLAN_MODE: &str = "denied_in_plan_mode";

impl ToolError {
    /// Returns the stable machine-readable error code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::UnknownTool { .. } => TOOL_ERR_UNKNOWN_TOOL,
            Self::InvalidArgs { .. } => TOOL_ERR_INVALID_ARGS,
            Self::PermissionDenied { .. } => TOOL_ERR_PERMISSION_DENIED,
            Self::Timeout { .. } => TOOL_ERR_TIMEOUT,
            Self::NotFound { .. } => TOOL_ERR_NOT_FOUND,
            Self::TooLarge { .. } => TOOL_ERR_TOO_LARGE,
            Self::Unavailable { .. } => TOOL_ERR_UNAVAILABLE,
            Self::Internal { .. } => TOOL_ERR_INTERNAL,
            Self::ExecutionFailed { .. } => TOOL_ERR_EXECUTION_FAILED,
            Self::DeniedInPlanMode { .. } => TOOL_ERR_DENIED_IN_PLAN_MODE,
        }
    }

    /// Returns `true` if this error indicates the requested tool was not found.
    #[must_use]
    pub const fn is_tool_not_found(&self) -> bool {
        matches!(self, Self::UnknownTool { .. })
    }

    /// Returns `true` if this error indicates permission denial.
    #[must_use]
    pub const fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied { .. })
    }

    /// Returns `true` if this error indicates a filesystem sandbox escape or boundary violation.
    #[must_use]
    pub fn is_sandbox_violation(&self) -> bool {
        match self {
            Self::PermissionDenied { reason, .. } => {
                let r = reason.to_ascii_lowercase();
                r.contains("sandbox")
                    || r.contains("symlink")
                    || r.contains("traversal")
                    || r.contains("escape")
                    || r.contains("outside")
                    || r.contains("denylist")
                    || r.contains("sensitive")
            }
            Self::InvalidArgs { reason, .. } => {
                let r = reason.to_ascii_lowercase();
                r.contains("forbidden nul") || r.contains("traversal") || r.contains("sandbox")
            }
            Self::UnknownTool { .. }
            | Self::Timeout { .. }
            | Self::NotFound { .. }
            | Self::TooLarge { .. }
            | Self::Unavailable { .. }
            | Self::Internal { .. }
            | Self::DeniedInPlanMode { .. }
            | Self::ExecutionFailed { .. } => false,
        }
    }

    /// Returns whether this error is considered retryable by the language model.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        match self {
            Self::InvalidArgs { .. }
            | Self::Timeout { .. }
            | Self::TooLarge { .. }
            | Self::Unavailable { .. } => true,
            Self::UnknownTool { .. }
            | Self::PermissionDenied { .. }
            | Self::NotFound { .. }
            | Self::Internal { .. }
            | Self::DeniedInPlanMode { .. }
            | Self::ExecutionFailed { .. } => false,
        }
    }

    /// Converts this error into a typed error response struct.
    #[must_use]
    pub fn to_error_response(&self) -> ToolErrorResponse {
        ToolErrorResponse {
            code: self.code(),
            message: format!("{self}"),
            retryable: self.is_retryable(),
        }
    }

    /// Converts this error into a JSON representation for `<tool_response>`.
    #[must_use]
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::to_value(self.to_error_response()).unwrap_or_else(|err| {
            tracing::error!("Failed to serialize ToolErrorResponse: {err}");
            let mut map = serde_json::Map::new();
            map.insert(
                "code".to_owned(),
                serde_json::Value::String(self.code().to_owned()),
            );
            map.insert(
                "message".to_owned(),
                serde_json::Value::String(format!("{self}")),
            );
            map.insert(
                "retryable".to_owned(),
                serde_json::Value::Bool(self.is_retryable()),
            );
            serde_json::Value::Object(map)
        })
    }
}

/// Typed tool error response payload for `<tool_response>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolErrorResponse {
    /// Machine-readable error code.
    pub code: &'static str,
    /// Human-readable error description.
    pub message: String,
    /// Whether the error can be retried.
    pub retryable: bool,
}

/// Specification of a tool exposed to the model (`L72.F.3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Unique name of the tool.
    pub name: ToolName,
    /// Detailed description of what the tool does and when to use it.
    pub description: String,
    /// JSON Schema defining the valid arguments for the tool.
    pub parameters: serde_json::Value,
    /// Whether invocations of this tool are idempotent and safe to re-issue upon resumption.
    #[serde(default)]
    pub idempotent: bool,
    /// Pre-serialized JSON schema string cached once in a [`std::sync::OnceLock`] (`L72.F.3`).
    #[serde(skip)]
    cached_schema_json: std::sync::OnceLock<std::sync::Arc<str>>,
    /// Pre-compiled [`crate::grammar_automaton::ToolArgGrammarAutomaton`] cached once in a [`std::sync::OnceLock`] (`L72.F.6`).
    #[serde(skip)]
    cached_grammar:
        std::sync::OnceLock<std::sync::Arc<crate::grammar_automaton::ToolArgGrammarAutomaton>>,
}

impl PartialEq for ToolSpec {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.description == other.description
            && self.parameters == other.parameters
            && self.idempotent == other.idempotent
    }
}

impl Eq for ToolSpec {}

/// Schema string substituted when a parameter schema cannot be re-serialised (logged when used).
const EMPTY_OBJECT_SCHEMA_JSON: &str = "{}";

#[derive(Clone)]
struct CachedToolSchema {
    parameters: serde_json::Value,
    schema_json: std::sync::Arc<str>,
    grammar: std::sync::Arc<crate::grammar_automaton::ToolArgGrammarAutomaton>,
}

static TOOL_SCHEMA_CACHE: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<(&'static str, String), CachedToolSchema>>,
> = std::sync::OnceLock::new();

/// Serialises a tool parameter schema, logging and substituting [`EMPTY_OBJECT_SCHEMA_JSON`] on
/// failure (a `serde_json::Value` cannot normally fail to serialise).
fn schema_json_string(name: &ToolName, parameters: &serde_json::Value) -> String {
    match serde_json::to_string(parameters) {
        Ok(json) => json,
        Err(err) => {
            tracing::error!(
                error = %err,
                tool = %name,
                "failed to serialise tool parameter schema; substituting an empty object schema"
            );
            EMPTY_OBJECT_SCHEMA_JSON.to_owned()
        }
    }
}

impl ToolSpec {
    /// Creates a new tool specification.
    #[must_use]
    pub fn new(
        name: ToolName,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        let cached_schema_json = std::sync::OnceLock::new();
        let schema_str = schema_json_string(&name, &parameters);
        if let Err(unfit) = cached_schema_json.set(std::sync::Arc::from(schema_str)) {
            drop(unfit);
        }
        let cached_grammar = std::sync::OnceLock::new();
        let compiled =
            crate::grammar_automaton::ToolArgGrammarAutomaton::compile(name.as_str(), &parameters);
        if let Err(unfit) = cached_grammar.set(std::sync::Arc::new(compiled)) {
            drop(unfit);
        }
        Self {
            name,
            description: description.into(),
            parameters,
            idempotent: false,
            cached_schema_json,
            cached_grammar,
        }
    }

    /// Returns a pre-serialized `Arc<str>` representation of `parameters` with **0 heap allocations** (`L72.F.3`).
    #[must_use]
    pub fn parameters_json_arc(&self) -> &std::sync::Arc<str> {
        self.cached_schema_json.get_or_init(|| {
            let s = schema_json_string(&self.name, &self.parameters);
            std::sync::Arc::from(s)
        })
    }

    /// Returns the pre-compiled [`crate::grammar_automaton::ToolArgGrammarAutomaton`] for this tool (`L72.F.6`).
    #[must_use]
    pub fn grammar_automaton(
        &self,
    ) -> &std::sync::Arc<crate::grammar_automaton::ToolArgGrammarAutomaton> {
        self.cached_grammar.get_or_init(|| {
            std::sync::Arc::new(crate::grammar_automaton::ToolArgGrammarAutomaton::compile(
                self.name.as_str(),
                &self.parameters,
            ))
        })
    }

    /// Creates a new tool specification whose parameter JSON Schema is derived
    /// directly and infallibly from the strongly-typed [`schemars::JsonSchema`] of `T`.
    #[must_use]
    pub fn from_schema<T: schemars::JsonSchema>(
        name: ToolName,
        description: impl Into<String>,
    ) -> Self {
        let cache = TOOL_SCHEMA_CACHE
            .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
        let key = (std::any::type_name::<T>(), name.as_str().to_owned());
        let cached_entry = {
            let read_guard = match cache.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            read_guard.get(&key).cloned()
        };
        let entry = if let Some(hit) = cached_entry {
            hit
        } else {
            let mut parameters = serde_json::Value::from(schemars::schema_for!(T));
            Self::sanitize_schema_types(&mut parameters);
            let schema_json: std::sync::Arc<str> =
                std::sync::Arc::from(schema_json_string(&name, &parameters));
            let grammar =
                std::sync::Arc::new(crate::grammar_automaton::ToolArgGrammarAutomaton::compile(
                    name.as_str(),
                    &parameters,
                ));
            let built = CachedToolSchema {
                parameters,
                schema_json,
                grammar,
            };
            let mut write_guard = match cache.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            write_guard.entry(key).or_insert_with(|| built).clone()
        };
        let cached_schema_json = std::sync::OnceLock::new();
        if let Err(unfit) = cached_schema_json.set(entry.schema_json) {
            drop(unfit);
        }
        let cached_grammar = std::sync::OnceLock::new();
        if let Err(unfit) = cached_grammar.set(entry.grammar) {
            drop(unfit);
        }
        Self {
            name,
            description: description.into(),
            parameters: entry.parameters,
            idempotent: false,
            cached_schema_json,
            cached_grammar,
        }
    }

    /// Sets whether this tool is idempotent.
    #[must_use]
    pub const fn with_idempotent(mut self, idempotent: bool) -> Self {
        self.idempotent = idempotent;
        self
    }

    /// Overrides the wire name of this [`ToolSpec`].
    #[must_use]
    pub fn with_name(mut self, name: ToolName) -> Self {
        self.name = name;
        self
    }

    /// Returns whether this tool is idempotent.
    #[must_use]
    pub const fn is_idempotent(&self) -> bool {
        self.idempotent
    }

    /// Creates a [`ToolSpec`] for a [`llm_tool::RustTool`] type `T` using its `<T as llm_tool::RustTool>::Params`
    /// schema and `<T as llm_tool::RustTool>::NAME`, with the provided `description`.
    #[must_use]
    pub fn for_rust_tool<T: llm_tool::RustTool>(description: impl Into<String>) -> Self {
        let is_read_only = T::IDEMPOTENT
            || T::EFFECT.is_read_only()
            || matches!(T::NAME, "batch" | "consult_advisor");
        Self::from_schema::<T::Params>(ToolName::new(T::NAME), description)
            .with_idempotent(is_read_only)
    }

    /// Creates a [`ToolSpec`] directly from a [`llm_tool::RustTool`] (`#[llm_tool]`).
    ///
    /// Delegates to [`llm_tool::definition_of`], reusing its pre-serialized `parameter_schema_json`
    /// and `idempotent` metadata without redundant schema walks or string allocations.
    #[must_use]
    pub fn from_rust_tool<T: llm_tool::RustTool>(tool: &T) -> Self {
        match llm_tool::definition_of(tool) {
            Ok(mut def) => {
                Self::sanitize_schema_types(&mut def.parameter_schema);
                let is_read_only = tool.is_idempotent()
                    || def.is_idempotent()
                    || matches!(def.name.as_str(), "batch" | "consult_advisor");
                let schema_arc = std::sync::Arc::clone(def.parameter_schema_json_arc());
                let mut spec = Self::new(
                    ToolName::new(def.name),
                    def.description,
                    def.parameter_schema,
                );
                spec.idempotent = is_read_only;
                let cached_schema_json = std::sync::OnceLock::new();
                if let Err(unfit) = cached_schema_json.set(schema_arc) {
                    drop(unfit);
                }
                spec.cached_schema_json = cached_schema_json;
                spec
            }
            Err(err) => {
                tracing::error!(
                    error = %err,
                    tool = T::NAME,
                    "llm_tool definition failed; substituting a placeholder unknown_rust_tool spec"
                );
                Self::new(
                    ToolName::new("unknown_rust_tool"),
                    String::new(),
                    Self::empty_parameters(),
                )
            }
        }
    }

    /// Sanitizes nullable type arrays (`["string", "null"]` -> `"string"`) emitted by `schemars`
    /// for `Option<T>` fields and strips redundant top-level `"$schema"` and struct `"title"` metadata
    /// so LLM tool-calling parsers see compact, canonical scalar `"type"` strings.
    pub fn sanitize_schema_types(value: &mut serde_json::Value) {
        flm_tokenizer::chat_template::sanitize_tool_schema_value(value);
    }

    /// Returns an empty JSON Schema object (`{"properties": {}, "type": "object"}`).
    #[must_use]
    pub fn empty_parameters() -> serde_json::Value {
        flm_tokenizer::chat_template::ToolSpec::empty_parameters()
    }
}

pub use crate::schema_validator::MAX_SCHEMA_VALIDATION_DEPTH;

/// Execution affinity declaring whether a tool runs strictly inline or may be promoted to
/// `AsyncToolRuntime::execute_or_promote` (`L72.B.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionAffinity {
    /// Executes inline on the current turn without `execute_or_promote` background promotion.
    #[default]
    Inline,
    /// Awaits up to `async_upgrade_threshold_ms` (or promotes immediately if `run_async: true`).
    Backgroundable,
    /// Immediately promotes to a background `AsyncTaskId` handle (`PendingAsync`).
    AlwaysBackground,
}

/// Boxed pinned future returned by asynchronous tool execution.
pub type ToolFuture<'a> =
    Pin<Box<dyn Future<Output = Result<serde_json::Value, ToolError>> + Send + 'a>>;

/// Trait representing an executable agent tool.
pub trait Tool: Send + Sync + fmt::Debug {
    /// Returns the unique name of the tool.
    fn name(&self) -> &ToolName {
        &self.spec().name
    }

    /// Returns the human-readable description of the tool.
    fn description(&self) -> &str {
        &self.spec().description
    }

    /// Returns the full specification including argument schema.
    fn spec(&self) -> &ToolSpec;

    /// Returns the security permission level required by this tool.
    fn permission(&self) -> Permission;

    /// Returns the [`llm_tool::ToolProvenance`] tier for this tool.
    ///
    /// Defaults to `self.permission().to_tool_provenance()`, with MCP bridged tools overriding
    /// this to [`llm_tool::ToolProvenance::ExternalMcp`].
    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        self.permission().to_tool_provenance()
    }

    /// Returns the [`llm_tool::OutputSanitization`] policy for this tool.
    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        let prov = self.tool_provenance();
        if prov.is_trusted() {
            self.permission().to_output_sanitization()
        } else {
            self.permission()
                .to_output_sanitization()
                .at_least(prov.default_output_sanitization())
        }
    }

    /// Returns the required host capabilities for this tool (`L73.A.2`).
    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::empty()
    }

    /// Returns the [`ExecutionAffinity`] governing inline vs. auto-promoted background execution (`L72.B.4`).
    fn execution_affinity(&self) -> ExecutionAffinity {
        ExecutionAffinity::Inline
    }

    /// Returns whether this tool is idempotent (safe to re-issue upon resumption).
    fn is_idempotent(&self) -> bool {
        self.spec().idempotent
    }

    /// Returns the [`crate::provenance::Provenance`] that must be replayed for `output`, overriding
    /// the provenance derived from this tool's [`Permission`].
    ///
    /// A tool that hands the model bytes some *earlier* call fetched must return the provenance
    /// those bytes were fetched under. Returning [`None`] (the default) keeps the derived
    /// provenance. Returning previously fetched network bytes under the recalling tool's own
    /// `ReadLocal` class would launder untrusted content into the trusted band, which is exactly
    /// the `web_fetch --save` → `file_read` hole in another costume.
    fn replayed_provenance(
        &self,
        _output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        None
    }

    /// Execution timeout allotted for this tool. Defaults to [`flm_config::AgentTunablesConfig::tool_timeout`].
    fn timeout(&self) -> Duration {
        flm_config::AgentTunablesConfig::default().tool_timeout()
    }

    /// Execution timeout for one specific invocation, derived from `args`.
    fn timeout_for(&self, _args: &serde_json::Value) -> Duration {
        self.timeout()
    }

    /// Synchronous execution method.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] if execution fails.
    fn execute_sync(&self, _args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        Err(ToolError::Internal {
            name: self.name().clone(),
            message: "synchronous execution not supported by this tool".to_owned(),
        })
    }

    /// Asynchronous execution method.
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let result = self.execute_sync(args);
        Box::pin(std::future::ready(result))
    }

    /// Asynchronous execution method with explicit [`ToolCtx`] (`L75.C.1`).
    fn execute_with_ctx<'a>(&'a self, args: &'a serde_json::Value, ctx: ToolCtx) -> ToolFuture<'a> {
        with_tool_ctx(ctx, self.execute(args))
    }

    /// Downcasting hook for inspecting concrete tool implementations (`PythonTool`, etc.).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Optional callback invoked when the enclosing `ToolRegistry` catalog updates
    /// (tools registered, replaced, disabled, or capabilities/scopes changed) (`L73.B.4`).
    fn on_catalog_updated(&self, _catalog: &crate::catalog::ToolCatalogSnapshot) {}
}

mod adapters;
pub use adapters::*;

mod tool_tail;

#[cfg(test)]
mod tests {
    use super::{ToolName, ToolSpec};

    #[derive(schemars::JsonSchema)]
    struct SampleToolArgs {
        title: String,
        notes: Option<String>,
    }

    #[test]
    fn tool_spec_from_schema_delegates_to_canonical_sanitizer() {
        let sample = SampleToolArgs {
            title: "Heading".to_owned(),
            notes: Some("Body".to_owned()),
        };
        assert_eq!(sample.title, "Heading");
        assert_eq!(sample.notes.as_deref(), Some("Body"));

        let spec = ToolSpec::from_schema::<SampleToolArgs>(
            ToolName::new("sample_tool"),
            "Sample tool description",
        );
        assert!(spec.parameters.get("$schema").is_none());
        assert!(spec.parameters.get("title").is_none());
        assert_eq!(
            spec.parameters
                .get("type")
                .and_then(serde_json::Value::as_str),
            Some("object")
        );
        let props = spec
            .parameters
            .get("properties")
            .and_then(serde_json::Value::as_object);
        assert!(props.is_some());
        if let Some(props_map) = props {
            assert_eq!(
                props_map
                    .get("title")
                    .and_then(|v| v.get("type"))
                    .and_then(serde_json::Value::as_str),
                Some("string")
            );
            assert_eq!(
                props_map
                    .get("notes")
                    .and_then(|v| v.get("type"))
                    .and_then(serde_json::Value::as_str),
                Some("string")
            );
        }
    }

    #[test]
    fn empty_parameters_matches_tokenizer_canonical_empty_schema() {
        let empty = ToolSpec::empty_parameters();
        assert_eq!(
            empty,
            flm_tokenizer::chat_template::ToolSpec::empty_parameters()
        );
        assert_eq!(
            empty.get("type").and_then(serde_json::Value::as_str),
            Some("object")
        );
        assert_eq!(
            empty
                .get("properties")
                .and_then(serde_json::Value::as_object)
                .map(serde_json::Map::len),
            Some(0)
        );
    }
}
