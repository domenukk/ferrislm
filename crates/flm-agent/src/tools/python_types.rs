#![forbid(unsafe_code)]
//! Strongly-typed execution arguments, traces, and results for [`super::python::PythonTool`].

use std::collections::HashMap;

use monty_types::MontyObject;
use serde::{Deserialize, Serialize};

use crate::{
    policy::Policy,
    tools::python_bridge::{PythonToolBridgeState, VirtualFileTable},
    types::ToolName,
};

/// Maximum serialized `result` JSON bytes returned from a Python script to the LLM context window (8 KiB).
pub const PYTHON_RESULT_MAX_BYTES: usize = 8 * 1024;

/// Strongly typed arguments for the `python` (`#[llm_tool]`) script execution tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PythonToolArgs {
    /// Python 3 script source code to execute inside the `monty` deterministic sandbox.
    /// All enabled agent tools are callable via `tools.<tool_name>(**kwargs)` or `<tool_name>(**kwargs)`.
    pub code: String,
    /// Optional structured JSON dictionary of input variables exposed under `inputs` in Python.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<std::collections::BTreeMap<String, crate::tools::MemoryValue>>,
    /// Optional session identifier for stateful cross-call variable persistence (defaults to "default").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    /// When `true`, resets the session's stored global variable namespace before execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_session: Option<bool>,
}

impl PythonToolArgs {
    /// Creates a new [`PythonToolArgs`] with the given script code.
    #[must_use]
    pub fn new(code: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            inputs: None,
            session: None,
            reset_session: None,
        }
    }

    /// Configures the session identifier.
    #[must_use]
    pub fn with_session(mut self, session: impl Into<String>) -> Self {
        self.session = Some(session.into());
        self
    }

    /// Configures whether to reset the session before execution.
    #[must_use]
    pub const fn with_reset_session(mut self, reset_session: bool) -> Self {
        self.reset_session = Some(reset_session);
        self
    }
}

impl Default for PythonToolArgs {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// Record of an individual `llm_tool` call made by a Python script during execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonToolCallTrace {
    /// Name of the invoked tool.
    pub tool_name: String,
    /// Whether the tool succeeded.
    pub ok: bool,
    /// Permission class of the invoked tool.
    pub permission: String,
}

/// Alias for [`PythonToolCallTrace`] used in tool trace records.
pub type PythonToolCallRecord = PythonToolCallTrace;

/// Strongly typed execution result returned by [`super::python::PythonTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonToolResult {
    /// Final return value of the Python script (last expression or `return` value).
    pub result: crate::tools::MemoryValue,
    /// Captured `print(...)` standard output from the script.
    pub stdout: String,
    /// Number of external `llm_tool` suspensions executed during the script.
    pub tool_calls_count: usize,
    /// Trace of external `llm_tool` invocations performed by the script.
    pub tool_calls: Vec<PythonToolCallTrace>,
    /// Whether the script ingested untrusted network data (`Permission::Network`).
    pub network_tainted: bool,
    /// Peak memory delta observed during execution in bytes.
    pub peak_memory_bytes: usize,
    /// Active virtual POSIX working directory after the script returns (e.g. `"/workspace"` or
    /// `"/workspace/sub"`), making any `os.chdir(...)` mutation explicit to callers.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cwd: String,
}

/// Internal execution loop state for stepping embedded Python runtime executions.
#[derive(Debug)]
pub struct PythonExecutionLoopState {
    pub(crate) tool_name: ToolName,
    pub(crate) state: PythonToolBridgeState,
    pub(crate) max_memory_bytes: usize,
    pub(crate) suspensions: usize,
    pub(crate) network_tainted: bool,
    pub(crate) active_policy: Policy,
    pub(crate) tool_calls_trace: Vec<PythonToolCallTrace>,
    pub(crate) virtual_file_table: VirtualFileTable,
    pub(crate) response_json_cache: HashMap<String, MontyObject>,
    pub(crate) stdout_buf: String,
    pub(crate) flushed_stdout_offset: usize,
    pub(crate) next_watermark_bytes: Option<usize>,
    pub(crate) http_script_context: Option<crate::tools::python_stdlib::PythonHttpScriptContext>,
}
