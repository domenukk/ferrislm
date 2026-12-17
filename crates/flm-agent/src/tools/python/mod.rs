#![forbid(unsafe_code)]
//! Embedded sandboxed Python interpreter (`#[llm_tool]`) powered by `monty`.
//!
//! Exposes all enabled `llm_tool`s in the [`ToolRegistry`] directly to Python scripts
//! both as top-level functions (`file_read(path="...")`) and under the `tools`
//! namespace (`tools.file_read(path="...")`).
//!
//! Every tool invocation from inside Python suspends the `monty` bytecode VM via
//! [`monty::RunProgress::FunctionCall`] and routes through [`ToolRegistry`] with:
//! - Full JSON Schema validation and size caps (`TOOL_ARGS_MAX_BYTES`, `TOOL_RESULT_MAX_BYTES`),
//! - Dynamic intra-script taint tracking (`Policy::decide_with_taint` — if a script calls
//!   `http_fetch` or `web_search`, `network_tainted` flips to `true` immediately for all
//!   subsequent `file_write` or `shell` calls inside the same script),
//! - Interactive [`PermissionBroker`] popup support including [`ApprovalGrantScope::AbortScript`]
//!   to immediately kill the running Python script from the popup,
//! - Hard RAM ceiling (`max_tool_memory_bytes` / `monty_types::LIVE_MEMORY`), deterministic
//!   suspension count caps (`max_python_suspensions`), recursion depth caps, and wall-clock
//!   timeout enforcement via [`ExecutionControlHandle`].

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_config::ApprovalGrantScope;
use monty::RunProgress;
use monty_types::{ExcType, MontyException, PrintWriter};

#[derive(serde::Serialize)]
struct PythonBackgroundTaskArgs {
    code_len: usize,
}

use crate::{
    broker::{ApprovalRequest, PermissionBroker},
    execution_control::{ExecutionControlHandle, ExecutionState},
    permission::Permission,
    policy::{Decision, Policy},
    registry::ToolRegistry,
    tool::{TOOL_RESULT_MAX_BYTES, Tool, ToolError, ToolFuture, ToolSpec},
    types::{ConversationId, ToolName},
};

/// Canonical tool name for the embedded `monty` Python script execution tool.
pub const TOOL_NAME_PYTHON: &str = "python";

/// Maximum captured `stdout` bytes returned from a Python script to the LLM context window (8 KiB).
pub const PYTHON_STDOUT_MAX_BYTES: usize = 8 * 1024;

/// Sentinel message raised via `SystemExit` when embedded Python calls `sys.exit(0)` / `sys.exit(None)`.
pub const CLEAN_SYS_EXIT_MARKER: &str = "__flm_clean_exit__:0";

/// Canonical provenance URL attached when a Python script observes untrusted network or external-MCP data.
pub(crate) const PYTHON_NETWORK_TAINT_PROVENANCE_URL: &str =
    "untrusted://python_tool_network_access";

/// Captures intra-script network taint, tool-call trace, and virtual cwd across abnormal exits
/// (such as `sys.exit(0)` / `SystemExit` or raised exceptions).
pub(super) struct PythonScriptExitMirror {
    pub(super) network_tainted: Arc<AtomicBool>,
    pub(super) tool_calls: Vec<PythonToolCallTrace>,
    pub(super) cwd: String,
}

impl PythonScriptExitMirror {
    fn new() -> Self {
        Self {
            network_tainted: Arc::new(AtomicBool::new(false)),
            tool_calls: Vec::new(),
            cwd: String::new(),
        }
    }
}

fn is_clean_system_exit_message(message: &str) -> bool {
    let trimmed = message.trim();
    trimmed.contains(CLEAN_SYS_EXIT_MARKER) || trimmed == "SystemExit: 0" || trimmed == "SystemExit"
}

pub(crate) use super::python_types::PythonExecutionLoopState;
pub use super::python_types::{
    PYTHON_RESULT_MAX_BYTES, PythonToolArgs, PythonToolCallRecord, PythonToolCallTrace,
    PythonToolResult,
};
pub use crate::tools::python_bridge::{
    ByteCountWatermark, PythonLogStreamSink, PythonToolBridgeState,
};

pub mod session_store;
pub use session_store::{MAX_PYTHON_SESSION_STATE_BYTES, PythonSessionKey, PythonSessionStore};

/// Sandboxed `monty` Python interpreter tool (`python`) with live access to enabled `llm_tool`s.
#[derive(Debug, Clone)]
pub struct PythonTool {
    spec: ToolSpec,
    bridge_state: Arc<RwLock<PythonToolBridgeState>>,
    session_store: PythonSessionStore,
    execution_control: ExecutionControlHandle,
    log_stream_sink: Option<PythonLogStreamSink>,
    async_runtime: Option<(crate::inbox::AsyncToolRuntime, String)>,
    ram_budget_class: Option<String>,
    terminal_sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
    active_block_id: Option<crate::terminal::CommandBlockId>,
    captured_stdout_mirror: Option<Arc<std::sync::Mutex<String>>>,
    active_call_id: Option<String>,
    tainted_call_ids: Arc<std::sync::Mutex<HashSet<String>>>,
}

impl Default for PythonTool {
    fn default() -> Self {
        Self::new()
    }
}

impl PythonTool {
    /// Creates a new [`PythonTool`] with default policy limits and an empty bridge state
    /// (populated automatically when registered into [`ToolRegistry`]).
    #[must_use]
    pub fn new() -> Self {
        let control = ExecutionControlHandle::default();
        let bridge_state = Arc::new(RwLock::new(PythonToolBridgeState {
            enable_requests: true,
            enable_vfs: true,
            policy: Policy::default_desktop(),
            max_suspensions: flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS,
            max_recursion_depth: flm_config::DEFAULT_MAX_PYTHON_RECURSION_DEPTH,
            max_duration: Duration::from_secs(flm_config::DEFAULT_MAX_PYTHON_DURATION_SECS),
            ..Default::default()
        }));
        let max_mem_mb = match usize::try_from(flm_config::DEFAULT_MAX_TOOL_MEMORY_MB) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    ?err,
                    "DEFAULT_MAX_TOOL_MEMORY_MB overflowed usize; falling back to 64"
                );
                64
            }
        };
        let spec = Self::build_spec(&[], max_mem_mb, flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS);
        Self {
            spec,
            bridge_state,
            session_store: PythonSessionStore::default(),
            execution_control: control,
            log_stream_sink: None,
            async_runtime: None,
            ram_budget_class: None,
            terminal_sink: None,
            active_block_id: None,
            captured_stdout_mirror: None,
            active_call_id: None,
            tainted_call_ids: Arc::new(std::sync::Mutex::new(HashSet::new())),
        }
    }

    /// Returns a reference to the associated [`PythonSessionStore`].
    #[must_use]
    pub const fn session_store(&self) -> &PythonSessionStore {
        &self.session_store
    }

    /// Attaches an explicit [`PythonSessionStore`] instance (`L158.D.1`).
    #[must_use]
    pub fn with_session_store(mut self, session_store: PythonSessionStore) -> Self {
        self.session_store = session_store;
        self
    }

    /// Attaches an optional [`crate::terminal::TerminalExecutionSink`] for live terminal mirroring (`L92.B.1`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
    ) -> Self {
        self.terminal_sink = Some(sink);
        self
    }

    /// Attaches a shared [`crate::workspace_context::SharedWorkspaceContext`] (`L73.A.1`).
    #[must_use]
    pub fn with_workspace_context(
        self,
        ctx: crate::workspace_context::SharedWorkspaceContext,
    ) -> Self {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "python bridge_state RwLock poisoned in with_workspace_context; recovering inner guard"
                );
                p.into_inner()
            }
        };
        guard.workspace_context = Some(ctx);
        drop(guard);
        self
    }

    /// Attaches an [`crate::tools::FsSandbox`] for virtual `open` and `replace_file_content` (`L91.B.1`, `L91.B.2`).
    #[must_use]
    pub fn with_sandbox(self, sandbox: impl std::borrow::Borrow<crate::tools::FsSandbox>) -> Self {
        let sb = sandbox.borrow().clone();
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "python bridge_state RwLock poisoned in with_sandbox; recovering inner guard"
                );
                p.into_inner()
            }
        };
        guard.workspace_context = Some(sb.workspace_context().clone());
        let fr: Arc<dyn Tool> = Arc::new(crate::tools::FileReadTool::new(sb.clone()));
        let _prev_fr = guard.tools.insert(fr.name().clone(), Arc::clone(&fr));
        let _prev_rf = guard.tools.insert(ToolName::new("read_file"), fr);
        let ld: Arc<dyn Tool> = Arc::new(crate::tools::ListDirTool::new(sb.clone()));
        let _prev_ld = guard.tools.insert(ld.name().clone(), ld);
        let sf: Arc<dyn Tool> = Arc::new(crate::tools::SearchFilesTool::new(sb.clone()));
        let _prev_sf = guard.tools.insert(sf.name().clone(), Arc::clone(&sf));
        let _prev_grep = guard.tools.insert(ToolName::new("grep"), sf);
        let fw: Arc<dyn Tool> = Arc::new(crate::tools::FileWriteTool::new(sb));
        if let Some(old) = guard.tools.insert(fw.name().clone(), Arc::clone(&fw)) {
            tracing::debug!("replaced FileWriteTool in python bridge: {}", old.name());
        }
        let _prev = guard.tools.insert(ToolName::new("write_file"), fw);
        let mem_store = crate::tools::MemoryStore::new();
        let mg: Arc<dyn Tool> = Arc::new(crate::tools::MemoryGetTool::new(mem_store.clone()));
        let _mg_entry = guard.tools.entry(mg.name().clone()).or_insert(mg);
        let mp: Arc<dyn Tool> = Arc::new(crate::tools::MemoryPutTool::new(mem_store));
        let _mp_entry = guard.tools.entry(mp.name().clone()).or_insert(mp);
        let rs: Arc<dyn Tool> = Arc::new(crate::tools::RuntimeStatusTool::new(
            crate::tools::RuntimeIntrospectionHandle::default(),
        ));
        let _rs_entry = guard.tools.entry(rs.name().clone()).or_insert(rs);
        drop(guard);
        self
    }

    /// Attaches an explicit [`Policy`] to the internal bridge state.
    #[must_use]
    pub fn with_policy(self, policy: Policy) -> Self {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "python bridge_state RwLock poisoned in with_policy; recovering inner guard"
                );
                p.into_inner()
            }
        };
        guard.policy = policy;
        drop(guard);
        self
    }

    /// Attaches or updates the [`PermissionBroker`] in the internal bridge state so nested
    /// tool calls and VFS writes (`open(..., 'w')`, `replace_file_content`) can be authorized.
    pub fn set_broker(&self, broker: Option<Arc<dyn PermissionBroker>>) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "python bridge_state RwLock poisoned in set_broker; recovering inner guard"
                );
                p.into_inner()
            }
        };
        guard.broker = broker;
    }

    /// Attaches a [`PermissionBroker`] only if none is currently configured on the bridge state.
    pub fn set_broker_if_unset(&self, broker: Arc<dyn PermissionBroker>) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(
                    "python bridge_state RwLock poisoned in set_broker_if_unset; recovering inner guard"
                );
                p.into_inner()
            }
        };
        if guard.broker.is_none() {
            guard.broker = Some(broker);
        }
    }

    /// Attaches a [`PythonLogStreamSink`] so every `RunProgress::FunctionCall` suspension flushes
    /// incremental `stdout` deltas into `LogRingBuffer` and fires `AsyncToolMilestone` when
    /// `ByteCountWatermark` (`notify_on_log_bytes`) is crossed (`L72.B.7`).
    #[must_use]
    pub fn with_log_stream_sink(mut self, sink: PythonLogStreamSink) -> Self {
        self.log_stream_sink = Some(sink);
        self
    }

    /// Attaches an [`crate::inbox::AsyncToolRuntime`] and `owner_run_id` so the running Python script
    /// is tracked under a parent [`crate::durable::AsyncTaskId`] and links any `tools.spawn_subagent`
    /// invocations as `AsyncTaskKind::Subagent` children (`L73.D.1`).
    #[must_use]
    pub fn with_async_runtime(
        mut self,
        runtime: crate::inbox::AsyncToolRuntime,
        owner_run_id: impl Into<String>,
    ) -> Self {
        self.async_runtime = Some((runtime, owner_run_id.into()));
        self
    }

    /// Sets the `RamBudgetClass` (`"foreground"` or `"background_service"`) inherited by nested
    /// `tools.spawn_subagent(...)` calls inside this Python execution (`L73.C.3`, `L73.D.1`).
    #[must_use]
    pub fn with_ram_budget_class(mut self, ram_budget_class: impl Into<String>) -> Self {
        self.ram_budget_class = Some(ram_budget_class.into());
        self
    }

    /// Shares an existing [`crate::subagent::SubagentSupervisor`] with `PythonTool` so
    /// `agent.run` / `agent.spawn` and `tools.spawn_subagent` track runs under one supervisor.
    #[must_use]
    pub fn with_subagent_supervisor(self, supervisor: crate::subagent::SubagentSupervisor) -> Self {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.subagent_supervisor = supervisor;
        drop(guard);
        self
    }

    /// Attaches an in-process [`crate::InferenceBackend`] for `llm.chat`, `llm.generate`, `llm.embed`, and `llm.models` (`L106.J.2`).
    #[must_use]
    pub fn with_inference_backend(self, backend: Arc<dyn crate::InferenceBackend>) -> Self {
        self.set_inference_backend(Some(backend));
        self
    }

    /// Updates the in-process [`crate::InferenceBackend`] in `bridge_state` (`L106.J.2`).
    pub fn set_inference_backend(&self, backend: Option<Arc<dyn crate::InferenceBackend>>) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        match backend {
            Some(ref b) => guard.subagent_supervisor.set_backend(Arc::clone(b)),
            None => guard.subagent_supervisor.clear_backend(),
        }
        guard.inference_backend = backend;
    }

    /// Assigns a stable `script_<run_id>` session identifier for `llm.*` prefix affinity (`L106.J.2`).
    #[must_use]
    pub fn with_script_session_id(self, session_id: impl Into<String>) -> Self {
        self.set_script_session_id(Some(session_id.into()));
        self
    }

    /// Updates the stable `script_<run_id>` session identifier in `bridge_state` (`L106.J.2`).
    pub fn set_script_session_id(&self, session_id: Option<String>) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.script_session_id = session_id;
    }

    /// Configures the bound `EmbeddedServer` loopback URL and ephemeral `flm_sk_script_<run_id>` token (`L106.J.2`).
    #[must_use]
    pub fn with_embedded_server_loopback(
        self,
        base_url: Option<String>,
        ephemeral_api_key: Option<String>,
    ) -> Self {
        self.set_embedded_server_loopback(base_url, ephemeral_api_key);
        self
    }

    /// Updates the active [`crate::Policy`] enforced inside `PythonTool` and any cloned scheduled handles.
    pub fn set_live_policy(&self, policy: Policy) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.policy = policy;
    }

    /// Updates the bound `EmbeddedServer` loopback URL and ephemeral token in `bridge_state` (`L106.J.2`).
    pub fn set_embedded_server_loopback(
        &self,
        base_url: Option<String>,
        ephemeral_api_key: Option<String>,
    ) {
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.allowed_loopback_base_url = base_url;
        guard.ephemeral_api_key = ephemeral_api_key;
    }

    /// Propagates a live [`flm_config::FlmConfig`] update into `PythonTool` (`L108.A.2`).
    pub fn update_live_config(&self, cfg: &flm_config::FlmConfig) {
        const BYTES_PER_MIB: usize = 1024 * 1024;
        const FALLBACK_TOOL_MEMORY_MB: usize = 64;
        let mut guard = match self.bridge_state.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.enable_requests = cfg.tools.python_enable_requests;
        guard.enable_vfs = cfg.tools.python_enable_vfs;
        guard.max_duration = Duration::from_secs(cfg.agent.tool_timeout_secs);
        guard.max_suspensions = cfg.policy.max_python_suspensions;
        guard.max_recursion_depth = cfg.policy.max_python_recursion_depth;
        let max_mem_mb = match usize::try_from(cfg.policy.max_tool_memory_mb) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    ?err,
                    "max_tool_memory_mb overflowed usize during live config update; falling back to {FALLBACK_TOOL_MEMORY_MB}"
                );
                FALLBACK_TOOL_MEMORY_MB
            }
        };
        guard.policy.max_tool_memory_bytes = max_mem_mb.saturating_mul(BYTES_PER_MIB);
    }

    /// Returns whether the virtual `requests` HTTP client is currently enabled (`L108.A.2`).
    #[must_use]
    pub fn is_requests_enabled(&self) -> bool {
        match self.bridge_state.read() {
            Ok(g) => g.enable_requests,
            Err(p) => p.into_inner().enable_requests,
        }
    }

    /// Returns whether the virtual filesystem (`open()`, `os.path`, `glob`) is currently enabled (`L108.A.2`).
    #[must_use]
    pub fn is_vfs_enabled(&self) -> bool {
        match self.bridge_state.read() {
            Ok(g) => g.enable_vfs,
            Err(p) => p.into_inner().enable_vfs,
        }
    }

    /// Returns the active script execution duration timeout (`L108.A.2`).
    #[must_use]
    pub fn max_duration(&self) -> Duration {
        match self.bridge_state.read() {
            Ok(g) => g.max_duration,
            Err(p) => p.into_inner().max_duration,
        }
    }

    /// Creates a new [`PythonTool`] configured with limits and policy from [`crate::config::AgentConfig`].
    #[must_use]
    pub fn from_flm_config(
        config: &crate::config::AgentConfig,
        execution_control: ExecutionControlHandle,
    ) -> Self {
        let bridge_state = Arc::new(RwLock::new(PythonToolBridgeState {
            tools: HashMap::new(),
            http_tools: HashMap::new(),
            enable_requests: config.tools.python_enable_requests,
            enable_vfs: config.tools.python_enable_vfs,
            policy: Policy::from_flm_config(config),
            conversation_id: None,
            broker: None,
            workspace_context: None,
            initial_network_tainted: false,
            max_suspensions: config.policy.max_python_suspensions,
            max_recursion_depth: config.policy.max_python_recursion_depth,
            max_duration: Duration::from_secs(config.policy.max_python_duration_secs),
            ..Default::default()
        }));
        let max_mem_mb = match usize::try_from(config.policy.max_tool_memory_mb) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    ?err,
                    "max_tool_memory_mb overflowed usize; falling back to 64"
                );
                64
            }
        };
        let spec = Self::build_spec(&[], max_mem_mb, config.policy.max_python_suspensions);
        Self {
            spec,
            bridge_state,
            session_store: PythonSessionStore::default(),
            execution_control,
            log_stream_sink: None,
            async_runtime: None,
            ram_budget_class: None,
            terminal_sink: None,
            active_block_id: None,
            captured_stdout_mirror: None,
            active_call_id: None,
            tainted_call_ids: Arc::new(std::sync::Mutex::new(HashSet::new())),
        }
    }

    fn build_spec(tool_names: &[String], max_mem_mb: usize, max_suspensions: usize) -> ToolSpec {
        let desc =
            crate::prompts::render_tool_python_description(tool_names, max_mem_mb, max_suspensions);
        let mut spec = ToolSpec::for_rust_tool::<Self>(desc);
        if let Some(props) = spec
            .parameters
            .get_mut("properties")
            .and_then(serde_json::Value::as_object_mut)
        {
            for (opt_key, base_ty) in [
                ("inputs", "object"),
                ("session", "string"),
                ("reset_session", "boolean"),
            ] {
                if let Some(prop_obj) = props
                    .get_mut(opt_key)
                    .and_then(serde_json::Value::as_object_mut)
                {
                    prop_obj.insert(
                        "type".to_owned(),
                        serde_json::Value::Array(vec![
                            serde_json::Value::String((*base_ty).to_owned()),
                            serde_json::Value::String("null".to_owned()),
                        ]),
                    );
                }
            }
        }
        spec
    }

    /// Returns the sorted list of tool names exposed to the `monty` Python VM via `tools.<name>`.
    #[must_use]
    pub fn exposed_tool_names(&self) -> Vec<String> {
        let mut names: Vec<String> = match self.bridge_state.read() {
            Ok(guard) => guard.tools.keys().map(|k| k.as_str().to_owned()).collect(),
            Err(err) => {
                tracing::warn!(
                    ?err,
                    "failed to acquire python bridge_state read lock in exposed_tool_names"
                );
                Vec::new()
            }
        };
        names.sort();
        names
    }

    /// Synchronizes the Python tool's internal bridge map and JSON Schema description from the live
    /// [`ToolRegistry`], excluding itself (`python`) and filtering by `ToolExecutionScope::Python` (`L73.B.3`).
    pub fn sync_from_registry(&mut self, registry: &ToolRegistry) {
        let (exposed_names, live_max_mem_mb, live_max_suspensions) =
            crate::tools::python_bridge::sync_bridge_state_from_registry(
                &self.bridge_state,
                registry,
            );
        self.execution_control = registry.execution_control().clone();
        if self.async_runtime.is_none() {
            self.async_runtime = Some((
                registry.execution_context().runtime.clone(),
                registry.execution_context().run_id.clone(),
            ));
        }
        self.terminal_sink = registry
            .execution_context()
            .terminal_sink()
            .or_else(|| self.terminal_sink.take());
        self.spec = Self::build_spec(&exposed_names, live_max_mem_mb, live_max_suspensions);
    }

    /// Updates the shared bridge state directly even when held behind an `Arc`.
    pub fn update_bridge_state(
        &self,
        tools: HashMap<ToolName, Arc<dyn Tool>>,
        policy: Policy,
        conversation_id: Option<ConversationId>,
        broker: Option<Arc<dyn PermissionBroker>>,
        initial_network_tainted: bool,
    ) {
        match self.bridge_state.write() {
            Ok(mut guard) => {
                guard.tools = tools;
                guard.policy = policy;
                guard.conversation_id = conversation_id;
                guard.broker = broker;
                guard.initial_network_tainted = initial_network_tainted;
            }
            Err(err) => {
                tracing::error!(%err, "failed to acquire python bridge state write lock in update_bridge_state");
            }
        }
    }

    /// Attaches a shared [`ExecutionControlHandle`] for pause, resume, stop, and OOM enforcement.
    #[must_use]
    pub fn with_execution_control(mut self, execution_control: ExecutionControlHandle) -> Self {
        self.execution_control = execution_control;
        self
    }

    /// Forks this [`PythonTool`] with a fresh `Arc<RwLock<PythonToolBridgeState>>` so per-conversation
    /// `conversation_id`, `workspace_context`, and `tools` mutations do not alias across conversations.
    #[must_use]
    pub fn fork_bridge_state(&self, conv_id: Option<ConversationId>) -> Self {
        let mut cloned_state = match self.bridge_state.read() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        if conv_id.is_some() {
            cloned_state.conversation_id = conv_id;
        }
        let mut forked = self.clone();
        forked.bridge_state = Arc::new(RwLock::new(cloned_state));
        forked.active_call_id = None;
        forked.tainted_call_ids = Arc::new(std::sync::Mutex::new(HashSet::new()));
        forked
    }

    pub(super) fn mark_current_call_network_tainted(&self) {
        if let Some(ref call_id) = self.active_call_id {
            let mut guard = match self.tainted_call_ids.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !guard.insert(call_id.clone()) {
                tracing::trace!(
                    call_id = %call_id,
                    "python call_id already marked network-tainted"
                );
            }
        }
    }

    /// Consumes and returns whether the Python execution identified by `call_id` observed
    /// untrusted network or external-MCP provenance before exiting or erroring.
    #[must_use]
    pub(crate) fn take_call_network_tainted(&self, call_id: &str) -> bool {
        let mut guard = match self.tainted_call_ids.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(call_id)
    }

    pub(crate) fn run_monty_step<F, R>(f: F) -> R
    where
        F: FnOnce() -> R,
    {
        #[cfg(not(target_arch = "wasm32"))]
        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                return tokio::task::block_in_place(f);
            }
            Ok(_) => {
                tracing::trace!("current runtime is single-threaded; executing step inline");
            }
            Err(err) => {
                tracing::trace!(error = %err, "no active multi-thread tokio runtime for block_in_place");
            }
        }
        f()
    }

    /// Returns a reference to the [`ExecutionControlHandle`].
    #[must_use]
    pub const fn execution_control(&self) -> &ExecutionControlHandle {
        &self.execution_control
    }

    /// Configures resource limits (`max_suspensions`, `max_recursion_depth`, `max_duration`).
    pub fn set_limits(
        &self,
        max_suspensions: usize,
        max_recursion_depth: usize,
        max_duration: Duration,
    ) {
        match self.bridge_state.write() {
            Ok(mut guard) => {
                guard.max_suspensions = max_suspensions;
                guard.max_recursion_depth = max_recursion_depth;
                guard.max_duration = max_duration;
            }
            Err(err) => {
                tracing::error!(%err, "failed to acquire python bridge state write lock in set_limits");
            }
        }
    }

    fn flush_incremental_stdout(
        &self,
        stdout_buf: &str,
        flushed_offset: &mut usize,
        next_watermark_bytes: &mut Option<usize>,
    ) {
        if stdout_buf.len() > *flushed_offset {
            let delta = &stdout_buf[*flushed_offset..];
            if let Some(ref mirror) = self.captured_stdout_mirror {
                match mirror.lock() {
                    Ok(mut buf) => buf.push_str(delta),
                    Err(poisoned) => poisoned.into_inner().push_str(delta),
                }
            }
            let already_teed = self
                .log_stream_sink
                .as_ref()
                .is_some_and(|s| s.terminal_sink.is_some() && s.block_id.is_some());
            if !already_teed
                && let (Some(s), Some(b_id)) = (&self.terminal_sink, self.active_block_id)
            {
                s.append_chunk(b_id, delta, false);
            }
        }
        crate::tools::python_bridge::flush_incremental_stdout(
            stdout_buf,
            flushed_offset,
            next_watermark_bytes,
            self.log_stream_sink.as_ref(),
        );
    }

    async fn run_script(&self, args: PythonToolArgs) -> Result<PythonToolResult, ToolError> {
        let current_ctx = crate::tool_outcome::current_tool_ctx();
        let effective_sink = self
            .terminal_sink
            .clone()
            .or_else(|| current_ctx.as_ref().and_then(|c| c.terminal_sink.clone()));
        let tool_call_id = current_ctx
            .as_ref()
            .and_then(|c| c.tool_call_id.clone().or_else(|| c.run_id.clone()))
            .unwrap_or_else(|| "agent_python".to_owned());
        let block_id_opt = effective_sink.as_ref().map(|sink| {
            let origin = crate::terminal::TerminalExecutionOrigin::AgentPython {
                tool_call_id: tool_call_id.clone(),
            };
            let cwd = std::path::Path::new(".");
            sink.begin_block(
                origin,
                flm_common::terminal::TerminalEngineKind::MontyRepl,
                &args.code,
                cwd,
            )
        });
        if let (Some(sink), Some(b_id)) = (&effective_sink, block_id_opt) {
            let ctrl = self.execution_control.clone();
            sink.register_cancellation_hook(
                b_id,
                Arc::new(move || {
                    ctrl.stop();
                }),
            );
        }

        let call_taint_key = current_ctx.as_ref().and_then(|c| c.tool_call_id.clone());
        if let Some(ref call_id) = call_taint_key {
            let mut guard = match self.tainted_call_ids.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.remove(call_id) {
                tracing::trace!(call_id = %call_id, "cleared stale python call_id taint entry");
            }
        }

        let stdout_mirror = Arc::new(std::sync::Mutex::new(String::new()));
        let mut tool_clone = self.clone();
        tool_clone.terminal_sink = effective_sink.clone();
        tool_clone.active_block_id = block_id_opt;
        tool_clone.captured_stdout_mirror = Some(Arc::clone(&stdout_mirror));
        tool_clone.active_call_id = call_taint_key;
        if let (Some(s), Some(b_id)) = (&effective_sink, block_id_opt)
            && let Some(ref mut sink) = tool_clone.log_stream_sink
        {
            sink.terminal_sink = Some(s.clone());
            sink.block_id = Some(b_id);
        }

        let active_parent_task: Option<(
            crate::durable::AsyncTaskId,
            Option<crate::CancellationToken>,
        )> = if let Some(ref sink) = self.log_stream_sink {
            Some((sink.task_id, None))
        } else if let Some((ref rt, ref owner)) = tool_clone.async_runtime {
            let args_json = match serde_json::to_string(&PythonBackgroundTaskArgs {
                code_len: args.code.len(),
            }) {
                Ok(serialized) => serialized,
                Err(err) => {
                    tracing::warn!(?err, "failed serializing PythonBackgroundTaskArgs");
                    String::from("{}")
                }
            };
            let (tid, tok) =
                rt.register_background_task_record(owner.clone(), TOOL_NAME_PYTHON, args_json, 0);
            Some((tid, Some(tok)))
        } else {
            None
        };

        let mut exit_mirror = PythonScriptExitMirror::new();
        let start_inst = flm_common::Instant::now();
        let mut res = Box::pin(tool_clone.run_script_inner(
            args,
            active_parent_task.as_ref(),
            &mut exit_mirror,
        ))
        .await;
        let mirrored_tainted = exit_mirror.network_tainted.load(Ordering::SeqCst);
        if let Err(ToolError::ExecutionFailed { ref message, .. }) = res
            && is_clean_system_exit_message(message)
        {
            let captured_stdout = match stdout_mirror.lock() {
                Ok(buf) => buf.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            let tool_calls = std::mem::take(&mut exit_mirror.tool_calls);
            let tool_calls_count = tool_calls.len();
            res = Ok(PythonToolResult {
                result: crate::tools::MemoryValue::Null,
                stdout: bound_python_stdout(captured_stdout, PYTHON_STDOUT_MAX_BYTES),
                tool_calls_count,
                tool_calls,
                network_tainted: mirrored_tainted,
                peak_memory_bytes: self.execution_control.peak_used_bytes(),
                cwd: std::mem::take(&mut exit_mirror.cwd),
            });
        }
        if mirrored_tainted || matches!(&res, Ok(ok_res) if ok_res.network_tainted) {
            tool_clone.mark_current_call_network_tainted();
        }
        let elapsed_ms = match u64::try_from(start_inst.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "elapsed milliseconds overflowed u64; falling back to u64::MAX"
                );
                u64::MAX
            }
        };

        if let (Some(s), Some(b_id)) = (&effective_sink, block_id_opt) {
            let status = match &res {
                Ok(_) => crate::terminal::TerminalBlockStatus::Succeeded,
                Err(err) => {
                    tracing::debug!(error = %err, "Python terminal block completed with error");
                    s.append_chunk(
                        b_id,
                        &crate::tools::python_bridge::format_python_terminal_stderr(err),
                        true,
                    );
                    crate::terminal::TerminalBlockStatus::Failed { exit_code: 1 }
                }
            };
            s.finish_block(b_id, status, Some(elapsed_ms), std::path::Path::new("."));
        }

        if let (Some((parent_tid, _)), Some((rt, _))) = (&active_parent_task, &self.async_runtime) {
            match &res {
                Ok(ok_res) => {
                    rt.finish_parent_script_or_defer(
                        *parent_tid,
                        format!(
                            "Python script completed ({} tool calls)",
                            ok_res.tool_calls_count
                        ),
                        elapsed_ms,
                    );
                }
                Err(err) => {
                    let completed =
                        rt.complete_task(parent_tid.as_str(), err.to_string(), true, elapsed_ms);
                    tracing::trace!(
                        task_id = %parent_tid,
                        completed,
                        "completed failed parent python script task"
                    );
                }
            }
        }
        res
    }

    fn resume_call(
        &self,
        call: monty::FunctionCall,
        result: impl Into<monty_types::ExtFunctionResult>,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<RunProgress, ToolError> {
        let stdout_buf = &mut loop_state.stdout_buf;
        let res = Self::run_monty_step(|| {
            call.resume(
                result,
                PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
            )
        });
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        res.map_err(|e| {
            self.map_monty_exception(&loop_state.tool_name, &e, loop_state.max_memory_bytes)
        })
    }

    async fn check_and_authorize_tool_call(
        &self,
        target_name: &ToolName,
        perm: Permission,
        call_args_json: &serde_json::Value,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<Option<MontyException>, ToolError> {
        let sink_blocked = if loop_state.network_tainted
            && loop_state.active_policy.execution_mode != flm_config::SessionExecutionMode::Yolo
        {
            match crate::taint::TurnTaint::UntrustedNetwork
                .check_sink_allowed(target_name.as_str(), None)
            {
                Ok(()) => false,
                Err(sink_err) => {
                    tracing::debug!(
                        tool = %target_name,
                        error = %sink_err,
                        "Python bridged tool call escalated by TurnTaint sink gate"
                    );
                    true
                }
            }
        } else {
            false
        };
        let effective_perm =
            if loop_state.network_tainted && (perm == Permission::WriteLocal || sink_blocked) {
                Permission::Dangerous
            } else {
                perm
            };
        let decision = loop_state
            .active_policy
            .decide_resources_for_args_with_taint(
                target_name,
                effective_perm,
                call_args_json,
                loop_state.active_policy.active_workspace.as_deref(),
                loop_state.state.conversation_id.as_ref(),
                loop_state.network_tainted,
            );

        match decision {
            Decision::Approve => Ok(None),
            Decision::Deny => Ok(Some(MontyException::new(
                ExcType::PermissionError,
                Some(format!(
                    "tool '{}' ({effective_perm}) is denied by security policy",
                    target_name.as_str()
                )),
            ))),
            Decision::AskUser => {
                let Some(broker) = &loop_state.state.broker else {
                    return Err(ToolError::PermissionDenied {
                        name: target_name.clone(),
                        permission: perm,
                        reason: format!(
                            "Python script call to '{}' requires explicit user authorization",
                            target_name.as_str()
                        ),
                    });
                };
                let mut req = ApprovalRequest::new(
                    format!("py_approval_{}", loop_state.suspensions),
                    target_name.to_string(),
                    perm,
                    Some(call_args_json.to_string()),
                    format!(
                        "Python script requested tool '{}' ({perm}){}",
                        target_name.as_str(),
                        if loop_state.network_tainted {
                            " [escalated: script is tainted by network data]"
                        } else {
                            ""
                        }
                    ),
                )
                .with_session_id(
                    loop_state
                        .state
                        .conversation_id
                        .as_ref()
                        .map(|c| c.0.clone()),
                );
                if !req
                    .available_scopes
                    .contains(&ApprovalGrantScope::AbortScript)
                {
                    req.available_scopes.push(ApprovalGrantScope::AbortScript);
                }
                match broker.request(req).await {
                    ApprovalGrantScope::AbortScript => {
                        self.execution_control.abort_script();
                        Err(ToolError::ExecutionFailed {
                            name: loop_state.tool_name.clone(),
                            message: "script aborted by user".to_owned(),
                        })
                    }
                    ApprovalGrantScope::DenyOnce
                    | ApprovalGrantScope::NeverAllowPath
                    | ApprovalGrantScope::NeverAllowCommand => {
                        if self.execution_control.state() == ExecutionState::Stopped {
                            return Err(ToolError::ExecutionFailed {
                                name: loop_state.tool_name.clone(),
                                message: "execution cancelled by user".to_owned(),
                            });
                        }
                        Ok(Some(MontyException::new(
                            ExcType::PermissionError,
                            Some(format!(
                                "user denied execution of tool '{}' inside Python script",
                                target_name.as_str()
                            )),
                        )))
                    }
                    ApprovalGrantScope::AllowForSession
                    | ApprovalGrantScope::AllowCommandForSession => {
                        if let Some(cid) = &loop_state.state.conversation_id {
                            if let Err(err) = loop_state.active_policy.grant_for_conversation(
                                cid.clone(),
                                target_name.clone(),
                                perm,
                            ) {
                                tracing::debug!(
                                    ?err,
                                    "Could not persist dangerous grant for session"
                                );
                            }
                            match self.bridge_state.write() {
                                Ok(mut guard) => {
                                    if let Err(err) = guard.policy.grant_for_conversation(
                                        cid.clone(),
                                        target_name.clone(),
                                        perm,
                                    ) {
                                        tracing::debug!(
                                            ?err,
                                            "Could not persist dangerous grant in bridge state"
                                        );
                                    }
                                }
                                Err(err) => {
                                    tracing::debug!(
                                        %err,
                                        "Could not acquire bridge state write lock"
                                    );
                                }
                            }
                        }
                        Ok(None)
                    }
                    ApprovalGrantScope::AllowOnce
                    | ApprovalGrantScope::RunCommandOnce
                    | ApprovalGrantScope::AllowThisFileAlways
                    | ApprovalGrantScope::AllowThisFolderAlways
                    | ApprovalGrantScope::AllowExactCommandAlways
                    | ApprovalGrantScope::AllowCommandPrefixAlways => Ok(None),
                }
            }
        }
    }
}

mod python_tail;
mod runner;

use crate::tools::python_bridge::{bound_python_result_json, bound_python_stdout};
pub use crate::tools::{
    python_bridge::{
        VirtualFileTable, atomic_write_sandboxed, build_tool_args_json, json_to_monty,
        monty_to_json, replace_file_content, rewrite_tools_namespace_calls,
        rewrite_tools_namespace_calls_with_state,
    },
    python_llm_bridge::PythonLlmBridge,
};

#[cfg(test)]
mod live_config_tests {
    use super::*;

    #[test]
    fn update_live_config_honors_policy_max_tool_memory_mb() {
        const COLD_MEM_MB: u64 = 256;
        const HOT_MEM_MB: u64 = 512;
        const BG_PYTHON_HEAP_MB: u32 = 64;
        const MIB: usize = 1024 * 1024;

        let mut cfg = flm_config::FlmConfig::default();
        cfg.policy.max_tool_memory_mb = COLD_MEM_MB;
        cfg.execution.background_python_heap_limit_mb = BG_PYTHON_HEAP_MB;
        let tool = PythonTool::from_flm_config(&cfg, ExecutionControlHandle::new(512 * MIB));
        let initial_bytes = tool
            .bridge_state
            .read()
            .expect("read bridge_state")
            .policy
            .max_tool_memory_bytes;
        assert_eq!(initial_bytes, 256 * MIB);

        cfg.policy.max_tool_memory_mb = HOT_MEM_MB;
        tool.update_live_config(&cfg);
        let updated_bytes = tool
            .bridge_state
            .read()
            .expect("read bridge_state")
            .policy
            .max_tool_memory_bytes;
        assert_eq!(updated_bytes, 512 * MIB);
    }
}
