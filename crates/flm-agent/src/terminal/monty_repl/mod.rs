#![forbid(unsafe_code)]
//! Stateful in-process `IPython`-grade Python REPL terminal engine (`L92.A.1`, `L116.A.1`, `L181.B`).

mod helpers;
mod magics;

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_box::{
    AllowedWorkspaceRoots, BoxEnv, BoxVfs, CommandSafetyPolicy, InMemoryBoxVfs,
    policy::CommandApprovalDecision,
};
use flm_common::{Instant, terminal::TerminalEngineKind};
use helpers::{TYPE_CLASS, TYPE_FUNCTION, classify_monty_object, rewrite_top_level_del_statements};
use magics::{MagicTurnOutput, TimeMagicSpec, format_monty_exception};
use monty::MontyRepl;
use monty_types::{
    CompileOptions, MontyException, MontyObject, PrintWriter, ResourceLimits, ResourceTracker,
};

use super::{
    TerminalEngine, TerminalEvent,
    block::{CommandBlockIdGenerator, TerminalCommandBlock, TerminalExecutionOrigin},
    completion::{
        IpythonPreprocessOutcome, TerminalCompletionResult, complete_terminal_input,
        preprocess_ipython_command,
    },
    error::TerminalError,
    flm_box::{
        BoxPythonExecHooks, BoxPythonStreamCallback, BoxPythonToolDispatcher,
        FlmBoxCompositeHandler, MontyHostBridgeProvider, drive_box_python_repl_snippet_full,
        normalize_box_cwd_path, resolve_confined_box_path, sandboxed_python_tool_names_slice,
        try_normalize_box_cwd_path,
    },
    slicer::TerminalTracebackSlicer,
};

pub(super) const REPL_SCRIPT_NAME: &str = "terminal_repl.py";
const DEFAULT_MAX_MEMORY_BYTES: usize = 32 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_MAX_REPL_DURATION_SECS: u64 = 10;
const DEFAULT_MAX_REPL_RECURSION_DEPTH: usize = 256;
const DEFAULT_MAX_REPL_SUSPENSIONS: usize = 4_096;
const DEFAULT_REPL_GC_INTERVAL: usize = 256;
pub(super) const DEFAULT_REPL_WORKSPACE_PATH: &str = "/workspace";
pub(super) const MAX_NUMBERED_OUT_HISTORY: usize = 64;
pub(super) const ENV_KEY_PWD: &str = "PWD";
pub(super) const ENV_KEY_OLDPWD: &str = "OLDPWD";
const ENV_KEY_PYTHONUTF8: &str = "PYTHONUTF8";
const ENV_VAL_PYTHONUTF8: &str = "1";
const MILLIS_PER_SEC: u64 = 1_000;
const EXIT_CODE_ERROR_DEFAULT: i32 = 1;
pub(super) const PASS_STATEMENT: &str = "pass";
pub(super) const VAR_LAST_1: &str = "_";
pub(super) const VAR_LAST_2: &str = "__";
pub(super) const VAR_LAST_3: &str = "___";

pub(super) fn build_fresh_monty_repl() -> MontyRepl {
    let base_limits = ResourceLimits::default()
        .max_memory(DEFAULT_MAX_MEMORY_BYTES)
        .max_recursion_depth(DEFAULT_MAX_REPL_RECURSION_DEPTH)
        .max_suspensions(DEFAULT_MAX_REPL_SUSPENSIONS)
        .gc_interval(DEFAULT_REPL_GC_INTERVAL);
    #[cfg(not(target_arch = "wasm32"))]
    let limits = base_limits.max_feed_duration(std::time::Duration::from_secs(
        DEFAULT_MAX_REPL_DURATION_SECS,
    ));
    #[cfg(target_arch = "wasm32")]
    let limits = base_limits;
    let tracker = ResourceTracker::new(limits);
    MontyRepl::new(REPL_SCRIPT_NAME, tracker, CompileOptions::default())
}

fn build_repl_box_env(
    vfs: &Arc<dyn BoxVfs>,
    root_path: &str,
    cwd: &str,
    is_host_backed: bool,
) -> BoxEnv {
    let handler = if is_host_backed {
        Arc::new(FlmBoxCompositeHandler::for_host_vfs(
            Arc::clone(vfs),
            root_path,
        ))
    } else {
        Arc::new(FlmBoxCompositeHandler::for_vfs(Arc::clone(vfs), cwd))
    };
    let mut env = BoxEnv::new(cwd).with_external_handler(handler);
    env.vars.insert(ENV_KEY_PWD.to_owned(), cwd.to_owned());
    env.vars
        .insert(ENV_KEY_PYTHONUTF8.to_owned(), ENV_VAL_PYTHONUTF8.to_owned());
    env
}

fn build_default_safety_policy(
    root_path: &str,
    cwd: &str,
    is_host_backed: bool,
) -> CommandSafetyPolicy {
    let roots = if is_host_backed || cwd.starts_with(root_path) {
        vec![root_path.to_owned()]
    } else {
        vec![root_path.to_owned(), cwd.to_owned()]
    };
    CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(roots))
}

fn initial_in_history() -> Vec<MontyObject> {
    vec![MontyObject::string(String::new())]
}

/// Stateful in-process `IPython`-grade Python REPL terminal engine (`L92.A.1`, `L116.A.1`, `L181.B`).
pub struct MontyReplEngine {
    pub(super) repl: Mutex<Option<MontyRepl>>,
    in_memory_vfs: InMemoryBoxVfs,
    pub(super) box_vfs: Arc<dyn BoxVfs>,
    pub(super) root_path: String,
    pub(super) is_host_backed: bool,
    pub(super) env: BoxEnv,
    pub(super) safety_policy: CommandSafetyPolicy,
    has_custom_safety_policy: bool,
    pub(super) shell_approval_decision: CommandApprovalDecision,
    host_bridge: Option<Arc<dyn MontyHostBridgeProvider>>,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) stdlib_runtime_loaded: bool,
    last_cwd: PathBuf,
    id_gen: CommandBlockIdGenerator,
    output_stream: Vec<u8>,
    events: Vec<TerminalEvent>,
    pub(super) history: Vec<(usize, String, Option<String>)>,
    pub(super) in_history: Vec<MontyObject>,
    pub(super) out_history: Vec<(MontyObject, MontyObject)>,
    pub(super) last_result: Option<MontyObject>,
    pub(super) last_outputs: VecDeque<MontyObject>,
    pub(super) numbered_outputs: VecDeque<(usize, MontyObject)>,
    pub(super) definitions: BTreeMap<String, String>,
    pub(super) imports: Vec<String>,
    pub(super) vars: BTreeMap<String, (String, String)>,
}

impl fmt::Debug for MontyReplEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MontyReplEngine")
            .field("cwd", &self.env.cwd)
            .field("root_path", &self.root_path)
            .field("is_host_backed", &self.is_host_backed)
            .field("stdlib_runtime_loaded", &self.stdlib_runtime_loaded)
            .field("host_bridge_attached", &self.host_bridge.is_some())
            .field("output_stream_bytes", &self.output_stream.len())
            .field("events_count", &self.events.len())
            .field("history_len", &self.history.len())
            .field("vars_len", &self.vars.len())
            .finish_non_exhaustive()
    }
}

impl MontyReplEngine {
    /// Creates a new [`MontyReplEngine`] with default resource limits and an isolated `/workspace` VFS.
    #[must_use]
    pub fn new() -> Self {
        Self::with_shared_vfs(InMemoryBoxVfs::new(DEFAULT_REPL_WORKSPACE_PATH))
    }

    /// Creates a new [`MontyReplEngine`] rooted directly at `cwd` (zero shell `cd` interpolation, `L181.B`).
    #[must_use]
    pub fn with_cwd(cwd: impl AsRef<Path>) -> Self {
        let cwd_path = cwd.as_ref();
        let cwd_norm = cwd_path.to_string_lossy().replace('\\', "/");
        let root = if cwd_norm == DEFAULT_REPL_WORKSPACE_PATH
            || cwd_norm.starts_with(&format!("{DEFAULT_REPL_WORKSPACE_PATH}/"))
        {
            DEFAULT_REPL_WORKSPACE_PATH.to_owned()
        } else if cwd_norm.starts_with('/') {
            cwd_norm
        } else {
            DEFAULT_REPL_WORKSPACE_PATH.to_owned()
        };
        let vfs = InMemoryBoxVfs::new(&root);
        let mut engine = Self::with_shared_vfs(vfs);
        engine.set_cwd(cwd_path);
        if engine.env.cwd != root
            && let Err(err) = engine.box_vfs.create_dir_all(&engine.env.cwd)
        {
            tracing::debug!(cwd = %engine.env.cwd, error = %err, "MontyReplEngine initial cwd mkdir skipped");
        }
        engine
    }

    /// Creates a new [`MontyReplEngine`] sharing `vfs` with an external [`super::FlmBoxEngine`].
    #[must_use]
    pub fn with_shared_vfs(vfs: InMemoryBoxVfs) -> Self {
        let root = BoxVfs::root_path(&vfs).to_owned();
        let vfs_arc: Arc<dyn BoxVfs> = Arc::new(vfs.clone());
        let env = build_repl_box_env(&vfs_arc, &root, &root, false);
        let safety_policy = build_default_safety_policy(&root, &root, false);
        Self {
            repl: Mutex::new(Some(build_fresh_monty_repl())),
            in_memory_vfs: vfs,
            box_vfs: vfs_arc,
            root_path: root.clone(),
            is_host_backed: false,
            env,
            safety_policy,
            has_custom_safety_policy: false,
            shell_approval_decision: CommandApprovalDecision::AllowOnce,
            host_bridge: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            stdlib_runtime_loaded: false,
            last_cwd: PathBuf::from(root),
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
            history: Vec::new(),
            in_history: initial_in_history(),
            out_history: Vec::new(),
            last_result: None,
            last_outputs: VecDeque::new(),
            numbered_outputs: VecDeque::new(),
            definitions: BTreeMap::new(),
            imports: Vec::new(),
            vars: BTreeMap::new(),
        }
    }

    /// Creates a new [`MontyReplEngine`] backed by an arbitrary shared [`BoxVfs`] (such as `OsBoxVfs`).
    #[must_use]
    pub fn with_box_vfs(vfs: Arc<dyn BoxVfs>, root_path: impl Into<String>) -> Self {
        let raw_root = root_path.into();
        let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &raw_root) {
            Ok(norm) => norm,
            Err(err) => {
                tracing::debug!(error = %err, raw_root, "MontyReplEngine::with_box_vfs root fallback");
                raw_root
            }
        };
        let env = build_repl_box_env(&vfs, &root_norm, &root_norm, true);
        let safety_policy = build_default_safety_policy(&root_norm, &root_norm, true);
        Self {
            repl: Mutex::new(Some(build_fresh_monty_repl())),
            in_memory_vfs: InMemoryBoxVfs::new(DEFAULT_REPL_WORKSPACE_PATH),
            box_vfs: vfs,
            last_cwd: PathBuf::from(&root_norm),
            root_path: root_norm,
            is_host_backed: true,
            env,
            safety_policy,
            has_custom_safety_policy: false,
            shell_approval_decision: CommandApprovalDecision::AllowOnce,
            host_bridge: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            stdlib_runtime_loaded: false,
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
            history: Vec::new(),
            in_history: initial_in_history(),
            out_history: Vec::new(),
            last_result: None,
            last_outputs: VecDeque::new(),
            numbered_outputs: VecDeque::new(),
            definitions: BTreeMap::new(),
            imports: Vec::new(),
            vars: BTreeMap::new(),
        }
    }

    /// Opens a configured [`MontyReplEngine`] sharing `vfs` with validated `cwd`, optional
    /// custom [`CommandSafetyPolicy`], optional [`MontyHostBridgeProvider`], and shared cancel token (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` contains `\0`, `\r`, or `\n`.
    pub fn open_with_vfs(
        vfs: InMemoryBoxVfs,
        cwd: &Path,
        safety_policy: Option<CommandSafetyPolicy>,
        host_bridge: Option<Arc<dyn MontyHostBridgeProvider>>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<Self, TerminalError> {
        let mut engine = Self::with_shared_vfs(vfs);
        engine.host_bridge = host_bridge;
        engine.cancel_flag = cancel_flag;
        if let Some(policy) = safety_policy {
            engine.safety_policy = policy;
            engine.has_custom_safety_policy = true;
        }
        let _applied = engine.try_set_cwd(cwd)?;
        Ok(engine)
    }

    /// Opens a configured [`MontyReplEngine`] backed by an arbitrary [`BoxVfs`] (such as `OsBoxVfs`)
    /// with validated `cwd`, optional [`MontyHostBridgeProvider`], and shared cancel token.
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` contains `\0`, `\r`, `\n`, or escapes `root_path`.
    pub fn open_with_box_vfs(
        vfs: Arc<dyn BoxVfs>,
        root_path: impl Into<String>,
        cwd: &Path,
        safety_policy: Option<CommandSafetyPolicy>,
        host_bridge: Option<Arc<dyn MontyHostBridgeProvider>>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<Self, TerminalError> {
        let mut engine = Self::with_box_vfs(vfs, root_path);
        engine.host_bridge = host_bridge;
        engine.cancel_flag = cancel_flag;
        if let Some(policy) = safety_policy {
            engine.safety_policy = policy;
            engine.has_custom_safety_policy = true;
        }
        let _applied = engine.try_set_cwd(cwd)?;
        Ok(engine)
    }

    /// Signals cooperative interruption (`KeyboardInterrupt`) on any in-flight REPL turn (`L181.B`).
    pub fn request_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    /// Borrows the session's sandboxed [`InMemoryBoxVfs`] (`L181.B`).
    #[must_use]
    pub const fn vfs(&self) -> &InMemoryBoxVfs {
        &self.in_memory_vfs
    }

    /// Borrows the active [`BoxVfs`] backing REPL file operations and shell escapes.
    #[must_use]
    pub fn box_vfs(&self) -> &dyn BoxVfs {
        self.box_vfs.as_ref()
    }

    /// Borrows the session's sandboxed [`BoxEnv`] (`L181.B`).
    #[must_use]
    pub const fn env(&self) -> &BoxEnv {
        &self.env
    }

    /// Creates a lightweight placeholder [`MontyReplEngine`] used when temporarily swapping ownership.
    #[must_use]
    pub(crate) fn empty_placeholder(vfs: InMemoryBoxVfs) -> Self {
        let vfs_arc: Arc<dyn BoxVfs> = Arc::new(vfs.clone());
        let env = BoxEnv::new(DEFAULT_REPL_WORKSPACE_PATH);
        let safety_policy = build_default_safety_policy(
            DEFAULT_REPL_WORKSPACE_PATH,
            DEFAULT_REPL_WORKSPACE_PATH,
            false,
        );
        Self {
            repl: Mutex::new(None),
            in_memory_vfs: vfs,
            box_vfs: vfs_arc,
            root_path: DEFAULT_REPL_WORKSPACE_PATH.to_owned(),
            is_host_backed: false,
            env,
            safety_policy,
            has_custom_safety_policy: false,
            shell_approval_decision: CommandApprovalDecision::AllowOnce,
            host_bridge: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            stdlib_runtime_loaded: false,
            last_cwd: PathBuf::from(DEFAULT_REPL_WORKSPACE_PATH),
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
            history: Vec::new(),
            in_history: initial_in_history(),
            out_history: Vec::new(),
            last_result: None,
            last_outputs: VecDeque::new(),
            numbered_outputs: VecDeque::new(),
            definitions: BTreeMap::new(),
            imports: Vec::new(),
            vars: BTreeMap::new(),
        }
    }

    /// Returns `true` if the virtualized Python standard library runtime preamble has been loaded into the REPL.
    #[must_use]
    pub const fn is_stdlib_runtime_loaded(&self) -> bool {
        self.stdlib_runtime_loaded
    }

    /// Returns the current working directory of the REPL's virtual environment.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        Path::new(&self.env.cwd)
    }

    /// Fallibly updates the working directory of the REPL's virtual environment,
    /// rejecting `\0`, `\r`, and `\n` (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` contains `\0`, `\r`, `\n`, or cannot be normalized.
    pub fn try_set_cwd(&mut self, cwd: impl AsRef<Path>) -> Result<PathBuf, TerminalError> {
        let normalized = try_normalize_box_cwd_path(cwd.as_ref())?;
        if self.is_host_backed
            && normalized != self.root_path
            && !normalized.starts_with(&format!("{}/", self.root_path))
        {
            return Err(TerminalError::InvalidCwd(format!(
                "path '{normalized}' escapes host workspace root '{}'",
                self.root_path
            )));
        }
        if !self.box_vfs.is_dir(&normalized)
            && let Err(err) = self.box_vfs.mkdir_p(&normalized)
        {
            tracing::debug!(error = %err, path = %normalized, "MontyReplEngine::try_set_cwd failed to mkdir_p");
        }
        self.env.cwd.clone_from(&normalized);
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), normalized.clone());
        if !self.has_custom_safety_policy {
            self.safety_policy =
                build_default_safety_policy(&self.root_path, &normalized, self.is_host_backed);
        }
        let updated = PathBuf::from(normalized);
        self.last_cwd.clone_from(&updated);
        Ok(updated)
    }

    /// Updates the working directory of the REPL's virtual environment directly without shell interpolation (`L181.B`).
    ///
    /// Leaves the active working directory unchanged if `cwd` contains `\0`, `\r`, or `\n`.
    pub fn set_cwd(&mut self, cwd: impl AsRef<Path>) {
        if let Err(err) = self.try_set_cwd(cwd) {
            tracing::debug!(error = %err, "MontyReplEngine::set_cwd rejected invalid working directory");
        }
    }

    pub(super) fn inject_runtime_bindings(&self, bindings: Vec<(String, MontyObject)>) {
        if bindings.is_empty() {
            return;
        }
        let mut discard_buf = String::new();
        let writer = PrintWriter::CollectString(&mut discard_buf, None);
        let mut repl_guard = match self.repl.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Err(err) = repl_guard
            .get_or_insert_with(build_fresh_monty_repl)
            .feed_run(PASS_STATEMENT, bindings, writer)
        {
            tracing::debug!(error = %err, "MontyReplEngine::inject_runtime_bindings warning");
        }
    }

    pub(super) fn probe_live_variable(&self, ident: &str) -> Option<MontyObject> {
        let mut discard_buf = String::new();
        let writer = PrintWriter::CollectString(&mut discard_buf, None);
        let mut repl_guard = match self.repl.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let probe_res = repl_guard
            .get_or_insert_with(build_fresh_monty_repl)
            .feed_run(ident, Vec::new(), writer);
        drop(repl_guard);
        match probe_res {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::trace!(error = %err, ident, "MontyReplEngine live variable probe missed");
                None
            }
        }
    }

    pub(super) fn feed_repl_internal(
        &mut self,
        py_code: &str,
        stdout_buf: &mut String,
        tool_dispatcher: Option<BoxPythonToolDispatcher<'_>>,
        stream_cb: Option<BoxPythonStreamCallback<'_>>,
    ) -> Result<MontyObject, MontyException> {
        let local_expanded =
            crate::tools::python_stdlib::expand_local_workspace_imports(py_code, |mod_name| {
                let candidates =
                    crate::tools::python_stdlib::workspace_module_candidate_paths(mod_name)?;
                for cand in &candidates {
                    let resolved =
                        match resolve_confined_box_path(&self.env, Some(&self.safety_policy), cand)
                        {
                            Ok(p) => p,
                            Err(err) => {
                                tracing::trace!(
                                    error = %err.summary(),
                                    candidate = %cand,
                                    "MontyRepl local module path did not resolve"
                                );
                                continue;
                            }
                        };
                    if self.box_vfs.exists(&resolved) && !self.box_vfs.is_dir(&resolved) {
                        match self.box_vfs.read_to_string(&resolved) {
                            Ok(src) => return Some(src),
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    path = %resolved,
                                    "failed reading MontyRepl local module"
                                );
                            }
                        }
                    }
                }
                None
            });
        let mut next_loaded = self.stdlib_runtime_loaded;
        let rewritten_code = crate::tools::python::rewrite_tools_namespace_calls_with_state(
            &local_expanded,
            sandboxed_python_tool_names_slice(),
            &mut next_loaded,
        );
        let inputs = self.build_ipython_context_inputs();
        let mut repl_guard = match self.repl.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "MontyReplEngine mutex poisoned in feed_repl_internal; recovering");
                poisoned.into_inner()
            }
        };
        let active_repl = repl_guard.take().unwrap_or_else(build_fresh_monty_repl);
        let hooks = BoxPythonExecHooks {
            tool_dispatcher,
            host_bridge: self.host_bridge.as_deref(),
            cancel_flag: Some(self.cancel_flag.as_ref()),
            stream_cb,
            safety_policy: Some(&self.safety_policy),
        };
        let _http_script_guard = crate::tools::python_stdlib::enter_python_http_script_scope(
            crate::tools::python_stdlib::PythonHttpScriptContext {
                expanded_code: local_expanded.clone(),
                inputs_json: None,
                session_globals: BTreeMap::new(),
                initial_cwd: Some(self.env.cwd.clone()),
            },
        );
        let (returned_repl, eval_res) = drive_box_python_repl_snippet_full(
            active_repl,
            &rewritten_code,
            inputs,
            self.box_vfs.as_ref(),
            &mut self.env,
            stdout_buf,
            hooks,
        );
        *repl_guard = Some(returned_repl);
        drop(repl_guard);
        if eval_res.is_ok() {
            self.stdlib_runtime_loaded = next_loaded;
        }
        eval_res
    }

    /// Compute `IPython`-style `Tab` completions at `cursor_byte_pos` over live session variables,
    /// `%magic` commands, `!cmd` shell applets, live `BoxVfs` paths, `$ENV`, and bridges (`L116.C.1`, `L181.B`).
    #[must_use]
    pub fn complete_input(&self, line: &str, cursor_byte_pos: usize) -> TerminalCompletionResult {
        complete_terminal_input(
            TerminalEngineKind::MontyRepl,
            line,
            cursor_byte_pos,
            Some(self.box_vfs.as_ref()),
            Some(&self.env),
            &self.vars,
        )
    }

    /// Return the tracked interactive session variables (`name -> (type_name, value_preview)`).
    #[must_use]
    pub const fn session_vars(&self) -> &BTreeMap<String, (String, String)> {
        &self.vars
    }

    /// Import session globals from a [`crate::tools::python::session_store::PythonSessionStore`] into the live REPL namespace.
    ///
    /// # Errors
    /// Returns a [`TerminalError`] if feeding global inputs into the REPL runtime fails.
    pub fn import_globals(
        &mut self,
        store: &crate::tools::python::session_store::PythonSessionStore,
        conv_id: Option<&crate::types::ConversationId>,
        session_id: &str,
    ) -> Result<usize, TerminalError> {
        let Some(globals) = store.get_session_globals(conv_id, session_id) else {
            return Ok(0);
        };
        let mut count = 0;
        let mut inputs = Vec::new();
        for (name, val) in &globals {
            let json_val = serde_json::Value::from(val.clone());
            let monty_obj = crate::tools::python_bridge::json_to_monty(&json_val);
            let classified = classify_monty_object(&monty_obj);
            self.vars.insert(name.clone(), classified);
            inputs.push((name.clone(), monty_obj));
            count += 1;
        }
        if !inputs.is_empty() {
            let mut discard_buf = String::new();
            let writer = PrintWriter::CollectString(&mut discard_buf, None);
            let feed_res = {
                let mut repl_guard = match self.repl.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                repl_guard
                    .get_or_insert_with(build_fresh_monty_repl)
                    .feed_run(PASS_STATEMENT, inputs, writer)
            };
            if let Err(err) = feed_res {
                return Err(TerminalError::Python(err.to_string()));
            }
        }
        Ok(count)
    }

    /// Export interactive session globals from the live REPL into a [`crate::tools::python::session_store::PythonSessionStore`].
    ///
    /// # Errors
    /// Returns a [`TerminalError`] if evaluating REPL variables fails.
    pub fn export_globals(
        &self,
        store: &crate::tools::python::session_store::PythonSessionStore,
        conv_id: Option<&crate::types::ConversationId>,
        session_id: &str,
    ) -> Result<usize, TerminalError> {
        let mut map = BTreeMap::new();
        for (name, (ty, _)) in &self.vars {
            if ty == TYPE_FUNCTION || ty == TYPE_CLASS || name.starts_with('_') {
                continue;
            }
            let Some(monty_val) = self.probe_live_variable(name) else {
                continue;
            };
            if crate::tools::python::session_store::is_serializable_monty_object(&monty_val) {
                let json_val = crate::tools::python_bridge::monty_to_json(&monty_val);
                map.insert(name.clone(), crate::tools::MemoryValue::from(json_val));
            }
        }
        let count = map.len();
        store.save_session_globals(conv_id, session_id, map);
        Ok(count)
    }

    /// Convenience helper to import session globals using the global [`crate::tools::python::session_store::PythonSessionStore`].
    ///
    /// # Errors
    /// Returns a [`TerminalError`] if feeding global inputs into the REPL runtime fails.
    pub fn import_session_globals(
        &mut self,
        conv_id: Option<&crate::types::ConversationId>,
        session_id: &str,
    ) -> Result<usize, TerminalError> {
        self.import_globals(
            crate::tools::python::session_store::PythonSessionStore::global(),
            conv_id,
            session_id,
        )
    }

    /// Convenience helper to export session globals using the global [`crate::tools::python::session_store::PythonSessionStore`].
    ///
    /// # Errors
    /// Returns a [`TerminalError`] if evaluating REPL variables fails.
    pub fn export_session_globals(
        &self,
        conv_id: Option<&crate::types::ConversationId>,
        session_id: &str,
    ) -> Result<usize, TerminalError> {
        self.export_globals(
            crate::tools::python::session_store::PythonSessionStore::global(),
            conv_id,
            session_id,
        )
    }

    /// Resets the interactive Python namespace (`%reset`) while preserving `cwd`, `vfs`, `env`, and `host_bridge`.
    fn reset_namespace(&mut self) {
        let mut repl_guard = match self.repl.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "MontyReplEngine mutex poisoned in reset_namespace; recovering");
                poisoned.into_inner()
            }
        };
        *repl_guard = Some(build_fresh_monty_repl());
        drop(repl_guard);
        self.cancel_flag.store(false, Ordering::Release);
        self.stdlib_runtime_loaded = false;
        self.history.clear();
        self.in_history = initial_in_history();
        self.out_history.clear();
        self.last_result = None;
        self.last_outputs.clear();
        self.numbered_outputs.clear();
        self.definitions.clear();
        self.imports.clear();
        self.vars.clear();
    }

    /// Executes `command` with optional live stdout/stderr chunk callback (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if execution fails.
    pub fn exec_streaming(
        &mut self,
        command: &str,
        stream_cb: &mut dyn FnMut(bool, &str),
    ) -> Result<TerminalCommandBlock, TerminalError> {
        Ok(self.exec_internal(command, None, Some(stream_cb)))
    }

    /// Executes `command` with an optional [`BoxPythonToolDispatcher`] for `tools.<name>(**kwargs)`.
    pub(crate) fn exec_with_tool_dispatcher(
        &mut self,
        command: &str,
        tool_dispatcher: Option<BoxPythonToolDispatcher<'_>>,
    ) -> TerminalCommandBlock {
        self.exec_internal(command, tool_dispatcher, None)
    }

    fn exec_internal(
        &mut self,
        command: &str,
        tool_dispatcher: Option<BoxPythonToolDispatcher<'_>>,
        mut stream_cb: Option<BoxPythonStreamCallback<'_>>,
    ) -> TerminalCommandBlock {
        let block_id = self.id_gen.allocate_next();
        let turn_num = self.history.len() + 1;
        let start_time = Instant::now();
        let started_at = crate::mcp::log::now_unix_millis();
        self.cancel_flag.store(false, Ordering::Release);

        let preprocessed = preprocess_ipython_command(command, &self.history, &self.vars);
        let mut was_reset = false;
        if !matches!(preprocessed, IpythonPreprocessOutcome::ResetSession) {
            self.in_history.push(MontyObject::string(command));
        }

        let turn_out = match preprocessed {
            IpythonPreprocessOutcome::HandledDirect(text) => {
                if !text.is_empty()
                    && let Some(cb) = stream_cb.as_mut()
                {
                    cb(false, &text);
                }
                MagicTurnOutput::ok(text)
            }
            IpythonPreprocessOutcome::PrintWorkingDirectory => {
                let text = format!("{}\n", self.env.cwd);
                if let Some(cb) = stream_cb.as_mut() {
                    cb(false, &text);
                }
                MagicTurnOutput::ok(text)
            }
            IpythonPreprocessOutcome::ChangeDirectory { target } => {
                let out = self.exec_cd_magic(target.as_deref());
                emit_turn_to_stream(&out, &mut stream_cb);
                out
            }
            IpythonPreprocessOutcome::Environment(action) => {
                let out = self.exec_env_magic(action);
                emit_turn_to_stream(&out, &mut stream_cb);
                out
            }
            IpythonPreprocessOutcome::ShellEscape {
                command: shell_cmd,
                capture_var,
            } => self.exec_shell_escape(&shell_cmd, capture_var.as_deref(), stream_cb),
            IpythonPreprocessOutcome::UsageError(err_text) => {
                if let Some(cb) = stream_cb.as_mut() {
                    cb(true, &err_text);
                }
                MagicTurnOutput::err(err_text, EXIT_CODE_ERROR_DEFAULT)
            }
            IpythonPreprocessOutcome::ResetSession => {
                was_reset = true;
                self.reset_namespace();
                let msg = "Interactive namespace reset.\n".to_owned();
                if let Some(cb) = stream_cb.as_mut() {
                    cb(false, &msg);
                }
                MagicTurnOutput::ok(msg)
            }
            IpythonPreprocessOutcome::TimeExecution {
                code,
                loops,
                repeats,
                is_timeit,
            } => {
                let spec = TimeMagicSpec {
                    turn_num,
                    code: &code,
                    explicit_loops: loops,
                    repeats,
                    is_timeit,
                };
                let out = self.exec_time_magic(&spec, tool_dispatcher, None);
                emit_turn_to_stream(&out, &mut stream_cb);
                out
            }
            IpythonPreprocessOutcome::ExecutePython(py_code) => {
                let mut stdout_buf = String::new();
                let had_stream_cb = stream_cb.is_some();
                let rewritten_del = rewrite_top_level_del_statements(&py_code, PASS_STATEMENT);
                let exec_source = match rewritten_del {
                    Some((ref code_without_del, _)) => code_without_del.as_str(),
                    None => py_code.as_str(),
                };
                let eval_result = {
                    let reborrowed_cb: Option<BoxPythonStreamCallback<'_>> = match stream_cb {
                        Some(ref mut cb) => Some(&mut **cb),
                        None => None,
                    };
                    self.feed_repl_internal(
                        exec_source,
                        &mut stdout_buf,
                        tool_dispatcher,
                        reborrowed_cb,
                    )
                };
                match eval_result {
                    Ok(val) => {
                        self.record_assigned_variables_live(exec_source);
                        if let Some((_, ref deleted_idents)) = rewritten_del
                            && let Err(name_err) = self.unbind_deleted_globals(deleted_idents)
                        {
                            if let Some(cb) = stream_cb.as_mut() {
                                cb(true, &name_err);
                            }
                            MagicTurnOutput {
                                stdout: stdout_buf,
                                stderr: name_err,
                                exit_code: EXIT_CODE_ERROR_DEFAULT,
                                out_repr: None,
                            }
                        } else {
                            let stdout_len_before = stdout_buf.len();
                            let out_repr = self.record_turn_output(turn_num, &val, &mut stdout_buf);
                            if had_stream_cb
                                && stdout_buf.len() > stdout_len_before
                                && let Some(cb) = stream_cb.as_mut()
                            {
                                cb(false, &stdout_buf[stdout_len_before..]);
                            }
                            MagicTurnOutput {
                                stdout: stdout_buf,
                                stderr: String::new(),
                                exit_code: 0,
                                out_repr,
                            }
                        }
                    }
                    Err(exc) => {
                        let (stderr_str, code) = format_monty_exception(&exc);
                        if let Some(cb) = stream_cb.as_mut() {
                            cb(true, &stderr_str);
                        }
                        MagicTurnOutput {
                            stdout: stdout_buf,
                            stderr: stderr_str,
                            exit_code: code,
                            out_repr: None,
                        }
                    }
                }
            }
        };

        if !was_reset {
            self.history
                .push((turn_num, command.to_owned(), turn_out.out_repr));
        }

        let elapsed = start_time.elapsed();
        let duration_ms = elapsed
            .as_secs()
            .saturating_mul(MILLIS_PER_SEC)
            .saturating_add(u64::from(elapsed.subsec_millis()));
        let stdout_bytes = turn_out.stdout.into_bytes();
        let stderr_bytes = turn_out.stderr.into_bytes();

        self.output_stream.extend_from_slice(&stdout_bytes);
        self.output_stream.extend_from_slice(&stderr_bytes);

        if !stdout_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: false,
                text: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            });
        }
        if !stderr_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: true,
                text: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            });
        }
        self.events.push(TerminalEvent::Exit {
            exit_code: turn_out.exit_code,
        });
        let current_cwd = PathBuf::from(&self.env.cwd);
        if current_cwd != self.last_cwd {
            self.events.push(TerminalEvent::CwdChanged {
                new_cwd: current_cwd.clone(),
            });
            self.last_cwd = current_cwd;
        }

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&stdout_bytes),
            String::from_utf8_lossy(&stderr_bytes)
        );
        let diagnostics = TerminalTracebackSlicer::slice(&combined);

        TerminalCommandBlock::new(
            block_id,
            TerminalEngineKind::MontyRepl,
            command,
            TerminalExecutionOrigin::UserInteractive,
            (started_at, duration_ms),
            (stdout_bytes, stderr_bytes),
            (Some(turn_out.exit_code), diagnostics),
        )
    }
}

fn emit_turn_to_stream(out: &MagicTurnOutput, stream_cb: &mut Option<BoxPythonStreamCallback<'_>>) {
    if let Some(cb) = stream_cb.as_mut() {
        if !out.stdout.is_empty() {
            cb(false, &out.stdout);
        }
        if !out.stderr.is_empty() {
            cb(true, &out.stderr);
        }
    }
}

impl Default for MontyReplEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalEngine for MontyReplEngine {
    fn engine_kind(&self) -> TerminalEngineKind {
        TerminalEngineKind::MontyRepl
    }

    fn init(&mut self) -> Result<(), TerminalError> {
        self.reset_namespace();
        let preserved_cwd = if self.is_host_backed {
            self.root_path.clone()
        } else {
            normalize_box_cwd_path(&self.last_cwd)
        };
        if !self.box_vfs.is_dir(&preserved_cwd)
            && let Err(err) = self.box_vfs.mkdir_p(&preserved_cwd)
        {
            tracing::debug!(error = %err, path = %preserved_cwd, "MontyReplEngine::init failed to mkdir_p");
        }
        self.env = build_repl_box_env(
            &self.box_vfs,
            &self.root_path,
            &preserved_cwd,
            self.is_host_backed,
        );
        if !self.has_custom_safety_policy {
            self.safety_policy =
                build_default_safety_policy(&self.root_path, &preserved_cwd, self.is_host_backed);
        }
        self.last_cwd = PathBuf::from(preserved_cwd);
        self.output_stream.clear();
        self.events.clear();
        Ok(())
    }

    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        Ok(self.exec_internal(command, None, None))
    }

    fn exec_streaming(
        &mut self,
        command: &str,
        on_chunk: &mut dyn FnMut(bool, &str),
    ) -> Result<TerminalCommandBlock, TerminalError> {
        Self::exec_streaming(self, command, on_chunk)
    }

    fn set_cwd(&mut self, cwd: &Path) {
        Self::set_cwd(self, cwd);
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(PathBuf::from(&self.env.cwd))
    }

    fn complete_input(&self, line: &str, cursor_byte_pos: usize) -> TerminalCompletionResult {
        Self::complete_input(self, line, cursor_byte_pos)
    }

    fn complete_session_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> TerminalCompletionResult {
        Self::complete_input(self, line, cursor_byte_pos)
    }

    fn sync_cwd(&mut self, cwd: &Path) {
        Self::set_cwd(self, cwd);
    }

    fn stream_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.output_stream)
    }

    fn send_input(&mut self, input: &str) -> Result<(), TerminalError> {
        if input.contains('\u{3}') {
            self.request_cancel();
            return Ok(());
        }
        self.output_stream.extend_from_slice(input.as_bytes());
        Ok(())
    }

    fn kill(&mut self) -> Result<(), TerminalError> {
        self.request_cancel();
        self.output_stream.clear();
        self.events.clear();
        Ok(())
    }

    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        std::mem::take(&mut self.events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terminal::{TerminalExecutionSink, UserTerminalSession};

    #[test]
    fn test_monty_repl_one_time_stdlib_preamble_loading_and_reset() {
        let mut repl = MontyReplEngine::new();
        assert!(!repl.is_stdlib_runtime_loaded());

        let b1 = repl
            .exec("import hashlib, statistics\nh = hashlib.sha256('ferrislm').hexdigest()\nm = statistics.mean([10, 20, 30])")
            .expect("first stdlib turn must succeed");
        assert_eq!(b1.exit_code, Some(0));
        assert!(repl.is_stdlib_runtime_loaded());

        let mut already_loaded = true;
        let second_rewritten =
            crate::tools::python_stdlib::inject_python_stdlib_preambles_with_state(
                "import hashlib\nprint(len(h))",
                &mut already_loaded,
            );
        assert!(
            second_rewritten.lines().count() <= 3,
            "Subsequent stdlib imports must not re-inject runtime preamble, got {} lines",
            second_rewritten.lines().count()
        );

        let b2 = repl
            .exec("import hashlib\nprint(len(h), int(m), len(hashlib.md5('ferrislm').hexdigest()))")
            .expect("second stdlib turn must reuse loaded preamble and globals");
        assert_eq!(b2.exit_code, Some(0));
        assert_eq!(b2.stdout_lossy().trim(), "64 20 32");

        let reset_block = repl.exec("%reset").expect("%reset must succeed");
        assert_eq!(reset_block.exit_code, Some(0));
        assert!(!repl.is_stdlib_runtime_loaded());
    }

    #[test]
    fn test_user_terminal_session_shares_vfs_between_flm_box_and_monty_repl_and_tracks_cwd() {
        let session = UserTerminalSession::with_cwd("/workspace");
        let sh_block = session
            .execute_user_command_with_engine(
                TerminalEngineKind::FlmBox,
                "mkdir -p /workspace/sub && echo '{\"k\": 99}' > /workspace/sub/data.json",
            )
            .expect("FlmBox mkdir + write should succeed");
        assert_eq!(sh_block.exit_code, Some(0));

        let py_block = session
            .execute_user_command_with_engine(
                TerminalEngineKind::MontyRepl,
                "import os, json\nos.chdir('/workspace/sub')\nwith open('data.json', 'r', encoding='utf-8') as f:\n    d = json.load(f)\nprint(d['k'] + 1)",
            )
            .expect("MontyRepl shared VFS read + os.chdir should succeed");
        assert_eq!(py_block.exit_code, Some(0));
        assert_eq!(py_block.stdout_lossy().trim(), "100");
        assert_eq!(
            session.current_cwd(),
            Path::new("/workspace/sub"),
            "TerminalEvent::CwdChanged from MontyRepl os.chdir must update UserTerminalSession cwd"
        );
    }

    #[test]
    fn test_shared_parse_python_open_args_error_contracts_preserve_repl_state() {
        let mut repl = MontyReplEngine::new();
        let b1 = repl
            .exec("kept_var = 777\nwith open('/workspace/existing.txt', 'w') as f:\n    f.write('ok')")
            .expect("initial write should succeed");
        assert_eq!(b1.exit_code, Some(0));

        let err_x = repl
            .exec("open('/workspace/existing.txt', 'x')")
            .expect("open('x') returns failed block");
        assert_eq!(err_x.exit_code, Some(1));
        assert!(err_x.stderr_lossy().contains("FileExistsError"));

        let err_enc = repl
            .exec("open('/workspace/existing.txt', 'r', encoding='latin-1')")
            .expect("open(encoding='latin-1') returns failed block");
        assert_eq!(err_enc.exit_code, Some(1));
        assert!(err_enc.stderr_lossy().contains("ValueError"));

        let b_after = repl
            .exec("kept_var + 23")
            .expect("REPL variable must survive after open() exceptions");
        assert_eq!(b_after.exit_code, Some(0));
        assert!(b_after.stdout_lossy().contains("800"));
    }
}
