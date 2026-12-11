//! Python tool bridge runtime state, VFS method rewriting, and incremental stdout streaming.

pub(super) use super::*;

pub(super) fn rewrite_virtual_file_methods_outside_strings_and_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut need_writelines = false;
    let mut need_enter = false;
    let mut need_exit = false;
    let mut need_resp_json = false;
    let mut need_raise_for_status = false;
    let mut need_json_dump = false;
    let mut need_json_load = false;

    while i < len {
        let b = byte_at(bytes, i);
        if b == b'#' {
            while i < len && byte_at(bytes, i) != b'\n' {
                out.push(byte_at(bytes, i) as char);
                i += 1;
            }
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            let is_triple =
                i + 2 < len && byte_at(bytes, i + 1) == quote && byte_at(bytes, i + 2) == quote;
            if is_triple {
                out.push(quote as char);
                out.push(quote as char);
                out.push(quote as char);
                i += 3;
                while i < len {
                    if byte_at(bytes, i) == b'\\' && i + 1 < len {
                        let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
                        out.push(ch);
                        i += ch.len_utf8();
                        if i < len {
                            let ch2 = slice_str_from(src, i).chars().next().unwrap_or('\0');
                            out.push(ch2);
                            i += ch2.len_utf8();
                        }
                        continue;
                    }
                    if i + 2 < len
                        && byte_at(bytes, i) == quote
                        && byte_at(bytes, i + 1) == quote
                        && byte_at(bytes, i + 2) == quote
                    {
                        out.push(quote as char);
                        out.push(quote as char);
                        out.push(quote as char);
                        i += 3;
                        break;
                    }
                    let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
                    out.push(ch);
                    i += ch.len_utf8().max(1);
                }
            } else {
                out.push(quote as char);
                i += 1;
                while i < len {
                    if byte_at(bytes, i) == b'\\' && i + 1 < len {
                        let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
                        out.push(ch);
                        i += ch.len_utf8();
                        if i < len {
                            let ch2 = slice_str_from(src, i).chars().next().unwrap_or('\0');
                            out.push(ch2);
                            i += ch2.len_utf8();
                        }
                        continue;
                    }
                    if byte_at(bytes, i) == quote {
                        out.push(quote as char);
                        i += 1;
                        break;
                    }
                    let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
                    out.push(ch);
                    i += ch.len_utf8().max(1);
                }
            }
            continue;
        }

        if (b.is_ascii_alphabetic() || b == b'_')
            && (i == 0
                || !(byte_at(bytes, i - 1).is_ascii_alphanumeric()
                    || byte_at(bytes, i - 1) == b'_'))
        {
            let mut j = i + 1;
            while j < len
                && (byte_at(bytes, j).is_ascii_alphanumeric() || byte_at(bytes, j) == b'_')
            {
                j += 1;
            }
            let ident = slice_str(src, i, j);
            let rest = slice_str_from(src, j);
            if ident == "json" && rest.starts_with(".dump(") {
                need_json_dump = true;
                out.push_str("__flm_json_dump(");
                i = j + ".dump(".len();
                continue;
            } else if ident == "json" && rest.starts_with(".load(") {
                need_json_load = true;
                out.push_str("__flm_json_load(");
                i = j + ".load(".len();
                continue;
            } else if rest.starts_with(".writelines(") {
                need_writelines = true;
                out.push_str("__flm_writelines(");
                out.push_str(ident);
                out.push_str(", ");
                i = j + ".writelines(".len();
                continue;
            } else if rest.starts_with(".__enter__()") {
                need_enter = true;
                out.push_str("__flm_enter(");
                out.push_str(ident);
                out.push(')');
                i = j + ".__enter__()".len();
                continue;
            } else if rest.starts_with(".__exit__(") {
                need_exit = true;
                out.push_str("__flm_exit(");
                out.push_str(ident);
                out.push_str(", ");
                i = j + ".__exit__(".len();
                continue;
            } else if rest.starts_with(".json()") {
                need_resp_json = true;
                out.push_str("__flm_resp_json(");
                out.push_str(ident);
                out.push(')');
                i = j + ".json()".len();
                continue;
            } else if rest.starts_with(".raise_for_status()") {
                need_raise_for_status = true;
                out.push_str("__flm_raise_for_status(");
                out.push_str(ident);
                out.push(')');
                i = j + ".raise_for_status()".len();
                continue;
            }
        }

        let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8().max(1);
    }

    if !need_writelines
        && !need_enter
        && !need_exit
        && !need_resp_json
        && !need_raise_for_status
        && !need_json_dump
        && !need_json_load
    {
        return out;
    }
    let mut preamble = String::new();
    if need_json_dump {
        preamble.push_str(
            "def __flm_json_dump(__obj, __fp, **__kw):\n    return __fp.write(json.dumps(__obj))\n",
        );
    }
    if need_json_load {
        preamble
            .push_str("def __flm_json_load(__fp, **__kw):\n    return json.loads(__fp.read())\n");
    }
    if need_writelines {
        preamble.push_str(
            "def __flm_writelines(__f, __lines):\n    for __l in __lines:\n        __f.write(__l)\n",
        );
    }
    if need_enter {
        preamble.push_str("def __flm_enter(__f):\n    return __f\n");
    }
    if need_exit {
        preamble.push_str("def __flm_exit(__f, *__args):\n    __f.close()\n");
    }
    if need_resp_json {
        preamble.push_str("def __flm_resp_json(__r):\n    __fn = __r.json\n    return __fn()\n");
    }
    if need_raise_for_status {
        preamble.push_str(
            "def __flm_raise_for_status(__r):\n    if not __r.ok:\n        raise RuntimeError(\"HTTP error status: \" + str(__r.status_code))\n    return None\n",
        );
    }
    preamble.push_str(&out);
    preamble
}

pub use crate::tools::python_vfs::{
    VirtualFileTable, atomic_write_sandboxed, replace_file_content,
};

/// Builds the runtime `tools` dictionary object exposing all tools, friendly aliases, and discovery helpers.
#[must_use]
pub fn build_tools_namespace_dict<S: std::hash::BuildHasher>(
    tools: &HashMap<ToolName, Arc<dyn Tool>, S>,
) -> MontyObject {
    let mut pairs = Vec::new();
    let mut seen = std::collections::HashSet::new();

    let builtins = [
        (
            "list",
            "__tools_list",
            "List all available tools and MCP aliases",
        ),
        (
            "help",
            "__tools_help",
            "Get interactive help and parameter schema for a tool",
        ),
        (
            "catalog",
            "__tools_catalog",
            "Get complete tool catalog dictionary",
        ),
        (
            "info",
            "__tools_info",
            "Get interactive help or tool catalog",
        ),
        ("open", "__virtual_open", "Open sandboxed file"),
        (
            "replace_file_content",
            "replace_file_content",
            "Replace string in sandboxed file",
        ),
        (
            "path_exists",
            "__os_path_exists",
            "Check if sandboxed path exists",
        ),
        (
            "listdir",
            "__os_listdir",
            "List directory entries in sandbox",
        ),
        ("remove", "__os_remove", "Remove sandboxed file"),
        ("mkdir", "__os_mkdir", "Create sandboxed directory"),
    ];
    for (key, fn_name, doc) in builtins {
        pairs.push((
            MontyObject::string(key),
            MontyObject::function(fn_name, Some(doc.to_owned())),
        ));
        seen.insert(key.to_owned());
    }

    for (name, tool) in tools {
        let name_str = name.as_str();
        if seen.insert(name_str.to_owned()) {
            pairs.push((
                MontyObject::string(name_str),
                MontyObject::function(name_str, Some(tool.spec().description.clone())),
            ));
        }
        if let Some(rest) = name_str.strip_prefix(crate::mcp::MCP_CANONICAL_TOOL_PREFIX)
            && let Some((server_id, tool_name)) = rest.split_once("__")
        {
            let alias = format!("{server_id}.{tool_name}");
            if seen.insert(alias.clone()) {
                pairs.push((
                    MontyObject::string(alias),
                    MontyObject::function(name_str, Some(tool.spec().description.clone())),
                ));
            }
        }
    }

    for (alias_expr, canonical_tool) in PYTHON_TOOL_NAMESPACE_ALIASES {
        if let Some(short_alias) = alias_expr.strip_prefix("tools.")
            && let Some(tool) = tools.get(&ToolName::new(*canonical_tool))
            && seen.insert(short_alias.to_owned())
        {
            pairs.push((
                MontyObject::string(short_alias),
                MontyObject::function(*canonical_tool, Some(tool.spec().description.clone())),
            ));
        }
    }

    MontyObject::dict(pairs)
}

/// Resolves Python variable and tool names into [`NameLookupResult`].
#[must_use]
pub fn resolve_monty_name_lookup<S: std::hash::BuildHasher>(
    looked_up_name: &str,
    tools: &HashMap<ToolName, Arc<dyn Tool>, S>,
) -> NameLookupResult {
    if looked_up_name == "tools" {
        return NameLookupResult::Value(build_tools_namespace_dict(tools));
    }
    if matches!(
        looked_up_name,
        "__os_getcwd"
            | "__os_chdir"
            | "open"
            | "__virtual_open"
            | "replace_file_content"
            | "__os_path_exists"
            | "__os_path_isfile"
            | "__os_path_isdir"
            | "__os_listdir"
            | "__os_remove"
            | "__os_mkdir"
            | "__tools_list"
            | "__tools_help"
            | "__tools_catalog"
            | "__tools_info"
            | "__virtual_requests_get"
            | "__virtual_requests_post"
            | "__virtual_requests_put"
            | "__virtual_requests_delete"
            | "__virtual_requests_patch"
            | "__virtual_requests_head"
            | "__virtual_requests_options"
            | "__virtual_requests_request"
    ) || crate::tools::python_requests::is_virtual_response_json_call(looked_up_name)
        || crate::tools::python_stdlib::is_stdlib_host_function(looked_up_name)
        || crate::tools::python_llm_bridge::is_python_llm_call(looked_up_name)
        || crate::tools::python_llm_bridge::resolve_python_agent_alias(looked_up_name).is_some()
        || crate::tools::device_intents::resolve_mobile_python_helper(looked_up_name).is_some()
    {
        return NameLookupResult::Value(MontyObject::function(looked_up_name, None));
    }
    if let Some(target_tool) = tools.get(&ToolName::new(looked_up_name)) {
        return NameLookupResult::Value(MontyObject::function(
            looked_up_name,
            Some(target_tool.spec().description.clone()),
        ));
    }
    for (alias_expr, canonical_tool) in PYTHON_TOOL_NAMESPACE_ALIASES {
        if let Some(short_alias) = alias_expr.strip_prefix("tools.")
            && looked_up_name == short_alias
            && let Some(target_tool) = tools.get(&ToolName::new(*canonical_tool))
        {
            return NameLookupResult::Value(MontyObject::function(
                *canonical_tool,
                Some(target_tool.spec().description.clone()),
            ));
        }
    }
    if let Some(builtin) = MontyObject::builtin_function_from_name(looked_up_name) {
        return NameLookupResult::Value(builtin);
    }
    NameLookupResult::Undefined
}

/// Flushes incremental standard output chunks to active [`crate::tool_outcome::ToolCtx`]
/// and [`crate::tools::python::PythonLogStreamSink`] sinks.
pub fn flush_incremental_stdout(
    stdout_buf: &str,
    flushed_offset: &mut usize,
    next_watermark_bytes: &mut Option<usize>,
    log_stream_sink: Option<&PythonLogStreamSink>,
) {
    if stdout_buf.len() <= *flushed_offset {
        return;
    }
    let delta = slice_str_from(stdout_buf, *flushed_offset);
    crate::log_ring::append_to_active_task_log_ring(delta);
    if let Some(ctx) = crate::tool_outcome::current_tool_ctx() {
        for line in delta.lines() {
            if ctx
                .sink
                .try_send(crate::tool_outcome::ToolStreamEvent::stdout(
                    line.to_owned(),
                ))
                .is_err()
            {
                tracing::trace!("python tool stream stdout chunk skipped or throttled");
            }
        }
    }
    let Some(sink) = log_stream_sink else {
        *flushed_offset = stdout_buf.len();
        return;
    };
    if let (Some(term_sink), Some(block_id)) = (&sink.terminal_sink, sink.block_id) {
        term_sink.append_chunk(block_id, delta, false);
    }
    if !sink.owner_run_id.is_empty()
        && let Err(err) = sink.runtime.append_task_log(sink.task_id.as_str(), delta)
    {
        tracing::debug!(?err, "PythonTool incremental log append skipped");
    }
    *flushed_offset = stdout_buf.len();
    if let Some(wm) = *next_watermark_bytes
        && *flushed_offset >= wm
    {
        let step = sink.notify_on_log_bytes.map_or(1, |w| w.0.max(1));
        *next_watermark_bytes = Some(flushed_offset.saturating_add(step));
        let now_ms = crate::types::UnixTimestampMs::now().as_u64();
        let _msg_id = sink.runtime.inbox().deliver_async_tool_milestone(
            &sink.owner_run_id,
            sink.task_id,
            crate::tools::TOOL_NAME_PYTHON,
            *flushed_offset as u64,
            delta.trim(),
            now_ms,
        );
    }
}

/// Snapshot of registered tools and active policy available to a `PythonTool` execution.
#[derive(Clone, Default)]
pub struct PythonToolBridgeState {
    /// Map of enabled tools by name.
    pub tools: HashMap<ToolName, Arc<dyn Tool>>,
    /// Map of HTTP client tools (`http_request`, `web_fetch`) available to virtual `requests`.
    pub http_tools: HashMap<ToolName, Arc<dyn Tool>>,
    /// Whether virtual `import requests` HTTP calls are enabled (`[tools].python_enable_requests`).
    pub enable_requests: bool,
    /// Whether virtual `open`, `os.path.*`, and `replace_file_content` VFS calls are enabled (`[tools].python_enable_vfs`).
    pub enable_vfs: bool,
    /// Active security policy.
    pub policy: Policy,
    /// Active conversation ID for session-scoped permission grants.
    pub conversation_id: Option<ConversationId>,
    /// Optional interactive permission broker for `AskUser` popups and `AbortScript`.
    pub broker: Option<Arc<dyn PermissionBroker>>,
    /// Shared per-session `WorkspaceContext` (`L73.A.1`).
    pub workspace_context: Option<crate::workspace_context::SharedWorkspaceContext>,
    /// Whether the current turn is already tainted by prior network tool outputs.
    pub initial_network_tainted: bool,
    /// Maximum number of tool call suspensions permitted per script run.
    pub max_suspensions: usize,
    /// Maximum recursion depth permitted inside the Python VM.
    pub max_recursion_depth: usize,
    /// Maximum wall-clock execution duration for the script.
    pub max_duration: Duration,
    /// Host target family used to evaluate iOS App Store Guideline 2.5.2 & Sandbox rules (`L118.B.1`).
    pub target_family: Option<crate::host_capabilities::TargetFamily>,
    /// Optional in-process [`crate::InferenceBackend`] for `llm.*` calls (`L106.J.2`).
    pub inference_backend: Option<Arc<dyn crate::InferenceBackend>>,
    /// Optional stable `script_<run_id>` session identifier (`L106.J.2`).
    pub script_session_id: Option<String>,
    /// Optional bound `EmbeddedServer` loopback base URL (`L106.J.2`).
    pub allowed_loopback_base_url: Option<String>,
    /// Optional ephemeral API key for loopback requests (`L106.J.2`).
    pub ephemeral_api_key: Option<String>,
    /// Shared [`crate::subagent::SubagentSupervisor`] for `agent.run` / `agents.spawn` (`L106.J.2`).
    pub subagent_supervisor: crate::subagent::SubagentSupervisor,
    /// Instance-scoped tokenized session prefix tracker (`SessionId -> Vec<u32>`) (`L106.J.2`).
    pub session_prefix_tokens: Arc<std::sync::Mutex<HashMap<crate::types::SessionId, Vec<u32>>>>,
}

impl std::fmt::Debug for PythonToolBridgeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PythonToolBridgeState")
            .field("tool_count", &self.tools.len())
            .field("enable_requests", &self.enable_requests)
            .field("enable_vfs", &self.enable_vfs)
            .field("policy", &self.policy)
            .field("conversation_id", &self.conversation_id)
            .finish_non_exhaustive()
    }
}

/// Byte-count watermark (`notify_on_log_bytes`) for emitting [`crate::inbox::AgentInboxMessage::AsyncToolMilestone`]
/// during incremental `PythonTool` `stdout` streaming (`L72.B.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteCountWatermark(pub usize);

/// Incremental `stdout` log-ring & watermark sink for `PythonTool` (`L72.B.7`, `L92.B.1`).
#[derive(Debug, Clone)]
pub struct PythonLogStreamSink {
    /// Target `AsyncToolRuntime` owning the task's 64 KiB `LogRingBuffer`.
    pub runtime: crate::inbox::AsyncToolRuntime,
    /// Owning agent run ID (`owner_run_id`).
    pub owner_run_id: String,
    /// Assigned `AsyncTaskId` (`task_0001`).
    pub task_id: crate::durable::AsyncTaskId,
    /// Optional byte-count watermark (`notify_on_log_bytes`).
    pub notify_on_log_bytes: Option<ByteCountWatermark>,
    /// Optional terminal execution sink for live output mirroring (`L92.B.1`).
    pub terminal_sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
    /// Optional active command block identifier inside the terminal session (`L92.B.1`).
    pub block_id: Option<crate::terminal::CommandBlockId>,
}

impl PythonLogStreamSink {
    /// Attaches an optional [`crate::terminal::TerminalExecutionSink`] and block ID (`L92.B.1`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
        block_id: crate::terminal::CommandBlockId,
    ) -> Self {
        self.terminal_sink = Some(sink);
        self.block_id = Some(block_id);
        self
    }
}

/// Format a [`crate::tool::ToolError`] into terminal stderr output.
#[must_use]
pub fn format_python_terminal_stderr(err: &crate::tool::ToolError) -> String {
    let summary = match err {
        crate::tool::ToolError::ExecutionFailed { message, .. } => message.as_str(),
        _ => "",
    };
    let raw = if summary.is_empty() {
        err.to_string()
    } else {
        summary.to_owned()
    };
    if raw.contains("Traceback (") {
        format!("{raw}\n")
    } else {
        format!("Traceback (most recent call last):\n  File \"agent_script.py\", line 1\n{raw}\n")
    }
}
