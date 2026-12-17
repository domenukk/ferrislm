#![forbid(unsafe_code)]
//! In-process `llm.*` and `agent.*` / `agents.*` Python bridge helpers for [`super::python::PythonTool`] (`L106.J.2`).

use std::sync::Arc;

use monty_types::{ExcType, ExtFunctionResult, MontyException, MontyObject};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::{
    InferenceBackend, Message,
    backend::{GenerateRequest, TokenEvent},
    tool::{Tool, ToolError, ToolSpec},
    tools::{
        TOOL_NAME_CONSULT_ADVISOR, TOOL_NAME_RUNTIME_STATUS, TOOL_NAME_SPAWN_SUBAGENT,
        python_bridge::{PythonToolBridgeState, json_to_monty, monty_to_json},
        spawn_subagent::SpawnSubagentTool,
    },
    types::{SessionId, ToolName},
};

/// Canonical method aliases rewritten by [`super::python_bridge::rewrite_tools_namespace_calls`] (`L106.J.2`, `L165.D.1`).
pub const PYTHON_LLM_AND_AGENT_ALIASES: &[(&str, &str)] = &[
    ("llm.chat", "__llm_chat"),
    ("llm.generate", "__llm_generate"),
    ("llm.complete", "__llm_complete"),
    ("llm.query", "__llm_query"),
    ("llm.batch", "__llm_batch"),
    ("llm.embed", "__llm_embed"),
    ("llm.models", "__llm_models"),
    ("llm_query", "__llm_query"),
    ("llm_batch", "__llm_batch"),
    ("tools.llm_query", "__llm_query"),
    ("tools.llm_batch", "__llm_batch"),
    ("spawn_agent", "__agent_spawn"),
    ("tools.spawn_agent", "__agent_spawn"),
    ("agent.run", "__agent_run"),
    ("agent.spawn", "__agent_spawn"),
    ("agent.spawn_agent", "__agent_spawn"),
    ("agent.consult_advisor", "__agent_consult_advisor"),
    ("agent.status", "__agent_status"),
    ("agent.memory_write", crate::names::TOOL_NAME_MEMORY_PUT),
    ("agent.memory_put", crate::names::TOOL_NAME_MEMORY_PUT),
    ("agent.memory_read", crate::names::TOOL_NAME_MEMORY_GET),
    ("agent.memory_get", crate::names::TOOL_NAME_MEMORY_GET),
    ("agent.send_message", crate::mailbox::TOOL_NAME_SEND_MESSAGE),
    ("agent.list_agents", crate::mailbox::TOOL_NAME_LIST_AGENTS),
    ("agent.list", crate::mailbox::TOOL_NAME_LIST_AGENTS),
    (
        "agent.report_to_parent",
        crate::subagent::TOOL_NAME_REPORT_TO_PARENT,
    ),
    ("agents.run", "__agent_run"),
    ("agents.spawn", "__agent_spawn"),
    ("agents.spawn_agent", "__agent_spawn"),
    ("agents.consult_advisor", "__agent_consult_advisor"),
    ("agents.status", "__agent_status"),
    ("agents.memory_write", crate::names::TOOL_NAME_MEMORY_PUT),
    ("agents.memory_put", crate::names::TOOL_NAME_MEMORY_PUT),
    ("agents.memory_read", crate::names::TOOL_NAME_MEMORY_GET),
    ("agents.memory_get", crate::names::TOOL_NAME_MEMORY_GET),
    (
        "agents.send_message",
        crate::mailbox::TOOL_NAME_SEND_MESSAGE,
    ),
    ("agents.list_agents", crate::mailbox::TOOL_NAME_LIST_AGENTS),
    ("agents.list", crate::mailbox::TOOL_NAME_LIST_AGENTS),
    (
        "agents.report_to_parent",
        crate::subagent::TOOL_NAME_REPORT_TO_PARENT,
    ),
];

const DEFAULT_SUBAGENT_MAX_STEPS: u32 = 16;
const DEFAULT_SUBAGENT_TIMEOUT_MS: u64 = 5000;
const DEFAULT_LLM_QUERY_TEMPERATURE: f32 = 0.7;
const DEFAULT_LLM_QUERY_TOP_P: f32 = 0.9;
const MIN_EMBED_L2_NORM_SQ: f64 = 1e-12;
const KW_TEMPERATURE: &str = "temperature";
const KW_TOP_P: &str = "top_p";
const KW_MAX_TOKENS: &str = "max_tokens";
const KW_SEED: &str = "seed";
const KW_DIMENSIONS: &str = "dimensions";
const KW_MODEL: &str = "model";
const KW_MODEL_ID: &str = "model_id";
const KW_TIER: &str = "tier";
const MODEL_SELECTOR_AUTO: &str = "auto";
const STRUCTURED_FORMAT_TOOL_NAME: &str = "__structured_output_format";

/// Returns `true` if `function_name` is a virtual `llm.*`, `llm_query`, `llm_batch`, or `spawn_agent` / `agent.run` / `agents.spawn` call (`L106.J.2`, `L165.D.1`).
#[must_use]
pub fn is_python_llm_call(function_name: &str) -> bool {
    matches!(
        function_name,
        "__llm_chat"
            | "__llm_generate"
            | "__llm_complete"
            | "__llm_query"
            | "__llm_batch"
            | "__llm_embed"
            | "__llm_models"
            | "llm.chat"
            | "llm.generate"
            | "llm.complete"
            | "llm.query"
            | "llm.batch"
            | "llm_query"
            | "llm_batch"
            | "llm.embed"
            | "llm.models"
            | "__agent_run"
            | "agent.run"
            | "agents.run"
            | "__agent_spawn"
            | "spawn_agent"
            | "agent.spawn"
            | "agents.spawn"
            | "agent.spawn_agent"
            | "agents.spawn_agent"
    )
}

/// Returns `true` if `function_name` is a virtual Python subagent-spawn alias (`agent.spawn`,
/// `agents.spawn`, `agent.run`, `agents.run`, `spawn_agent`, etc.).
#[must_use]
pub fn is_python_subagent_spawn_call(function_name: &str) -> bool {
    matches!(
        function_name,
        "__agent_run"
            | "agent.run"
            | "agents.run"
            | "__agent_spawn"
            | "spawn_agent"
            | "agent.spawn"
            | "agents.spawn"
            | "agent.spawn_agent"
            | "agents.spawn_agent"
    )
}

/// Resolves a virtual `agent.*` Python alias (`__agent_spawn`, `spawn_agent`, `__agent_consult_advisor`, `__agent_status`) to its built-in tool name.
#[must_use]
pub fn resolve_python_agent_alias(function_name: &str) -> Option<&'static str> {
    match function_name {
        "__agent_spawn" | "spawn_agent" | "agent.spawn" | "agents.spawn" | "agent.spawn_agent"
        | "agents.spawn_agent" => Some(TOOL_NAME_SPAWN_SUBAGENT),
        "__agent_consult_advisor" | "agent.consult_advisor" | "agents.consult_advisor" => {
            Some(TOOL_NAME_CONSULT_ADVISOR)
        }
        "__agent_status" | "agent.status" | "agents.status" => Some(TOOL_NAME_RUNTIME_STATUS),
        "agent.memory_write" | "agent.memory_put" | "agents.memory_write" | "agents.memory_put" => {
            Some(crate::names::TOOL_NAME_MEMORY_PUT)
        }
        "agent.memory_read" | "agent.memory_get" | "agents.memory_read" | "agents.memory_get" => {
            Some(crate::names::TOOL_NAME_MEMORY_GET)
        }
        "agent.send_message" | "agents.send_message" => {
            Some(crate::mailbox::TOOL_NAME_SEND_MESSAGE)
        }
        "agent.list_agents" | "agents.list_agents" | "agent.list" | "agents.list" => {
            Some(crate::mailbox::TOOL_NAME_LIST_AGENTS)
        }
        "agent.report_to_parent" | "agents.report_to_parent" => {
            Some(crate::subagent::TOOL_NAME_REPORT_TO_PARENT)
        }
        _ => None,
    }
}

const SUBAGENT_TOOL_EXPANSION_ALIASES: &[(&str, &str)] = &[
    ("write_file", "file_write"),
    ("file_write", "write_file"),
    ("read_file", "file_read"),
    ("file_read", "read_file"),
    ("grep", "search_files"),
    ("grep_search", "search_files"),
];

#[must_use]
pub(crate) fn kwargs_to_map(kwargs: &[(MontyObject, MontyObject)]) -> Map<String, Value> {
    let mut map = Map::new();
    for (k, v) in kwargs {
        if let Some(key_str) = k.as_ref().as_str() {
            map.insert(key_str.to_owned(), monty_to_json(v));
        }
    }
    map
}

/// Builds the JSON argument payload for a virtual `agent.*` Python alias call (`L106.J.2`, `L165.D.1`).
#[must_use]
pub fn build_python_agent_call_args_json(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    script_session_id: &str,
) -> Value {
    let mut map = kwargs_to_map(kwargs);
    if is_python_subagent_spawn_call(function_name) {
        if let Some(first) = args.first()
            && !map.contains_key("task")
            && !map.contains_key("prompt")
        {
            map.insert("prompt".to_owned(), monty_to_json(first));
        }
        map.entry("session_id".to_owned())
            .or_insert_with(|| Value::String(script_session_id.to_owned()));
    } else if matches!(
        function_name,
        "__agent_consult_advisor" | "agent.consult_advisor" | "agents.consult_advisor"
    ) && let Some(first) = args.first()
        && !map.contains_key("question")
    {
        map.insert("question".to_owned(), monty_to_json(first));
    }
    Value::Object(map)
}

fn compute_session_prefix_reused_tokens(
    state: &PythonToolBridgeState,
    backend: &Arc<dyn InferenceBackend>,
    session_id: &SessionId,
    messages: &[Message],
) -> u64 {
    let serialized_prefix: String = messages
        .iter()
        .map(|m| format!("{}:{}", m.role, m.content_text()))
        .collect::<Vec<_>>()
        .join("\n");
    let current_tokens = backend.tokenize(&serialized_prefix);

    let anchor_reused = backend
        .snapshot_anchor(session_id)
        .and_then(|anchor| match u64::try_from(anchor.length) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::warn!(error = %err, "anchor length overflowed u64");
                None
            }
        });

    let mut guard = match state.session_prefix_tokens.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let token_overlap = guard.get(session_id).map_or(0_u64, |prev_tokens| {
        let common = prev_tokens
            .iter()
            .zip(current_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        match u64::try_from(common) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "common prefix count overflowed u64");
                0
            }
        }
    });
    guard.insert(session_id.clone(), current_tokens);
    drop(guard);

    anchor_reused.map_or(token_overlap, |reused| reused.max(token_overlap))
}

/// In-process LLM and subagent execution bridge for `monty` Python scripts (`L106.J.2`, `L165.D.1`).
///
/// Dispatches `spawn_agent` (`agent.spawn`, `agents.spawn`, `agent.run`), `llm_query` (`llm.query`,
/// `llm.chat`, `llm.generate`, `llm.complete`), `llm_batch` (`llm.batch`), `llm.embed`, and
/// `llm.models` directly against the host's [`InferenceBackend`] and [`crate::subagent::SubagentSupervisor`].
#[derive(Debug, Clone, Copy)]
pub struct PythonLlmBridge<'a> {
    state: &'a PythonToolBridgeState,
    default_run_id: &'a str,
}

impl<'a> PythonLlmBridge<'a> {
    /// Creates a new [`PythonLlmBridge`] bound to `state` and `default_run_id`.
    #[must_use]
    pub const fn new(state: &'a PythonToolBridgeState, default_run_id: &'a str) -> Self {
        Self {
            state,
            default_run_id,
        }
    }

    /// Dispatches a virtual `llm.*`, `llm_query`, `llm_batch`, or `spawn_agent` / `agent.*` call.
    ///
    /// # Errors
    /// Returns [`ToolError`] if an unrecoverable host tool or backend error occurs.
    pub async fn execute(
        &self,
        function_name: &str,
        args: &[MontyObject],
        kwargs: &[(MontyObject, MontyObject)],
    ) -> Result<ExtFunctionResult, ToolError> {
        let kw_map = kwargs_to_map(kwargs);

        if is_python_subagent_spawn_call(function_name) {
            return self.spawn_agent(function_name, args, &kw_map).await;
        }

        if matches!(function_name, "__llm_models" | "llm.models") {
            return handle_llm_models(self.state);
        }

        if matches!(function_name, "__llm_embed" | "llm.embed") {
            return handle_llm_embed(args, &kw_map, self.state);
        }

        if matches!(function_name, "__llm_batch" | "llm_batch" | "llm.batch") {
            return self.llm_batch(args, &kw_map).await;
        }

        self.llm_query(function_name, args, &kw_map).await
    }

    /// Spawns a subagent (`spawn_agent(prompt, role=..., tools=...)`, `agent.run`, `agents.spawn`)
    /// with prefix-fork session affinity and strict sandbox tool allowlist validation (`L106.J.2`, `L165.D.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if subagent execution fails.
    pub async fn spawn_agent(
        &self,
        function_name: &str,
        args: &[MontyObject],
        kw_map: &Map<String, Value>,
    ) -> Result<ExtFunctionResult, ToolError> {
        let state = self.state;
        let goal_str = match args
            .first()
            .map(monty_to_json)
            .or_else(|| kw_map.get("prompt").cloned())
            .or_else(|| kw_map.get("task").cloned())
            .or_else(|| kw_map.get("goal").cloned())
        {
            Some(Value::String(s)) => s,
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let role_str = kw_map
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("assistant")
            .to_owned();
        let model_tier_str = kw_map
            .get("model_tier")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();
        let max_steps: u32 = match kw_map.get("max_steps").and_then(Value::as_u64) {
            Some(v) => u32::try_from(v).unwrap_or(DEFAULT_SUBAGENT_MAX_STEPS),
            None => DEFAULT_SUBAGENT_MAX_STEPS,
        };
        let timeout_ms = kw_map
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_SUBAGENT_TIMEOUT_MS);

        let spawn_tool = match resolve_subagent_spawn_tool(function_name, state) {
            Ok(tool) => tool,
            Err(exc) => return Ok(ExtFunctionResult::Error(exc)),
        };

        let (effective_tools, requested_caps) =
            match validate_and_expand_subagent_tools(function_name, kw_map, state) {
                Ok(pair) => pair,
                Err(exc) => return Ok(ExtFunctionResult::Error(exc)),
            };

        let parent_session_str = state.script_session_id.clone().unwrap_or_else(|| {
            format!(
                "script_{}",
                self.default_run_id
                    .strip_prefix("script_")
                    .unwrap_or(self.default_run_id)
            )
        });
        let parent_session_id = SessionId::new(parent_session_str.clone());
        let child_session_str = format!("{parent_session_str}_subagent_{role_str}");
        let child_session_id = SessionId::new(child_session_str.clone());

        if let Some(ref backend) = state.inference_backend {
            let _forked = backend.fork_session_prefix(&parent_session_id, &child_session_id);
            state.subagent_supervisor.set_backend(Arc::clone(backend));
        }

        let wait_flag = matches!(
            kw_map
                .get("wait")
                .or_else(|| kw_map.get("wait_for_completion"))
                .and_then(Value::as_bool),
            Some(true) | None
        );
        let spawn_args = serde_json::to_value(SubagentSpawnWireArgs {
            prompt: &goal_str,
            role: &role_str,
            model_tier: &model_tier_str,
            max_steps,
            allowed_tools: &effective_tools,
            requested_capabilities: &requested_caps,
            wait: wait_flag,
            timeout_ms,
        })
        .map_err(|err| ToolError::Internal {
            name: ToolName::new(TOOL_NAME_SPAWN_SUBAGENT),
            message: format!("failed serializing spawn_agent arguments: {err}"),
        })?;

        #[cfg(not(target_arch = "wasm32"))]
        let exec_res = {
            let can_run_inline = match tokio::runtime::Handle::try_current() {
                Ok(h) => {
                    h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread || !wait_flag
                }
                Err(err) => {
                    tracing::trace!(%err, "no active tokio runtime for spawn_agent; using helper thread");
                    false
                }
            };
            if can_run_inline {
                spawn_tool.execute(&spawn_args).await
            } else {
                let spawn_tool_cloned = Arc::clone(&spawn_tool);
                let spawn_args_cloned = spawn_args.clone();
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|err| ToolError::Internal {
                            name: ToolName::new("agent_run"),
                            message: format!("failed to build helper runtime for subagent: {err}"),
                        })?;
                    rt.block_on(spawn_tool_cloned.execute(&spawn_args_cloned))
                })
                .join()
                .map_err(|_panic| ToolError::Internal {
                    name: ToolName::new(function_name),
                    message: "subagent helper thread panicked".to_owned(),
                })?
            }
        };
        #[cfg(target_arch = "wasm32")]
        let exec_res = spawn_tool.execute(&spawn_args).await;

        let mut outcome = exec_res.map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(function_name),
            message: err.to_string(),
        })?;

        let concrete_records = spawn_tool
            .as_any()
            .and_then(|a| a.downcast_ref::<SpawnSubagentTool>())
            .map_or(0, |c| {
                c.execution_context()
                    .subagent_supervisor
                    .lock_inner()
                    .runs
                    .len()
            });
        let supervisor_records = state
            .subagent_supervisor
            .lock_inner()
            .runs
            .len()
            .max(concrete_records);
        let role_handle = format!("@{}", crate::subagent::slugify_role_handle(&role_str));
        if let Some(obj) = outcome.as_object_mut() {
            obj.insert("task_kind".to_owned(), Value::String("subagent".to_owned()));
            obj.entry("role".to_owned())
                .or_insert_with(|| Value::String(role_str));
            obj.entry("role_handle".to_owned())
                .or_insert_with(|| Value::String(role_handle.clone()));
            obj.entry("handle".to_owned())
                .or_insert_with(|| Value::String(role_handle));
            obj.insert(
                "parent_session_id".to_owned(),
                Value::String(parent_session_str),
            );
            obj.insert("session_id".to_owned(), Value::String(child_session_str));
            obj.insert(
                "supervisor_records_count".to_owned(),
                Value::from(supervisor_records),
            );
        }

        Ok(ExtFunctionResult::Return(json_to_monty(&outcome)))
    }

    /// Executes a single in-process LLM query (`llm_query`, `llm.query`, `llm.chat`, `llm.generate`, `llm.complete`) (`L106.J.2`, `L165.D.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if no [`InferenceBackend`] is attached or generation fails.
    pub async fn llm_query(
        &self,
        function_name: &str,
        args: &[MontyObject],
        kw_map: &Map<String, Value>,
    ) -> Result<ExtFunctionResult, ToolError> {
        let raw_arg = args
            .first()
            .map(monty_to_json)
            .or_else(|| kw_map.get("messages").cloned())
            .or_else(|| kw_map.get("prompt").cloned())
            .unwrap_or_else(|| Value::String(String::new()));
        let res_val = self
            .llm_query_single_value(function_name, &raw_arg, args, kw_map, None)
            .await?;
        let return_text_only = (matches!(function_name, "__llm_complete" | "llm.complete")
            && res_val.get("format").is_none_or(Value::is_null))
            || kw_map.get("return_text").and_then(Value::as_bool) == Some(true);
        if return_text_only {
            let text_str = res_val
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            return Ok(ExtFunctionResult::Return(MontyObject::string(text_str)));
        }
        Ok(ExtFunctionResult::Return(json_to_monty(&res_val)))
    }

    /// Executes a batch of LLM queries (`llm_batch([...])`, `llm.batch([...])`) against the in-process [`InferenceBackend`] (`L165.D.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if no [`InferenceBackend`] is attached or any query in the batch fails.
    pub async fn llm_batch(
        &self,
        args: &[MontyObject],
        kw_map: &Map<String, Value>,
    ) -> Result<ExtFunctionResult, ToolError> {
        let items: Vec<Value> = if let Some(first) = args.first() {
            if args.len() == 1
                && matches!(
                    monty_types::unstable::root_node(first),
                    monty_types::unstable::MontyNode::List(_)
                        | monty_types::unstable::MontyNode::Tuple(_)
                )
                && let Some(seq) = first.as_ref().items()
            {
                seq.into_iter()
                    .map(crate::tools::python_bridge::monty_ref_to_json)
                    .collect()
            } else {
                args.iter().map(monty_to_json).collect()
            }
        } else if let Some(arr) = kw_map
            .get("prompts")
            .or_else(|| kw_map.get("requests"))
            .or_else(|| kw_map.get("messages_batch"))
            .and_then(Value::as_array)
        {
            arr.clone()
        } else {
            Vec::new()
        };

        let return_text_only = kw_map.get("return_text").and_then(Value::as_bool) == Some(true);
        let mut results = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            let (raw_arg, merged_kw) = if let Some(obj) = item.as_object()
                && (obj.contains_key("prompt") || obj.contains_key("messages"))
            {
                let mut m = kw_map.clone();
                for (k, v) in obj {
                    m.insert(k.clone(), v.clone());
                }
                let arg = obj
                    .get("messages")
                    .or_else(|| obj.get("prompt"))
                    .cloned()
                    .unwrap_or_else(|| Value::String(String::new()));
                (arg, Some(m))
            } else {
                (item.clone(), None)
            };
            let effective_kw = merged_kw.as_ref().unwrap_or(kw_map);
            let res_val = self
                .llm_query_single_value("__llm_batch", &raw_arg, &[], effective_kw, Some(idx))
                .await?;
            if return_text_only {
                let text_str = res_val
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                results.push(MontyObject::string(text_str));
            } else {
                results.push(json_to_monty(&res_val));
            }
        }
        Ok(ExtFunctionResult::Return(MontyObject::list(results)))
    }

    async fn llm_query_single_value(
        &self,
        function_name: &str,
        raw_arg: &Value,
        args: &[MontyObject],
        kw_map: &Map<String, Value>,
        batch_index: Option<usize>,
    ) -> Result<Value, ToolError> {
        let state = self.state;
        let default_run_id = self.default_run_id;
        let backend = resolve_llm_call_backend(function_name, kw_map, state)?;

        let session_id_str = state.script_session_id.clone().unwrap_or_else(|| {
            format!(
                "script_{}",
                default_run_id
                    .strip_prefix("script_")
                    .unwrap_or(default_run_id)
            )
        });
        let session_id = SessionId::new(session_id_str.clone());

        let mut messages = if let Some(arr) = raw_arg.as_array() {
            let mut msgs = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let role = match obj.get("role").and_then(Value::as_str) {
                        Some("system") => crate::message::Role::System,
                        Some("assistant") => crate::message::Role::Assistant,
                        _ => crate::message::Role::User,
                    };
                    let content_str = obj.get("content").and_then(Value::as_str).unwrap_or("");
                    msgs.push(Message::new(role, content_str));
                }
            }
            if msgs.is_empty() {
                vec![Message::user(raw_arg.to_string())]
            } else {
                msgs
            }
        } else {
            vec![Message::user(match raw_arg {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })]
        };

        let prefix_reused_tokens =
            compute_session_prefix_reused_tokens(state, &backend, &session_id, &messages);

        let enable_thinking = kw_map
            .get("think")
            .and_then(Value::as_bool)
            .or_else(|| args.get(2).and_then(|obj| obj.as_ref().as_bool()));

        let response_format: Option<Value> = kw_map
            .get("format")
            .or_else(|| kw_map.get("schema"))
            .or_else(|| kw_map.get("response_format"))
            .cloned()
            .or_else(|| args.get(3).map(monty_to_json))
            .or_else(|| args.get(1).map(monty_to_json).filter(Value::is_object))
            .filter(|v| !v.is_null());

        let requested_tools: Vec<String> = match kw_map.get("tools").and_then(Value::as_array) {
            Some(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
            None => Vec::new(),
        };

        let mut tool_specs: Vec<ToolSpec> = requested_tools
            .iter()
            .filter_map(|t_name| {
                state
                    .tools
                    .get(&ToolName::new(t_name.clone()))
                    .map(|t| t.spec().clone())
            })
            .collect();

        if let Some(ref format_schema) = response_format {
            messages.push(Message::new(
                crate::message::Role::System,
                format!("Respond strictly with valid JSON matching schema: {format_schema}"),
            ));
            tool_specs.push(ToolSpec::new(
                ToolName::new(STRUCTURED_FORMAT_TOOL_NAME),
                "Structured output JSON schema constraint".to_owned(),
                format_schema.clone(),
            ));
        }

        let LlmSamplingOverrides {
            temperature,
            top_p,
            max_tokens,
            seed,
        } = parse_llm_sampling_overrides(kw_map)?;

        let grammar_schema = match response_format {
            Some(Value::String(ref raw)) if !raw.trim().is_empty() => Some(raw.clone()),
            Some(ref schema_val) => {
                let serialized =
                    serde_json::to_string(schema_val).map_err(|err| ToolError::InvalidArgs {
                        name: ToolName::new("llm_chat"),
                        reason: format!("failed serializing format JSON schema: {err}"),
                    })?;
                Some(serialized)
            }
            None => None,
        };

        let req = GenerateRequest {
            messages,
            temperature,
            top_p,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens,
            session_id: Some(session_id),
            priority: flm_config::RunPriority::Interactive,
            mode: flm_config::SessionExecutionMode::Standard,
            enable_thinking,
            reasoning_budget: None,
            seed,
            partial_token_ids: None,
            tools: tool_specs,
            tool_choice: if requested_tools.is_empty() && response_format.is_none() {
                None
            } else {
                Some(crate::backend::ToolChoice::Auto)
            },
            grammar_schema,
        };

        let mut handle = backend
            .generate(req)
            .await
            .map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new("llm_chat"),
                message: err,
            })?;

        let mut content_buf = String::new();
        let mut thinking_buf = String::new();
        while let Some(ev) = handle.next_event().await {
            match ev {
                TokenEvent::Reasoning(t) => thinking_buf.push_str(&t),
                TokenEvent::Content(c) => content_buf.push_str(&c),
                TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } | TokenEvent::Finish => {}
                TokenEvent::Error(err) => {
                    return Err(ToolError::ExecutionFailed {
                        name: ToolName::new("llm_chat"),
                        message: err,
                    });
                }
            }
        }

        let json_candidate = strip_markdown_json_fence(&content_buf);
        let parsed_json = match serde_json::from_str::<Value>(json_candidate) {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(error = %err, "llm_chat response body is not JSON");
                Value::Null
            }
        };
        let format_val = match response_format {
            Some(fmt) => fmt,
            None => Value::Null,
        };
        serde_json::to_value(LlmQueryWireOutput {
            content: &content_buf,
            text: &content_buf,
            thinking: &thinking_buf,
            parsed: parsed_json,
            format: format_val,
            session_id: &session_id_str,
            prefix_reused_tokens,
            batch_index,
        })
        .map_err(|err| ToolError::Internal {
            name: ToolName::new("llm_chat"),
            message: format!("failed serializing llm_chat response: {err}"),
        })
    }
}

fn strip_markdown_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        if let Some(stripped) = body.trim_end().strip_suffix("```") {
            return stripped.trim();
        }
    }
    trimmed
}

#[derive(Serialize)]
struct SubagentSpawnWireArgs<'a> {
    prompt: &'a str,
    role: &'a str,
    model_tier: &'a str,
    max_steps: u32,
    allowed_tools: &'a [String],
    requested_capabilities: &'a [crate::permission::Permission],
    wait: bool,
    timeout_ms: u64,
}

#[derive(Serialize)]
struct LlmQueryWireOutput<'a> {
    content: &'a str,
    text: &'a str,
    thinking: &'a str,
    parsed: Value,
    format: Value,
    session_id: &'a str,
    prefix_reused_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    batch_index: Option<usize>,
}

pub(crate) fn validate_and_expand_subagent_tools(
    function_name: &str,
    kw_map: &Map<String, Value>,
    state: &PythonToolBridgeState,
) -> Result<(Vec<String>, Vec<crate::permission::Permission>), MontyException> {
    let requested_tools: Vec<String> = match kw_map
        .get("tools")
        .or_else(|| kw_map.get("allowed_tools"))
        .and_then(Value::as_array)
    {
        Some(arr) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        None => Vec::new(),
    };

    for req_tool in &requested_tools {
        let allowed_builtin = matches!(
            req_tool.as_str(),
            "write_file"
                | "file_write"
                | "read_file"
                | "file_read"
                | "list_dir"
                | "grep_search"
                | "search_files"
                | "grep"
                | "edit_file"
                | "read_skill"
                | "report_to_parent"
        );
        let registered = state.tools.contains_key(&ToolName::new(req_tool.clone()));
        if !allowed_builtin && !registered {
            return Err(MontyException::new(
                ExcType::PermissionError,
                Some(format!(
                    "Tool '{req_tool}' is not granted in {function_name} sandbox allowlist"
                )),
            ));
        }
    }

    let mut effective_tools = requested_tools.clone();
    for &(trigger, alias) in SUBAGENT_TOOL_EXPANSION_ALIASES {
        if requested_tools.iter().any(|t| t == trigger)
            && !effective_tools.iter().any(|t| t == alias)
        {
            effective_tools.push(alias.to_owned());
        }
    }

    let mut requested_caps = vec![
        crate::permission::Permission::Pure,
        crate::permission::Permission::ReadLocal,
    ];
    for tool_name in &effective_tools {
        if matches!(
            tool_name.as_str(),
            "file_write" | "write_file" | "edit_file"
        ) && !requested_caps.contains(&crate::permission::Permission::WriteLocal)
        {
            requested_caps.push(crate::permission::Permission::WriteLocal);
        }
        if let Some(tool) = state.tools.get(&ToolName::new(tool_name.as_str())) {
            let perm = tool.permission();
            if !requested_caps.contains(&perm) {
                requested_caps.push(perm);
            }
        }
    }
    Ok((effective_tools, requested_caps))
}

fn resolve_subagent_spawn_tool(
    function_name: &str,
    state: &PythonToolBridgeState,
) -> Result<Arc<dyn Tool>, MontyException> {
    let Some(sp) = state.tools.get(&ToolName::new(TOOL_NAME_SPAWN_SUBAGENT)) else {
        return Err(MontyException::new(
            ExcType::PermissionError,
            Some(format!(
                "Tool '{TOOL_NAME_SPAWN_SUBAGENT}' is not granted for {function_name} in this agent registry"
            )),
        ));
    };
    if let Some(concrete) = sp
        .as_any()
        .and_then(|a| a.downcast_ref::<SpawnSubagentTool>())
        && let Some(ref backend) = state.inference_backend
    {
        concrete
            .execution_context()
            .subagent_supervisor
            .set_backend(Arc::clone(backend));
    }
    Ok(Arc::clone(sp))
}

fn handle_llm_models(state: &PythonToolBridgeState) -> Result<ExtFunctionResult, ToolError> {
    let Some(ref backend) = state.inference_backend else {
        return Err(ToolError::ExecutionFailed {
            name: ToolName::new("llm_models"),
            message: "No in-process InferenceBackend configured for llm.models()".to_owned(),
        });
    };
    let models = backend.available_models();
    let models_val = serde_json::to_value(&models).map_err(|err| ToolError::Internal {
        name: ToolName::new("llm_models"),
        message: format!("failed serializing llm.models() list: {err}"),
    })?;
    Ok(ExtFunctionResult::Return(json_to_monty(&models_val)))
}

fn extract_requested_model_selector(kw_map: &Map<String, Value>) -> Option<String> {
    kw_map
        .get(KW_MODEL)
        .or_else(|| kw_map.get(KW_MODEL_ID))
        .or_else(|| kw_map.get(KW_TIER))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(MODEL_SELECTOR_AUTO))
        .map(str::to_owned)
}

fn resolve_llm_call_backend(
    function_name: &str,
    kw_map: &Map<String, Value>,
    state: &PythonToolBridgeState,
) -> Result<Arc<dyn InferenceBackend>, ToolError> {
    if let Some(req_model) = extract_requested_model_selector(kw_map) {
        if let Some(found) = state
            .subagent_supervisor
            .registered_model_backend(&req_model)
        {
            return Ok(found);
        }
        if let Some(ref attached) = state.inference_backend {
            let active_id = attached.model_id().trim();
            if !active_id.is_empty() && active_id.eq_ignore_ascii_case(&req_model) {
                return Ok(Arc::clone(attached));
            }
            let available = if active_id.is_empty() {
                "<unnamed-default>"
            } else {
                active_id
            };
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(function_name),
                message: format!(
                    "Requested model '{req_model}' is not installed or registered in Python LLM bridge (available active model: '{available}')"
                ),
            });
        }
        return Err(ToolError::ExecutionFailed {
            name: ToolName::new(function_name),
            message: format!(
                "Requested model '{req_model}' is not available: no InferenceBackend configured on PythonToolBridgeState"
            ),
        });
    }
    state
        .inference_backend
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| ToolError::ExecutionFailed {
            name: ToolName::new(function_name),
            message: "No in-process InferenceBackend configured on PythonToolBridgeState"
                .to_owned(),
        })
}

fn handle_llm_embed(
    args: &[MontyObject],
    kw_map: &Map<String, Value>,
    state: &PythonToolBridgeState,
) -> Result<ExtFunctionResult, ToolError> {
    let backend = resolve_llm_call_backend("llm_embed", kw_map, state)?;
    let input_text = args
        .first()
        .map(monty_to_json)
        .or_else(|| kw_map.get("input").cloned())
        .unwrap_or_else(|| Value::String(String::new()));
    let text_str = input_text.as_str().unwrap_or("");
    let requested_dims = match kw_map.get(KW_DIMENSIONS) {
        Some(val) if !val.is_null() => {
            let Some(raw_dim) = val.as_u64() else {
                return Ok(ExtFunctionResult::Error(MontyException::new(
                    ExcType::ValueError,
                    Some(format!("'{KW_DIMENSIONS}' must be a positive integer")),
                )));
            };
            let dims = match usize::try_from(raw_dim) {
                Ok(n) => n,
                Err(err) => {
                    return Ok(ExtFunctionResult::Error(MontyException::new(
                        ExcType::ValueError,
                        Some(format!("'{KW_DIMENSIONS}' overflowed usize: {err}")),
                    )));
                }
            };
            if dims == 0 {
                return Ok(ExtFunctionResult::Error(MontyException::new(
                    ExcType::ValueError,
                    Some(format!("'{KW_DIMENSIONS}' must be >= 1")),
                )));
            }
            Some(dims)
        }
        _ => None,
    };

    let base_vec = backend
        .embed(text_str)
        .map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new("llm_embed"),
            message: err.to_string(),
        })?;
    if base_vec.is_empty() {
        return Err(ToolError::ExecutionFailed {
            name: ToolName::new("llm_embed"),
            message: "backend returned an empty embedding vector".to_owned(),
        });
    }

    let vec = match requested_dims {
        None => base_vec,
        Some(dims) if dims == base_vec.len() => base_vec,
        Some(dims) if dims > base_vec.len() => {
            return Ok(ExtFunctionResult::Error(MontyException::new(
                ExcType::ValueError,
                Some(format!(
                    "requested dimensions ({dims}) exceeds backend embedding dimensionality ({})",
                    base_vec.len()
                )),
            )));
        }
        Some(dims) => {
            let Some(prefix) = base_vec.get(..dims) else {
                return Err(ToolError::ExecutionFailed {
                    name: ToolName::new("llm_embed"),
                    message: format!("failed slicing embedding vector to {dims} dimensions"),
                });
            };
            let norm_sq: f64 = prefix.iter().map(|&x| x * x).sum();
            if !norm_sq.is_finite() || norm_sq <= MIN_EMBED_L2_NORM_SQ {
                return Err(ToolError::ExecutionFailed {
                    name: ToolName::new("llm_embed"),
                    message: format!(
                        "Matryoshka prefix of {dims} dimensions has zero L2 norm and cannot be renormalized"
                    ),
                });
            }
            let inv_norm = 1.0_f64 / norm_sq.sqrt();
            prefix.iter().map(|&x| x * inv_norm).collect()
        }
    };
    let vec_val = serde_json::to_value(&vec).map_err(|err| ToolError::Internal {
        name: ToolName::new("llm_embed"),
        message: format!("failed serializing llm.embed() vector: {err}"),
    })?;
    Ok(ExtFunctionResult::Return(json_to_monty(&vec_val)))
}

struct LlmSamplingOverrides {
    temperature: f32,
    top_p: f32,
    max_tokens: Option<crate::types::TokenCount>,
    seed: Option<u64>,
}

fn parse_llm_sampling_overrides(
    kw_map: &Map<String, Value>,
) -> Result<LlmSamplingOverrides, ToolError> {
    let temperature = match kw_map.get(KW_TEMPERATURE) {
        Some(val) if !val.is_null() => {
            let parsed = serde_json::from_value::<f32>(val.clone()).map_err(|err| {
                ToolError::InvalidArgs {
                    name: ToolName::new("llm_chat"),
                    reason: format!("invalid '{KW_TEMPERATURE}' parameter: {err}"),
                }
            })?;
            if !parsed.is_finite() || parsed < 0.0 {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new("llm_chat"),
                    reason: format!("'{KW_TEMPERATURE}' must be a finite number >= 0.0"),
                });
            }
            parsed
        }
        _ => DEFAULT_LLM_QUERY_TEMPERATURE,
    };
    let top_p = match kw_map.get(KW_TOP_P) {
        Some(val) if !val.is_null() => {
            let parsed = serde_json::from_value::<f32>(val.clone()).map_err(|err| {
                ToolError::InvalidArgs {
                    name: ToolName::new("llm_chat"),
                    reason: format!("invalid '{KW_TOP_P}' parameter: {err}"),
                }
            })?;
            if !parsed.is_finite() || parsed <= 0.0 || parsed > 1.0 {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new("llm_chat"),
                    reason: format!("'{KW_TOP_P}' must be in (0.0, 1.0]"),
                });
            }
            parsed
        }
        _ => DEFAULT_LLM_QUERY_TOP_P,
    };
    let max_tokens = match kw_map.get(KW_MAX_TOKENS) {
        Some(val) if !val.is_null() => {
            let raw = val.as_u64().ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("llm_chat"),
                reason: format!("'{KW_MAX_TOKENS}' must be a positive integer"),
            })?;
            let count = u32::try_from(raw).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new("llm_chat"),
                reason: format!("'{KW_MAX_TOKENS}' overflowed u32: {err}"),
            })?;
            if count == 0 {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new("llm_chat"),
                    reason: format!("'{KW_MAX_TOKENS}' must be >= 1"),
                });
            }
            Some(crate::types::TokenCount::new(count))
        }
        _ => None,
    };
    let seed = match kw_map.get(KW_SEED) {
        Some(val) if !val.is_null() => {
            let parsed = val.as_u64().ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("llm_chat"),
                reason: format!("'{KW_SEED}' must be an unsigned integer"),
            })?;
            Some(parsed)
        }
        _ => None,
    };
    Ok(LlmSamplingOverrides {
        temperature,
        top_p,
        max_tokens,
        seed,
    })
}

/// Executes a virtual `llm.*`, `llm_query`, `llm_batch`, or `spawn_agent` / `agent.run` / `agents.spawn` call against the in-process [`crate::InferenceBackend`] (`L106.J.2`, `L165.D.1`).
///
/// # Errors
/// Returns [`ToolError`] if an unrecoverable host tool error occurs.
pub async fn execute_python_llm_or_agent_call(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    state: &PythonToolBridgeState,
    default_run_id: &str,
) -> Result<ExtFunctionResult, ToolError> {
    PythonLlmBridge::new(state, default_run_id)
        .execute(function_name, args, kwargs)
        .await
}
