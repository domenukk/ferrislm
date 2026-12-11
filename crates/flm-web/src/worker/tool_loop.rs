//! Browser agentic tool-call execution and loop-detection step helpers for [`super::WorkerHost`].

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    ContentPart, Message, MessageId, MessageMeta, Role, ToolCallDelta, ToolCallId, ToolSpec,
    agent_loop::{LoopDetector, LoopVerdict},
};
use sha2::{Digest, Sha256};

use super::{
    FINISH_REASON_ABORT, FINISH_REASON_STOP, FINISH_REASON_TOOL_CALLS, MAX_WORKER_TOOL_LOOP_STEPS,
};
use crate::protocol::WorkerToolCallItem;

const RPC_STATUS_ERROR: &str = "error";
const EMPTY_TOOL_NAME: &str = "";
const EMPTY_JSON_OBJECT: &str = "{}";
const MAX_PINNED_TOOL_SESSIONS: usize = 16;
const TOOLS_CONFIG_DIGEST_PREFIX: &[u8] = b"tools_cfg_v1:";
const TOOLS_CONFIG_ENABLED_SUFFIX: &[u8] = b"=1\0";
const TOOLS_CONFIG_DISABLED_SUFFIX: &[u8] = b"=0\0";
const ZONE0_PRESET_SYSTEM_MSG_ID: &str = "sys_active_preset";
const PRESET_SLUG_UNDERSCORE: char = '_';
const PRESET_SLUG_HYPHEN: char = '-';
const PRESET_SLUG_UNDERSCORE_STR: &str = "_";
const PRESET_SLUG_HYPHEN_STR: &str = "-";
const LOOP_NUDGE_OBSERVATION_WARNING: &str = "<loop_warning>Repeated identical tool call detected without workspace progress. Do not repeat the same tool call with identical arguments; adjust your approach or provide a final response.</loop_warning>";

const CLIENT_ASYNC_NETWORK_TOOLS: &[&str] = &["web_search", "wikipedia"];

const MUTATING_BROWSER_TOOLS: &[&str] = &[
    "write_file",
    "file_write",
    "workspace_write_file",
    "edit_file",
    "multiedit",
    "apply_patch",
    "fs_copy",
    "fs_delete",
    "fs_move",
    "vcs_restore",
    "mkdir",
    "create_dir",
    "delete_file",
    "remove_file",
    "move_file",
    "copy_file",
    "run_script",
    "terminal_exec",
    "shell",
    "bash",
    "flm_box",
    "python",
    "monty_repl",
    "batch",
    "todowrite",
    "memory_put",
    "bookmark_add",
    "bookmark_remove",
    "schedule",
    "manage_tasks",
    "spawn_subagent",
    "send_message",
    "config_set",
    "plan_enter",
    "plan_exit",
];

#[derive(serde::Deserialize)]
struct ToolRpcEnvelopeCheck {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    result: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<String>,
}

struct ParsedToolRpcOutcome {
    output: String,
    is_error: bool,
}

#[derive(Debug, Clone)]
struct PinnedSessionToolsEntry {
    tools_config_digest: [u8; 32],
    tools: Vec<ToolSpec>,
}

/// Bounded LRU cache pinning canonical alphabetically sorted browser [`ToolSpec`]s per session
/// so multi-turn Zone-0 tool definitions and `BROWSER_TOOL_SECURITY_CONTRACT` stay byte-identical.
#[derive(Debug, Default)]
pub(crate) struct SessionPinnedToolsCache {
    entries: HashMap<String, PinnedSessionToolsEntry>,
    order: VecDeque<String>,
}

fn compute_tools_config_digest(enabled_entries: Option<&BTreeMap<String, bool>>) -> [u8; 32] {
    let Some(entries) = enabled_entries else {
        return [0u8; 32];
    };
    let mut hasher = Sha256::new();
    hasher.update(TOOLS_CONFIG_DIGEST_PREFIX);
    for (name, enabled) in entries {
        hasher.update(name.as_bytes());
        hasher.update(if *enabled {
            TOOLS_CONFIG_ENABLED_SUFFIX
        } else {
            TOOLS_CONFIG_DISABLED_SUFFIX
        });
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

impl SessionPinnedToolsCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    pub(crate) fn resolve_or_pin(
        &mut self,
        session_key: &str,
        messages: &[Message],
        enabled_entries: Option<&BTreeMap<String, bool>>,
    ) -> Vec<ToolSpec> {
        let digest = compute_tools_config_digest(enabled_entries);
        if let Some(existing) = self.entries.get(session_key)
            && existing.tools_config_digest == digest
            && !existing.tools.is_empty()
        {
            let tools = existing.tools.clone();
            self.touch_order(session_key);
            return tools;
        }

        let mut selected = crate::browser_tools::browser_agent_tool_specs_for_messages(messages);
        if let Some(enabled) = enabled_entries {
            selected.retain(|spec| {
                crate::browser_tools::is_browser_tool_enabled(spec.name.as_str(), enabled)
            });
        }
        selected.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));

        if !selected.is_empty() {
            self.insert_bounded(
                session_key.to_owned(),
                PinnedSessionToolsEntry {
                    tools_config_digest: digest,
                    tools: selected.clone(),
                },
            );
        } else if self
            .entries
            .get(session_key)
            .is_some_and(|entry| entry.tools_config_digest != digest)
        {
            let removed = self.entries.remove(session_key);
            debug_assert!(removed.is_some());
            self.order.retain(|k| k != session_key);
        }
        selected
    }

    fn touch_order(&mut self, session_key: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == session_key)
            && let Some(key) = self.order.remove(pos)
        {
            self.order.push_back(key);
        }
    }

    fn insert_bounded(&mut self, session_key: String, entry: PinnedSessionToolsEntry) {
        if let Some(slot) = self.entries.get_mut(&session_key) {
            *slot = entry;
            self.touch_order(&session_key);
            return;
        }
        while self.entries.len() >= MAX_PINNED_TOOL_SESSIONS {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            let removed = self.entries.remove(&evicted);
            debug_assert!(removed.is_some());
        }
        self.order.push_back(session_key.clone());
        let prev = self.entries.insert(session_key, entry);
        debug_assert!(prev.is_none());
    }
}

pub(super) fn prepend_active_preset_system_prompt(
    cfg: &flm_config::FlmConfig,
    messages: &mut Vec<Message>,
) {
    if messages.first().is_some_and(|m| m.role == Role::System) {
        return;
    }
    let Some(sys_prompt) = resolve_active_preset_system_prompt(cfg) else {
        return;
    };
    messages.insert(
        0,
        Message {
            id: MessageId::new(ZONE0_PRESET_SYSTEM_MSG_ID),
            role: Role::System,
            content: vec![ContentPart::Text(sys_prompt)],
            meta: MessageMeta::default(),
        },
    );
}

fn resolve_active_preset_system_prompt(cfg: &flm_config::FlmConfig) -> Option<String> {
    let active_slug = match flm_config::ext_registry::ASSISTANT_ACTIVE_PRESET.get(&cfg.ext) {
        Ok(Some(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            trimmed.to_owned()
        }
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed reading [ext].assistant.active_preset; skipping Zone-0 system prompt"
            );
            return None;
        }
    };
    let profile = cfg
        .agents
        .get(&active_slug)
        .or_else(|| {
            if active_slug.contains(PRESET_SLUG_UNDERSCORE) {
                cfg.agents
                    .get(&active_slug.replace(PRESET_SLUG_UNDERSCORE, PRESET_SLUG_HYPHEN_STR))
            } else if active_slug.contains(PRESET_SLUG_HYPHEN) {
                cfg.agents
                    .get(&active_slug.replace(PRESET_SLUG_HYPHEN, PRESET_SLUG_UNDERSCORE_STR))
            } else {
                None
            }
        })
        .or_else(|| {
            let lower = active_slug.to_ascii_lowercase();
            let lower_hyphen = lower.replace(PRESET_SLUG_UNDERSCORE, PRESET_SLUG_HYPHEN_STR);
            let lower_under = lower.replace(PRESET_SLUG_HYPHEN, PRESET_SLUG_UNDERSCORE_STR);
            cfg.agents.profiles.iter().find_map(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                (kl == lower || kl == lower_hyphen || kl == lower_under).then_some(v)
            })
        })?;
    let prompt = profile.system_prompt.as_deref()?.trim();
    (!prompt.is_empty()).then(|| prompt.to_owned())
}

fn is_client_async_network_tool(name: &str) -> bool {
    let normalized = name.trim().to_ascii_lowercase();
    CLIENT_ASYNC_NETWORK_TOOLS.contains(&normalized.as_str())
}

pub(super) fn should_delegate_tool_calls_to_client(
    client_handles_tool_calls: bool,
    completed_calls: &[ToolCallDelta],
    is_wasm_runtime: bool,
) -> bool {
    if client_handles_tool_calls {
        return true;
    }
    is_wasm_runtime
        && completed_calls.iter().any(|call| {
            call.name
                .as_deref()
                .is_some_and(is_client_async_network_tool)
        })
}

pub(super) fn to_worker_tool_call_items(
    request_id: u64,
    completed_calls: &[ToolCallDelta],
) -> Vec<WorkerToolCallItem> {
    completed_calls
        .iter()
        .enumerate()
        .filter_map(|(idx, call)| {
            let name = call.name.as_deref()?.trim();
            if name.is_empty() {
                return None;
            }
            let id_trimmed = call.id.as_str().trim();
            let id = if id_trimmed.is_empty() {
                format!("call_{request_id}_{idx}")
            } else {
                id_trimmed.to_owned()
            };
            let trimmed_args = call.arguments_buffer.trim();
            let arguments_json = if trimmed_args.is_empty() {
                EMPTY_JSON_OBJECT.to_owned()
            } else {
                trimmed_args.to_owned()
            };
            Some(WorkerToolCallItem {
                id,
                name: name.to_owned(),
                arguments_json,
            })
        })
        .collect()
}

struct ParsedLoopDetectorCall {
    name: String,
    args: serde_json::Value,
}

struct ExecutedToolResult {
    id: ToolCallId,
    output: String,
    is_error: bool,
}

/// Identifies the request and iteration index of a single worker tool-loop step.
#[derive(Debug, Clone, Copy)]
pub(super) struct ToolLoopStepContext {
    pub(super) request_id: u64,
    pub(super) step: usize,
}

pub(super) fn is_mutating_browser_tool(name: &str) -> bool {
    let normalized = name.trim().to_ascii_lowercase();
    MUTATING_BROWSER_TOOLS.contains(&normalized.as_str())
}

fn parse_loop_detector_args(call: &ToolCallDelta) -> ParsedLoopDetectorCall {
    let name = call
        .name
        .as_deref()
        .unwrap_or(EMPTY_TOOL_NAME)
        .trim()
        .to_owned();
    let trimmed_args = call.arguments_buffer.trim();
    let args = if trimmed_args.is_empty() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        match serde_json::from_str::<serde_json::Value>(trimmed_args) {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!(error = %err, "hashing raw malformed args for LoopDetector");
                serde_json::Value::String(call.arguments_buffer.clone())
            }
        }
    };
    ParsedLoopDetectorCall { name, args }
}

fn unwrap_and_compact_tool_rpc_result(rpc_json: &str) -> ParsedToolRpcOutcome {
    let env = match serde_json::from_str::<ToolRpcEnvelopeCheck>(rpc_json) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!(error = %err, "treating malformed tool RPC JSON as error");
            return ParsedToolRpcOutcome {
                output: rpc_json.to_owned(),
                is_error: true,
            };
        }
    };
    let is_error = env.status.as_deref() == Some(RPC_STATUS_ERROR);
    let raw_result = match env.result {
        Some(serde_json::Value::String(text)) => text,
        Some(val) => match serde_json::to_string(&val) {
            Ok(serialized) => serialized,
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing unwrapped tool RPC result");
                rpc_json.to_owned()
            }
        },
        None => match env.error {
            Some(err_msg) => err_msg,
            None => rpc_json.to_owned(),
        },
    };
    let output = match flm_agent::tools::model_view::model_facing_tool_output(&raw_result) {
        Cow::Owned(compact) => compact,
        Cow::Borrowed(_) => raw_result,
    };
    ParsedToolRpcOutcome { output, is_error }
}

#[must_use]
pub(super) fn execute_parsed_browser_tool_calls_with_abort(
    request_id: u64,
    tool_calls: &[ToolCallDelta],
    abort_flag: Option<&AtomicBool>,
) -> Vec<String> {
    #[derive(serde::Serialize)]
    struct BrowserToolRpcEnvelope<'a> {
        r#type: &'static str,
        request_id: u64,
        tool_name: &'a str,
        params: serde_json::Value,
    }

    #[derive(serde::Serialize)]
    struct BrowserToolInvalidArgsWire<'a> {
        r#type: &'static str,
        request_id: u64,
        tool_name: &'a str,
        tool: &'a str,
        status: &'static str,
        error: String,
    }

    let push_invalid_wire = |results: &mut Vec<String>, tool_name: &str, error: String| {
        let err_wire = BrowserToolInvalidArgsWire {
            r#type: crate::terminal::WEB_RPC_TOOL_CALL_RESULT,
            request_id,
            tool_name,
            tool: tool_name,
            status: RPC_STATUS_ERROR,
            error,
        };
        match serde_json::to_string(&err_wire) {
            Ok(s) => results.push(s),
            Err(ser_err) => tracing::warn!(
                request_id,
                tool = %tool_name,
                error = %ser_err,
                "failed to serialize BrowserToolInvalidArgsWire"
            ),
        }
    };

    let mut results = Vec::new();
    for call in tool_calls {
        if abort_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            break;
        }
        if !call.is_complete {
            continue;
        }
        let Some(ref raw_name) = call.name else {
            continue;
        };
        let tool_name = raw_name.trim();
        if tool_name.is_empty() {
            push_invalid_wire(
                &mut results,
                raw_name,
                "tool call rejected: tool_name cannot be empty or whitespace".to_owned(),
            );
            continue;
        }
        let trimmed_args = call.arguments_buffer.trim();
        let params = if trimmed_args.is_empty() {
            serde_json::Value::Object(serde_json::Map::new())
        } else {
            match serde_json::from_str::<serde_json::Value>(trimmed_args) {
                Ok(v) if v.is_object() => v,
                Ok(_) => {
                    push_invalid_wire(
                        &mut results,
                        tool_name,
                        format!("invalid arguments for tool '{tool_name}': expected JSON object"),
                    );
                    continue;
                }
                Err(err) => {
                    push_invalid_wire(
                        &mut results,
                        tool_name,
                        format!("invalid JSON arguments for tool '{tool_name}': {err}"),
                    );
                    continue;
                }
            }
        };
        let envelope = BrowserToolRpcEnvelope {
            r#type: crate::terminal::WEB_RPC_TOOL_CALL,
            request_id,
            tool_name,
            params,
        };
        match serde_json::to_string(&envelope) {
            Ok(req_json) => results.push(crate::terminal::dispatch_web_terminal_rpc(&req_json)),
            Err(err) => tracing::warn!(
                request_id,
                tool = %tool_name,
                error = %err,
                "failed to serialize BrowserToolRpcEnvelope"
            ),
        }
    }
    results
}

pub(super) fn process_step_tool_calls(
    ctx: ToolLoopStepContext,
    step_text: String,
    completed_calls: &[ToolCallDelta],
    abort_flag: &AtomicBool,
    loop_detector: &mut LoopDetector,
    messages: &mut Vec<Message>,
) -> Option<&'static str> {
    let request_id = ctx.request_id;
    let step = ctx.step;
    let mut has_nudge = false;
    let mut asst_parts = Vec::with_capacity(completed_calls.len() + 1);
    if !step_text.is_empty() {
        asst_parts.push(ContentPart::Text(step_text));
    }
    let mut tool_results = Vec::with_capacity(completed_calls.len());
    for call in completed_calls {
        if abort_flag.load(Ordering::Acquire) {
            return Some(FINISH_REASON_ABORT);
        }
        let parsed = parse_loop_detector_args(call);
        let outcome = match loop_detector.check(&parsed.name, &parsed.args) {
            LoopVerdict::Abort(reason) => {
                tracing::debug!(?reason, "browser tool loop aborted by LoopDetector");
                return Some(FINISH_REASON_STOP);
            }
            LoopVerdict::Nudge { details } => {
                has_nudge = true;
                ExecutedToolResult {
                    id: call.id.clone(),
                    output: format!("{LOOP_NUDGE_OBSERVATION_WARNING} ({details})"),
                    is_error: true,
                }
            }
            LoopVerdict::Fresh => {
                let single_res = execute_parsed_browser_tool_calls_with_abort(
                    request_id,
                    std::slice::from_ref(call),
                    Some(abort_flag),
                );
                if abort_flag.load(Ordering::Acquire) {
                    return Some(FINISH_REASON_ABORT);
                }
                let Some(rpc_json) = single_res.into_iter().next() else {
                    continue;
                };
                let parsed_rpc = unwrap_and_compact_tool_rpc_result(&rpc_json);
                if !parsed_rpc.is_error && is_mutating_browser_tool(&parsed.name) {
                    loop_detector.note_workspace_mutation();
                }
                ExecutedToolResult {
                    id: call.id.clone(),
                    output: parsed_rpc.output,
                    is_error: parsed_rpc.is_error,
                }
            }
        };
        asst_parts.push(ContentPart::ToolCall {
            id: call.id.clone(),
            name: parsed.name,
            arguments: call.arguments_buffer.clone(),
        });
        tool_results.push(outcome);
    }
    if abort_flag.load(Ordering::Acquire) {
        return Some(FINISH_REASON_ABORT);
    }
    if step + 1 >= MAX_WORKER_TOOL_LOOP_STEPS {
        return Some(FINISH_REASON_TOOL_CALLS);
    }
    messages.push(Message {
        id: MessageId::new(format!("asst_tool_{request_id}_{step}")),
        role: Role::Assistant,
        content: asst_parts,
        meta: MessageMeta::default(),
    });
    for (idx, res) in tool_results.into_iter().enumerate() {
        messages.push(Message {
            id: MessageId::new(format!("tool_res_{request_id}_{step}_{idx}")),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: res.id,
                output: res.output,
                is_error: res.is_error,
            }],
            meta: MessageMeta::default(),
        });
    }
    if has_nudge {
        messages.push(Message {
            id: MessageId::new(format!("loop_nudge_{request_id}_{step}")),
            role: Role::User,
            content: vec![ContentPart::Text(LOOP_NUDGE_OBSERVATION_WARNING.to_owned())],
            meta: MessageMeta::default(),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_delta(id: &str, name: &str, args: &str) -> ToolCallDelta {
        ToolCallDelta {
            id: ToolCallId::new(id),
            index: 0,
            name: Some(name.to_owned()),
            arguments_delta: String::new(),
            arguments_buffer: args.to_owned(),
            is_complete: true,
            parsed_arguments: None,
        }
    }

    #[test]
    fn test_client_delegation_rules_and_item_conversion() {
        let local_call = [sample_delta("call_1", "read_file", r#"{"path":"a.txt"}"#)];
        let net_call = [sample_delta("call_2", "web_search", r#"{"query":"rust"}"#)];
        let wiki_call = [sample_delta("call_3", "wikipedia", r#"{"query":"webgpu"}"#)];

        assert!(should_delegate_tool_calls_to_client(
            true,
            &local_call,
            false
        ));
        assert!(!should_delegate_tool_calls_to_client(
            false,
            &local_call,
            true
        ));
        assert!(should_delegate_tool_calls_to_client(false, &net_call, true));
        assert!(should_delegate_tool_calls_to_client(
            false, &wiki_call, true
        ));
        assert!(!should_delegate_tool_calls_to_client(
            false, &net_call, false
        ));

        let items = to_worker_tool_call_items(77, &net_call);
        assert_eq!(
            items,
            vec![WorkerToolCallItem {
                id: "call_2".to_owned(),
                name: "web_search".to_owned(),
                arguments_json: r#"{"query":"rust"}"#.to_owned(),
            }]
        );
    }

    #[test]
    fn test_unwrap_and_compact_tool_rpc_result_strips_file_diff_visualization() {
        let rpc_envelope = serde_json::json!({
            "type": "tool_call_result",
            "request_id": 9,
            "tool_name": "write_file",
            "tool": "write_file",
            "status": "ok",
            "result": {
                "path": "notes.txt",
                "bytes_written": 12,
                "actor_badge": "agent",
                "unified_diff": "--- a/notes.txt\n+++ b/notes.txt\n+hello\n",
                "hunks": [{"header": "@@ -0,0 +1,1 @@"}],
                "visualization": {
                    "kind": "file_diff",
                    "before_content": "",
                    "after_content": "hello\n"
                }
            }
        })
        .to_string();

        let outcome = unwrap_and_compact_tool_rpc_result(&rpc_envelope);
        assert!(!outcome.is_error);
        let parsed: serde_json::Value =
            serde_json::from_str(&outcome.output).expect("compacted JSON");
        assert_eq!(parsed["path"], "notes.txt");
        assert_eq!(parsed["bytes_written"], 12);
        assert!(parsed.get("visualization").is_none());
        assert!(parsed.get("unified_diff").is_none());
        assert!(parsed.get("hunks").is_none());
        assert!(parsed.get("actor_badge").is_none());
    }

    #[test]
    fn test_prepend_active_preset_system_prompt_respects_existing_system_message() {
        let mut cfg = flm_config::FlmConfig::default();
        let mut custom_profile = cfg
            .agents
            .get("build")
            .expect("built-in build profile")
            .clone();
        custom_profile.name = "rust_tutor".to_owned();
        custom_profile.description = "Custom Rust tutor".to_owned();
        custom_profile.system_prompt = Some("Answer concisely with idiomatic Rust.".to_owned());
        cfg.agents.upsert_profile(custom_profile);
        flm_config::ext_registry::ASSISTANT_ACTIVE_PRESET
            .set(&mut cfg.ext, "rust_tutor".to_owned())
            .expect("set active preset");

        let mut msgs = vec![Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text("Explain lifetimes".to_owned())],
            meta: MessageMeta::default(),
        }];
        prepend_active_preset_system_prompt(&cfg, &mut msgs);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(
            msgs[0].content,
            vec![ContentPart::Text(
                "Answer concisely with idiomatic Rust.".to_owned()
            )]
        );

        // Calling again when Role::System is already first must be a no-op.
        prepend_active_preset_system_prompt(&cfg, &mut msgs);
        assert_eq!(msgs.len(), 2);
    }
}
