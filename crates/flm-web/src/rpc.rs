//! Single-pass strongly-typed Web Worker JSON RPC deserialization (`L181.C`).
//!
//! Parses every incoming Web Worker JSON message — engine [`WorkerRequest`] commands,
//! [`WebControlRequest`] turn-control / [`crate::OpfsChatStore`] / Hub-search commands
//! (whether discriminated by `"type"` or `"control_op"`), browser SSOT [`AppSsotRpcRequest`]
//! commands (whether discriminated by `"type"` or `"op"`), and sandboxed terminal/tool/VFS
//! requests — in **exactly one** `serde_json` deserialization pass with zero untyped
//! `serde_json::Value` map probing and zero repeated fallback parses.

use std::cell::Cell;

use flm_agent::Message;
use serde::{
    Deserialize,
    de::{self, DeserializeSeed, Deserializer, MapAccess, Visitor},
};

use crate::{
    chat_store::{
        WebChatStoreSnapshot, WebControlRequest, WebPersistedConversation, WebPersistedQueuedTurn,
        WebPersistedSessionState,
    },
    error::{Result, WebError},
    protocol::WorkerRequest,
    terminal::{AppSsotRpcRequest, WebFitnessCandidateInput},
    worker::worker_hub_search::WebHubSearchParams,
};

const WIRE_KEY_TYPE: &str = "type";
const WIRE_KEY_CONTROL_OP: &str = "control_op";
const WIRE_KEY_OP: &str = "op";
const WIRE_KEY_DUPLICATE_TAG_ALIAS: &str = "_ignored_alias_tag";
const REDACTED_TOKEN_NON_EMPTY: &str = "HubToken(***)";
const REDACTED_TOKEN_EMPTY: &str = "HubToken(empty)";

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static RPC_DESERIALIZE_PASS_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Number of `serde_json` request-deserialization passes executed on the current thread via [`parse_worker_rpc_request`].
#[must_use]
pub fn worker_rpc_deserialize_pass_count() -> u64 {
    RPC_DESERIALIZE_PASS_COUNT.with(Cell::get)
}

/// Strongly-typed single-pass Worker JSON RPC request enum (`L181.C`).
#[derive(Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRpcRequest {
    /// Initialize the inference engine from a verified OPFS model directory.
    Initialize {
        /// Local OPFS repository or checkpoint name.
        model_name: String,
        /// Optional maximum context window override.
        #[serde(default)]
        max_context_length: Option<usize>,
    },
    /// Start an autoregressive generation stream.
    Generate {
        /// Unique request identifier.
        request_id: u64,
        /// Conversation history messages.
        messages: Vec<Message>,
        /// Sampling temperature.
        temperature: f32,
        /// Nucleus sampling top-p.
        top_p: f32,
        /// Optional top-k candidate cutoff (`>= 1`).
        #[serde(default)]
        top_k: Option<usize>,
        /// Optional maximum generated token budget.
        #[serde(default)]
        max_tokens: Option<u32>,
        /// Optional fixed RNG seed for deterministic sampling.
        #[serde(default)]
        seed: Option<u64>,
        /// Optional session identifier for KV-cache reuse and isolation.
        #[serde(default)]
        session_id: Option<String>,
        /// Optional explicit reasoning (`<think>` / `<|channel>thought`) toggle.
        #[serde(default)]
        enable_thinking: Option<bool>,
        /// Optional reasoning token budget before the governor forces think close.
        #[serde(default)]
        reasoning_budget: Option<u32>,
        /// When `true`, emit structured [`crate::WorkerResponse::ToolCalls`] for client orchestration.
        #[serde(default)]
        client_handles_tool_calls: bool,
    },
    /// Abort an in-flight generation or download request.
    Abort {
        /// Target request identifier.
        request_id: u64,
    },
    /// Run WebGPU adapter capability and OPFS storage quota probe.
    Probe,
    /// Resolve and download a Hugging Face Hub repository into OPFS.
    DownloadHfModel {
        /// Unique request identifier.
        request_id: u64,
        /// Hugging Face repository identifier (`<org>/<repo>`).
        repo_id: String,
        /// Optional revision (`main`, tag, or commit).
        #[serde(default)]
        revision: Option<String>,
        /// Optional bearer token for gated repositories.
        #[serde(default)]
        hf_token: Option<String>,
        /// Optional Hub base URL override.
        #[serde(default)]
        base_url: Option<String>,
    },
    /// List verified model repositories cached in OPFS.
    ListCachedOpfsModels {
        /// Unique request identifier.
        request_id: u64,
    },
    /// Delete a cached model repository and its artefacts from OPFS.
    DeleteOpfsModel {
        /// Unique request identifier.
        request_id: u64,
        /// Target Hugging Face repository identifier.
        repo_id: String,
    },
    /// Parse Markdown into a typed [`flm_markdown::MdDocument`] AST.
    #[serde(alias = "render_markdown_ast")]
    RenderMarkdown {
        /// Unique request identifier (defaults to `0` for direct overlay calls).
        #[serde(default)]
        request_id: u64,
        /// Raw Markdown source text.
        #[serde(default)]
        text: String,
    },
    /// Syntax-highlight a source snippet into typed [`flm_markdown::HighlightedLine`] spans.
    RenderHighlightedCode {
        /// Unique request identifier.
        request_id: u64,
        /// Language token or filename.
        language: String,
        /// Source code text.
        code: String,
    },
    /// Load canonical OPFS-backed [`flm_config::FlmConfig`] snapshot.
    ConfigSnapshot {
        /// Unique request identifier.
        request_id: u64,
    },
    /// Apply typed configuration patches to `opfs://config/agent.toml`.
    ConfigApplyKeyValues {
        /// Unique request identifier.
        request_id: u64,
        /// Dot-path configuration key-value entries.
        entries: Vec<(String, ConfigPatchWireValue)>,
    },
    /// Execute the shared `WHT-KV4` & `WHT-2bit` sparse KV cache benchmark + OPFS probe (`Track L197.B-2`).
    BenchKvCache {
        /// Unique request identifier.
        request_id: u64,
        /// Sequence lengths to sweep across GQA and MLA decode kernels.
        seq_lens: Vec<usize>,
        /// Timed decode repetitions averaged per point (`>= 1`).
        reps: usize,
        /// Untimed warmup repetitions executed before timing each kernel.
        warmup: usize,
    },
    /// Pause an active generation stream by request ID and/or turn ID.
    PauseTurn {
        /// Optional target request ID.
        #[serde(default)]
        request_id: Option<u64>,
        /// Optional target turn/conversation ID.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Resume a paused generation stream by request ID and/or turn ID.
    ResumeTurn {
        /// Optional target request ID.
        #[serde(default)]
        request_id: Option<u64>,
        /// Optional target turn/conversation ID.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Query whether a turn or request is currently paused.
    QueryTurnPaused {
        /// Envelope request ID.
        request_id: u64,
        /// Optional target generation request ID.
        #[serde(default)]
        target_request_id: Option<u64>,
        /// Optional target turn/conversation ID.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Load the full [`WebChatStoreSnapshot`] from [`crate::OpfsChatStore`].
    #[serde(alias = "load_chat_store_snapshot")]
    ChatStoreLoad {
        /// Envelope request ID.
        request_id: u64,
        /// Transition interrupted `InProgress`/`Paused` nodes on boot recovery.
        #[serde(default)]
        recover_in_flight: bool,
    },
    /// Atomically persist a complete [`WebChatStoreSnapshot`] to [`crate::OpfsChatStore`].
    #[serde(alias = "save_chat_store_snapshot")]
    ChatStoreSave {
        /// Envelope request ID.
        request_id: u64,
        /// Complete snapshot document to save.
        snapshot: WebChatStoreSnapshot,
    },
    /// Atomically upsert a single conversation and optional session state in [`crate::OpfsChatStore`].
    #[serde(alias = "upsert_conversation")]
    ChatStoreUpsert {
        /// Envelope request ID.
        request_id: u64,
        /// Conversation record and trajectory nodes.
        conversation: WebPersistedConversation,
        /// Optional foreground session state update.
        #[serde(default)]
        session: Option<WebPersistedSessionState>,
    },
    /// Atomically delete a conversation by ID from [`crate::OpfsChatStore`].
    #[serde(alias = "delete_conversation")]
    ChatStoreDelete {
        /// Envelope request ID.
        request_id: u64,
        /// Conversation ID to remove.
        conversation_id: String,
    },
    /// List persisted conversation summaries ordered by descending `updated_at_ms`.
    ChatStoreList {
        /// Envelope request ID.
        request_id: u64,
    },
    /// Fetch a single persisted conversation and trajectory by ID.
    ChatStoreGet {
        /// Envelope request ID.
        request_id: u64,
        /// Target conversation ID.
        conversation_id: String,
    },
    /// Atomically persist foreground [`WebPersistedSessionState`] to [`crate::OpfsChatStore`].
    ChatStorePutSession {
        /// Envelope request ID.
        request_id: u64,
        /// Updated session state.
        session: WebPersistedSessionState,
    },
    /// Enqueue a conversation-scoped follow-up turn in [`crate::OpfsChatStore`].
    ChatStoreEnqueueTurn {
        /// Envelope request ID.
        request_id: u64,
        /// Queued turn descriptor.
        item: WebPersistedQueuedTurn,
    },
    /// Pop the next non-steering queued turn for a conversation from [`crate::OpfsChatStore`].
    ChatStoreDequeueTurn {
        /// Envelope request ID.
        request_id: u64,
        /// Target conversation ID.
        conversation_id: String,
    },
    /// Search Hugging Face Hub models via [`flm_get::HubClient`].
    SearchHubModels {
        /// Envelope request ID.
        request_id: u64,
        /// Typed Hub search parameters.
        #[serde(flatten)]
        params: WebHubSearchParams,
    },
    /// Query live engine residency, OPFS multiplexer, and Tier-2 `PreadBundleCache` diagnostics (`L185.C`).
    EngineDiagnostics {
        /// Envelope request ID.
        request_id: u64,
    },
    /// Parse and validate an `flm://` deep-link URI.
    ParseDeeplink {
        /// Raw deep-link URI.
        #[serde(default)]
        uri: String,
    },
    /// Parse a per-turn cloud/tier/model routing directive.
    ParseTurnRoutingDirective {
        /// Optional cloud policy token.
        #[serde(default)]
        cloud_policy: Option<String>,
        /// Optional pinned model identifier.
        #[serde(default)]
        pin_model_id: Option<String>,
        /// Optional pinned tier slot token.
        #[serde(default)]
        pin_tier: Option<String>,
    },
    /// Parse and evaluate an interactive `/slash` command.
    SlashCommand {
        /// Optional owning conversation ID.
        #[serde(default)]
        conv_id: Option<String>,
        /// Optional raw slash command text.
        #[serde(default)]
        command: Option<String>,
        /// Optional legacy `cmd` field alias.
        #[serde(default)]
        cmd: Option<String>,
    },
    /// Evaluate hardware fitness for a single candidate model.
    EvaluateModelFitness {
        /// Model identifier.
        #[serde(default)]
        model_id: String,
        /// Weight size in bytes.
        #[serde(default)]
        weight_bytes: u64,
        /// Optional transformer layer count.
        #[serde(default)]
        num_hidden_layers: Option<usize>,
        /// Optional available RAM in bytes.
        #[serde(default)]
        available_ram_bytes: Option<u64>,
    },
    /// Rank multiple candidate models against an available RAM budget.
    RecommendModelsForRamBytes {
        /// Candidate models.
        #[serde(default)]
        candidates: Vec<WebFitnessCandidateInput>,
        /// Optional available RAM in bytes.
        #[serde(default)]
        available_ram_bytes: Option<u64>,
    },
    /// Return baseline context window zone token & byte breakdown (`flm_agent::ContextPlanner`).
    InspectContextReport {
        /// Maximum context window tokens.
        #[serde(default)]
        max_context_tokens: Option<u32>,
        /// Whether active model supports tool calling.
        #[serde(default)]
        supports_tools: Option<bool>,
    },
    /// Return on-demand baseline context drilldown (`"system"`, `"tools"`, `"skills"`, or item name).
    InspectContextDrilldown {
        /// Drilldown target identifier.
        #[serde(default)]
        target: String,
        /// Maximum context window tokens.
        #[serde(default)]
        max_context_tokens: Option<u32>,
        /// Whether active model supports tool calling.
        #[serde(default)]
        supports_tools: Option<bool>,
    },
    /// Sandboxed agent tool invocation handled by `flm-agent` `WebTerminalSession`.
    ToolCall {},
    /// Sandboxed Python/`FlmBox` script execution handled by `WebTerminalSession`.
    RunScript {},
    /// Interactive terminal command execution handled by `WebTerminalSession`.
    TerminalExec {},
    /// Synchronous BPE token counter request handled by `WebTerminalSession`.
    CountTokens {},
    /// Virtual filesystem root listing handled by `WebTerminalSession`.
    WorkspaceRoots {},
    /// Virtual filesystem directory listing handled by `WebTerminalSession`.
    WorkspaceListDir {},
    /// Virtual filesystem file read handled by `WebTerminalSession`.
    WorkspaceReadFile {},
    /// Virtual filesystem file write handled by `WebTerminalSession`.
    WorkspaceWriteFile {},
}

impl core::fmt::Debug for WorkerRpcRequest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            } => {
                let redacted = match hf_token {
                    Some(tok) if tok.is_empty() => Some(REDACTED_TOKEN_EMPTY),
                    Some(_) => Some(REDACTED_TOKEN_NON_EMPTY),
                    None => None,
                };
                f.debug_struct("DownloadHfModel")
                    .field("request_id", request_id)
                    .field("repo_id", repo_id)
                    .field("revision", revision)
                    .field("hf_token", &redacted)
                    .field("base_url", base_url)
                    .finish()
            }
            Self::SearchHubModels { request_id, params } => f
                .debug_struct("SearchHubModels")
                .field("request_id", request_id)
                .field("params", params)
                .finish(),
            _ => f.write_str(self.variant_name()),
        }
    }
}

/// Categorized strongly-typed execution target produced by [`WorkerRpcRequest::into_dispatch`].
#[derive(Debug, Clone, PartialEq)]
pub enum WorkerRpcDispatch {
    /// Core engine, OPFS model, Markdown, or config request.
    Worker(WorkerRequest),
    /// Per-turn pause/resume, [`crate::OpfsChatStore`], or Hub discovery control request.
    Control(Box<WebControlRequest>),
    /// Browser SSOT deep-link, routing directive, slash command, or model fitness request.
    AppSsot(AppSsotRpcRequest),
    /// Sandboxed `flm-box` / `MontyRepl` / workspace VFS terminal RPC.
    SandboxedTerminal,
}

impl WorkerRpcRequest {
    /// Wire variant discriminator name for diagnostics.
    #[must_use]
    pub const fn variant_name(&self) -> &'static str {
        match self {
            Self::Initialize { .. } => "initialize",
            Self::Generate { .. } => "generate",
            Self::Abort { .. } => "abort",
            Self::Probe => "probe",
            Self::DownloadHfModel { .. } => "download_hf_model",
            Self::ListCachedOpfsModels { .. } => "list_cached_opfs_models",
            Self::DeleteOpfsModel { .. } => "delete_opfs_model",
            Self::RenderMarkdown { .. } => "render_markdown",
            Self::RenderHighlightedCode { .. } => "render_highlighted_code",
            Self::ConfigSnapshot { .. } => "config_snapshot",
            Self::ConfigApplyKeyValues { .. } => "config_apply_key_values",
            Self::BenchKvCache { .. } => "bench_kv_cache",
            Self::PauseTurn { .. } => "pause_turn",
            Self::ResumeTurn { .. } => "resume_turn",
            Self::QueryTurnPaused { .. } => "query_turn_paused",
            Self::ChatStoreLoad { .. } => "chat_store_load",
            Self::ChatStoreSave { .. } => "chat_store_save",
            Self::ChatStoreUpsert { .. } => "chat_store_upsert",
            Self::ChatStoreDelete { .. } => "chat_store_delete",
            Self::ChatStoreList { .. } => "chat_store_list",
            Self::ChatStoreGet { .. } => "chat_store_get",
            Self::ChatStorePutSession { .. } => "chat_store_put_session",
            Self::ChatStoreEnqueueTurn { .. } => "chat_store_enqueue_turn",
            Self::ChatStoreDequeueTurn { .. } => "chat_store_dequeue_turn",
            Self::SearchHubModels { .. } => "search_hub_models",
            Self::EngineDiagnostics { .. } => "engine_diagnostics",
            Self::ParseDeeplink { .. } => "parse_deeplink",
            Self::ParseTurnRoutingDirective { .. } => "parse_turn_routing_directive",
            Self::SlashCommand { .. } => "slash_command",
            Self::EvaluateModelFitness { .. } => "evaluate_model_fitness",
            Self::RecommendModelsForRamBytes { .. } => "recommend_models_for_ram_bytes",
            Self::InspectContextReport { .. } => "inspect_context_report",
            Self::InspectContextDrilldown { .. } => "inspect_context_drilldown",
            Self::ToolCall {} => "tool_call",
            Self::RunScript {} => "run_script",
            Self::TerminalExec {} => "terminal_exec",
            Self::CountTokens {} => "count_tokens",
            Self::WorkspaceRoots {} => "workspace_roots",
            Self::WorkspaceListDir {} => "workspace_list_dir",
            Self::WorkspaceReadFile {} => "workspace_read_file",
            Self::WorkspaceWriteFile {} => "workspace_write_file",
        }
    }

    /// Convert into the categorized [`WorkerRpcDispatch`] target without cloning fields.
    #[must_use]
    pub fn into_dispatch(self) -> WorkerRpcDispatch {
        match self {
            Self::Initialize {
                model_name,
                max_context_length,
            } => WorkerRpcDispatch::Worker(WorkerRequest::Initialize {
                model_name,
                max_context_length,
            }),
            Self::Generate {
                request_id,
                messages,
                temperature,
                top_p,
                top_k,
                max_tokens,
                seed,
                session_id,
                enable_thinking,
                reasoning_budget,
                client_handles_tool_calls,
            } => WorkerRpcDispatch::Worker(WorkerRequest::Generate {
                request_id,
                messages,
                temperature,
                top_p,
                top_k,
                max_tokens,
                seed,
                session_id,
                enable_thinking,
                reasoning_budget,
                client_handles_tool_calls,
            }),
            Self::Abort { request_id } => {
                WorkerRpcDispatch::Worker(WorkerRequest::Abort { request_id })
            }
            Self::Probe => WorkerRpcDispatch::Worker(WorkerRequest::Probe),
            Self::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            } => WorkerRpcDispatch::Worker(WorkerRequest::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            }),
            Self::ListCachedOpfsModels { request_id } => {
                WorkerRpcDispatch::Worker(WorkerRequest::ListCachedOpfsModels { request_id })
            }
            Self::DeleteOpfsModel {
                request_id,
                repo_id,
            } => WorkerRpcDispatch::Worker(WorkerRequest::DeleteOpfsModel {
                request_id,
                repo_id,
            }),
            Self::RenderMarkdown { request_id, text } => {
                WorkerRpcDispatch::Worker(WorkerRequest::RenderMarkdown { request_id, text })
            }
            Self::RenderHighlightedCode {
                request_id,
                language,
                code,
            } => WorkerRpcDispatch::Worker(WorkerRequest::RenderHighlightedCode {
                request_id,
                language,
                code,
            }),
            Self::ConfigSnapshot { request_id } => {
                WorkerRpcDispatch::Worker(WorkerRequest::ConfigSnapshot { request_id })
            }
            Self::ConfigApplyKeyValues {
                request_id,
                entries,
            } => WorkerRpcDispatch::Worker(WorkerRequest::ConfigApplyKeyValues {
                request_id,
                entries: entries.into_iter().map(|(k, v)| (k, v.into())).collect(),
            }),
            Self::BenchKvCache {
                request_id,
                seq_lens,
                reps,
                warmup,
            } => WorkerRpcDispatch::Worker(WorkerRequest::BenchKvCache {
                request_id,
                seq_lens,
                reps,
                warmup,
            }),
            Self::PauseTurn {
                request_id,
                turn_id,
            } => Self::control(WebControlRequest::PauseTurn {
                request_id,
                turn_id,
            }),
            Self::ResumeTurn {
                request_id,
                turn_id,
            } => Self::control(WebControlRequest::ResumeTurn {
                request_id,
                turn_id,
            }),
            Self::QueryTurnPaused {
                request_id,
                target_request_id,
                turn_id,
            } => Self::control(WebControlRequest::QueryTurnPaused {
                request_id,
                target_request_id,
                turn_id,
            }),
            Self::ChatStoreLoad {
                request_id,
                recover_in_flight,
            } => Self::control(WebControlRequest::LoadChatStoreSnapshot {
                request_id,
                recover_in_flight,
            }),
            Self::ChatStoreSave {
                request_id,
                snapshot,
            } => Self::control(WebControlRequest::SaveChatStoreSnapshot {
                request_id,
                snapshot,
            }),
            Self::ChatStoreUpsert {
                request_id,
                conversation,
                session,
            } => Self::control(WebControlRequest::UpsertConversation {
                request_id,
                conversation,
                session,
            }),
            Self::ChatStoreDelete {
                request_id,
                conversation_id,
            } => Self::control(WebControlRequest::DeleteConversation {
                request_id,
                conversation_id,
            }),
            Self::ChatStoreList { request_id } => {
                Self::control(WebControlRequest::ChatStoreList { request_id })
            }
            Self::ChatStoreGet {
                request_id,
                conversation_id,
            } => Self::control(WebControlRequest::ChatStoreGet {
                request_id,
                conversation_id,
            }),
            Self::ChatStorePutSession {
                request_id,
                session,
            } => Self::control(WebControlRequest::ChatStorePutSession {
                request_id,
                session,
            }),
            Self::ChatStoreEnqueueTurn { request_id, item } => {
                Self::control(WebControlRequest::ChatStoreEnqueueTurn { request_id, item })
            }
            Self::ChatStoreDequeueTurn {
                request_id,
                conversation_id,
            } => Self::control(WebControlRequest::ChatStoreDequeueTurn {
                request_id,
                conversation_id,
            }),
            Self::SearchHubModels { request_id, params } => {
                Self::control(WebControlRequest::SearchHubModels { request_id, params })
            }
            Self::EngineDiagnostics { request_id } => {
                Self::control(WebControlRequest::EngineDiagnostics { request_id })
            }
            other => other.into_ssot_or_terminal_dispatch(),
        }
    }

    fn control(req: WebControlRequest) -> WorkerRpcDispatch {
        WorkerRpcDispatch::Control(Box::new(req))
    }

    fn into_ssot_or_terminal_dispatch(self) -> WorkerRpcDispatch {
        match self {
            Self::ParseDeeplink { uri } => {
                WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::ParseDeeplink { uri })
            }
            Self::ParseTurnRoutingDirective {
                cloud_policy,
                pin_model_id,
                pin_tier,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::ParseTurnRoutingDirective {
                cloud_policy,
                pin_model_id,
                pin_tier,
            }),
            Self::SlashCommand {
                conv_id,
                command,
                cmd,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::SlashCommand {
                conv_id,
                command,
                cmd,
            }),
            Self::EvaluateModelFitness {
                model_id,
                weight_bytes,
                num_hidden_layers,
                available_ram_bytes,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::EvaluateModelFitness {
                model_id,
                weight_bytes,
                num_hidden_layers,
                available_ram_bytes,
            }),
            Self::RecommendModelsForRamBytes {
                candidates,
                available_ram_bytes,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::RecommendModelsForRamBytes {
                candidates,
                available_ram_bytes,
            }),
            Self::InspectContextReport {
                max_context_tokens,
                supports_tools,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::InspectContextReport {
                max_context_tokens,
                supports_tools,
            }),
            Self::InspectContextDrilldown {
                target,
                max_context_tokens,
                supports_tools,
            } => WorkerRpcDispatch::AppSsot(AppSsotRpcRequest::InspectContextDrilldown {
                target,
                max_context_tokens,
                supports_tools,
            }),
            _ => WorkerRpcDispatch::SandboxedTerminal,
        }
    }
}

/// Typed scalar or string-array config patch payload accepted by [`WorkerRpcRequest::ConfigApplyKeyValues`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ConfigPatchWireValue {
    /// Boolean flag value.
    Bool(bool),
    /// Signed 64-bit integer value.
    Int(i64),
    /// Unsigned 64-bit integer value.
    Uint(u64),
    /// IEEE-754 floating-point value.
    Float(f64),
    /// UTF-8 string value.
    Text(String),
    /// Null reset value.
    Null,
    /// Homogeneous or mixed list of config scalars.
    List(Vec<Self>),
    /// Key-value table (e.g. `tools.enabled_tools`).
    Table(std::collections::BTreeMap<String, Self>),
}

impl From<ConfigPatchWireValue> for serde_json::Value {
    fn from(value: ConfigPatchWireValue) -> Self {
        match value {
            ConfigPatchWireValue::Bool(b) => Self::Bool(b),
            ConfigPatchWireValue::Int(i) => Self::Number(i.into()),
            ConfigPatchWireValue::Uint(u) => Self::Number(u.into()),
            ConfigPatchWireValue::Float(f) => {
                serde_json::Number::from_f64(f).map_or(Self::Null, Self::Number)
            }
            ConfigPatchWireValue::Text(s) => Self::String(s),
            ConfigPatchWireValue::Null => Self::Null,
            ConfigPatchWireValue::List(items) => {
                Self::Array(items.into_iter().map(Self::from).collect())
            }
            ConfigPatchWireValue::Table(entries) => Self::Object(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, Self::from(v)))
                    .collect(),
            ),
        }
    }
}

/// Deserialize an incoming Web Worker JSON message into a strongly-typed [`WorkerRpcRequest`]
/// in a single streaming `serde_json` pass (`L181.C`).
///
/// Accepts `"type"`, `"control_op"`, or `"op"` as the top-level variant discriminator without
/// pre-parsing into `serde_json::Value` or performing fallback trial deserializations.
///
/// # Errors
/// Returns [`WebError::Worker`] if `request_json` is malformed JSON or has an unknown/invalid schema.
pub fn parse_worker_rpc_request(request_json: &str) -> Result<WorkerRpcRequest> {
    RPC_DESERIALIZE_PASS_COUNT.with(|c| c.set(c.get().saturating_add(1)));
    let mut json_de = serde_json::Deserializer::from_str(request_json);
    let req = WorkerRpcRequest::deserialize(TopLevelTagNormalizer {
        inner: &mut json_de,
    })
    .map_err(|err| WebError::Worker(format!("Failed to deserialize WorkerRequest JSON: {err}")))?;
    json_de
        .end()
        .map_err(|err| WebError::Worker(format!("Trailing tokens in WorkerRequest JSON: {err}")))?;
    Ok(req)
}

/// Zero-allocation top-level `Deserializer` adapter normalizing `"control_op"` and `"op"` to `"type"`
/// exclusively at object depth 1 when `"type"` has not yet been emitted.
struct TopLevelTagNormalizer<D> {
    inner: D,
}

struct NormalizedTopMapAccess<M> {
    inner: M,
    emitted_discriminator: bool,
}

struct TopLevelKeySeed<'a, K> {
    seed: K,
    emitted_discriminator: &'a mut bool,
}

struct TopLevelKeyNormalizer<'a, D> {
    inner: D,
    emitted_discriminator: &'a mut bool,
}

struct TopLevelKeyVisitor<'a, V> {
    inner: V,
    emitted_discriminator: &'a mut bool,
}

fn map_top_level_tag_key<'s>(emitted_discriminator: &mut bool, key: &'s str) -> &'s str {
    if !*emitted_discriminator
        && (key == WIRE_KEY_TYPE || key == WIRE_KEY_CONTROL_OP || key == WIRE_KEY_OP)
    {
        *emitted_discriminator = true;
        WIRE_KEY_TYPE
    } else if *emitted_discriminator && key == WIRE_KEY_TYPE {
        WIRE_KEY_DUPLICATE_TAG_ALIAS
    } else {
        key
    }
}

impl<'de, V: Visitor<'de>> Visitor<'de> for TopLevelKeyVisitor<'_, V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.inner.expecting(formatter)
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> core::result::Result<Self::Value, E> {
        let this = self;
        let mapped = map_top_level_tag_key(this.emitted_discriminator, v);
        this.inner.visit_borrowed_str(mapped)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> core::result::Result<Self::Value, E> {
        let mapped = map_top_level_tag_key(self.emitted_discriminator, v);
        self.inner.visit_str(mapped)
    }

    fn visit_string<E: de::Error>(self, v: String) -> core::result::Result<Self::Value, E> {
        if !*self.emitted_discriminator
            && (v == WIRE_KEY_TYPE || v == WIRE_KEY_CONTROL_OP || v == WIRE_KEY_OP)
        {
            *self.emitted_discriminator = true;
            self.inner.visit_borrowed_str(WIRE_KEY_TYPE)
        } else if *self.emitted_discriminator && v == WIRE_KEY_TYPE {
            self.inner.visit_borrowed_str(WIRE_KEY_DUPLICATE_TAG_ALIAS)
        } else {
            self.inner.visit_string(v)
        }
    }

    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> core::result::Result<Self::Value, E> {
        match core::str::from_utf8(v) {
            Ok(as_str) => {
                let mapped = map_top_level_tag_key(self.emitted_discriminator, as_str);
                self.inner.visit_bytes(mapped.as_bytes())
            }
            Err(_non_utf8) => self.inner.visit_bytes(v),
        }
    }

    fn visit_borrowed_bytes<E: de::Error>(
        self,
        v: &'de [u8],
    ) -> core::result::Result<Self::Value, E> {
        match core::str::from_utf8(v) {
            Ok(as_str) => {
                let mapped = map_top_level_tag_key(self.emitted_discriminator, as_str);
                self.inner.visit_borrowed_bytes(mapped.as_bytes())
            }
            Err(_non_utf8) => self.inner.visit_borrowed_bytes(v),
        }
    }
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for TopLevelKeyNormalizer<'_, D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_any(TopLevelKeyVisitor {
            inner: visitor,
            emitted_discriminator: self.emitted_discriminator,
        })
    }

    fn deserialize_identifier<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_identifier(TopLevelKeyVisitor {
            inner: visitor,
            emitted_discriminator: self.emitted_discriminator,
        })
    }

    fn deserialize_str<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_str(TopLevelKeyVisitor {
            inner: visitor,
            emitted_discriminator: self.emitted_discriminator,
        })
    }

    fn deserialize_string<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_string(TopLevelKeyVisitor {
            inner: visitor,
            emitted_discriminator: self.emitted_discriminator,
        })
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct
        enum ignored_any
    }
}

impl<'de, K: DeserializeSeed<'de>> DeserializeSeed<'de> for TopLevelKeySeed<'_, K> {
    type Value = K::Value;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> core::result::Result<Self::Value, D::Error> {
        let normalizer = TopLevelKeyNormalizer {
            inner: deserializer,
            emitted_discriminator: self.emitted_discriminator,
        };
        self.seed.deserialize(normalizer)
    }
}

impl<'de, M: MapAccess<'de>> MapAccess<'de> for NormalizedTopMapAccess<M> {
    type Error = M::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> core::result::Result<Option<K::Value>, Self::Error> {
        self.inner.next_key_seed(TopLevelKeySeed {
            seed,
            emitted_discriminator: &mut self.emitted_discriminator,
        })
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner.next_value_seed(seed)
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct TopLevelMapVisitor<V> {
    inner: V,
}

impl<'de, V: Visitor<'de>> Visitor<'de> for TopLevelMapVisitor<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.inner.expecting(formatter)
    }

    fn visit_map<M: MapAccess<'de>>(self, map: M) -> core::result::Result<Self::Value, M::Error> {
        self.inner.visit_map(NormalizedTopMapAccess {
            inner: map,
            emitted_discriminator: false,
        })
    }
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for TopLevelTagNormalizer<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner
            .deserialize_any(TopLevelMapVisitor { inner: visitor })
    }

    fn deserialize_map<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> core::result::Result<V::Value, Self::Error> {
        self.inner
            .deserialize_map(TopLevelMapVisitor { inner: visitor })
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct struct enum identifier ignored_any
    }
}
