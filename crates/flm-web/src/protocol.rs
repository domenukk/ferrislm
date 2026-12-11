//! Worker-Main thread message serialization protocol (L21.16, L66.5, `docs/design/gpu_and_streaming.md` §21.5, `docs/design/web_engine.md` §13.5).

use flm_agent::Message;
use flm_markdown::{HighlightedLine, MdDocument};

use crate::{download::DownloadProgress, probe::WebGpuCapabilityStatus};

/// Summary of a verified `HuggingFace` model repository cached in browser OPFS (`L66.5`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpfsCachedModelEntry {
    /// Canonical `HuggingFace` repository identifier (`<org>/<repo>`).
    pub repo_id: String,
    /// Total verified byte size on disk across all cached artefacts.
    pub total_bytes: u64,
    /// Number of verified model files stored in OPFS.
    pub verified_files: usize,
}

/// Single structured tool call emitted by the Web Worker for client-side orchestration.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkerToolCallItem {
    /// Unique tool call identifier.
    pub id: String,
    /// Canonical tool name to invoke.
    pub name: String,
    /// Raw JSON arguments string emitted by the model.
    pub arguments_json: String,
}

/// Requests sent from Main thread to the Web Worker.
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequest {
    /// Initialize the inference engine on the worker.
    Initialize {
        /// Local OPFS checkpoint directory or archive name.
        model_name: String,
        /// Maximum context window.
        max_context_length: Option<usize>,
    },
    /// Start a new generation stream.
    Generate {
        /// Unique generation request identifier.
        request_id: u64,
        /// Full conversation message history.
        messages: Vec<Message>,
        /// Sampling temperature.
        temperature: f32,
        /// Nucleus sampling top-p.
        top_p: f32,
        /// Optional top-k candidate cutoff (`>= 1`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_k: Option<usize>,
        /// Maximum generated tokens limit.
        max_tokens: Option<u32>,
        /// Optional fixed RNG seed for deterministic sampling.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
        /// Optional per-conversation / per-tab session identifier for KV-cache isolation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        /// Optional explicit reasoning (`<think>` / `<|channel>thought`) toggle.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enable_thinking: Option<bool>,
        /// Optional reasoning token budget before the governor forces think close.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_budget: Option<u32>,
        /// When `true`, emit structured [`WorkerResponse::ToolCalls`] instead of executing tools inside the worker.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        client_handles_tool_calls: bool,
    },
    /// Abort an ongoing generation stream.
    Abort {
        /// Request identifier to cancel.
        request_id: u64,
    },
    /// Run capability and storage probe.
    Probe,
    /// Resolve and download a `HuggingFace` Hub repository directly into browser OPFS (`L66.2`, `L66.5`).
    DownloadHfModel {
        /// Unique request identifier.
        request_id: u64,
        /// `HuggingFace` repository ID (`<org>/<repo>`).
        repo_id: String,
        /// Optional branch, tag, or commit revision (defaults to `"main"`).
        revision: Option<String>,
        /// Optional `HuggingFace` bearer token for gated/private repositories.
        hf_token: Option<String>,
        /// Optional custom `HuggingFace` Hub base URL override.
        base_url: Option<String>,
    },
    /// Enumerate all verified model repositories cached in browser OPFS (`L66.5`).
    ListCachedOpfsModels {
        /// Unique request identifier.
        request_id: u64,
    },
    /// Delete a cached model repository and its artefacts from browser OPFS (`L66.5`).
    DeleteOpfsModel {
        /// Unique request identifier.
        request_id: u64,
        /// `HuggingFace` repository ID to evict.
        repo_id: String,
    },
    /// Parse Markdown into the typed `flm_markdown` AST without touching the engine (`L84.C.4`).
    RenderMarkdown {
        /// Unique request identifier.
        request_id: u64,
        /// Raw Markdown source.
        text: String,
    },
    /// Syntax-highlight a code snippet without touching the engine (`L84.C.4`).
    RenderHighlightedCode {
        /// Unique request identifier.
        request_id: u64,
        /// Language token or file name (e.g. `rust`, `main.rs`); empty means plain text.
        language: String,
        /// Source code to highlight.
        code: String,
    },
    /// Retrieve the canonical OPFS-backed [`flm_config::FlmConfig`] snapshot from [`crate::OpfsConfigStore`] (`L108.C.1`).
    ConfigSnapshot {
        /// Unique request identifier.
        request_id: u64,
    },
    /// Apply one or more `(key, value)` patches atomically via [`flm_config::HotReloadConfigEngine`] and persist to `opfs://config/agent.toml` (`L108.C.1`).
    ConfigApplyKeyValues {
        /// Unique request identifier.
        request_id: u64,
        /// Dot-separated configuration key paths and JSON values.
        entries: Vec<(String, serde_json::Value)>,
    },
    /// Run the shared `WHT-KV4` & `WHT-2bit` sparse KV cache benchmark + OPFS cartridge probe (`Track L197.B-2`).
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
}

impl core::fmt::Debug for WorkerRequest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Initialize {
                model_name,
                max_context_length,
            } => f
                .debug_struct("Initialize")
                .field("model_name", model_name)
                .field("max_context_length", max_context_length)
                .finish(),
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
            } => f
                .debug_struct("Generate")
                .field("request_id", request_id)
                .field("messages", messages)
                .field("temperature", temperature)
                .field("top_p", top_p)
                .field("top_k", top_k)
                .field("max_tokens", max_tokens)
                .field("seed", seed)
                .field("session_id", session_id)
                .field("enable_thinking", enable_thinking)
                .field("reasoning_budget", reasoning_budget)
                .field("client_handles_tool_calls", client_handles_tool_calls)
                .finish(),
            Self::Abort { request_id } => f
                .debug_struct("Abort")
                .field("request_id", request_id)
                .finish(),
            Self::Probe => f.write_str("Probe"),
            Self::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            } => {
                let redacted = match hf_token {
                    Some(token) if token.is_empty() => Some("HubToken(empty)"),
                    Some(_) => Some("HubToken(***)"),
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
            Self::ListCachedOpfsModels { request_id } => f
                .debug_struct("ListCachedOpfsModels")
                .field("request_id", request_id)
                .finish(),
            Self::DeleteOpfsModel {
                request_id,
                repo_id,
            } => f
                .debug_struct("DeleteOpfsModel")
                .field("request_id", request_id)
                .field("repo_id", repo_id)
                .finish(),
            Self::RenderMarkdown { request_id, text } => f
                .debug_struct("RenderMarkdown")
                .field("request_id", request_id)
                .field("text_chars", &text.chars().count())
                .finish(),
            Self::RenderHighlightedCode {
                request_id,
                language,
                code,
            } => f
                .debug_struct("RenderHighlightedCode")
                .field("request_id", request_id)
                .field("language", language)
                .field("code_chars", &code.chars().count())
                .finish(),
            Self::ConfigSnapshot { request_id } => f
                .debug_struct("ConfigSnapshot")
                .field("request_id", request_id)
                .finish(),
            Self::ConfigApplyKeyValues {
                request_id,
                entries,
            } => f
                .debug_struct("ConfigApplyKeyValues")
                .field("request_id", request_id)
                .field("entry_count", &entries.len())
                .finish(),
            Self::BenchKvCache {
                request_id,
                seq_lens,
                reps,
                warmup,
            } => f
                .debug_struct("BenchKvCache")
                .field("request_id", request_id)
                .field("seq_lens", seq_lens)
                .field("reps", reps)
                .field("warmup", warmup)
                .finish(),
        }
    }
}

/// Responses emitted by the Web Worker back to the Main thread.
// NOLINT: WorkerResponse is serialized directly across the Web Worker postMessage boundary
#[expect(
    clippy::large_enum_variant,
    reason = "WorkerResponse is serialized directly across the Web Worker postMessage boundary"
)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    /// Engine initialization complete.
    InitResult {
        /// Whether initialization succeeded.
        success: bool,
        /// Error message if initialization failed.
        error: Option<String>,
    },
    /// Generated token content event.
    TokenChunk {
        /// Associated generation request identifier.
        request_id: u64,
        /// Decoded text fragment.
        text: String,
        /// Whether this token belongs to a separate reasoning channel.
        is_reasoning: bool,
    },
    /// Structured tool calls emitted for client-side approval and execution.
    ToolCalls {
        /// Associated generation request identifier.
        request_id: u64,
        /// Ordered list of completed tool calls emitted by the model.
        calls: Vec<WorkerToolCallItem>,
    },
    /// Generation stream finished.
    Finish {
        /// Associated generation request identifier.
        request_id: u64,
        /// Reason for completion (e.g. "stop", "length", "abort").
        reason: String,
    },
    /// An error occurred during generation or model acquisition.
    Error {
        /// Associated request identifier.
        request_id: u64,
        /// Diagnostic error description.
        error: String,
    },
    /// Capability probe results.
    ProbeResult(WebGpuCapabilityStatus),
    /// Live `HuggingFace`-to-OPFS model download progress event (`L66.2`, `L66.5`).
    DownloadProgress {
        /// Associated download request identifier.
        request_id: u64,
        /// Target `HuggingFace` repository ID.
        repo_id: String,
        /// Granular transfer/verification progress payload.
        progress: DownloadProgress,
    },
    /// List of verified model repositories currently cached in browser OPFS (`L66.5`).
    CachedModelsList {
        /// Associated request identifier.
        request_id: u64,
        /// Cached repository descriptors.
        models: Vec<OpfsCachedModelEntry>,
    },
    /// Confirmation that a cached model repository was deleted from OPFS (`L66.5`).
    ModelDeleted {
        /// Associated request identifier.
        request_id: u64,
        /// Deleted `HuggingFace` repository ID.
        repo_id: String,
    },
    /// Typed Markdown AST answering [`WorkerRequest::RenderMarkdown`] (`L84.C.4`).
    MarkdownDocument {
        /// Associated request identifier.
        request_id: u64,
        /// Parsed document with syntax-highlighted code blocks.
        document: MdDocument,
    },
    /// Highlighted lines answering [`WorkerRequest::RenderHighlightedCode`] (`L84.C.4`).
    HighlightedCode {
        /// Associated request identifier.
        request_id: u64,
        /// One entry per source line, each split into semantic token spans.
        lines: Vec<HighlightedLine>,
    },
    /// Canonical OPFS-backed [`flm_config::FlmConfig`] snapshot answering [`WorkerRequest::ConfigSnapshot`] and [`WorkerRequest::ConfigApplyKeyValues`] (`L108.C.1`).
    ConfigSnapshotReady {
        /// Associated request identifier.
        request_id: u64,
        /// Canonical `agent.toml` text.
        toml_text: String,
        /// Canonical `mcp.json` text.
        mcp_json_text: String,
        /// Persisted path URI (`opfs://config/agent.toml`).
        persisted_path: String,
        /// Resolved strongly-typed [`flm_config::FlmConfig`].
        config: flm_config::FlmConfig,
    },
    /// Completed `WHT-KV4` & `WHT-2bit` sparse KV cache benchmark + OPFS cartridge probe (`Track L197.B-2`).
    KvCacheBenchReport {
        /// Associated request identifier.
        request_id: u64,
        /// Cross-platform benchmark report.
        report: flm_engine::eval::kv_cache_bench::KvCacheBenchReport,
        /// Current WebAssembly linear memory footprint in bytes (`0` on native builds).
        wasm_heap_bytes: u64,
        /// Measured OPFS `OpfsByteSource` cold-slot read + checksum verification time in microseconds.
        opfs_cold_read_us: f64,
        /// Verified `FLMIKV1` cartridge file size in browser OPFS (bytes).
        opfs_cartridge_bytes: u64,
    },
}

impl WorkerResponse {
    /// Return the request identifier if this response is associated with a specific request.
    #[must_use]
    pub const fn request_id(&self) -> Option<u64> {
        match self {
            Self::TokenChunk { request_id, .. }
            | Self::ToolCalls { request_id, .. }
            | Self::Finish { request_id, .. }
            | Self::Error { request_id, .. }
            | Self::DownloadProgress { request_id, .. }
            | Self::CachedModelsList { request_id, .. }
            | Self::ModelDeleted { request_id, .. }
            | Self::MarkdownDocument { request_id, .. }
            | Self::HighlightedCode { request_id, .. }
            | Self::ConfigSnapshotReady { request_id, .. }
            | Self::KvCacheBenchReport { request_id, .. } => Some(*request_id),
            Self::InitResult { .. } | Self::ProbeResult(_) => None,
        }
    }
}

/// Wire discriminator of [`WorkerResponse::InitResult`] (`rename_all = "snake_case"`).
const WIRE_INIT_RESULT_TAG: &str = "init_result";

#[derive(serde::Deserialize)]
struct InitializeCorrelationPeek {
    #[serde(default)]
    request_id: Option<u64>,
}

#[derive(serde::Serialize)]
struct CorrelatedInitResultEnvelope<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    success: bool,
    error: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_name: Option<&'a str>,
}

/// Correlation metadata extracted from an incoming `WorkerRequest::Initialize` JSON envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InitRequestCorrelation {
    pub(crate) request_id: Option<u64>,
    pub(crate) model_name: String,
}

impl InitRequestCorrelation {
    /// Extracts optional `request_id` and `model_name` when `request` is [`WorkerRequest::Initialize`].
    #[must_use]
    pub(crate) fn from_request_json(request: &WorkerRequest, request_json: &str) -> Option<Self> {
        let WorkerRequest::Initialize { model_name, .. } = request else {
            return None;
        };
        let request_id = match serde_json::from_str::<InitializeCorrelationPeek>(request_json) {
            Ok(peek) => peek.request_id,
            Err(err) => {
                tracing::debug!(%err, "failed peeking optional request_id on initialize request");
                None
            }
        };
        Some(Self {
            request_id,
            model_name: model_name.clone(),
        })
    }
}

/// Serializes `resp` to JSON, attaching `request_id` and `model_name` when `resp` is
/// [`WorkerResponse::InitResult`] and `init_ctx` is present.
///
/// # Errors
/// Returns [`serde_json::Error`] if JSON serialization fails.
pub(crate) fn encode_worker_response_json(
    resp: &WorkerResponse,
    init_ctx: Option<&InitRequestCorrelation>,
) -> Result<String, serde_json::Error> {
    if let (WorkerResponse::InitResult { success, error }, Some(ctx)) = (resp, init_ctx) {
        return serde_json::to_string(&CorrelatedInitResultEnvelope {
            kind: WIRE_INIT_RESULT_TAG,
            success: *success,
            error: error.as_deref(),
            request_id: ctx.request_id,
            model_name: Some(ctx.model_name.as_str()),
        });
    }
    serde_json::to_string(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq, serde::Deserialize)]
    struct DecodedInitResult {
        #[serde(rename = "type")]
        kind: String,
        success: bool,
        error: Option<String>,
        #[serde(default)]
        request_id: Option<u64>,
        #[serde(default)]
        model_name: Option<String>,
    }

    #[test]
    fn init_result_envelope_carries_request_id_and_model_name_while_preserving_worker_response() {
        let req = WorkerRequest::Initialize {
            model_name: "org/model-a".to_owned(),
            max_context_length: Some(4096),
        };
        let raw_with_id = r#"{"type":"initialize","model_name":"org/model-a","max_context_length":4096,"request_id":42}"#;
        let ctx = InitRequestCorrelation::from_request_json(&req, raw_with_id)
            .expect("Initialize extracts correlation context");
        assert_eq!(ctx.request_id, Some(42));
        assert_eq!(ctx.model_name, "org/model-a");

        let ok_json = encode_worker_response_json(
            &WorkerResponse::InitResult {
                success: true,
                error: None,
            },
            Some(&ctx),
        )
        .expect("encode correlated success init_result");
        let decoded: DecodedInitResult =
            serde_json::from_str(&ok_json).expect("decode correlated success init_result");
        assert_eq!(
            decoded,
            DecodedInitResult {
                kind: WIRE_INIT_RESULT_TAG.to_owned(),
                success: true,
                error: None,
                request_id: Some(42),
                model_name: Some("org/model-a".to_owned()),
            }
        );
        // Backwards-compatible with WorkerResponse enum deserialization.
        let legacy: WorkerResponse =
            serde_json::from_str(&ok_json).expect("WorkerResponse still deserializes");
        assert_eq!(
            legacy,
            WorkerResponse::InitResult {
                success: true,
                error: None,
            }
        );

        // Legacy request without request_id omits request_id but still carries model_name.
        let raw_without_id =
            r#"{"type":"initialize","model_name":"org/model-a","max_context_length":null}"#;
        let legacy_ctx = InitRequestCorrelation::from_request_json(&req, raw_without_id)
            .expect("Initialize without request_id still extracts model_name");
        assert_eq!(legacy_ctx.request_id, None);
        let err_json = encode_worker_response_json(
            &WorkerResponse::InitResult {
                success: false,
                error: Some("LOAD_FAILED: OOM".to_owned()),
            },
            Some(&legacy_ctx),
        )
        .expect("encode legacy failure init_result");
        assert!(!err_json.contains("request_id"));
        let decoded_err: DecodedInitResult =
            serde_json::from_str(&err_json).expect("decode legacy failure init_result");
        assert_eq!(decoded_err.request_id, None);
        assert_eq!(decoded_err.model_name.as_deref(), Some("org/model-a"));
        assert!(!decoded_err.success);
        assert_eq!(decoded_err.error.as_deref(), Some("LOAD_FAILED: OOM"));
    }
}
