#![forbid(unsafe_code)]
//! Ollama chat, generate, ps, embed, create, copy, delete, and web tool wire DTOs.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{OllamaDuration, OllamaModelDetails, OllamaOptions, OllamaThinkValue};
use crate::api::dto::IncomingChatMessage;

/// Tool definition accepted by Ollama `/api/chat` and `/api/generate` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaToolDef {
    /// OpenAI/Ollama nested `{"type": "function", "function": {...}}` format.
    OpenAi(crate::api::dto::ChatCompletionTool),
    /// Direct `ToolSpec` `{"name": ..., "description": ..., "parameters": ...}` format.
    Direct(flm_tokenizer::chat_template::ToolSpec),
}

impl OllamaToolDef {
    /// Converts this [`OllamaToolDef`] into a [`flm_tokenizer::chat_template::ToolSpec`].
    #[must_use]
    pub fn to_tool_spec(&self) -> flm_tokenizer::chat_template::ToolSpec {
        match self {
            Self::OpenAi(tool) => flm_tokenizer::chat_template::ToolSpec::new(
                tool.function.name.clone(),
                tool.function
                    .description
                    .clone()
                    .unwrap_or_else(String::new),
                tool.function
                    .parameters
                    .clone()
                    .unwrap_or_else(flm_tokenizer::chat_template::ToolSpec::empty_parameters),
            ),
            Self::Direct(spec) => spec.clone(),
        }
    }
}

/// Tool call function payload in `OllamaChatMessage.tool_calls` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaToolCallFunction {
    /// Optional 0-based index of the tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    /// Name of the invoked function.
    pub name: String,
    /// Parsed JSON arguments object.
    pub arguments: serde_json::Value,
}

/// Tool call entry in `OllamaChatMessage.tool_calls` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaToolCall {
    /// Optional tool call identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional tool call type (`"function"`).
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    /// Function call details.
    pub function: OllamaToolCallFunction,
}

/// Individual conversation message in Ollama chat requests and responses.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OllamaChatMessage {
    /// Role identifier (e.g. `"user"`, `"assistant"`, `"system"`).
    pub role: String,
    /// Text content of the message.
    #[serde(default)]
    pub content: String,
    /// Optional thinking / reasoning trace (`L106.C.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Optional parsed tool calls (`L106.C.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OllamaToolCall>>,
    /// Optional attached images in base64 format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
}

/// Request payload for `POST /api/chat`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct OllamaChatRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation message sequence.
    #[serde(default)]
    pub messages: Vec<IncomingChatMessage>,
    /// Whether to stream responses using NDJSON.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Thinking control (`bool` or `"low"|"medium"|"high"`, `L106.C.2`).
    #[serde(default)]
    pub think: Option<OllamaThinkValue>,
    /// Tool definitions exposed to the model (`L106.C.2`).
    #[serde(default)]
    pub tools: Option<Vec<OllamaToolDef>>,
    /// Target output format (e.g. `"json"` or JSON Schema).
    #[serde(default)]
    pub format: Option<serde_json::Value>,
    /// Optional generation options.
    #[serde(default)]
    pub options: Option<OllamaOptions>,
    /// Session keep-alive duration (`0` unloads model, `> 0` warms/loads model, `L106.C.2`).
    #[serde(default)]
    pub keep_alive: Option<OllamaDuration>,
    /// Optional per-request `LoRA` adapter overrides (`[{"id": ..., "scale": ...}]`, `L185.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
}

/// Response chunk/frame for `POST /api/chat` (streaming NDJSON or non-streaming JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaChatResponse {
    /// Model name used for generation.
    pub model: String,
    /// ISO 8601 timestamp of generation.
    pub created_at: String,
    /// Incremental or complete assistant message.
    pub message: OllamaChatMessage,
    /// Reason generation completed, if finished.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    /// Whether generation has finished.
    pub done: bool,
    /// Total request duration in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    /// Model load duration in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    /// Number of tokens evaluated in the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<usize>,
    /// Duration spent evaluating prompt in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    /// Number of tokens generated in completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<usize>,
    /// Duration spent generating tokens in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

/// Request payload for `POST /api/generate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OllamaGenerateRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Input prompt text.
    #[serde(default)]
    pub prompt: String,
    /// Optional system instruction override.
    #[serde(default)]
    pub system: Option<String>,
    /// Optional prompt template override.
    #[serde(default)]
    pub template: Option<String>,
    /// Whether to stream responses using NDJSON.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Thinking control (`bool` or `"low"|"medium"|"high"`, `L106.C.2`).
    #[serde(default)]
    pub think: Option<OllamaThinkValue>,
    /// Tool definitions (`L106.C.2`).
    #[serde(default)]
    pub tools: Option<Vec<OllamaToolDef>>,
    /// If true, disables prompt templating.
    #[serde(default)]
    pub raw: Option<bool>,
    /// Optional generation options.
    #[serde(default)]
    pub options: Option<OllamaOptions>,
    /// Session keep-alive duration (`0` unloads model, `> 0` warms/loads model, `L106.C.2`).
    #[serde(default)]
    pub keep_alive: Option<OllamaDuration>,
    /// Optional per-request `LoRA` adapter overrides (`[{"id": ..., "scale": ...}]`, `L185.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
}

/// Response chunk/frame for `POST /api/generate` (streaming NDJSON or non-streaming JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaGenerateResponse {
    /// Model name used for generation.
    pub model: String,
    /// ISO 8601 timestamp of generation.
    pub created_at: String,
    /// Incremental or complete generated text.
    pub response: String,
    /// Optional extracted thinking trace (`L106.C.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Reason generation completed, if finished.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    /// Whether generation has finished.
    pub done: bool,
    /// Total request duration in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    /// Model load duration in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    /// Number of tokens evaluated in the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<usize>,
    /// Duration spent evaluating prompt in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    /// Number of tokens generated in completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<usize>,
    /// Duration spent generating tokens in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

/// Streaming MoE runtime telemetry exposed by `GET /api/ps` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaStreamingMoeTelemetry {
    /// Active streaming execution class (e.g. `"E3b_ActiveSetSlotPool"`).
    pub execution_class: String,
    /// Out-of-core SSD expert checkpoint bytes (e.g. `17.98 GB`).
    pub disk_expert_bytes: u64,
    /// Resident hot/warm `SlotPool` capacity in bytes.
    pub slot_pool_bytes: u64,
    /// Current resident peak RSS bytes (`1–2.5 GB` envelope).
    pub peak_rss_bytes: u64,
    /// Expert cache hit rate in `[0.0, 1.0]`.
    pub expert_cache_hit_rate: f64,
    /// Prerouter multi-step lookahead hit rate in `[0.0, 1.0]`.
    pub prerouter_hit_rate: f64,
    /// Currently attached unmerged `LoRA` adapters.
    pub active_lora_adapters: Vec<String>,
}

/// Running or parked model entry in `GET /api/ps` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaPsModelEntry {
    /// Model name with tag.
    pub name: String,
    /// Model identifier.
    pub model: String,
    /// On-disk checkpoint size in bytes (e.g. `19.4 GB` for `edge0-35b`).
    pub size: u64,
    /// Resident RAM/VRAM budget in bytes (trunk + `SlotPool` + MLA KV, e.g. `1.42 GB`).
    pub size_vram: u64,
    /// Digest string.
    pub digest: String,
    /// Architectural details.
    pub details: OllamaModelDetails,
    /// Expiration timestamp.
    pub expires_at: String,
    /// Configured context length.
    pub context_length: usize,
    /// Out-of-core MoE streaming telemetry (`L106.C.2`).
    pub streaming_moe: OllamaStreamingMoeTelemetry,
}

/// Response payload for `GET /api/ps` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaPsResponse {
    /// Running / parked models.
    pub models: Vec<OllamaPsModelEntry>,
}

/// Input specification for `POST /api/embed` (`L106.C.2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaEmbedInput {
    /// Single string to embed.
    Single(String),
    /// Batch of strings to embed.
    Batch(Vec<String>),
}

/// Request payload for `POST /api/embed` (`L106.C.2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaEmbedRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Input text or array of texts (`input` or legacy `prompt`).
    #[serde(alias = "prompt")]
    pub input: OllamaEmbedInput,
    /// Whether to truncate inputs exceeding context window.
    #[serde(default)]
    pub truncate: Option<bool>,
    /// Optional output dimensionality.
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Optional keep-alive duration.
    #[serde(default)]
    pub keep_alive: Option<OllamaDuration>,
}

/// Response payload for `POST /api/embed` (`L106.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaEmbedResponse {
    /// Model name.
    pub model: String,
    /// Array of L2-normalized embedding vectors.
    pub embeddings: Vec<Vec<f32>>,
    /// Legacy single-vector field for `POST /api/embeddings` compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Total duration in nanoseconds.
    pub total_duration: u64,
    /// Load duration in nanoseconds.
    pub load_duration: u64,
    /// Total prompt tokens evaluated.
    pub prompt_eval_count: usize,
}

/// Exemplar conversation turn compiled from a `Modelfile` `MESSAGE <role> <content>` directive (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelfileMessageDto {
    /// Message speaker role (`"system"`, `"user"`, `"assistant"`).
    pub role: String,
    /// Message content text.
    pub content: String,
}

/// Request payload for `POST /api/create` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OllamaCreateRequest {
    /// Target model alias name (`name` or `model`).
    #[serde(default)]
    pub name: Option<String>,
    /// Target model alias (`model`).
    #[serde(default)]
    pub model: Option<String>,
    /// Optional complete `Modelfile` source text (`FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `ADAPTER`, `LICENSE`, `MESSAGE`).
    #[serde(default)]
    pub modelfile: Option<String>,
    /// Optional structured `FROM` base model or checkpoint path override.
    #[serde(default)]
    pub from: Option<String>,
    /// Optional structured `SYSTEM` prompt override.
    #[serde(default)]
    pub system: Option<String>,
    /// Optional structured `TEMPLATE` override.
    #[serde(default)]
    pub template: Option<String>,
    /// Optional structured `LICENSE` text override.
    #[serde(default)]
    pub license: Option<String>,
    /// Optional structured `ADAPTER` (`LoRA`) path override.
    #[serde(default)]
    pub adapter: Option<String>,
    /// Optional structured `QUANTIZE` target override.
    #[serde(default)]
    pub quantize: Option<String>,
    /// Optional structured `PARAMETER` key-value map.
    #[serde(default)]
    pub parameters: Option<HashMap<String, serde_json::Value>>,
    /// Optional structured exemplar `MESSAGE` list.
    #[serde(default)]
    pub messages: Option<Vec<ModelfileMessageDto>>,
    /// Optional explicit underlying GGUF/SafeTensors blob file path for shared-blob lifecycle tracking.
    #[serde(default, alias = "path")]
    pub blob_path: Option<String>,
    /// Optional streaming flag (`false` returns a single JSON object).
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Response payload for `POST /api/create` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaCreateResponse {
    /// Creation status (`"success"`).
    pub status: String,
    /// Registered model alias name.
    pub model: String,
    /// Base model or checkpoint path from `FROM`.
    pub from: String,
    /// Compiled `SYSTEM` prompt, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Compiled `TEMPLATE`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// Compiled `PARAMETER` key-value pairs.
    #[serde(default)]
    pub parameters: HashMap<String, String>,
    /// Compiled `ADAPTER` path, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// Compiled `QUANTIZE` target, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantize: Option<String>,
    /// Compiled `LICENSE` text, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Compiled `MESSAGE` exemplar turns.
    #[serde(default)]
    pub messages: Vec<ModelfileMessageDto>,
    /// Deterministic manifest/blob digest (`sha256:...`).
    pub digest: String,
}

/// Request payload for `POST /api/copy` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OllamaCopyRequest {
    /// Source model alias or tag name.
    #[serde(default)]
    pub source: String,
    /// Destination model alias or tag name.
    #[serde(default)]
    pub destination: String,
}

/// Response payload for `POST /api/copy` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaCopyResponse {
    /// Copy status (`"success"`).
    pub status: String,
    /// Canonical source model tag.
    pub source: String,
    /// Canonical destination model tag.
    pub destination: String,
    /// Shared underlying blob/manifest digest (`sha256:...`).
    pub digest: String,
    /// Number of aliases currently sharing the underlying blob/digest.
    pub shared_blob_refs: usize,
}

/// Request payload for `DELETE /api/delete` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OllamaDeleteRequest {
    /// Model alias or tag to remove (`name` or `model`).
    #[serde(default, alias = "model")]
    pub name: String,
}

/// Response payload for `DELETE /api/delete` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaDeleteResponse {
    /// Deletion status (`"deleted"`).
    pub status: String,
    /// Removed model alias/tag name.
    pub name: String,
    /// Always `true` when the alias was removed.
    pub deleted: bool,
    /// Whether the underlying GGUF/SafeTensors blob file was unlinked from disk (`false` when still referenced by another tag).
    pub blob_unlinked: bool,
    /// Number of remaining tags still referencing the same underlying blob/digest.
    pub remaining_blob_refs: usize,
}

/// Request payload for policy-gated `POST /api/experimental/web_search` (`docs/design/llama_cpp_parity.md` §6.1, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OllamaWebSearchRequest {
    /// Search query string.
    #[serde(default)]
    pub query: String,
    /// Optional maximum number of results (`max_results` or `limit`, default `5`).
    #[serde(default, alias = "limit")]
    pub max_results: Option<usize>,
}

/// Single search hit in [`OllamaWebSearchResponse`] (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaWebSearchResultItem {
    /// Result page title.
    pub title: String,
    /// Canonical page URL.
    pub url: String,
    /// Extracted snippet/content.
    pub content: String,
}

/// Response payload for `POST /api/experimental/web_search` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaWebSearchResponse {
    /// Sanitized search query.
    pub query: String,
    /// Search result items.
    pub results: Vec<OllamaWebSearchResultItem>,
}

/// Request payload for policy-gated `POST /api/experimental/web_fetch` (`docs/design/llama_cpp_parity.md` §6.1, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OllamaWebFetchRequest {
    /// Target URL to fetch.
    #[serde(default)]
    pub url: String,
    /// Optional response byte cap.
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Response payload for `POST /api/experimental/web_fetch` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaWebFetchResponse {
    /// Fetched URL.
    pub url: String,
    /// Extracted page title.
    pub title: String,
    /// Extracted page text / markdown content.
    pub content: String,
    /// Discovered hyperlinks on the page.
    #[serde(default)]
    pub links: Vec<String>,
}
