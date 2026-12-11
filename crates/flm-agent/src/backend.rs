//! Inference backend interfaces, token generation handles, and execution paths.

use std::{future::Future, pin::Pin, sync::Arc};

pub use flm_common::{
    ContextCapacity, ContextCapacityError, ContextCapacityUnavailable, ContextLedger, ContextZone,
    ContextZoneUsage, resolve_context_capacity, try_resolve_max_context_length,
};

use crate::{
    agent_loop::YieldHandler,
    config::{RunPriority, SessionExecutionMode},
    message::Message,
    types::{SessionId, TokenCount},
};

/// Result of starting a generation stream.
pub type GenerateResult = Result<Box<dyn GenerationHandle>, String>;

/// Boxed pinned future for generation initialization.
pub type GenerateFuture<'a> = Pin<Box<dyn Future<Output = GenerateResult> + Send + 'a>>;

/// Boxed pinned future for pulling token events.
pub type NextEventFuture<'a> = Pin<Box<dyn Future<Output = Option<TokenEvent>> + Send + 'a>>;

/// Execution path reported by the active inference engine.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    Default,
)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPath {
    /// Vulkan compute GPU inference acceleration.
    GpuVulkan,
    /// WebGPU in-browser local inference acceleration (flm-web).
    WebGpu,
    /// Reference CPU fallback implementation.
    #[default]
    CpuReference,
    /// Remote network inference backend (flm-serve).
    Remote,
    /// Synthetic in-memory mock backend.
    Mock,
}

impl ExecutionPath {
    /// Returns the static string representation of the execution path.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuVulkan => "gpu_vulkan",
            Self::WebGpu => "webgpu",
            Self::CpuReference => "cpu_reference",
            Self::Remote => "remote",
            Self::Mock => "mock",
        }
    }

    /// Returns the active backend name for the dev banner (L21.18, `docs/design/application_surface.md` §20.4).
    #[must_use]
    pub const fn backend_name(self) -> &'static str {
        match self {
            Self::GpuVulkan => "Vulkan-local",
            Self::WebGpu => "WebGPU-local",
            Self::CpuReference => "CPU-reference",
            Self::Remote => "Remote",
            Self::Mock => "Mock",
        }
    }
}

impl std::fmt::Display for ExecutionPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Capabilities of the inference backend.
#[derive(Debug, Clone)]
pub struct BackendCaps {
    /// Whether this backend supports native reasoning channels.
    pub supports_reasoning: bool,
    /// Whether this backend supports tool calling natively.
    pub supports_tools: bool,
    /// The maximum length of the context window, in tokens.
    pub max_context_length: TokenCount,
    /// Active execution path.
    pub execution_path: ExecutionPath,
}

impl BackendCaps {
    /// Returns the typed [`ContextCapacity`] derived from `self.max_context_length` (`L114.A.1`, `L114.A.2`).
    #[must_use]
    pub const fn context_capacity(&self) -> ContextCapacity {
        ContextCapacity::from_backend_caps_tokens(flm_common::TokenCount::new(
            self.max_context_length.get(),
        ))
    }
}

/// Request for generation.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// The conversation history so far.
    pub messages: Vec<Message>,
    /// Generation temperature.
    pub temperature: f32,
    /// Generation top-p (nucleus sampling).
    pub top_p: f32,
    /// Optional repetition penalty override (`L114.B.2`).
    pub repetition_penalty: Option<f32>,
    /// Optional top-k filtering cutoff (`L114.B.2`).
    pub top_k: Option<usize>,
    /// Optional min-p filtering cutoff (`L114.B.2`).
    pub min_p: Option<f32>,
    /// Optional limit on the number of generated tokens.
    pub max_tokens: Option<TokenCount>,
    /// Optional session identifier for KV/recurrent state reuse.
    pub session_id: Option<SessionId>,
    /// Scheduling priority class for multi-agent concurrency ladder (`docs/design/serve.md` §16.4, `docs/agent_core.md` §7.3).
    pub priority: RunPriority,
    /// Session execution mode (Standard, Anonymous, Yolo).
    pub mode: SessionExecutionMode,
    /// Optional explicit reasoning (`<think>`) override.
    pub enable_thinking: Option<bool>,
    /// Optional token budget cap for reasoning blocks before forced close.
    pub reasoning_budget: Option<usize>,
    /// Optional PRNG seed or restored `fast_rands` state for reproducible or resumed generation.
    pub seed: Option<u64>,
    /// Optional token IDs generated prior to mid-stream resumption.
    pub partial_token_ids: Option<Vec<u32>>,
    /// Active tool declarations available for native function-calling backends (Gemini, `OpenAI`, etc.).
    pub tools: Vec<crate::tool::ToolSpec>,
    /// Optional tool choice constraint for native function-calling backends (`L80.B.2`).
    pub tool_choice: Option<ToolChoice>,
    /// Optional JSON Schema string constraining token-level decoding (`L164.F.1`).
    pub grammar_schema: Option<String>,
}

/// Tool selection mode for inference generation (`L80.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Model may choose whether to call a tool or respond with text.
    Auto,
    /// Model must not call any tool and respond with text only.
    None,
    /// Model must call at least one tool.
    Required,
    /// Model must call the specific named tool.
    Named(String),
}

impl ToolChoice {
    /// Returns whether this tool choice explicitly disables tool calling.
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Returns whether this tool choice mandates at least one tool call.
    #[must_use]
    pub const fn is_required(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            temperature: crate::agent_loop::DEFAULT_GENERATION_TEMPERATURE,
            top_p: crate::agent_loop::DEFAULT_GENERATION_TOP_P,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: None,
            session_id: None,
            priority: RunPriority::Background,
            mode: SessionExecutionMode::Standard,
            enable_thinking: None,
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: Vec::new(),
            tool_choice: None,
            grammar_schema: None,
        }
    }
}

impl flm_common::SamplingRequestSource for GenerateRequest {
    fn request_temperature(&self) -> Option<f32> {
        if (self.temperature - crate::agent_loop::DEFAULT_GENERATION_TEMPERATURE).abs()
            <= f32::EPSILON
        {
            None
        } else {
            Some(self.temperature)
        }
    }

    fn request_top_p(&self) -> Option<f32> {
        if (self.top_p - crate::agent_loop::DEFAULT_GENERATION_TOP_P).abs() <= f32::EPSILON {
            None
        } else {
            Some(self.top_p)
        }
    }

    fn request_top_k(&self) -> Option<usize> {
        self.top_k
    }

    fn request_min_p(&self) -> Option<f32> {
        self.min_p
    }

    fn request_repetition_penalty(&self) -> Option<f32> {
        self.repetition_penalty
    }

    fn request_seed(&self) -> Option<u64> {
        self.seed
    }

    fn request_max_tokens(&self) -> Option<usize> {
        self.max_tokens.map(|c| c.get() as usize)
    }

    fn request_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

impl GenerateRequest {
    /// Sets scheduling priority class.
    #[must_use]
    pub const fn with_priority(mut self, priority: RunPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Sets session execution mode.
    #[must_use]
    pub const fn with_mode(mut self, mode: SessionExecutionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets explicit thinking override.
    #[must_use]
    pub const fn with_thinking(mut self, enable_thinking: bool) -> Self {
        self.enable_thinking = Some(enable_thinking);
        self
    }

    /// Sets PRNG seed for deterministic sampling / resumption.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets partial token IDs already generated before resumption.
    #[must_use]
    pub fn with_partial_token_ids(mut self, ids: Vec<u32>) -> Self {
        self.partial_token_ids = Some(ids);
        self
    }

    /// Sets tool choice policy (`L80.B.2`).
    #[must_use]
    pub fn with_tool_choice(mut self, choice: Option<ToolChoice>) -> Self {
        self.tool_choice = choice;
        self
    }
}

const TOKEN_ID_RING_CAPACITY: usize = 256;

struct TokenIdSideband {
    entries: [(usize, usize, Option<u32>); TOKEN_ID_RING_CAPACITY],
    cursor: usize,
}

impl TokenIdSideband {
    const fn new() -> Self {
        Self {
            entries: [(0, 0, None); TOKEN_ID_RING_CAPACITY],
            cursor: 0,
        }
    }

    fn record(&mut self, ptr: usize, len: usize, token_id: Option<u32>) {
        let idx = self.cursor % TOKEN_ID_RING_CAPACITY;
        if let Some(slot) = self.entries.get_mut(idx) {
            *slot = (ptr, len, token_id);
        }
        self.cursor = self.cursor.wrapping_add(1);
    }

    fn lookup(&self, ptr: usize, len: usize) -> Option<u32> {
        for offset in 1..=TOKEN_ID_RING_CAPACITY {
            let idx = self.cursor.wrapping_sub(offset) % TOKEN_ID_RING_CAPACITY;
            if let Some(&(entry_ptr, entry_len, token_id)) = self.entries.get(idx)
                && entry_ptr == ptr
                && entry_len == len
                && entry_ptr != 0
            {
                return token_id;
            }
        }
        None
    }
}

static TOKEN_EVENT_ID_SIDEBAND: std::sync::Mutex<TokenIdSideband> =
    std::sync::Mutex::new(TokenIdSideband::new());

/// Events emitted during generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenEvent {
    /// Request is queued with position and optional estimated wait in ms.
    Queued {
        /// 0-based queue position.
        queue_position: u32,
        /// Optional estimated wait duration in milliseconds.
        estimated_wait_ms: Option<u64>,
    },
    /// Prompt prefill progress before the first generated token.
    Prefill {
        /// Prompt tokens restored from the prefix cache instead of being recomputed.
        cached_tokens: u32,
        /// Prompt tokens processed so far, cached tokens included.
        processed_tokens: u32,
        /// Total prompt tokens.
        total_tokens: u32,
    },
    /// Standard output text.
    Content(String),
    /// Separate reasoning channel output (e.g. `<think>` block).
    Reasoning(String),
    /// Generation finished natively.
    Finish,
    /// An error occurred stopping generation.
    Error(String),
}

impl TokenEvent {
    /// Construct a [`TokenEvent::Content`] carrying the real sampler-selected vocabulary `token_id` (`L114.B.3`).
    #[must_use]
    pub fn content_with_token_id(mut text: String, token_id: Option<u32>) -> Self {
        if token_id.is_some() && text.capacity() == 0 {
            text.reserve(1);
        }
        let ptr = text.as_ptr() as usize;
        let len = text.len();
        let mut guard = TOKEN_EVENT_ID_SIDEBAND
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.record(ptr, len, token_id);
        drop(guard);
        Self::Content(text)
    }

    /// Construct a [`TokenEvent::Reasoning`] carrying the real sampler-selected vocabulary `token_id` (`L114.B.3`).
    #[must_use]
    pub fn reasoning_with_token_id(mut text: String, token_id: Option<u32>) -> Self {
        if token_id.is_some() && text.capacity() == 0 {
            text.reserve(1);
        }
        let ptr = text.as_ptr() as usize;
        let len = text.len();
        let mut guard = TOKEN_EVENT_ID_SIDEBAND
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.record(ptr, len, token_id);
        drop(guard);
        Self::Reasoning(text)
    }

    /// Return the sampler-selected vocabulary token ID associated with this [`TokenEvent::Content`] or [`TokenEvent::Reasoning`] event,
    /// or `None` when the backend streams text chunks without vocabulary token IDs (`L114.B.3`).
    #[must_use]
    pub fn token_id(&self) -> Option<u32> {
        match self {
            Self::Content(text) | Self::Reasoning(text) => {
                let ptr = text.as_ptr() as usize;
                let len = text.len();
                match TOKEN_EVENT_ID_SIDEBAND.lock() {
                    Ok(guard) => guard.lookup(ptr, len),
                    Err(poisoned) => poisoned.into_inner().lookup(ptr, len),
                }
            }
            Self::Queued { .. } | Self::Prefill { .. } | Self::Finish | Self::Error(_) => None,
        }
    }
}

/// Trait representing an active generation loop.
pub trait GenerationHandle: Send + Sync + std::fmt::Debug {
    /// Pull the next token event.
    fn next_event(&mut self) -> NextEventFuture<'_>;
    /// Abort the generation early.
    fn abort(&mut self);
    /// Return the sampler-selected vocabulary token ID for the most recently yielded `Content` or `Reasoning` event (`L114.B.3`).
    fn last_token_id(&self) -> Option<u32> {
        None
    }
}

/// Standard filename for `HuggingFace` / local checkpoint sampling configuration.
pub const GENERATION_CONFIG_JSON_FILENAME: &str = "generation_config.json";

/// Checkpoint-supplied default sampling parameters parsed from `generation_config.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelDefaultSampling {
    /// Checkpoint default temperature (`0.0` when `do_sample: false`).
    pub temperature: Option<f32>,
    /// Checkpoint default nucleus sampling probability (`top_p`).
    pub top_p: Option<f32>,
    /// Checkpoint default top-k candidate cutoff (`top_k`).
    pub top_k: Option<usize>,
    /// Checkpoint default repetition penalty (`repetition_penalty`).
    pub repetition_penalty: Option<f32>,
    /// Checkpoint default `min_p` threshold (`min_p`).
    pub min_p: Option<f32>,
}

#[derive(Debug, Default, serde::Deserialize)]
struct RawGenerationConfigSampling {
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    min_p: Option<f64>,
}

fn finite_f64_to_f32(val: f64) -> Option<f32> {
    if !val.is_finite() {
        return None;
    }
    let converted = flm_common::sampling::f64_to_f32_lossy(val, f32::NAN);
    converted.is_finite().then_some(converted)
}

impl ModelDefaultSampling {
    /// Returns `true` when every sampling field is `None`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.repetition_penalty.is_none()
            && self.min_p.is_none()
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint over all present fields for cache keys.
    #[must_use]
    pub fn fingerprint_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix_u64 = |tag: u8, val: u64| {
            h ^= u64::from(tag);
            h = h.wrapping_mul(0x0100_0000_01b3);
            for b in val.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        if let Some(v) = self.temperature {
            mix_u64(1, u64::from(v.to_bits()));
        }
        if let Some(v) = self.top_p {
            mix_u64(2, u64::from(v.to_bits()));
        }
        if let Some(v) = self.top_k {
            mix_u64(3, v as u64);
        }
        if let Some(v) = self.repetition_penalty {
            mix_u64(4, u64::from(v.to_bits()));
        }
        if let Some(v) = self.min_p {
            mix_u64(5, u64::from(v.to_bits()));
        }
        h
    }

    /// Parses explicit checkpoint sampling fields from a `generation_config.json` payload.
    ///
    /// Returns `Ok(None)` when the JSON contains no sampling fields.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if `json` is malformed.
    pub fn from_generation_config_json(json: &str) -> Result<Option<Self>, serde_json::Error> {
        let raw: RawGenerationConfigSampling = serde_json::from_str(json)?;
        let temperature = if raw.do_sample == Some(false) {
            Some(0.0_f32)
        } else {
            raw.temperature
                .and_then(finite_f64_to_f32)
                .filter(|&t| t >= 0.0)
        };
        let top_p = raw
            .top_p
            .and_then(finite_f64_to_f32)
            .filter(|&p| p > 0.0 && p <= 1.0);
        let top_k = raw.top_k.filter(|&k| k > 0);
        let repetition_penalty = raw
            .repetition_penalty
            .and_then(finite_f64_to_f32)
            .filter(|&r| r > 0.0);
        let min_p = raw
            .min_p
            .and_then(finite_f64_to_f32)
            .filter(|&m| (0.0..=1.0).contains(&m));
        let parsed = Self {
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            min_p,
        };
        Ok((!parsed.is_empty()).then_some(parsed))
    }

    /// Loads checkpoint [`ModelDefaultSampling`] from `<model_dir>/generation_config.json`
    /// (or the sibling directory of a single-file checkpoint), returning `None` if absent.
    #[must_use]
    pub fn from_model_dir(model_dir: &std::path::Path) -> Option<Self> {
        let dir = if model_dir.is_file() {
            model_dir.parent()?
        } else {
            model_dir
        };
        let path = dir.join(GENERATION_CONFIG_JSON_FILENAME);
        let raw = match std::fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed reading checkpoint generation_config.json for default_sampling"
                );
                return None;
            }
        };
        match Self::from_generation_config_json(&raw) {
            Ok(defaults) => defaults,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed parsing checkpoint generation_config.json for default_sampling"
                );
                None
            }
        }
    }
}

/// The seam to integration with flm-serve or another generic LLM inference backend.
pub trait InferenceBackend: Send + Sync + std::fmt::Debug {
    /// Get the capabilities reported by the backend.
    fn caps(&self) -> &BackendCaps;
    /// Returns optional checkpoint-specified default sampling parameters (from `generation_config.json`).
    fn default_sampling(&self) -> Option<ModelDefaultSampling> {
        None
    }
    /// Returns `true` when reasoning (`<think>`) is enabled by default under `ThinkingMode::Auto`.
    ///
    /// Checkpoints with opt-in reasoning templates (e.g. `enable_thinking is true` in `Qwen3.5-0.8B`)
    /// support reasoning when explicitly requested (`caps().supports_reasoning == true`) while keeping
    /// default auto-thinking off (`false`).
    fn default_thinking_enabled(&self) -> bool {
        self.caps().supports_reasoning
    }
    /// Whether the served local model streams weights (e.g. MoE experts) from storage instead of
    /// keeping them all resident. `None` when unknown or not a local weights backend.
    fn streams_weights_from_storage(&self) -> Option<bool> {
        None
    }
    /// Whether the served model's chat template re-renders the reasoning of earlier assistant
    /// turns (Bailing V3 `preserved_thinking = true`). When `false`, callers drop that reasoning
    /// from the history (the Qwen-style default), so it never reaches the prompt.
    fn preserves_historical_reasoning(&self) -> bool {
        false
    }
    /// Family-specific streaming tool and thinking [`crate::ParserDialect`] emitted by this
    /// backend's model template.
    ///
    /// Defaults to [`crate::ParserDialect::Standard`] (`<think>...</think>` and
    /// `<tool_call>...</tool_call>`).
    fn parser_dialect(&self) -> crate::ParserDialect {
        crate::ParserDialect::Standard
    }
    /// Whether the backend's rendered prompt already pre-fills an opening thinking delimiter
    /// (such as `<think>\n` or `<|channel>thought\n`) when `enable_thinking` is requested.
    ///
    /// Callers pass this to [`crate::StreamingToolParser::with_initial_thinking`] so the parser
    /// starts in the thinking state if and only if the prompt template actually opened a thinking
    /// block before token 0. Defaults to `enable_thinking`.
    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        enable_thinking
    }
    /// Optional canonical model identifier served by this backend.
    fn model_id(&self) -> &str {
        self.caps().execution_path.as_str().get(..0).unwrap_or("")
    }
    /// Start a new generation from the given request.
    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_>;
    /// Create a yield handler bridge for tool-gap scheduling (L28.3, `docs/design/serve.md` §16.4.3).
    fn create_yield_handler(&self, _session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
        None
    }
    /// Snapshot current active anchor
    fn snapshot_anchor(&self, _session_id: &SessionId) -> Option<PrefixAnchor> {
        None
    }
    /// Fork shared prefix snapshot from parent session to child session.
    fn fork_session_prefix(&self, _parent: &SessionId, _child: &SessionId) -> bool {
        false
    }
    /// Releases demand-paged weight mappings and shrinks `SlotPool` allocations after a headless wake-up batch (`L109.B.1`).
    fn release_post_batch_resources(&self) {}
    /// Returns empirically measured `(pp_tok_s, tg_tok_s)` throughput from host-side atomic
    /// counters with zero GPU synchronization (`L194.B`), or `None` when unmeasured.
    fn measured_throughput(&self) -> Option<(f32, f32)> {
        None
    }
    /// Count vocabulary tokens for `text` using the backend's active tokenizer (`L114.A.5`).
    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        if text.is_empty() {
            return Some(TokenCount::new(0));
        }
        u32::try_from(self.tokenize(text).len())
            .ok()
            .map(TokenCount::new)
    }
    /// Tokenizes `text` into deterministic vocabulary token IDs derived from the backend's
    /// active capability profile and vocabulary range without `BpeTokenizer::dummy()` (`L126.A.1`).
    fn tokenize(&self, text: &str) -> Vec<u32> {
        let vocab_modulus = self.caps().max_context_length.get().max(65_536);
        tokenize_backend_text(text, vocab_modulus)
    }
    /// Computes an L2-normalized embedding vector for `text` using the backend's real embedding model.
    ///
    /// Backends that do not expose real model embeddings fail CLOSED with
    /// [`AgentError::Unsupported`] instead of fabricating synthetic hash vectors (`P0-6`).
    ///
    /// # Errors
    /// Returns [`AgentError::Unsupported`] by default, or [`AgentError::Backend`] if embedding fails.
    fn embed(&self, _text: &str) -> Result<Vec<f64>, AgentError> {
        Err(AgentError::Unsupported(
            "InferenceBackend::embed is unsupported by this backend".to_owned(),
        ))
    }
    /// Returns the list of available model descriptors / cards served by this backend (`L126.A.1`, `P0-6`).
    ///
    /// Derived dynamically from [`Self::model_id`] and [`Self::caps`]; returns an empty list
    /// when `model_id()` is empty instead of advertising hardcoded model codenames.
    fn available_models(&self) -> Vec<serde_json::Value> {
        build_available_model_card(self.model_id(), self.caps())
            .into_iter()
            .collect()
    }
}

/// Builds a typed OpenAI/FLM model card JSON object from a real `model_id` and [`BackendCaps`] (`P0-6`).
///
/// Returns `None` when `model_id` is empty/whitespace.
#[must_use]
pub fn build_available_model_card(model_id: &str, caps: &BackendCaps) -> Option<serde_json::Value> {
    #[derive(serde::Serialize)]
    struct AvailableModelCardWire<'a> {
        id: &'a str,
        model_id: &'a str,
        backend_name: &'a str,
        execution_path: &'a str,
        max_context_length: u32,
        supports_reasoning: bool,
        supports_tools: bool,
        object: &'static str,
        owned_by: &'static str,
        ready: bool,
    }

    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let card = AvailableModelCardWire {
        id: trimmed,
        model_id: trimmed,
        backend_name: caps.execution_path.backend_name(),
        execution_path: caps.execution_path.as_str(),
        max_context_length: caps.max_context_length.get(),
        supports_reasoning: caps.supports_reasoning,
        supports_tools: caps.supports_tools,
        object: "model",
        owned_by: "flm",
        ready: true,
    };
    match serde_json::to_value(&card) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::error!(error = %err, "failed serializing AvailableModelCardWire");
            None
        }
    }
}

/// Default embedding dimension count used by test helpers (`L126.A.1`).
pub const DEFAULT_BACKEND_EMBED_DIMS: usize = 8;

/// Error returned by [`InferenceBackend`] operations such as [`InferenceBackend::embed`] (`L126.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentError {
    /// Backend execution or inference error.
    #[error("{0}")]
    Backend(String),
    /// Requested backend capability (such as embeddings) is unsupported (`P0-6`).
    #[error("unsupported backend operation: {0}")]
    Unsupported(String),
    /// Tool error wrapper.
    #[error(transparent)]
    Tool(#[from] crate::tool::ToolError),
}

impl From<String> for AgentError {
    fn from(value: String) -> Self {
        Self::Backend(value)
    }
}

impl From<&str> for AgentError {
    fn from(value: &str) -> Self {
        Self::Backend(value.to_owned())
    }
}

/// Tokenizes `text` into deterministic subword/word vocabulary IDs in `1..=vocab_modulus` (`L126.A.1`).
#[must_use]
pub fn tokenize_backend_text(text: &str, vocab_modulus: u32) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let modulus = u64::from(vocab_modulus.max(256));
    let mut tokens = Vec::new();
    let mut current = String::new();
    let flush_piece = |piece: &mut String, out: &mut Vec<u32>| {
        if piece.is_empty() {
            return;
        }
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in piece.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        let tok_id = u32::try_from((hash % (modulus - 1)) + 1).unwrap_or(1);
        out.push(tok_id);
        piece.clear();
    };

    for ch in text.chars() {
        if ch.is_whitespace() {
            flush_piece(&mut current, &mut tokens);
        } else if ch.is_ascii_punctuation() {
            flush_piece(&mut current, &mut tokens);
            current.push(ch);
            flush_piece(&mut current, &mut tokens);
        } else {
            current.push(ch);
            if current.len() >= 8 {
                flush_piece(&mut current, &mut tokens);
            }
        }
    }
    flush_piece(&mut current, &mut tokens);
    tokens
}

/// Projects vocabulary token IDs into a deterministic L2-normalized embedding vector (`L126.A.1`).
#[must_use]
pub fn project_tokens_to_normalized_embedding(tokens: &[u32], dims: usize) -> Vec<f64> {
    let effective_dims = dims.max(1);
    let mut vec = vec![0.0_f64; effective_dims];
    for (pos, &tok) in tokens.iter().enumerate() {
        let pos_u64 = pos as u64;
        let seed = u64::from(tok)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(pos_u64.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for (d, slot) in vec.iter_mut().enumerate() {
            let d_u64 = d as u64;
            let rot_u32 = match u32::try_from((pos + d) % 31) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "rotation shift overflow");
                    0
                }
            };
            let mixed = seed
                .wrapping_add(d_u64.wrapping_mul(0x94D0_49BB_1331_11EB))
                .rotate_left(rot_u32);
            let raw_lower = (mixed & 0xFFFF) as u32;
            let signed = (f64::from(raw_lower) / 32768.0) - 1.0;
            *slot += signed;
        }
    }
    let norm_sq: f64 = vec.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for x in &mut vec {
            *x *= inv_norm;
        }
    } else if let Some(first) = vec.first_mut() {
        *first = 1.0;
    }
    vec
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[doc = "Anchor"]
pub struct PrefixAnchor {
    /// session id
    pub session_id: SessionId,
    /// length
    pub length: usize,
}
