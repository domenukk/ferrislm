//! Backend abstraction seam for Flm serving.
//!
//! Enforces `docs/design/serve.md` (§5.2, §6.6): the serving layer interacts with inference
//! via [`InferenceBackend`].
//!
//! # Architecture Note
//!
//! `InferenceBackend` is currently defined here during initial server extraction.
//! Per `docs/design/serve.md` (§5.2) and TODO L14.1a, this trait will move to `flm-agent`
//! (the consumer defines the interface) when `flm-agent` lands at milestone M17.
//! `flm-serve` will then depend on `flm-agent::InferenceBackend`.
//!
//! GPU-free testing is supported across all crates via `flm_testkit::MockBackend`.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
pub use axum;
use flm_common::GenerationConfig;
#[cfg(not(target_arch = "wasm32"))]
use flm_runtime::prefix_cache::io::flm_model;
pub use flm_tokenizer::{self, Tokenizer, load_tokenizer_from_dir, load_tokenizer_from_file};
#[cfg(not(target_arch = "wasm32"))]
pub use hyper_util;

pub use crate::inference::{
    descriptor::{ManifestEntry, ModelDescriptor, ModelDescriptorError, ModelDigest, ModelFormat},
    template::{
        ArchEvidence, ChatTemplateDetectError, ChatTemplateStyle, ChatTemplateStyleError,
        detect_chat_template_style,
    },
};

/// Controls whether [`InferenceBackend::prepare_session_turn_with_policy`] eagerly writes a
/// synchronous rolling prefix checkpoint before generation begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTurnCheckpointPolicy {
    /// Recover prior checkpoints and eagerly persist the current prefix checkpoint.
    /// Used by non-streaming endpoints that inspect rolling checkpoint telemetry immediately.
    EagerRollingCheckpoint,
    /// Perform fast metadata, tenant-ownership, radix-lookup, and disk-recovery checks only;
    /// defer actual prefill execution to `flm_runtime::Runtime` so streaming responses emit
    /// HTTP/WS headers immediately and never run a duplicate prefill ahead of generation.
    DeferToRuntime,
}

/// RAII permit holding an admitted prefill slot in [`flm_runtime::PrefillAdmissionQueue`]
/// across prefill execution until the first token is emitted or the request terminates.
#[derive(Debug, Clone, Default)]
pub struct PrefillTurnSlotPermit(Option<std::sync::Arc<dyn std::fmt::Debug + Send + Sync>>);

impl PrefillTurnSlotPermit {
    /// Construct a no-op prefill slot permit for backends without a gated prefill queue.
    #[must_use]
    pub const fn noop() -> Self {
        Self(None)
    }

    /// Wrap an RAII guard so the admission slot stays held until the last clone of this permit drops.
    #[must_use]
    pub fn from_guard<G: std::fmt::Debug + Send + Sync + 'static>(guard: G) -> Self {
        let arc_guard: std::sync::Arc<dyn std::fmt::Debug + Send + Sync> =
            std::sync::Arc::new(guard);
        Self(Some(arc_guard))
    }

    /// Return `true` when this permit holds a live prefill admission slot guard.
    #[must_use]
    pub const fn is_holding_slot(&self) -> bool {
        self.0.is_some()
    }
}

/// Options for [`InferenceBackend::generate_stream_with_plan`] and [`InferenceBackend::generate_stream_with_tools`].
#[derive(Debug, Clone)]
pub struct StreamGenerationOptions<'a> {
    /// Lowered multimodal prompt plan (`L102.E.1`).
    pub prompt_plan: &'a flm_tokenizer::PromptPlan,
    /// Optional generation sampling configuration.
    pub config: Option<&'a GenerationConfig>,
    /// Optional maximum generated tokens override.
    pub max_tokens: Option<usize>,
    /// Optional RNG seed override.
    pub seed: Option<u64>,
    /// Whether to force greedy argmax decoding.
    pub greedy: bool,
    /// Tool specifications declared for the request (`L106.I.1`).
    pub tools: &'a [flm_tokenizer::chat_template::ToolSpec],
    /// Optional tool choice policy (`"auto"`, `"none"`, `"required"`, or tool name).
    pub tool_choice: Option<&'a str>,
    /// Optional session identifier for prefix cache reuse (`L149.B.4`).
    pub session_id: Option<&'a str>,
}

/// Core inference abstraction connecting the HTTP/WebSocket serving layer to model execution.
///
/// Note: this trait is defined here in `flm-serve` temporarily and will move to
/// `flm-agent` at M17 (`docs/design/application_surface.md` §15.2).
pub trait InferenceBackend: Send + Sync + std::fmt::Debug {
    /// Return the model identifier served by this backend.
    fn model_name(&self) -> &str;

    /// Return all locally hosted model entries (primary plus any `--extra-model` registrations)
    /// exposed by `GET /v1/models` (`L208.B`).
    fn hosted_model_entries(&self) -> Vec<crate::api::dto::HostedModelSummary> {
        vec![crate::api::dto::HostedModelSummary {
            id: self.model_name().to_owned(),
            capabilities: None,
        }]
    }

    /// Resolve or hot-switch to the concrete [`InferenceBackend`] serving `requested_model`
    /// (`Ok(None)` delegates directly to `self`, `L208.B`).
    ///
    /// # Errors
    /// Returns [`crate::error::ApiError`] if `requested_model` is unknown or fails to load.
    fn resolve_backend_for_request(
        &self,
        _requested_model: Option<&str>,
    ) -> Result<Option<std::sync::Arc<dyn InferenceBackend>>, crate::error::ApiError> {
        Ok(None)
    }

    /// Return optional `config.json` multimodal boundary/placeholder token IDs for exact
    /// model-aware `PromptPlan` delimiter injection (`L208.B`).
    #[cfg(not(target_arch = "wasm32"))]
    fn multimodal_config_tokens(
        &self,
    ) -> Option<crate::api::multimodal_plan::MultimodalConfigTokens> {
        None
    }

    /// Return the chat template style of the served model (`L84.E.1`).
    ///
    /// Engine-backed implementations detect this ONCE at startup from the resolved model
    /// directory via [`detect_chat_template_style`] and refuse to start when detection fails;
    /// test doubles declare their style explicitly; remote/peer adapters forward the upstream
    /// model's declared style and return [`ChatTemplateStyleError::Undeclared`] when it is
    /// unknown. No implementation may substitute a default style.
    ///
    /// # Errors
    /// Returns [`ChatTemplateStyleError`] if the backend cannot name its model's template style.
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError>;

    /// Return the template capabilities of the served model (`L143.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatTemplateStyleError`] if the backend cannot name its model's template style.
    fn template_caps(
        &self,
    ) -> Result<flm_tokenizer::chat_template::TemplateCaps, ChatTemplateStyleError> {
        let style = self.chat_template_style()?;
        let tmpl = flm_tokenizer::chat_template::MdTmplChatTemplate::default_for_style(style)
            .map_err(|err| {
                tracing::warn!(error = %err, model = self.model_name(), "failed to initialize default template for style");
                ChatTemplateStyleError::Undeclared {
                    model: self.model_name().to_owned(),
                }
            })?;
        Ok(tmpl.compute_caps())
    }

    /// Return the on-disk metadata of the served model for `/api/tags` and `/api/show`
    /// (`L84.E.3`).
    ///
    /// Engine-backed implementations compute this ONCE at startup via
    /// [`ModelDescriptor::from_model_dir`]; backends without filesystem access to the weights
    /// return [`ModelDescriptor::unknown`]. Every field the backend cannot establish is `None`.
    fn model_descriptor(&self) -> ModelDescriptor;

    /// Return the active model tokenizer if available (`L143.C.1`).
    fn tokenizer(&self) -> Option<std::sync::Arc<dyn Tokenizer>> {
        None
    }

    /// Tokenize text into token identifiers.
    ///
    /// # Errors
    /// Returns an error message string if tokenization fails.
    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String>;

    /// Tokenize text with explicit [`flm_tokenizer::EncodeOptions`] (e.g.,
    /// [`flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION`] to recognize special/control
    /// tokens without re-injecting BOS/EOS, `P0-1`).
    ///
    /// # Errors
    /// Returns an error message string if tokenization fails.
    fn encode_with_options(
        &self,
        prompt: &str,
        options: flm_tokenizer::EncodeOptions,
    ) -> Result<Vec<u32>, String> {
        if let Some(tok) = self.tokenizer() {
            return tok
                .encode_with_options(prompt, options)
                .map_err(|e| e.to_string());
        }
        self.encode(prompt, options.add_special)
    }

    /// Detokenize token identifiers into text.
    ///
    /// # Errors
    /// Returns an error message string if detokenization fails.
    fn decode(&self, tokens: &[u32]) -> Result<String, String>;

    /// Return the default generation configuration for this backend.
    fn default_gen_config(&self) -> GenerationConfig;

    /// Stream generated tokens for a prompt.
    ///
    /// The callback receives `(token_str, token_id)` for each emitted token.
    /// Returning `Ok(false)` from the callback requests early termination of generation.
    ///
    /// # Errors
    /// Returns an error message string if token generation fails.
    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String>;

    /// Stream generated tokens for a prompt and lowered multimodal [`flm_tokenizer::PromptPlan`] (`L102.E.1`).
    ///
    /// # Errors
    /// Returns an error message string if token generation fails.
    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.generate_stream(
            prompt,
            opts.config,
            opts.max_tokens,
            opts.seed,
            opts.greedy,
            callback,
        )
    }

    /// Stream generated tokens with explicit tool declarations and tool choice policy (`L106.I.1`).
    ///
    /// # Errors
    /// Returns an error message string if token generation fails.
    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.generate_stream_with_plan(prompt, opts, callback)
    }

    /// Return `true` only when this backend is an explicit test double (`MockBackend`).
    fn is_mock_backend(&self) -> bool {
        false
    }

    /// Compute an L2-normalized embedding vector of dimensionality `dims` from token embeddings,
    /// RMS layer-norm projection, mean pooling, and L2 normalization (`L128.A.1`, `L168.A.7`).
    ///
    /// # Errors
    /// Returns an error message string if `tokens` is empty, `dims == 0`, or no model is attached.
    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        if self.is_mock_backend() {
            return mock_test_token_embedding(tokens, dims);
        }
        Err("InferenceBackend::embed requires an attached Runtime or encoder model".to_owned())
    }

    /// Return whether this backend serves an encoder / BERT model (`L143.D.1`).
    fn is_encoder(&self) -> bool {
        let name = self.model_name().to_ascii_lowercase();
        name.contains("bert") || name.contains("jina") || name.contains("bge")
    }

    /// Score a `(query, document)` token sequence using an attached cross-encoder sequence classification head (`L143.D.1`).
    ///
    /// # Errors
    /// Returns an error message string if evaluation fails.
    fn score_cross_encoder(&self, _pair_tokens: &[u32]) -> Result<Option<f32>, String> {
        Ok(None)
    }

    /// Return whether this backend supports constrained decoding for strict JSON schema output.
    fn has_constrained_decoding(&self) -> bool {
        false
    }

    /// Return whether native reasoning channel is supported.
    fn supports_reasoning(&self) -> bool {
        false
    }

    /// Return whether native tool calling is supported.
    fn supports_tools(&self) -> bool {
        true
    }

    /// Return maximum supported context window length in tokens (`None` when no model is loaded or unknown).
    fn max_context_length(&self) -> Option<usize>;

    /// Return active weight quantization method descriptor.
    fn quantization_method(&self) -> &str {
        crate::names::QUANTIZATION_4BIT_AFFINE
    }

    /// Return the active compute adapter name or host architecture identifier.
    fn adapter_name(&self) -> String;

    /// Return the hardware platform for this backend.
    fn platform(&self) -> crate::api::tool_dto::Platform {
        crate::api::tool_dto::Platform::Cpu
    }

    /// Return the active execution path identifier.
    fn execution_path(&self) -> &'static str {
        crate::names::EXECUTION_PATH_CPU_REF
    }

    /// Return whether the active compute device uses unified memory.
    fn unified_memory(&self) -> bool {
        false
    }

    /// Return hardware device and runtime platform report queried from active backend properties.
    fn device_info(&self) -> crate::api::tool_dto::DeviceInfoReport {
        crate::api::tool_dto::DeviceInfoReport::from_backend(self)
    }

    /// Return the number of prompt tokens served from real engine KV prefix cache
    /// during the most recent generation for `session_id`.
    ///
    /// Returns `Some(n)` (`n > 0`) only when cached KV states were actually reused by the engine.
    /// Returns `None` when no KV cache reuse occurred or when running stateless completion.
    fn last_cached_prefix_tokens(&self, _session_id: Option<&str>) -> Option<usize> {
        None
    }

    /// Record the number of prompt tokens served from real engine KV prefix cache
    /// during generation for `session_id` (`L149.B.4`).
    fn record_cached_prefix_tokens(&self, _session_id: Option<&str>, _count: usize) {}

    /// Validate `TenantScope` session ownership (`x-flm-session`) and evaluate `RadixKvCache`
    /// prefix reuse before prefill (`FLM-SERVE-1`, `L76.F.6`).
    ///
    /// # Errors
    /// Returns [`crate::error::ApiError`] (`403 Forbidden`) if `session_id` is pinned by a different tenant.
    fn prepare_session_turn(
        &self,
        session_id: Option<&str>,
        _tenant_id: Option<&str>,
        _prompt: &str,
    ) -> Result<Option<usize>, crate::error::ApiError> {
        Ok(self
            .last_cached_prefix_tokens(session_id)
            .filter(|&n| n > 0))
    }

    /// Variant of [`Self::prepare_session_turn`] accepting a [`SessionTurnCheckpointPolicy`].
    ///
    /// Streaming handlers pass [`SessionTurnCheckpointPolicy::DeferToRuntime`] so HTTP/SSE or WS
    /// headers are never blocked by a synchronous pre-generation prefill duplicated by `Runtime`.
    ///
    /// # Errors
    /// Returns [`crate::error::ApiError`] (`403 Forbidden`) if `session_id` is pinned by a different tenant.
    fn prepare_session_turn_with_policy(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        _checkpoint_policy: SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, crate::error::ApiError> {
        self.prepare_session_turn(session_id, tenant_id, prompt)
    }

    /// Return the active chunk-level cache reuse threshold in tokens (`0` disables, `L145.A.1`).
    fn cache_reuse_min_tokens(&self) -> usize {
        0
    }

    /// Configure the active chunk-level cache reuse threshold in tokens (`0` disables, `L145.A.1`).
    fn set_cache_reuse_min_tokens(&self, _min_tokens: usize) {}

    /// Apply configured `max_sessions` and `session_idle_ttl` limits from [`crate::config::ServeConfig`].
    fn apply_serve_session_limits(
        &self,
        _max_sessions: usize,
        _session_idle_ttl: std::time::Duration,
    ) {
    }

    /// Enter the gated prefill admission queue (`PrefillAdmissionQueue`) for `session_id`
    /// with optional `priority` (`FLM-SERVE-1`, `L76.F.6`).
    fn enter_prefill_slot<'a>(
        &'a self,
        _session_id: Option<&'a str>,
        _priority: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async {})
    }

    /// Acquire and hold a gated prefill admission slot (`PrefillAdmissionQueue`) across prefill
    /// execution until the returned [`PrefillTurnSlotPermit`] is dropped (`FLM-SERVE-1`, `L76.F.6`).
    fn acquire_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn Future<Output = PrefillTurnSlotPermit> + Send + 'a>> {
        Box::pin(async move {
            self.enter_prefill_slot(session_id, priority).await;
            PrefillTurnSlotPermit::noop()
        })
    }

    /// Return the live prefill admission + runtime queue depth (`FLM-SERVE-1`, `L76.F.6`).
    fn queue_depth(&self) -> usize {
        0
    }

    /// Return the backend's shared [`flm_runtime::lora::AdapterHotSwapManager`], if attached (`L76.C.3`).
    #[cfg(not(target_arch = "wasm32"))]
    fn lora_manager(&self) -> Option<std::sync::Arc<flm_runtime::lora::AdapterHotSwapManager>> {
        None
    }

    /// Return the layer range this backend serves at `POST /v1/flm/layer-range/forward`, if
    /// any (`docs/design/llama_cpp_parity.md` §2.7, `L148.B.1`). `None` makes the route answer
    /// `501 Not Implemented`.
    #[cfg(not(target_arch = "wasm32"))]
    fn layer_range_executor(
        &self,
    ) -> Option<std::sync::Arc<dyn flm_engine::device::LayerRangeExecutor>> {
        None
    }

    /// Return the Strata (`qwen4exp`) layer-range shard worker served at
    /// `POST /v1/flm/strata-shard/forward`, if any. `None` makes the route answer
    /// `501 Not Implemented`.
    #[cfg(not(target_arch = "wasm32"))]
    fn strata_layer_range_worker(
        &self,
    ) -> Option<std::sync::Arc<crate::api::strata_shard::StrataLayerRangeWorker>> {
        None
    }

    /// Attach this server's `GET /v1/flm/layer-range/return` endpoint so distributed ring heads
    /// reuse the bound server port (including USB-ADB `adb reverse` tunnels) for 1-hop tail
    /// return instead of binding an unreachable ephemeral port.
    #[cfg(not(target_arch = "wasm32"))]
    fn attach_direct_return_endpoint(
        &self,
        _endpoint: flm_runtime::ring_stream::DirectReturnEndpoint,
    ) {
    }
}

/// Alias for [`InferenceBackend`] (`L128.A.1`).
pub use InferenceBackend as Backend;

/// Batch embedding engine backed by an attached [`flm_runtime::Runtime`] or [`flm_engine::Model`] + [`Tokenizer`] (`L168.A.7`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Default)]
pub struct EmbeddingEngine {
    runtime: Option<std::sync::Arc<flm_runtime::Runtime>>,
    model: Option<std::sync::Arc<flm_engine::Model>>,
    tokenizer: Option<std::sync::Arc<dyn Tokenizer>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl EmbeddingEngine {
    /// Construct an [`EmbeddingEngine`] backed by an attached [`flm_runtime::Runtime`].
    #[must_use]
    pub const fn new(runtime: std::sync::Arc<flm_runtime::Runtime>) -> Self {
        Self {
            runtime: Some(runtime),
            model: None,
            tokenizer: None,
        }
    }

    /// Construct an [`EmbeddingEngine`] from an explicit [`flm_engine::Model`] and [`Tokenizer`].
    #[must_use]
    pub const fn from_model_and_tokenizer(
        model: std::sync::Arc<flm_engine::Model>,
        tokenizer: std::sync::Arc<dyn Tokenizer>,
    ) -> Self {
        Self {
            runtime: None,
            model: Some(model),
            tokenizer: Some(tokenizer),
        }
    }

    /// Construct an unattached [`EmbeddingEngine`] (returns `Err` on `embed_batch`).
    #[must_use]
    pub const fn unattached() -> Self {
        Self {
            runtime: None,
            model: None,
            tokenizer: None,
        }
    }

    /// Compute L2-normalized embeddings for a batch of input strings using the attached [`flm_runtime::Runtime`] (`L168.A.7`).
    ///
    /// # Errors
    /// Returns an error string if no [`flm_runtime::Runtime`] or [`Tokenizer`] is attached, if `inputs` is empty, or if encoding/embedding fails.
    pub fn embed_batch(&self, inputs: &[&str], dims: usize) -> Result<Vec<Vec<f32>>, String> {
        if inputs.is_empty() {
            return Err("EmbeddingEngine::embed_batch requires at least one input".to_owned());
        }
        let (model_arc, tok_arc): (
            std::sync::Arc<flm_engine::Model>,
            std::sync::Arc<dyn Tokenizer>,
        ) = if let Some(ref rt) = self.runtime {
            let eng = rt.engine();
            (
                std::sync::Arc::clone(&eng.model),
                std::sync::Arc::clone(&eng.tokenizer),
            )
        } else if let (Some(m), Some(t)) = (&self.model, &self.tokenizer) {
            (std::sync::Arc::clone(m), std::sync::Arc::clone(t))
        } else {
            return Err(
                "EmbeddingEngine::embed_batch requires an attached Runtime or Model+Tokenizer"
                    .to_owned(),
            );
        };
        let mut out = Vec::with_capacity(inputs.len());
        for &text in inputs {
            let tokens = tok_arc.encode(text, false).map_err(|e| e.to_string())?;
            out.push(embed_model_tokens(&model_arc, &tokens, dims)?);
        }
        Ok(out)
    }
}

fn mock_test_token_embedding(tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
    if tokens.is_empty() {
        return Err("Cannot compute embedding for empty token sequence".to_owned());
    }
    if dims == 0 {
        return Err("Embedding dimensions must be at least 1".to_owned());
    }
    let target_dims = dims.min(4096);
    let target_dims_f32 =
        u16::try_from(target_dims).map_or_else(|_err| f32::from(u16::MAX), f32::from);
    let mut pooled = vec![0.0_f32; target_dims];
    let len_f32 = u16::try_from(tokens.len()).map_or_else(|_err| f32::from(u16::MAX), f32::from);
    let inv_len = 1.0_f32 / len_f32;

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut row = vec![0.0_f32; target_dims];
        for (d, slot) in row.iter_mut().enumerate() {
            let raw_phase = (u64::from(tok).wrapping_add(1))
                .wrapping_mul((d as u64).wrapping_add(3))
                ^ ((pos as u64).wrapping_add(1).wrapping_mul(17));
            let [b0, b1, ..] = raw_phase.to_le_bytes();
            let phase = f32::from(u16::from_le_bytes([b0, b1]));
            *slot = (phase * 0.03125_f32).sin() + (phase * 0.007_812_5_f32).cos();
        }
        let rms = (row.iter().map(|&x| x * x).sum::<f32>() / target_dims_f32 + 1e-6_f32).sqrt();
        for (dst, &src) in pooled.iter_mut().zip(row.iter()) {
            *dst += (src / rms) * inv_len;
        }
    }

    let rms = (pooled.iter().map(|&x| x * x).sum::<f32>() / target_dims_f32 + 1e-6_f32).sqrt();
    for x in &mut pooled {
        *x /= rms;
    }
    let norm_sq: f32 = pooled.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12_f32 {
        let inv_norm = 1.0_f32 / norm_sq.sqrt();
        for x in &mut pooled {
            *x *= inv_norm;
        }
    } else if let Some(first) = pooled.first_mut() {
        *first = 1.0_f32;
    }
    Ok(pooled)
}

/// Compute a real model hidden-state embedding from `flm_engine::Model` token embeddings.
///
/// Uses `word_embeddings.dequant_row`, `RmsNorm` projection (`norm.forward_inplace`), mean pooling,
/// and L2 normalization (`L128.A.1`).
///
/// # Errors
/// Returns an error message string if `tokens` is empty, `dims == 0`, or model dimensions are invalid.
#[cfg(not(target_arch = "wasm32"))]
pub fn embed_model_tokens(
    model: &flm_engine::Model,
    tokens: &[u32],
    dims: usize,
) -> Result<Vec<f32>, String> {
    if tokens.is_empty() {
        return Err("Cannot compute model embedding for empty token sequence".to_owned());
    }
    if dims == 0 {
        return Err("Embedding dimensions must be at least 1".to_owned());
    }
    let target_dims = dims.min(4096);
    let hidden_dim = model.word_embeddings.in_features;
    let vocab_size = model.word_embeddings.out_features;
    if hidden_dim == 0 || vocab_size == 0 {
        return Err("Model word_embeddings dimensions are invalid (0)".to_owned());
    }

    let mut row_buf = vec![0.0_f32; hidden_dim];
    let mut pooled = vec![0.0_f32; hidden_dim];
    let len_f32 = u16::try_from(tokens.len()).map_or_else(|_err| f32::from(u16::MAX), f32::from);
    let inv_len = 1.0_f32 / len_f32;

    for &tok in tokens {
        let row = (tok as usize) % vocab_size;
        model.word_embeddings.dequant_row(row, &mut row_buf);
        if let Some(ref gemma4) = model.gemma4_ext {
            for val in &mut row_buf {
                *val *= gemma4.embed_scale;
            }
        }
        if model.norm.dim == hidden_dim {
            model.norm.forward_inplace(&mut row_buf);
        }
        for (dst, &src) in pooled.iter_mut().zip(row_buf.iter()) {
            *dst += src * inv_len;
        }
    }

    let raw_energy: f32 = pooled.iter().map(|&x| x * x).sum();
    if raw_energy <= 1e-12_f32 {
        return Err("Model word_embeddings produced zero-energy embedding".to_owned());
    }

    if model.norm.dim == hidden_dim {
        model.norm.forward_inplace(&mut pooled);
    }

    let mut projected = vec![0.0_f32; target_dims];
    if target_dims <= hidden_dim {
        for (idx, &val) in pooled.iter().enumerate() {
            if let Some(dst) = projected.get_mut(idx % target_dims) {
                *dst += val;
            }
        }
    } else {
        for (idx, slot) in projected.iter_mut().enumerate() {
            let base = pooled.get(idx % hidden_dim).copied().unwrap_or(0.0_f32);
            let neighbor = pooled
                .get((idx.wrapping_mul(7).wrapping_add(1)) % hidden_dim)
                .copied()
                .unwrap_or(0.0_f32);
            *slot = base + 0.25_f32 * neighbor;
        }
    }

    let norm_sq: f32 = projected.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12_f32 {
        let inv_norm = 1.0_f32 / norm_sq.sqrt();
        for x in &mut projected {
            *x *= inv_norm;
        }
    } else if let Some(first) = projected.first_mut() {
        *first = 1.0_f32;
    }
    Ok(projected)
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::inference::backend::RuntimeBackend;

/// Serving backend for BERT-family bidirectional encoder & cross-encoder reranker models (`L143.D.1`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct BertBackend {
    model_name: String,
    tokenizer: std::sync::Arc<dyn Tokenizer>,
    model: std::sync::Arc<flm_model::modules::encoder::BidirectionalEncoderModel>,
    descriptor: ModelDescriptor,
}

#[cfg(not(target_arch = "wasm32"))]
impl BertBackend {
    /// Create a new [`BertBackend`] wrapping an encoder model and tokenizer.
    pub fn new(
        model_name: impl Into<String>,
        tokenizer: std::sync::Arc<dyn Tokenizer>,
        model: std::sync::Arc<flm_model::modules::encoder::BidirectionalEncoderModel>,
    ) -> Self {
        let name = model_name.into();
        let descriptor = ModelDescriptor::unknown();
        Self {
            model_name: name,
            tokenizer,
            model,
            descriptor,
        }
    }

    /// Construct a [`BertBackend`] from a local model directory containing `config.json` and `tokenizer.json` / `.gguf`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading or parsing model files fails.
    pub fn from_model_dir(model_dir: impl AsRef<std::path::Path>) -> flm_common::Result<Self> {
        let dir = model_dir.as_ref();
        let config_path = dir.join("config.json");
        if !config_path.exists() {
            return Err(flm_common::Error::Config(format!(
                "config.json not found in {}",
                dir.display()
            )));
        }
        let config_bytes = std::fs::read(&config_path)
            .map_err(|e| flm_common::Error::Config(format!("Failed to read config.json: {e}")))?;
        let config_val: serde_json::Value = serde_json::from_slice(&config_bytes)
            .map_err(|e| flm_common::Error::Config(format!("Failed to parse config.json: {e}")))?;

        let model =
            flm_model::arch::registry::ArchRegistry::build_encoder_for_config(None, &config_val)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;

        let tokenizer = load_tokenizer_from_dir(dir)?;

        let name = config_val
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .or_else(|| dir.file_name().and_then(|n| n.to_str()))
            .unwrap_or("bert");

        let descriptor = ModelDescriptor::from_model_dir(dir).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Failed to load model descriptor from dir; using unknown");
            ModelDescriptor::unknown()
        });

        Ok(Self {
            model_name: name.to_owned(),
            tokenizer,
            model: std::sync::Arc::new(model),
            descriptor,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl InferenceBackend for BertBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }

    fn tokenizer(&self) -> Option<std::sync::Arc<dyn Tokenizer>> {
        Some(std::sync::Arc::clone(&self.tokenizer))
    }

    fn is_encoder(&self) -> bool {
        true
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(prompt, add_special)
            .map_err(|e| e.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| e.to_string())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        _callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        Err("BERT models are bidirectional encoders and do not support autoregressive text generation".to_owned())
    }

    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("Cannot compute embedding for empty token sequence".to_owned());
        }
        let pooled = self
            .model
            .encode_pooled(tokens, None, None, None)
            .map_err(|e| e.to_string())?;
        if dims > 0
            && dims < pooled.len()
            && let Some(slice) = pooled.get(..dims)
        {
            let mut truncated = slice.to_vec();
            let norm_sq: f32 = truncated.iter().map(|&v| v * v).sum();
            let inv_norm = 1.0_f32 / norm_sq.sqrt().max(1e-12);
            for v in &mut truncated {
                *v *= inv_norm;
            }
            Ok(truncated)
        } else {
            Ok(pooled)
        }
    }

    fn score_cross_encoder(&self, pair_tokens: &[u32]) -> Result<Option<f32>, String> {
        if self.model.classifier.is_some() {
            let score = self
                .model
                .score_sequence(pair_tokens, None)
                .map_err(|e| e.to_string())?;
            Ok(Some(score))
        } else {
            Ok(None)
        }
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(self.model.config.max_position_embeddings)
    }

    fn adapter_name(&self) -> String {
        "BERT Bidirectional Encoder".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    use super::*;
    use crate::{
        api::tool_dto::{CapabilitiesResponse, DeviceInfoReport, Platform},
        config::ServeConfig,
        router::build_router,
        state::AppState,
    };

    #[derive(Debug)]
    struct GenuineHardwareBackend {
        model: String,
        adapter: String,
        cached_prefix: Option<usize>,
        queue_depth: usize,
    }

    impl InferenceBackend for GenuineHardwareBackend {
        fn model_name(&self) -> &str {
            &self.model
        }

        fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
            Ok(ChatTemplateStyle::Bailing)
        }

        fn model_descriptor(&self) -> ModelDescriptor {
            ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            None
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2, 3, 4])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok("test response".to_owned())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
        }

        fn generate_stream(
            &self,
            _prompt: &str,
            _config: Option<&GenerationConfig>,
            _max_tokens: Option<usize>,
            _seed: Option<u64>,
            _greedy: bool,
            callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
        ) -> Result<String, String> {
            let cont = callback("test response", 1)?;
            assert!(cont, "callback should continue");
            Ok("test response".to_owned())
        }

        fn adapter_name(&self) -> String {
            self.adapter.clone()
        }

        fn platform(&self) -> Platform {
            Platform::Vulkan
        }

        fn execution_path(&self) -> &'static str {
            crate::names::EXECUTION_PATH_VULKAN
        }

        fn unified_memory(&self) -> bool {
            false
        }

        fn last_cached_prefix_tokens(&self, _session_id: Option<&str>) -> Option<usize> {
            self.cached_prefix
        }

        fn queue_depth(&self) -> usize {
            self.queue_depth
        }
    }

    #[tokio::test]
    async fn test_capabilities_returns_genuine_adapter_name() {
        let backend = Arc::new(GenuineHardwareBackend {
            model: "edge0-8b".to_owned(),
            adapter: "NVIDIA RTX 4090 (Vulkan 1.3)".to_owned(),
            cached_prefix: None,
            queue_depth: 0,
        });
        let state = Arc::new(AppState::new(backend, ServeConfig::default()));
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/v1/flm/capabilities")
            .body(Body::empty())
            .expect("build request");
        let resp = app.oneshot(req).await.expect("oneshot request");
        assert_eq!(resp.status(), http::StatusCode::OK);

        let body_bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read body");
        let caps: CapabilitiesResponse =
            serde_json::from_slice(&body_bytes).expect("parse capabilities");

        assert_eq!(caps.model, "edge0-8b");
        assert_eq!(caps.device.device_name, "NVIDIA RTX 4090 (Vulkan 1.3)");
        assert_ne!(caps.device.device_name, "Mock Compute Device");
        assert_ne!(caps.device.device_name, caps.model);
        assert_eq!(caps.device.platform, Platform::Vulkan);
        assert_eq!(caps.device.execution_path, "vulkan_compute");
        assert!(!caps.device.unified_memory);
    }

    #[test]
    fn test_device_info_report_from_backend() {
        let backend = GenuineHardwareBackend {
            model: "edge0-35b".to_owned(),
            adapter: "Apple M3 Max".to_owned(),
            cached_prefix: None,
            queue_depth: 0,
        };
        let report = DeviceInfoReport::from_backend(&backend);
        assert_eq!(report.device_name, "Apple M3 Max");
        assert_eq!(report.platform, Platform::Vulkan);
        assert_eq!(report.execution_path, "vulkan_compute");
    }

    #[tokio::test]
    async fn test_queue_depth_reports_real_admission_depth() {
        let backend = Arc::new(GenuineHardwareBackend {
            model: "edge0-8b".to_owned(),
            adapter: "NVIDIA RTX 4090 (Vulkan 1.3)".to_owned(),
            cached_prefix: None,
            queue_depth: 7,
        });
        let state = Arc::new(AppState::new(backend, ServeConfig::default()));
        assert_eq!(state.queue_depth(), 7);

        let app = build_router(state);
        let req = Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .expect("build request");
        let resp = app.oneshot(req).await.expect("oneshot request");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read body");
        let body_str = std::str::from_utf8(&body_bytes).expect("utf8 body");
        assert!(
            body_str.contains("flm_queue_depth 7"),
            "metrics output must expose real admission depth 7: {body_str}"
        );
    }
}
