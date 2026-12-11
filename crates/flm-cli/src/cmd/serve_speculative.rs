//! Speculative decoding [`InferenceBackend`] decorator for `flm serve` (`L168.A.5`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::Engine;
use flm_serve::{InferenceBackend, backend::ModelDescriptor};

/// [`InferenceBackend`] decorator for speculative decoding in `flm serve`.
///
/// Routes token streaming through [`flm_engine::speculative::select_speculative_generator`]
/// when an external `--draft-model` or static n-gram cache is configured.
pub struct SpeculativeServeBackend {
    inner: Arc<dyn InferenceBackend>,
    engine: Arc<Engine>,
    draft_engine: Option<Arc<Engine>>,
    static_ngram_cache: Option<flm_engine::speculative::StaticNgramCache>,
    draft_cfg: flm_engine::speculative::ExternalDraftConfig,
    accepted_draft_tokens: std::sync::atomic::AtomicU64,
    proposed_draft_tokens: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for SpeculativeServeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeculativeServeBackend")
            .field("model", &self.inner.model_name())
            .field("has_draft_engine", &self.draft_engine.is_some())
            .field("has_static_ngram_cache", &self.static_ngram_cache.is_some())
            .field("draft_cfg", &self.draft_cfg)
            .field("accepted_draft_tokens", &self.accepted_draft_tokens())
            .field("proposed_draft_tokens", &self.proposed_draft_tokens())
            .finish_non_exhaustive()
    }
}

impl SpeculativeServeBackend {
    /// Wrap `inner` with speculative draft-model and/or static n-gram decoding backed by `engine`.
    #[must_use]
    pub fn new(
        inner: Arc<dyn InferenceBackend>,
        engine: Arc<Engine>,
        draft_engine: Option<Arc<Engine>>,
        static_ngram_cache: Option<flm_engine::speculative::StaticNgramCache>,
        draft_cfg: flm_engine::speculative::ExternalDraftConfig,
    ) -> Self {
        Self {
            inner,
            engine,
            draft_engine,
            static_ngram_cache,
            draft_cfg,
            accepted_draft_tokens: std::sync::atomic::AtomicU64::new(0),
            proposed_draft_tokens: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Returns `true` if a speculative draft model engine is attached (`L168.A.5`).
    #[must_use]
    pub const fn has_draft_engine(&self) -> bool {
        self.draft_engine.is_some()
    }

    /// Returns a reference to the attached speculative draft model [`Engine`], if any (`L168.A.5`).
    #[must_use]
    pub const fn draft_engine(&self) -> Option<&Arc<Engine>> {
        self.draft_engine.as_ref()
    }

    /// Total draft tokens accepted across requests served by this backend.
    #[must_use]
    pub fn accepted_draft_tokens(&self) -> u64 {
        self.accepted_draft_tokens
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Total draft tokens proposed across requests served by this backend.
    #[must_use]
    pub fn proposed_draft_tokens(&self) -> u64 {
        self.proposed_draft_tokens
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl InferenceBackend for SpeculativeServeBackend {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }
    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        self.inner.chat_template_style()
    }
    fn template_caps(
        &self,
    ) -> Result<
        flm_tokenizer::chat_template::TemplateCaps,
        flm_serve::backend::ChatTemplateStyleError,
    > {
        self.inner.template_caps()
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        self.inner.model_descriptor()
    }
    fn tokenizer(&self) -> Option<Arc<dyn flm_tokenizer::Tokenizer>> {
        self.inner.tokenizer()
    }
    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.inner.encode(prompt, add_special)
    }
    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.inner.decode(tokens)
    }
    fn default_gen_config(&self) -> flm_common::GenerationConfig {
        self.inner.default_gen_config()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&flm_common::GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let already_framed = prompt.starts_with("<bos>")
            || prompt.starts_with("<|begin_of_text|>")
            || prompt.starts_with("<|startoftext|>")
            || prompt.starts_with("<s>");
        let prompt_tokens = self
            .engine
            .tokenizer
            .encode(prompt, !already_framed)
            .map_err(|e| e.to_string())?;
        if !prompt_tokens.is_empty() {
            let spec_options = flm_engine::SpeculativeOptions {
                cfg_override: config,
                max_tokens,
                seed,
                greedy,
            };
            let maybe_spec = flm_engine::speculative::select_speculative_generator(
                &self.engine,
                &prompt_tokens,
                self.draft_engine.as_deref(),
                self.static_ngram_cache.clone(),
                self.draft_cfg,
                spec_options,
            )
            .map_err(|e| e.to_string())?;
            if let Some(mut spec_gen) = maybe_spec {
                let mut generated_ids = Vec::new();
                let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
                for token_res in &mut spec_gen {
                    let token = token_res.map_err(|e| e.to_string())?;
                    generated_ids.push(token);
                    let token_bytes = self
                        .engine
                        .tokenizer
                        .decode_bytes(&[token], false)
                        .map_err(|e| e.to_string())?;
                    let piece = stream_decoder.push_bytes(&token_bytes);
                    if !callback(&piece, token)? {
                        break;
                    }
                }
                let tail = stream_decoder.finish();
                if !tail.is_empty()
                    && let Some(&last_tok) = generated_ids.last()
                {
                    let keep_going = callback(&tail, last_tok)?;
                    if !keep_going {
                        tracing::debug!("Token stream decoder tail callback signaled stop");
                    }
                }
                let metrics = spec_gen.metrics();
                self.accepted_draft_tokens.fetch_add(
                    metrics.accepted_tokens_total,
                    std::sync::atomic::Ordering::Relaxed,
                );
                self.proposed_draft_tokens.fetch_add(
                    metrics.draft_tokens_total,
                    std::sync::atomic::Ordering::Relaxed,
                );
                return self
                    .engine
                    .tokenizer
                    .decode(&generated_ids, true)
                    .map_err(|e| e.to_string());
            }
        }
        self.inner
            .generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &flm_serve::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if !opts.prompt_plan.has_media() && opts.tools.is_empty() {
            return self.generate_stream(
                prompt,
                opts.config,
                opts.max_tokens,
                opts.seed,
                opts.greedy,
                callback,
            );
        }
        self.inner.generate_stream_with_plan(prompt, opts, callback)
    }

    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &flm_serve::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if !opts.prompt_plan.has_media() && opts.tools.is_empty() {
            return self.generate_stream_with_plan(prompt, opts, callback);
        }
        self.inner
            .generate_stream_with_tools(prompt, opts, callback)
    }

    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        self.inner.embed(tokens, dims)
    }
    fn is_encoder(&self) -> bool {
        self.inner.is_encoder()
    }
    fn score_cross_encoder(&self, pair_tokens: &[u32]) -> Result<Option<f32>, String> {
        self.inner.score_cross_encoder(pair_tokens)
    }
    fn has_constrained_decoding(&self) -> bool {
        self.inner.has_constrained_decoding()
    }
    fn supports_reasoning(&self) -> bool {
        self.inner.supports_reasoning()
    }
    fn supports_tools(&self) -> bool {
        self.inner.supports_tools()
    }
    fn max_context_length(&self) -> Option<usize> {
        self.inner.max_context_length()
    }
    fn quantization_method(&self) -> &str {
        self.inner.quantization_method()
    }
    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }
    fn platform(&self) -> flm_serve::api::tool_dto::Platform {
        self.inner.platform()
    }
    fn execution_path(&self) -> &'static str {
        self.inner.execution_path()
    }
    fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }
    fn device_info(&self) -> flm_serve::api::tool_dto::DeviceInfoReport {
        self.inner.device_info()
    }
    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        self.inner.last_cached_prefix_tokens(session_id)
    }
    fn prepare_session_turn(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
    ) -> Result<Option<usize>, flm_serve::ApiError> {
        self.inner
            .prepare_session_turn(session_id, tenant_id, prompt)
    }
    fn prepare_session_turn_with_policy(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        checkpoint_policy: flm_serve::backend::SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, flm_serve::ApiError> {
        self.inner.prepare_session_turn_with_policy(
            session_id,
            tenant_id,
            prompt,
            checkpoint_policy,
        )
    }
    fn cache_reuse_min_tokens(&self) -> usize {
        self.inner.cache_reuse_min_tokens()
    }
    fn set_cache_reuse_min_tokens(&self, min_tokens: usize) {
        self.inner.set_cache_reuse_min_tokens(min_tokens);
    }
    fn enter_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        self.inner.enter_prefill_slot(session_id, priority)
    }
    fn queue_depth(&self) -> usize {
        self.inner.queue_depth()
    }
    fn lora_manager(&self) -> Option<Arc<flm_runtime::lora::AdapterHotSwapManager>> {
        self.inner.lora_manager()
    }
    fn layer_range_executor(&self) -> Option<Arc<dyn flm_engine::device::LayerRangeExecutor>> {
        self.inner.layer_range_executor()
    }
}
