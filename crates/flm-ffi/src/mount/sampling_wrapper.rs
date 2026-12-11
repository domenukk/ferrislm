#![forbid(unsafe_code)]
//! Transparent [`flm_agent::InferenceBackend`] decorator exposing checkpoint `generation_config.json`
//! [`flm_agent::ModelDefaultSampling`] on locally mounted backends (`LocalBackend`, `StrataBackend`).

use std::{path::Path, sync::Arc};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, ModelDefaultSampling,
    SessionId, TokenCount, YieldHandler,
    backend::{AgentError, PrefixAnchor},
};

/// Transparent wrapper forwarding all [`InferenceBackend`] calls to `inner` while surfacing
/// checkpoint-level `generation_config.json` sampling defaults via [`InferenceBackend::default_sampling`].
#[derive(Debug, Clone)]
pub(super) struct CheckpointSamplingBackend {
    inner: Arc<dyn InferenceBackend>,
    default_sampling: ModelDefaultSampling,
}

impl CheckpointSamplingBackend {
    /// Creates a wrapper pairing `inner` with `default_sampling`.
    #[must_use]
    pub(super) const fn new(
        inner: Arc<dyn InferenceBackend>,
        default_sampling: ModelDefaultSampling,
    ) -> Self {
        Self {
            inner,
            default_sampling,
        }
    }
}

/// Wraps `inner` with [`ModelDefaultSampling`] read from `<model_dir>/generation_config.json`
/// when present; returns `inner` unchanged if no checkpoint sampling defaults exist.
#[must_use]
pub(crate) fn wrap_backend_with_checkpoint_sampling(
    inner: Arc<dyn InferenceBackend>,
    model_dir: Option<&Path>,
) -> Arc<dyn InferenceBackend> {
    let Some(defaults) = model_dir.and_then(ModelDefaultSampling::from_model_dir) else {
        return inner;
    };
    Arc::new(CheckpointSamplingBackend::new(inner, defaults))
}

impl InferenceBackend for CheckpointSamplingBackend {
    fn caps(&self) -> &BackendCaps {
        self.inner.caps()
    }

    fn default_sampling(&self) -> Option<ModelDefaultSampling> {
        Some(self.default_sampling)
    }

    fn default_thinking_enabled(&self) -> bool {
        self.inner.default_thinking_enabled()
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        self.inner.streams_weights_from_storage()
    }

    fn preserves_historical_reasoning(&self) -> bool {
        self.inner.preserves_historical_reasoning()
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.inner.parser_dialect()
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        self.inner.prompt_prefills_open_think(enable_thinking)
    }

    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.inner.generate(req)
    }

    fn create_yield_handler(&self, session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
        self.inner.create_yield_handler(session_id)
    }

    fn snapshot_anchor(&self, session_id: &SessionId) -> Option<PrefixAnchor> {
        self.inner.snapshot_anchor(session_id)
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        self.inner.fork_session_prefix(parent, child)
    }

    fn release_post_batch_resources(&self) {
        self.inner.release_post_batch_resources();
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        self.inner.measured_throughput()
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        self.inner.count_tokens(text)
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.inner.tokenize(text)
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, AgentError> {
        self.inner.embed(text)
    }

    fn available_models(&self) -> Vec<serde_json::Value> {
        self.inner.available_models()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn flush_device_caches(
    dev: Option<Arc<dyn gpu_compute::ComputeDevice>>,
) -> Result<(), String> {
    let Some(dev) = dev else {
        return Ok(());
    };
    dev.reset_transient_caches();
    let rec = dev.recorder().map_err(|err| err.to_string())?;
    let mut sub = rec.submit().map_err(|err| err.to_string())?;
    sub.wait().map_err(|err| err.to_string())?;
    dev.reclaim_transient_caches();
    Ok(())
}
