//! Unified `StrataEngine` backend implementing both [`crate::InferenceBackend`] (`flm serve`)
//! and [`flm_agent::InferenceBackend`] (`flm chat`, `flm agent`, `flm-ffi`, `L189.B`).
//!
//! Works across Desktop (`ResidentFast`) and mobile Android (`LowRamStream`) with real streaming
//! UTF-8 tokens, `<think>...</think>` reasoning channel separation, and `<tool_call>` support.

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle, NextEventFuture,
    TokenCount, TokenEvent,
};
use flm_common::{GenerationConfig, Result, memory_budget::ResolvedStrataResidency};
use flm_model::strata::{
    StrataByteSources, StrataChatMessage, StrataChatRole, StrataExpertFormat,
    StrataReasoningEffort, THINK_OPEN_TAG, format_strata_chat_prompt,
    session::{
        StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams,
        StrataSession, StrataStreamKind,
    },
};

use crate::{
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    inference::{
        descriptor::{ManifestEntry, ModelDigest},
        f64_to_f32_lossy,
    },
};

const DEFAULT_SERVE_MAX_TOKENS: usize = 512;
const DEFAULT_AGENT_MAX_TOKENS: usize = 1024;
const STREAM_CHANNEL_CAPACITY: usize = 128;
const QUANT_LABEL_Q3K: &str = "strata-q3_k-iq4_nl";
const QUANT_LABEL_NVFP4: &str = "strata-nvfp4";
const FAMILY_QWEN4EXP: &str = "qwen4exp";
const DEFAULT_STRATA_MODEL_NAME: &str = "strata-model";
const THINK_OPEN_NEWLINE: &str = "<think>\n";
const THINK_CLOSE_NEWLINE: &str = "</think>\n";

/// Active generation handle streaming [`TokenEvent`]s from a blocking [`StrataSession`] turn.
#[derive(Debug)]
struct StrataGenerationHandle {
    rx: tokio::sync::mpsc::Receiver<TokenEvent>,
    cancelled: Arc<AtomicBool>,
}

impl GenerationHandle for StrataGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.rx.recv().await })
    }

    fn abort(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// Thread-safe backend wrapping a loaded [`StrataEngine`] for `flm serve`, `flm chat`,
/// `flm agent`, and `flm-ffi` (`L189.B`).
#[derive(Debug)]
pub struct StrataBackend {
    engine: Arc<StrataEngine>,
    session: Arc<Mutex<StrataSession>>,
    model_name: String,
    pack_dir: PathBuf,
    caps: BackendCaps,
    descriptor: ModelDescriptor,
    adapter: String,
    quant_label: &'static str,
}

impl StrataBackend {
    /// Load a `strata` pack directory and construct a ready [`StrataBackend`].
    ///
    /// # Errors
    /// Propagates any pack validation, memory-budget, or workspace initialization error.
    pub fn load(pack_dir: impl AsRef<Path>, opts: StrataLoadOptions) -> Result<Self> {
        let engine = StrataEngine::load(pack_dir, opts)?;
        Self::from_engine(engine)
    }

    /// Load a `strata` pack from platform-agnostic [`StrataByteSources`] (`L191.C`).
    ///
    /// # Errors
    /// Propagates any validation, memory-budget, or workspace initialization error.
    pub fn from_byte_sources(sources: StrataByteSources, opts: StrataLoadOptions) -> Result<Self> {
        let engine = StrataEngine::from_byte_sources(sources, opts)?;
        Self::from_engine(engine)
    }

    /// Wrap an already-loaded [`StrataEngine`] into a [`StrataBackend`].
    ///
    /// # Errors
    /// Returns an error if allocating the initial [`StrataSession`] workspace fails.
    pub fn from_engine(engine: StrataEngine) -> Result<Self> {
        let session = engine.new_session()?;
        let pack_dir = engine.model().pack_dir().to_path_buf();
        let declared_name = engine.model().model_json().model_name.trim();
        let model_name = if declared_name.is_empty() {
            pack_dir
                .file_name()
                .and_then(|n| n.to_str())
                .map_or_else(|| DEFAULT_STRATA_MODEL_NAME.to_owned(), str::to_owned)
        } else {
            declared_name.to_owned()
        };

        let ctx_u32 = match u32::try_from(engine.fit_plan().context_len) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, context_len = engine.fit_plan().context_len, "context_len exceeds u32; capping");
                u32::MAX
            }
        };
        let has_gpu_weights = engine
            .model()
            .gpu()
            .is_some_and(flm_model::strata::StrataGpuAccel::has_any_gpu_weights);
        let execution_path = if has_gpu_weights {
            ExecutionPath::GpuVulkan
        } else {
            ExecutionPath::CpuReference
        };
        let caps = BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(ctx_u32),
            execution_path,
        };
        let adapter = engine.model().gpu().map_or_else(
            || {
                format!(
                    "cpu-{}-{}t",
                    std::env::consts::ARCH,
                    flm_common::parallelism::CpuThreadPool::global_num_threads()
                )
            },
            |g| g.device_name().to_owned(),
        );
        let quant_label = strata_quant_label(engine.expert_format());
        let descriptor = build_strata_descriptor(&pack_dir, quant_label);

        Ok(Self {
            engine: Arc::new(engine),
            session: Arc::new(Mutex::new(session)),
            model_name,
            pack_dir,
            caps,
            descriptor,
            adapter,
            quant_label,
        })
    }

    /// Underlying [`StrataEngine`].
    #[must_use]
    pub fn engine(&self) -> &StrataEngine {
        &self.engine
    }

    /// Pack directory path on disk.
    #[must_use]
    pub fn pack_dir(&self) -> &Path {
        &self.pack_dir
    }

    /// Reclaim clean file-backed `mmap`/`pread` page cache and PLE LRU cache under memory pressure (`L191.C`).
    #[must_use]
    pub fn trim_memory(&self) -> u64 {
        self.engine.trim_memory()
    }

    fn sampling_from_serve(
        &self,
        config: Option<&GenerationConfig>,
        seed: Option<u64>,
        greedy: bool,
    ) -> StrataSamplingParams {
        if greedy {
            return StrataSamplingParams::greedy();
        }
        let geom = self.engine.geometry();
        let temp = config.map_or(geom.default_temp, |c| {
            f64_to_f32_lossy(c.temperature, geom.default_temp)
        });
        if temp <= 0.0 {
            return StrataSamplingParams::greedy();
        }
        StrataSamplingParams {
            temperature: temp,
            top_p: config.map_or(geom.default_top_p, |c| {
                f64_to_f32_lossy(c.top_p, geom.default_top_p)
            }),
            top_k: config.map_or(geom.default_top_k, |c| c.top_k),
            min_p: 0.0,
            repetition_penalty: config
                .and_then(|c| c.repetition_penalty)
                .map_or(1.0, |v| f64_to_f32_lossy(v, 1.0)),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: seed.unwrap_or(1),
        }
    }

    fn sampling_from_agent(&self, req: &GenerateRequest) -> StrataSamplingParams {
        if req.temperature <= 0.0 {
            return StrataSamplingParams::greedy();
        }
        let geom = self.engine.geometry();
        StrataSamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k.unwrap_or(geom.default_top_k),
            min_p: req.min_p.unwrap_or(0.0),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: req.seed.unwrap_or(1),
        }
    }
}

pub(crate) const fn strata_quant_label(format: StrataExpertFormat) -> &'static str {
    match format {
        StrataExpertFormat::Q3kIq4Nl => QUANT_LABEL_Q3K,
        StrataExpertFormat::Nvfp4 => QUANT_LABEL_NVFP4,
    }
}

pub(crate) fn build_strata_descriptor(pack_dir: &Path, quant_label: &str) -> ModelDescriptor {
    let mut size_bytes = 0u64;
    let mut newest_mtime: Option<SystemTime> = None;
    let mut entries = Vec::new();
    match std::fs::read_dir(pack_dir) {
        Ok(rd) => {
            for item_res in rd {
                let item = match item_res {
                    Ok(i) => i,
                    Err(err) => {
                        tracing::trace!(error = %err, "skipping unreadable strata pack entry");
                        continue;
                    }
                };
                let path = item.path();
                if !path.is_file() {
                    continue;
                }
                match item.metadata() {
                    Ok(meta) => {
                        size_bytes = size_bytes.saturating_add(meta.len());
                        match meta.modified() {
                            Ok(mtime) => {
                                newest_mtime =
                                    Some(newest_mtime.map_or(mtime, |prev| prev.max(mtime)));
                                entries.push(ManifestEntry {
                                    relative_path: item.file_name().to_string_lossy().into_owned(),
                                    size_bytes: meta.len(),
                                    modified_at: mtime,
                                });
                            }
                            Err(err) => {
                                tracing::trace!(path = %path.display(), error = %err, "strata file mtime unavailable");
                            }
                        }
                    }
                    Err(err) => {
                        tracing::trace!(path = %path.display(), error = %err, "strata file metadata unavailable");
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(path = %pack_dir.display(), error = %err, "cannot scan strata pack directory");
        }
    }
    let digest = if entries.is_empty() {
        None
    } else {
        match ModelDigest::from_manifest(&entries) {
            Ok(d) => Some(d),
            Err(err) => {
                tracing::debug!(error = %err, "failed hashing strata pack manifest digest");
                None
            }
        }
    };
    let license = ["LICENSE", "LICENSE.txt", "LICENSE.md"]
        .iter()
        .find_map(|name| match std::fs::read_to_string(pack_dir.join(name)) {
            Ok(text) => Some(text),
            Err(err) => {
                tracing::trace!(file = name, error = %err, "strata license file absent");
                None
            }
        });
    ModelDescriptor {
        size_bytes: (size_bytes > 0).then_some(size_bytes),
        modified_at: newest_mtime,
        digest,
        family: Some(FAMILY_QWEN4EXP.to_owned()),
        parameter_count: None,
        quantization: Some(quant_label.to_owned()),
        format: None,
        license,
    }
}

impl InferenceBackend for StrataBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(
        &self,
    ) -> std::result::Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> std::result::Result<Vec<u32>, String> {
        self.engine
            .tokenizer()
            .encode(prompt)
            .map_err(|e| e.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> std::result::Result<String, String> {
        self.engine
            .tokenizer()
            .decode(tokens, false)
            .map_err(|e| e.to_string())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        let geom = self.engine.geometry();
        GenerationConfig {
            temperature: f64::from(geom.default_temp),
            top_p: f64::from(geom.default_top_p),
            top_k: geom.default_top_k,
            ..GenerationConfig::default()
        }
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let prompt_ids = self.encode(prompt, true)?;
        let starts_in_thinking =
            prompt.ends_with(THINK_OPEN_NEWLINE) || prompt.ends_with(THINK_OPEN_TAG);
        let req = StrataGenerateRequest {
            max_new_tokens: max_tokens.unwrap_or(DEFAULT_SERVE_MAX_TOKENS).max(1),
            sampling: self.sampling_from_serve(config, seed, greedy),
            starts_in_thinking,
            collect_stage_profile: false,
        };
        let mut sess = match self.session.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StrataBackend session mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        sess.reset();

        let mut prev_kind = starts_in_thinking.then_some(StrataStreamKind::Thinking);
        let mut cb_err: Option<String> = None;
        let out = sess
            .generate_tokens(&prompt_ids, &req, |kind, piece| {
                if prev_kind != Some(kind) {
                    let transition_tag = match (prev_kind, kind) {
                        (_, StrataStreamKind::Thinking) => Some(THINK_OPEN_NEWLINE),
                        (Some(StrataStreamKind::Thinking), StrataStreamKind::Content) => {
                            Some(THINK_CLOSE_NEWLINE)
                        }
                        _ => None,
                    };
                    if let Some(tag) = transition_tag {
                        match callback(tag, 0) {
                            Ok(true) => {}
                            Ok(false) => return false,
                            Err(err) => {
                                cb_err = Some(err);
                                return false;
                            }
                        }
                    }
                    prev_kind = Some(kind);
                }
                match callback(piece, 0) {
                    Ok(keep) => keep,
                    Err(err) => {
                        cb_err = Some(err);
                        false
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        drop(sess);
        if let Some(err) = cb_err {
            return Err(err);
        }
        Ok(out.raw_text)
    }

    fn supports_reasoning(&self) -> bool {
        true
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(self.engine.fit_plan().context_len)
    }

    fn quantization_method(&self) -> &str {
        self.quant_label
    }

    fn adapter_name(&self) -> String {
        self.adapter.clone()
    }

    fn platform(&self) -> crate::api::tool_dto::Platform {
        if self
            .engine
            .model()
            .gpu()
            .is_some_and(flm_model::strata::StrataGpuAccel::has_any_gpu_weights)
        {
            crate::api::tool_dto::Platform::Vulkan
        } else {
            crate::api::tool_dto::Platform::Cpu
        }
    }

    fn execution_path(&self) -> &'static str {
        if self
            .engine
            .model()
            .gpu()
            .is_some_and(flm_model::strata::StrataGpuAccel::has_any_gpu_weights)
        {
            crate::names::EXECUTION_PATH_VULKAN
        } else {
            crate::names::EXECUTION_PATH_CPU_REF
        }
    }
}

const fn map_chat_role(role: flm_tokenizer::chat_template::ChatRole) -> StrataChatRole {
    match role {
        flm_tokenizer::chat_template::ChatRole::System => StrataChatRole::System,
        flm_tokenizer::chat_template::ChatRole::Assistant
        | flm_tokenizer::chat_template::ChatRole::Thinking => StrataChatRole::Assistant,
        flm_tokenizer::chat_template::ChatRole::Tool => StrataChatRole::Tool,
        flm_tokenizer::chat_template::ChatRole::User => StrataChatRole::User,
    }
}

fn flatten_chat_parts(parts: &[flm_tokenizer::ContentPart]) -> String {
    let mut out = String::new();
    for part in parts {
        if let flm_tokenizer::ContentPart::Text(text) = part {
            out.push_str(text);
        }
    }
    out
}

impl flm_agent::InferenceBackend for StrataBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn default_thinking_enabled(&self) -> bool {
        false
    }

    fn prompt_prefills_open_think(&self, _enable_thinking: bool) -> bool {
        false
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        Some(self.engine.fit_plan().residency == ResolvedStrataResidency::LowRamStream)
    }

    fn model_id(&self) -> &str {
        &self.model_name
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        match self.engine.tokenizer().encode(text) {
            Ok(ids) => ids,
            Err(err) => {
                tracing::warn!(error = %err, "StrataBackend::tokenize failed; returning empty ids");
                Vec::new()
            }
        }
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let engine = Arc::clone(&self.engine);
        let session = Arc::clone(&self.session);
        let sampling = self.sampling_from_agent(&req);
        let max_new_tokens = req
            .max_tokens
            .map_or(DEFAULT_AGENT_MAX_TOKENS, |c| match usize::try_from(c.get()) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(error = %err, raw = c.get(), "max_tokens exceeds usize; using default");
                    DEFAULT_AGENT_MAX_TOKENS
                }
            })
            .max(1);
        let enable_thinking = matches!(req.enable_thinking, Some(true));

        Box::pin(async move {
            let chat_msgs = flm_agent::prompt::map_agent_messages_to_chat(&req.messages);
            let strata_msgs: Vec<StrataChatMessage> = chat_msgs
                .into_iter()
                .map(|m| StrataChatMessage {
                    role: map_chat_role(m.role),
                    content: flatten_chat_parts(&m.content),
                    reasoning_content: None,
                })
                .collect();
            let prompt = format_strata_chat_prompt(
                &strata_msgs,
                enable_thinking,
                StrataReasoningEffort::Medium,
                true,
            )
            .map_err(|e| e.to_string())?;
            let prompt_ids = engine
                .tokenizer()
                .encode(&prompt)
                .map_err(|e| e.to_string())?;

            let (tx, rx) = tokio::sync::mpsc::channel(STREAM_CHANNEL_CAPACITY);
            let cancelled = Arc::new(AtomicBool::new(false));
            let cancelled_bg = Arc::clone(&cancelled);
            let total_prompt_u32 = match u32::try_from(prompt_ids.len()) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(error = %err, prompt_tokens = prompt_ids.len(), "prompt token count exceeds u32");
                    u32::MAX
                }
            };

            let _worker = tokio::task::spawn_blocking(move || {
                let mut sess = match session.lock() {
                    Ok(g) => g,
                    Err(poisoned) => {
                        tracing::warn!("StrataBackend agent session mutex poisoned; recovering");
                        poisoned.into_inner()
                    }
                };
                sess.reset();
                let gen_req = StrataGenerateRequest {
                    max_new_tokens,
                    sampling,
                    starts_in_thinking: enable_thinking,
                    collect_stage_profile: false,
                };
                if let Err(err) = tx.blocking_send(TokenEvent::Prefill {
                    cached_tokens: 0,
                    processed_tokens: 0,
                    total_tokens: total_prompt_u32,
                }) {
                    tracing::trace!(error = %err, "StrataBackend receiver dropped before Prefill");
                    return;
                }
                let result = sess.generate_tokens(&prompt_ids, &gen_req, |kind, piece| {
                    if cancelled_bg.load(Ordering::Acquire) {
                        return false;
                    }
                    let ev = match kind {
                        StrataStreamKind::Thinking => TokenEvent::Reasoning(piece.to_owned()),
                        StrataStreamKind::Content => TokenEvent::Content(piece.to_owned()),
                    };
                    match tx.blocking_send(ev) {
                        Ok(()) => true,
                        Err(err) => {
                            tracing::trace!(error = %err, "StrataBackend receiver dropped mid-stream");
                            false
                        }
                    }
                });
                drop(sess);
                match result {
                    Ok(_) => {
                        if let Err(err) = tx.blocking_send(TokenEvent::Finish) {
                            tracing::trace!(error = %err, "StrataBackend receiver dropped before Finish");
                        }
                    }
                    Err(err) => {
                        if let Err(send_err) = tx.blocking_send(TokenEvent::Error(err.to_string()))
                        {
                            tracing::trace!(error = %send_err, "StrataBackend receiver dropped before Error");
                        }
                    }
                }
            });

            let handle: Box<dyn GenerationHandle> =
                Box::new(StrataGenerationHandle { rx, cancelled });
            Ok(handle)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn strata_backend_serves_both_serve_and_agent_traits_on_synthetic_pack() {
        let dir = tempfile::tempdir().expect("tempdir");
        flm_model::strata::write_synthetic_strata_pack(
            dir.path(),
            flm_model::strata::SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 42,
                nvfp4_ple: false,
            },
        )
        .expect("write synthetic strata pack");

        let backend = StrataBackend::load(dir.path(), StrataLoadOptions::default())
            .expect("load StrataBackend");
        assert_eq!(
            InferenceBackend::chat_template_style(&backend).expect("style"),
            ChatTemplateStyle::ChatMl
        );
        assert!(InferenceBackend::supports_reasoning(&backend));
        assert!(InferenceBackend::supports_tools(&backend));
        assert!(InferenceBackend::max_context_length(&backend).is_some());

        let mut streamed = String::new();
        let raw = InferenceBackend::generate_stream(
            &backend,
            "hello",
            None,
            Some(4),
            Some(1),
            true,
            &mut |piece, _id| {
                streamed.push_str(piece);
                Ok(true)
            },
        )
        .expect("serve generate_stream");
        assert!(!raw.is_empty() || !streamed.is_empty());

        let agent_req = GenerateRequest {
            messages: vec![flm_agent::Message {
                id: flm_agent::MessageId::new("u1"),
                role: flm_agent::Role::User,
                content: vec![flm_agent::ContentPart::Text("hi".to_owned())],
                meta: flm_agent::MessageMeta::default(),
            }],
            temperature: 0.0,
            max_tokens: Some(TokenCount::new(4)),
            enable_thinking: Some(false),
            ..GenerateRequest::default()
        };
        let mut handle = flm_agent::InferenceBackend::generate(&backend, agent_req)
            .await
            .expect("agent generate");
        let mut saw_finish = false;
        while let Some(ev) = handle.next_event().await {
            if matches!(ev, TokenEvent::Finish) {
                saw_finish = true;
                break;
            }
            assert!(
                !matches!(ev, TokenEvent::Error(_)),
                "unexpected error {ev:?}"
            );
        }
        assert!(saw_finish, "agent generation handle must emit Finish");
    }
}
