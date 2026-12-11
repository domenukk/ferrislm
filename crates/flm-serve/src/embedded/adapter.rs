#![forbid(unsafe_code)]
//! Adapter bridging [`flm_agent::InferenceBackend`] into [`crate::InferenceBackend`] for embedded serving (`L114.B.3`, `L181.A`).

use std::{
    path::Path,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use flm_chat::ChatError;
use flm_common::GenerationConfig;
use flm_tokenizer::{Tokenizer, chat_template::ToolSpec, load_tokenizer_from_dir};

use super::diagnostics::{
    extract_tools_and_thinking_from_prompt, validate_known_chat_template_model_type,
};
use crate::{
    InferenceBackend as ServeInferenceBackend, StreamGenerationOptions,
    backend::{
        ArchEvidence, ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor,
        detect_chat_template_style,
    },
};

const OPEN_THINK_TAG: &str = "<think>";
const CLOSE_THINK_TAG: &str = "</think>";
const ERR_EMBEDDED_CHAT_TEMPLATE_UNDETECTED: &str =
    "Unable to detect chat template style for mounted model directory";
const ERR_EMBEDDED_MODEL_METADATA_UNREADABLE: &str =
    "Unable to read model metadata from mounted model directory";

static EMBEDDED_ANONYMOUS_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn shared_embedded_stream_runtime() -> Result<&'static tokio::runtime::Runtime, String> {
    static STREAM_RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    STREAM_RT
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(|e| format!("failed to build embedded stream runtime: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Metadata resolved from a mounted model directory (`config.json`, `tokenizer.flmtok`, `tokenizer.json`).
pub struct MountedModelMetadata {
    /// Detected chat template style, if known.
    pub chat_template_style: Option<ChatTemplateStyle>,
    /// Parsed model descriptor.
    pub model_descriptor: ModelDescriptor,
    /// Loaded tokenizer, if present on disk.
    pub tokenizer: Option<Arc<dyn Tokenizer>>,
}

impl std::fmt::Debug for MountedModelMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MountedModelMetadata")
            .field("chat_template_style", &self.chat_template_style)
            .field("model_descriptor", &self.model_descriptor)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .finish_non_exhaustive()
    }
}

/// Resolves [`MountedModelMetadata`] from an optional mounted model directory (`L181.A`).
///
/// # Errors
/// Returns [`ChatError::Config`] if `mounted_dir` is `Some` and its template, metadata, or tokenizer fails to load.
pub fn resolve_mounted_model_metadata(
    model_name: &str,
    mounted_dir: Option<&Path>,
) -> Result<MountedModelMetadata, ChatError> {
    let Some(dir) = mounted_dir else {
        let style = crate::inference::template::classify_model_type(model_name);
        if style.is_none() {
            match validate_known_chat_template_model_type(model_name) {
                Ok(_known) => {}
                Err(u) => {
                    tracing::warn!(model_type = u.model_type(), "unknown unmounted model_type");
                }
            }
        }
        return Ok(MountedModelMetadata {
            chat_template_style: style,
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: None,
        });
    };
    let disp = dir.display();
    let style = detect_chat_template_style(dir, ArchEvidence::default()).map_err(|e| {
        ChatError::Config {
            details: format!("{ERR_EMBEDDED_CHAT_TEMPLATE_UNDETECTED}: {disp} ({e})"),
        }
    })?;
    let descriptor = ModelDescriptor::from_model_dir(dir).map_err(|e| ChatError::Config {
        details: format!("{ERR_EMBEDDED_MODEL_METADATA_UNREADABLE}: {disp} ({e})"),
    })?;
    let has_tok = dir
        .join(flm_tokenizer::bpe::filenames::TOKENIZER_FLMTOK)
        .exists()
        || dir
            .join(flm_tokenizer::bpe::filenames::TOKENIZER_JSON)
            .exists();
    let tokenizer = if has_tok {
        Some(load_tokenizer_from_dir(dir).map_err(|e| ChatError::Config {
            details: format!("Failed to load tokenizer from mounted model dir {disp}: {e}"),
        })?)
    } else {
        tracing::debug!(dir = %disp, "using UTF-8 byte tokenizer fallback");
        None
    };
    Ok(MountedModelMetadata {
        chat_template_style: Some(style),
        model_descriptor: descriptor,
        tokenizer,
    })
}

fn is_already_chat_templated_prompt(p: &str) -> bool {
    p.contains("<|im_start|>")
        || p.contains("<role>SYSTEM</role>")
        || p.contains("<role>HUMAN</role>")
        || p.contains("<|turn>")
        || p.contains("<|start_header_id|>")
        || p.contains("[INST]")
        || p.contains("<｜User｜>")
        || p.contains("<|channel|>")
        || p.contains(flm_tokenizer::chat_template::dialects::extended::GIGACHAT4_ROLE_SEP_MARKER)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamStep {
    Continue,
    Abort,
    Done,
}

struct StreamRelayState {
    full: String,
    seq: u32,
    in_think: bool,
    token_buf: Vec<u32>,
}

fn emit_tag_piece(
    st: &mut StreamRelayState,
    tag: &str,
    cb: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
) -> Result<bool, String> {
    let tok = st.seq;
    st.seq = st.seq.saturating_add(1);
    st.full.push_str(tag);
    cb(tag, tok)
}

/// Adapter bridging [`flm_agent::InferenceBackend`] into [`ServeInferenceBackend`] (`L114.B.3`).
pub struct AppServeBackendAdapter {
    inner: Arc<dyn flm_agent::InferenceBackend>,
    model_name: String,
    chat_template_style: Option<ChatTemplateStyle>,
    model_descriptor: ModelDescriptor,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    take_token_buf: fn() -> Vec<u32>,
    return_token_buf: fn(Vec<u32>),
}

impl std::fmt::Debug for AppServeBackendAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppServeBackendAdapter")
            .field("model_name", &self.model_name)
            .field("chat_template_style", &self.chat_template_style)
            .field("model_descriptor", &self.model_descriptor)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .finish_non_exhaustive()
    }
}

const INITIAL_CHUNK_TOKEN_BUF_CAPACITY: usize = 16;

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static DEFAULT_CHUNK_TOKEN_BUF: std::cell::RefCell<Vec<u32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn default_take_token_buf() -> Vec<u32> {
    DEFAULT_CHUNK_TOKEN_BUF.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mut buf = std::mem::take(&mut *slot);
        buf.clear();
        if buf.capacity() == 0 {
            buf.reserve(INITIAL_CHUNK_TOKEN_BUF_CAPACITY);
        }
        buf
    })
}

fn default_return_token_buf(mut buf: Vec<u32>) {
    if buf.capacity() == 0 {
        return;
    }
    buf.clear();
    DEFAULT_CHUNK_TOKEN_BUF.with(|cell| {
        let mut slot = cell.borrow_mut();
        if buf.capacity() > slot.capacity() {
            *slot = buf;
        }
    });
}

impl AppServeBackendAdapter {
    /// Constructs a new [`AppServeBackendAdapter`] around `inner` and resolved [`MountedModelMetadata`].
    #[must_use]
    pub fn new(
        inner: Arc<dyn flm_agent::InferenceBackend>,
        model_name: String,
        mounted: MountedModelMetadata,
    ) -> Self {
        Self {
            inner,
            model_name,
            chat_template_style: mounted.chat_template_style,
            model_descriptor: mounted.model_descriptor,
            tokenizer: mounted.tokenizer,
            take_token_buf: default_take_token_buf,
            return_token_buf: default_return_token_buf,
        }
    }

    /// Attaches pooled `Vec<u32>` checkout/return callbacks so repeated streams avoid reallocating.
    #[must_use]
    pub fn with_chunk_token_buf_pool(
        mut self,
        take_token_buf: fn() -> Vec<u32>,
        return_token_buf: fn(Vec<u32>),
    ) -> Self {
        self.take_token_buf = take_token_buf;
        self.return_token_buf = return_token_buf;
        self
    }

    fn relay_stream_event(
        &self,
        st: &mut StreamRelayState,
        ev: flm_agent::TokenEvent,
        fallback_tok: Option<u32>,
        cb: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<StreamStep, String> {
        let ev_tok = ev.token_id().or(fallback_tok);
        match ev {
            flm_agent::TokenEvent::Reasoning(r) if r.is_empty() => Ok(StreamStep::Continue),
            flm_agent::TokenEvent::Reasoning(r) => {
                if !st.in_think {
                    if !r.starts_with(OPEN_THINK_TAG) && !emit_tag_piece(st, OPEN_THINK_TAG, cb)? {
                        return Ok(StreamStep::Abort);
                    }
                    st.in_think = true;
                }
                let tok = self.resolve_chunk_token_id(&r, ev_tok, &mut st.seq, &mut st.token_buf);
                st.full.push_str(&r);
                if !cb(&r, tok)? {
                    return Ok(StreamStep::Abort);
                }
                if r.contains(CLOSE_THINK_TAG) {
                    st.in_think = false;
                }
                Ok(StreamStep::Continue)
            }
            flm_agent::TokenEvent::Content(text) => {
                if std::mem::replace(&mut st.in_think, false)
                    && !emit_tag_piece(st, CLOSE_THINK_TAG, cb)?
                {
                    return Ok(StreamStep::Abort);
                }
                let tok =
                    self.resolve_chunk_token_id(&text, ev_tok, &mut st.seq, &mut st.token_buf);
                st.full.push_str(&text);
                Ok(if cb(&text, tok)? {
                    StreamStep::Continue
                } else {
                    StreamStep::Abort
                })
            }
            flm_agent::TokenEvent::Finish => Ok(StreamStep::Done),
            flm_agent::TokenEvent::Error(err) => Err(err),
            flm_agent::TokenEvent::Queued { .. } | flm_agent::TokenEvent::Prefill { .. } => {
                Ok(StreamStep::Continue)
            }
        }
    }

    fn drive_stream_via_bg_runtime(
        &self,
        req: flm_agent::GenerateRequest,
        cb: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let rt = shared_embedded_stream_runtime()?;
        let inner = Arc::clone(&self.inner);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancelled);
        let (ev_tx, ev_rx) = std::sync::mpsc::sync_channel(0);
        std::thread::spawn(move || {
            rt.block_on(async move {
                match inner.generate(req).await {
                    Ok(mut s) => {
                        while let Some(ev) = s.next_event().await {
                            let send_closed = match ev_tx.send(Ok((ev, s.last_token_id()))) {
                                Ok(()) => false,
                                Err(closed_err) => {
                                    tracing::trace!("{closed_err}");
                                    true
                                }
                            };
                            if cancel_bg.load(Ordering::Acquire) || send_closed {
                                s.abort();
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        if let Err(se) = ev_tx.send(Err(err)) {
                            tracing::trace!("{se}");
                        }
                    }
                }
            });
        });
        let mut st = StreamRelayState {
            full: String::new(),
            seq: 1,
            in_think: false,
            token_buf: (self.take_token_buf)(),
        };
        while let Ok(item) = ev_rx.recv() {
            let (ev, last_tok) = item?;
            match self.relay_stream_event(&mut st, ev, last_tok, cb)? {
                StreamStep::Continue => {}
                StreamStep::Abort => {
                    cancelled.store(true, Ordering::Release);
                    (self.return_token_buf)(std::mem::take(&mut st.token_buf));
                    return Ok(std::mem::take(&mut st.full));
                }
                StreamStep::Done => break,
            }
        }
        if st.in_think {
            let keep = emit_tag_piece(&mut st, CLOSE_THINK_TAG, cb)?;
            tracing::trace!(keep, "closed trailing reasoning");
        }
        (self.return_token_buf)(std::mem::take(&mut st.token_buf));
        Ok(std::mem::take(&mut st.full))
    }

    fn run_stream_with_request(
        &self,
        req: flm_agent::GenerateRequest,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
        {
            return tokio::task::block_in_place(|| self.drive_stream_via_bg_runtime(req, callback));
        }
        self.drive_stream_via_bg_runtime(req, callback)
    }

    fn resolve_chunk_token_id(
        &self,
        chunk: &str,
        event_token_id: Option<u32>,
        next_seq: &mut u32,
        token_buf: &mut Vec<u32>,
    ) -> u32 {
        let fallback = *next_seq;
        *next_seq = next_seq.saturating_add(1);
        if let Some(real_id) = event_token_id {
            return real_id;
        }
        if let Some(first_id) = self.tokenizer.as_ref().and_then(|tok| {
            token_buf.clear();
            let res = flm_tokenizer::with_thread_local_scratch(|scratch| {
                tok.encode_into(
                    chunk,
                    flm_tokenizer::EncodeOptions::NO_SPECIAL,
                    scratch,
                    token_buf,
                )
            });
            match res {
                Ok(()) => token_buf.first().copied(),
                Err(err) => {
                    tracing::trace!("chunk token encode fallback: {err}");
                    None
                }
            }
        }) {
            return first_id;
        }
        fallback
    }

    /// Builds an [`flm_agent::GenerateRequest`] from serving parameters and prompt templates (`L114.B.3`).
    #[must_use]
    pub fn build_generate_request(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        overrides: &flm_common::SamplingRequestOverrides,
        tools: &[ToolSpec],
        tool_choice: Option<&str>,
        session_id: Option<&str>,
    ) -> flm_agent::GenerateRequest {
        let default_cfg = self.default_gen_config();
        let active_cfg = config.unwrap_or(&default_cfg);
        let model_defaults = flm_common::ModelSamplingDefaults::from_generation_config(active_cfg);
        let user_sampling = flm_common::SamplingConfig::default();
        let resolved_sampler =
            flm_common::SamplingPolicy::resolve(&model_defaults, &user_sampling, overrides);
        let resolved_max = flm_common::SamplingPolicy::resolve_max_tokens(
            &model_defaults,
            &user_sampling,
            overrides,
            self.max_context_length(),
        )
        .and_then(|n| {
            u32::try_from(n).map_or(None, |v| Some(flm_agent::types::TokenCount::new(v)))
        });

        let (mut parsed_tools, parsed_choice, enable_thinking) =
            extract_tools_and_thinking_from_prompt(prompt);
        if !tools.is_empty() {
            parsed_tools = tools
                .iter()
                .map(|t| {
                    flm_agent::tool::ToolSpec::new(
                        flm_agent::types::ToolName::new(&t.name),
                        t.description.clone(),
                        t.parameters.clone(),
                    )
                })
                .collect();
        }
        let resolved_choice = match tool_choice {
            Some("none") => Some(flm_agent::ToolChoice::None),
            Some("required" | "any") => Some(flm_agent::ToolChoice::Required),
            Some("auto") => Some(flm_agent::ToolChoice::Auto),
            Some(named) => Some(flm_agent::ToolChoice::Named(named.to_owned())),
            None => parsed_choice,
        };
        let resolved_sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || {
                    format!(
                        "embedded-srv-{}-{}",
                        self.model_name,
                        EMBEDDED_ANONYMOUS_REQ_SEQ.fetch_add(1, Ordering::Relaxed)
                    )
                },
                str::to_owned,
            );
        let pre_tokenized = is_already_chat_templated_prompt(prompt)
            .then_some(self.tokenizer.as_ref())
            .flatten()
            .and_then(|tok| {
                match tok.encode_with_options(
                    prompt,
                    flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION,
                ) {
                    Ok(tokens) if !tokens.is_empty() => Some(tokens),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::trace!("chat-templated prompt encode fallback: {err}");
                        None
                    }
                }
            });
        let (messages, partial_token_ids) = match pre_tokenized {
            Some(tokens) => (Vec::new(), Some(tokens)),
            None => (vec![flm_agent::Message::user(prompt)], None),
        };
        flm_agent::GenerateRequest {
            messages,
            temperature: resolved_sampler.temperature,
            top_p: resolved_sampler.top_p.unwrap_or(1.0),
            repetition_penalty: resolved_sampler.repetition_penalty,
            top_k: resolved_sampler.top_k,
            min_p: resolved_sampler.min_p,
            enable_thinking,
            reasoning_budget: None,
            max_tokens: resolved_max,
            session_id: Some(flm_agent::types::SessionId::new(resolved_sid)),
            priority: flm_agent::RunPriority::Interactive,
            mode: flm_agent::SessionExecutionMode::Standard,
            partial_token_ids,
            seed: resolved_sampler.seed,
            tools: parsed_tools,
            tool_choice: resolved_choice,
            grammar_schema: None,
        }
    }
}

impl ServeInferenceBackend for AppServeBackendAdapter {
    fn adapter_name(&self) -> String {
        self.model_name.clone()
    }
    fn model_name(&self) -> &str {
        &self.model_name
    }
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        self.chat_template_style
            .ok_or_else(|| ChatTemplateStyleError::Undeclared {
                model: self.model_name.clone(),
            })
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        self.model_descriptor.clone()
    }
    fn supports_reasoning(&self) -> bool {
        self.inner.caps().supports_reasoning
    }
    fn supports_tools(&self) -> bool {
        self.inner.caps().supports_tools
    }
    fn max_context_length(&self) -> Option<usize> {
        match usize::try_from(self.inner.caps().max_context_length.get()) {
            Ok(n) => Some(n).filter(|&len| len > 0),
            Err(err) => {
                tracing::warn!("EmbeddedServer backend max_context_length overflows usize: {err}");
                None
            }
        }
    }
    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        if let Some(ref tok) = self.tokenizer {
            return tok.encode(prompt, add_special).map_err(|e| e.to_string());
        }
        Ok(prompt.bytes().map(u32::from).collect())
    }
    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        if let Some(ref tok) = self.tokenizer {
            return tok.decode(tokens, false).map_err(|e| e.to_string());
        }
        let mut bytes = Vec::with_capacity(tokens.len());
        for &t in tokens {
            match u8::try_from(t) {
                Ok(b) => bytes.push(b),
                Err(err) => {
                    tracing::trace!(token = t, error = %err, "Skipping out-of-byte-range token in fallback decode");
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }
    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let overrides = flm_common::SamplingRequestOverrides {
            max_tokens,
            seed,
            greedy,
            ..flm_common::SamplingRequestOverrides::default()
        };
        let req = self.build_generate_request(prompt, config, &overrides, &[], None, None);
        self.run_stream_with_request(req, callback)
    }
    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let overrides = flm_common::SamplingRequestOverrides {
            max_tokens: opts.max_tokens,
            seed: opts.seed,
            greedy: opts.greedy,
            ..flm_common::SamplingRequestOverrides::default()
        };
        let req = self.build_generate_request(
            prompt,
            opts.config,
            &overrides,
            opts.tools,
            opts.tool_choice,
            opts.session_id,
        );
        self.run_stream_with_request(req, callback)
    }
}
