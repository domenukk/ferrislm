//! Browser `wasm32` + WebGPU + OPFS execution bridge for `StrataEngine` (`L191.C`).
//!
//! Mounts multi-file Strata packs over 64-bit `OpfsByteSource` handles with `< 512 MiB` heap.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{GenerateRequest, GenerationHandle, TokenEvent};
use flm_common::memory_budget::StrataResidencyMode;
use flm_engine::{
    DecodeStream, ERR_YIELD_BUDGET_ABORTED, YieldBudget, collect_eos_token_ids,
    strata_exec::{
        StrataByteSources, StrataEngine, StrataLatentDenseFormat, StrataLoadOptions, StrataSampler,
        StrataSamplingParams, StrataSession,
    },
    suppress_eos_logits,
};
use flm_model::strata::{
    CHATML_IM_END, StrataChatMessage, StrataChatRole, StrataReasoningEffort,
    format_strata_chat_prompt,
};
use flm_tokenizer::Tokenizer;
use gpu_compute::{device::ComputeDevice, wgpu::WgpuDevice};

use super::{
    OpfsStrataLatentDenseKind, TOKEN_DECODE_SCRATCH_CAPACITY_BYTES, WebGenerationHandle,
    WebStreamTokenParser, collect_prompt_text_for_model_with_tools_and_thinking,
    flush_trailing_stream_events, generation_token_budget, governor,
    open_strata_pack_from_opfs_with_multiplexer, resolve_sampling_options, stream_parser,
};
use crate::{
    error::{Result, WebError},
    storage::OpfsHandleMultiplexer,
    verified_dir::VerifiedOpfsModelDir,
};

/// Maximum `labels.bin` byte size (`16 MiB` generous cap; 48 × 512 × 4 = 96 KiB in practice).
const MAX_STRATA_LABELS_BYTES: u64 = 16 * 1024 * 1024;
/// Prompt prefill cooperative yield chunk size in browser Web Workers (`64` tokens: matches
/// `LOWRAM_BATCH_PREFILL_CAP` so up to 64 prompt tokens share a single layer-major OPFS/HTTP pass
/// with `< 8 MiB` transient scratch instead of sweeping all 48 layers every 8 tokens).
const WEB_STRATA_PREFILL_CHUNK_TOKENS: usize = 64;
/// Opening `<think>` suffix appended on Strata tool turns when thinking is explicitly enabled.
const STRATA_THINK_OPEN_SUFFIX: &str = "<think>\n";
/// Empty closed `<think>` suffix appended on Strata tool turns when thinking is disabled.
const STRATA_THINK_EMPTY_SUFFIX: &str = "<think>\n\n</think>\n\n";
/// Trailing `ChatML` turn terminator with newline stripped on assistant continuation turns.
const STRATA_IM_END_NL: &str = "<|im_end|>\n";
/// Maximum consecutive suppressed EOS tokens tolerated after a think block before terminating.
const MAX_STRATA_SUPPRESSED_EOS_ATTEMPTS: usize = 2;

/// Cached `StrataSession` plus owning `session_id` and committed `token_history` for prefix reuse.
pub(super) struct CachedStrataSession {
    pub(super) session_id: Option<flm_agent::types::SessionId>,
    pub(super) token_history: Vec<u32>,
    pub(super) session: StrataSession,
}

struct CheckedOutStrataSession {
    session: StrataSession,
    token_history: Vec<u32>,
    reused_prefix_len: usize,
}

/// Loaded `StrataEngine` + recycled `StrataSession` owned by [`super::WebLocalBackend`] (`L191.C`).
pub(super) struct StrataWebRuntime {
    pub(super) engine: StrataEngine,
    pub(super) session_slot: Mutex<Option<CachedStrataSession>>,
    pub(super) default_gen_config: flm_common::GenerationConfig,
}

impl core::fmt::Debug for StrataWebRuntime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StrataWebRuntime")
            .field("layers", &self.engine.geometry().n_layers)
            .field("context_len", &self.engine.fit_plan().context_len)
            .finish_non_exhaustive()
    }
}

impl StrataWebRuntime {
    pub(super) const fn new(
        engine: StrataEngine,
        warm_session: StrataSession,
        default_gen_config: flm_common::GenerationConfig,
    ) -> Self {
        Self {
            engine,
            session_slot: Mutex::new(Some(CachedStrataSession {
                session_id: None,
                token_history: Vec::new(),
                session: warm_session,
            })),
            default_gen_config,
        }
    }

    pub(super) fn has_cached_session(&self) -> bool {
        match self.session_slot.lock() {
            Ok(g) => g.is_some(),
            Err(poisoned) => poisoned.into_inner().is_some(),
        }
    }

    fn checkout_session(
        &self,
        session_id: Option<&flm_agent::types::SessionId>,
        prompt_ids: &[u32],
    ) -> Result<CheckedOutStrataSession> {
        let existing = match self.session_slot.lock() {
            Ok(mut g) => g.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(mut cached) = existing {
            let can_reuse = session_id.is_some()
                && cached.session_id.as_ref() == session_id
                && !cached.token_history.is_empty()
                && cached.session.position() == cached.token_history.len()
                && cached.token_history.len() < prompt_ids.len()
                && prompt_ids.starts_with(&cached.token_history);
            if can_reuse {
                let reused_prefix_len = cached.token_history.len();
                return Ok(CheckedOutStrataSession {
                    session: cached.session,
                    token_history: cached.token_history,
                    reused_prefix_len,
                });
            }
            cached.session.reset();
            cached.token_history.clear();
            return Ok(CheckedOutStrataSession {
                session: cached.session,
                token_history: cached.token_history,
                reused_prefix_len: 0,
            });
        }
        let session = self
            .engine
            .new_session()
            .map_err(|err| WebError::Engine(format!("StrataEngine::new_session failed: {err}")))?;
        Ok(CheckedOutStrataSession {
            session,
            token_history: Vec::new(),
            reused_prefix_len: 0,
        })
    }

    fn checkin_session(
        &self,
        mut session_id: Option<flm_agent::types::SessionId>,
        mut token_history: Vec<u32>,
        mut session: StrataSession,
    ) {
        if session.position() != token_history.len() {
            session.reset();
            token_history.clear();
            session_id = None;
        }
        let entry = CachedStrataSession {
            session_id,
            token_history,
            session,
        };
        match self.session_slot.lock() {
            Ok(mut g) => *g = Some(entry),
            Err(poisoned) => *poisoned.into_inner() = Some(entry),
        }
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn load_strata_web_runtime_from_opfs(
    dir: &VerifiedOpfsModelDir,
    device: Arc<WgpuDevice>,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<(Arc<StrataWebRuntime>, Arc<dyn Tokenizer>, usize)> {
    let mut pack = open_strata_pack_from_opfs_with_multiplexer(dir, multiplexer).await?;
    let labels_bytes = {
        let labels_src = pack.labels_bin.take().ok_or_else(|| {
            WebError::Manifest(format!(
                "StrataPack '{}' is missing required labels.bin",
                dir.directory_name()
            ))
        })?;
        let labels_len_u64 = labels_src.len_u64();
        if labels_len_u64 > MAX_STRATA_LABELS_BYTES {
            return Err(WebError::Manifest(format!(
                "labels.bin ({labels_len_u64} B) exceeds {MAX_STRATA_LABELS_BYTES} B limit"
            )));
        }
        let labels_len = usize::try_from(labels_len_u64)
            .map_err(|_e| WebError::Manifest("labels.bin length overflows usize".to_owned()))?;
        let mut buf = vec![0u8; labels_len];
        labels_src
            .read_exact_at_u64(0, &mut buf)
            .map_err(|err| WebError::Opfs(format!("Failed reading labels.bin from OPFS: {err}")))?;
        buf
    };

    let latent_dense_format = match pack.latent_dense_kind {
        OpfsStrataLatentDenseKind::Q4_0 => StrataLatentDenseFormat::Q4_0,
        OpfsStrataLatentDenseKind::Q8_0 => StrataLatentDenseFormat::Q8_0,
    };

    let sources = StrataByteSources {
        pack_name: dir.directory_name().to_owned(),
        skeleton_gguf: pack.skeleton_gguf,
        experts_bin: pack.experts_bin,
        latent_dense: pack.latent_dense,
        latent_dense_format,
        alt_latent_dense: None,
        ple_gguf: pack.ple_gguf,
        model_json: pack.model_json_bytes,
        index_txt: Some(pack.index_bytes),
        native_experts_txt: pack.native_experts_bytes,
        labels_bin: labels_bytes,
        scales_f32: pack.scale_files,
        tokenizer_files: pack.tokenizer_files,
    };

    let gpu_dev: Arc<dyn ComputeDevice> = device;
    let engine = StrataEngine::from_byte_sources(
        sources,
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            gpu_device: Some(gpu_dev),
            ..StrataLoadOptions::default()
        },
    )
    .map_err(|err| WebError::Engine(format!("StrataEngine::from_byte_sources failed: {err}")))?;

    let warm_session = engine
        .new_session()
        .map_err(|err| WebError::Engine(format!("StrataEngine::new_session failed: {err}")))?;
    let tokenizer = Arc::clone(engine.tokenizer().inner());
    let ctx_len = engine.fit_plan().context_len;
    let runtime = Arc::new(StrataWebRuntime::new(
        engine,
        warm_session,
        pack.generation_config,
    ));
    Ok((runtime, tokenizer, ctx_len))
}

fn to_strata_sampling(opts: &flm_engine::SamplingOptions) -> StrataSamplingParams {
    if opts.greedy || opts.temperature <= 0.0 {
        return StrataSamplingParams::greedy();
    }
    StrataSamplingParams {
        temperature: opts.temperature,
        top_k: opts.top_k.unwrap_or(20),
        top_p: opts.top_p.unwrap_or(0.95),
        min_p: opts.min_p.unwrap_or(0.0),
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: opts.repetition_penalty.unwrap_or(1.0),
        seed: opts.seed.unwrap_or(1),
    }
}

const fn map_strata_role(role: flm_tokenizer::chat_template::ChatRole) -> StrataChatRole {
    match role {
        flm_tokenizer::chat_template::ChatRole::System => StrataChatRole::System,
        flm_tokenizer::chat_template::ChatRole::Assistant
        | flm_tokenizer::chat_template::ChatRole::Thinking => StrataChatRole::Assistant,
        flm_tokenizer::chat_template::ChatRole::Tool => StrataChatRole::Tool,
        flm_tokenizer::chat_template::ChatRole::User => StrataChatRole::User,
    }
}

pub(super) struct FormattedStrataPrompt {
    pub(super) prompt_text: String,
    pub(super) initial_thinking: bool,
}

fn last_non_empty_message_role(messages: &[flm_agent::Message]) -> Option<flm_agent::Role> {
    messages.iter().rev().find_map(|msg| {
        let has_non_empty_part = msg.content.iter().any(|part| match part {
            flm_agent::ContentPart::Text(text) | flm_agent::ContentPart::Reasoning(text) => {
                !text.trim().is_empty()
            }
            flm_agent::ContentPart::ToolCall { name, .. } => !name.trim().is_empty(),
            flm_agent::ContentPart::ToolResult { id, output, .. } => {
                !id.as_str().trim().is_empty() || !output.trim().is_empty()
            }
        });
        has_non_empty_part.then_some(msg.role)
    })
}

pub(super) fn format_web_strata_prompt(req: &GenerateRequest) -> Result<FormattedStrataPrompt> {
    let Some(last_role) = last_non_empty_message_role(&req.messages) else {
        return Err(WebError::EmptyPrompt);
    };
    let add_generation_prompt = last_role != flm_agent::Role::Assistant;
    let enable_thinking = matches!(req.enable_thinking, Some(true));
    if !req.tools.is_empty() {
        let mut rendered = collect_prompt_text_for_model_with_tools_and_thinking(
            &req.messages,
            None,
            &req.tools,
            req.enable_thinking,
        )?;
        if add_generation_prompt {
            if enable_thinking {
                if !stream_parser::prompt_ends_with_open_thought_tag(&rendered) {
                    rendered.push_str(STRATA_THINK_OPEN_SUFFIX);
                }
            } else if !rendered.ends_with(STRATA_THINK_EMPTY_SUFFIX) {
                rendered.push_str(STRATA_THINK_EMPTY_SUFFIX);
            }
        }
        let initial_thinking =
            add_generation_prompt && stream_parser::prompt_ends_with_open_thought_tag(&rendered);
        return Ok(FormattedStrataPrompt {
            prompt_text: rendered,
            initial_thinking,
        });
    }
    let chat_msgs = flm_agent::prompt::map_agent_messages_to_chat(&req.messages);
    let strata_msgs: Vec<StrataChatMessage> = chat_msgs
        .into_iter()
        .filter_map(|m| {
            let mut body = String::new();
            for part in &m.content {
                if let flm_tokenizer::ContentPart::Text(text) = part {
                    body.push_str(text);
                }
            }
            (!body.trim().is_empty()).then(|| StrataChatMessage {
                role: map_strata_role(m.role),
                content: body,
                reasoning_content: None,
            })
        })
        .collect();
    if strata_msgs.is_empty() {
        return Err(WebError::EmptyPrompt);
    }
    let mut prompt_text = format_strata_chat_prompt(
        &strata_msgs,
        enable_thinking,
        StrataReasoningEffort::Medium,
        add_generation_prompt,
    )
    .map_err(|err| WebError::Engine(format!("Strata prompt format error: {err}")))?;
    if !add_generation_prompt {
        if let Some(stripped) = prompt_text.strip_suffix(STRATA_IM_END_NL) {
            let new_len = stripped.len();
            prompt_text.truncate(new_len);
        } else if let Some(stripped) = prompt_text.strip_suffix(CHATML_IM_END) {
            let new_len = stripped.len();
            prompt_text.truncate(new_len);
        }
    }
    let initial_thinking =
        add_generation_prompt && stream_parser::prompt_ends_with_open_thought_tag(&prompt_text);
    Ok(FormattedStrataPrompt {
        prompt_text,
        initial_thinking,
    })
}

pub(super) struct StrataWebTurn<'a> {
    pub tokenizer: &'a dyn Tokenizer,
    pub gen_gate: Option<&'a Arc<tokio::sync::Mutex<()>>>,
    pub req: &'a GenerateRequest,
    pub buffer_events: bool,
}

struct PreparedStrataTurn {
    prompt_ids: Vec<u32>,
    token_budget: usize,
    initial_thinking: bool,
    sampler: StrataSampler,
    decode_stream: DecodeStream,
    eos_ids: Vec<u32>,
}

struct StrataStreamFlush<'a> {
    decode_stream: &'a mut DecodeStream,
    stream_parser: &'a mut WebStreamTokenParser,
    token_events_scratch: &'a mut Vec<TokenEvent>,
    events_queue: &'a mut VecDeque<TokenEvent>,
    buffer_events: bool,
    stopped_by_caller: bool,
}

enum StrataPrefillOutcome {
    Ready(Vec<f32>),
    Aborted,
}

impl StrataWebRuntime {
    fn collect_strata_eos_ids(&self, tokenizer: &dyn Tokenizer) -> Vec<u32> {
        let mut eos_ids = collect_eos_token_ids(self.engine.geometry().eos_token_id, tokenizer);
        for &stop_id in self.engine.tokenizer().stop_token_ids() {
            if !eos_ids.contains(&stop_id) {
                eos_ids.push(stop_id);
            }
        }
        eos_ids
    }

    async fn prefill_strata_prompt<P>(
        sess: &mut StrataSession,
        token_history: &mut Vec<u32>,
        delta_prompt_ids: &[u32],
        budget: &mut YieldBudget,
        mut on_progress: P,
    ) -> Result<StrataPrefillOutcome>
    where
        P: FnMut(usize, usize) -> bool,
    {
        let total_prompt = delta_prompt_ids.len();
        let mut processed = 0usize;
        let mut logits_last: Vec<f32> = Vec::new();
        let mut chunks = delta_prompt_ids
            .chunks(WEB_STRATA_PREFILL_CHUNK_TOKENS)
            .peekable();
        while let Some(chunk) = chunks.next() {
            if let Err(err) = budget.maybe_yield().await {
                if err.to_string().contains(ERR_YIELD_BUDGET_ABORTED) {
                    return Ok(StrataPrefillOutcome::Aborted);
                }
                return Err(WebError::Engine(format!(
                    "Strata prefill yield error: {err}"
                )));
            }
            let is_last_chunk = chunks.peek().is_none();
            if is_last_chunk {
                let logits_slice = sess
                    .prefill_async(chunk)
                    .await
                    .map_err(|err| WebError::Engine(format!("Strata prefill failed: {err}")))?;
                logits_last = logits_slice.to_vec();
            } else {
                sess.prefill_intermediate_async(chunk)
                    .await
                    .map_err(|err| WebError::Engine(format!("Strata prefill failed: {err}")))?;
            }
            token_history.extend_from_slice(chunk);
            processed += chunk.len();
            if !on_progress(processed, total_prompt) {
                return Ok(StrataPrefillOutcome::Aborted);
            }
        }
        Ok(StrataPrefillOutcome::Ready(logits_last))
    }

    fn emit_strata_token_events<T>(
        events: &mut Vec<TokenEvent>,
        buffer_events: bool,
        events_queue: &mut VecDeque<TokenEvent>,
        on_token: &mut T,
    ) -> bool
    where
        T: FnMut(TokenEvent) -> bool,
    {
        for ev in events.drain(..) {
            if buffer_events {
                events_queue.push_back(ev.clone());
            }
            if !on_token(ev) {
                return true;
            }
        }
        false
    }

    fn prepare_strata_turn(&self, turn: &StrataWebTurn<'_>) -> Result<PreparedStrataTurn> {
        let formatted = format_web_strata_prompt(turn.req)?;
        let mut token_budget = generation_token_budget(turn.req.max_tokens)?;
        if let Some(cfg_max) = self.default_gen_config.max_new_tokens.filter(|&m| m > 0) {
            token_budget = token_budget.min(cfg_max);
        }
        let prompt_ids = turn
            .tokenizer
            .encode(&formatted.prompt_text, true)
            .map_err(|err| WebError::Engine(format!("Strata tokenizer encode error: {err}")))?;
        if prompt_ids.is_empty() {
            return Err(WebError::EmptyTokenization {
                prompt_chars: formatted.prompt_text.chars().count(),
            });
        }
        let sampling_opts = resolve_sampling_options(&self.default_gen_config, turn.req);
        let sampler = StrataSampler::new(to_strata_sampling(&sampling_opts));
        let estimated_params =
            governor::strata_param_shape(self.engine.geometry()).estimate_total_params();
        let gov = governor::build_strata_reasoning_governor(
            turn.req,
            estimated_params,
            &formatted.prompt_text,
            token_budget,
        );
        let eos_ids = self.collect_strata_eos_ids(turn.tokenizer);
        let decode_stream = gov.map_or_else(DecodeStream::new, DecodeStream::with_governor);
        Ok(PreparedStrataTurn {
            prompt_ids,
            token_budget,
            initial_thinking: formatted.initial_thinking,
            sampler,
            decode_stream,
            eos_ids,
        })
    }

    pub(super) async fn run_generation<P, T>(
        &self,
        turn: StrataWebTurn<'_>,
        budget: &mut YieldBudget,
        on_progress: P,
        mut on_token: T,
    ) -> Result<WebGenerationHandle>
    where
        P: FnMut(usize, usize) -> bool,
        T: FnMut(TokenEvent) -> bool,
    {
        let PreparedStrataTurn {
            prompt_ids,
            token_budget,
            initial_thinking,
            mut sampler,
            mut decode_stream,
            eos_ids,
        } = self.prepare_strata_turn(&turn)?;
        let mut gov_bytes = Vec::with_capacity(TOKEN_DECODE_SCRATCH_CAPACITY_BYTES);
        let mut gov_text = String::with_capacity(TOKEN_DECODE_SCRATCH_CAPACITY_BYTES);
        let mut suppressed_eos_attempts: usize = 0;

        let _guard = match turn.gen_gate {
            Some(gate) => Some(gate.lock().await),
            None => None,
        };
        let CheckedOutStrataSession {
            session: mut sess,
            mut token_history,
            reused_prefix_len,
        } = self.checkout_session(turn.req.session_id.as_ref(), &prompt_ids)?;
        let delta_prompt_ids = match prompt_ids.get(reused_prefix_len..) {
            Some(slice) => slice,
            None => &prompt_ids,
        };
        let mut logits_last = match Self::prefill_strata_prompt(
            &mut sess,
            &mut token_history,
            delta_prompt_ids,
            budget,
            on_progress,
        )
        .await
        {
            Ok(StrataPrefillOutcome::Ready(logits)) => logits,
            Ok(StrataPrefillOutcome::Aborted) => {
                self.checkin_session(turn.req.session_id.clone(), token_history, sess);
                let mut handle = WebGenerationHandle::new(VecDeque::new());
                handle.abort();
                return Ok(handle);
            }
            Err(err) => {
                sess.reset();
                token_history.clear();
                self.checkin_session(None, token_history, sess);
                return Err(err);
            }
        };

        let mut events_queue = if turn.buffer_events {
            VecDeque::with_capacity(token_budget + 1)
        } else {
            VecDeque::new()
        };
        let mut stopped_by_caller = false;
        let mut stream_parser = WebStreamTokenParser::with_initial_thinking(initial_thinking);
        let mut token_events_scratch = Vec::new();
        let max_ctx = self.engine.fit_plan().context_len;
        let strata_tok = self.engine.tokenizer();
        let mut emitted = 0usize;

        while emitted < token_budget {
            let forced_tok = decode_stream.next_forced_token();
            let is_forced = forced_tok.is_some();
            let next_tok = if let Some(tok) = forced_tok {
                suppressed_eos_attempts = 0;
                tok
            } else {
                if decode_stream.needs_post_think_eos_suppression() {
                    suppress_eos_logits(&mut logits_last, &eos_ids);
                }
                sampler.sample(&mut logits_last)
            };

            if !is_forced {
                if strata_tok.is_stop_token(next_tok) || turn.tokenizer.is_eos(next_tok) {
                    if !decode_stream.needs_post_think_eos_suppression() {
                        break;
                    }
                    suppressed_eos_attempts = suppressed_eos_attempts.saturating_add(1);
                    if suppressed_eos_attempts >= MAX_STRATA_SUPPRESSED_EOS_ATTEMPTS {
                        tracing::warn!(
                            token = next_tok,
                            suppressed_eos_attempts,
                            "Strata post-think EOS suppression cap reached"
                        );
                        break;
                    }
                    continue;
                }
                suppressed_eos_attempts = 0;
            }

            gov_bytes.clear();
            if let Err(err) = turn.tokenizer.decode_into(
                std::slice::from_ref(&next_tok),
                flm_tokenizer::DecodeOptions::KEEP_SPECIAL,
                &mut gov_bytes,
            ) {
                self.checkin_session(turn.req.session_id.clone(), token_history, sess);
                return Err(WebError::Engine(format!(
                    "Strata token decode error: {err}"
                )));
            }
            gov_text.clear();
            decode_stream.push_bytes_into(&gov_bytes, &mut gov_text);
            if !is_forced
                && decode_stream.is_governor_configured()
                && let Some(reason) =
                    decode_stream.observe_decoded_token(next_tok, &gov_text, turn.tokenizer)
            {
                tracing::trace!(
                    ?reason,
                    emitted,
                    "Strata governor queued forced think close"
                );
            }

            token_events_scratch.clear();
            stream_parser.push_token_into(&gov_text, Some(next_tok), &mut token_events_scratch);
            if Self::emit_strata_token_events(
                &mut token_events_scratch,
                turn.buffer_events,
                &mut events_queue,
                &mut on_token,
            ) {
                stopped_by_caller = true;
            }
            emitted += 1;
            if stopped_by_caller || emitted >= token_budget || sess.position() >= max_ctx {
                break;
            }
            if let Err(err) = budget.maybe_yield().await {
                if err.to_string().contains(ERR_YIELD_BUDGET_ABORTED) {
                    self.checkin_session(turn.req.session_id.clone(), token_history, sess);
                    let mut handle = WebGenerationHandle::new(events_queue)
                        .with_tool_calls(stream_parser.into_tool_calls());
                    handle.abort();
                    return Ok(handle);
                }
                self.checkin_session(turn.req.session_id.clone(), token_history, sess);
                return Err(WebError::Engine(format!(
                    "Strata decode yield error: {err}"
                )));
            }
            let step_logits = match sess.decode_step_async(next_tok).await {
                Ok(s) => s,
                Err(err) => {
                    sess.reset();
                    token_history.clear();
                    self.checkin_session(None, token_history, sess);
                    return Err(WebError::Engine(format!(
                        "Strata decode_step failed: {err}"
                    )));
                }
            };
            token_history.push(next_tok);
            logits_last.clear();
            logits_last.extend_from_slice(step_logits);
        }

        Self::finish_strata_stream(
            StrataStreamFlush {
                decode_stream: &mut decode_stream,
                stream_parser: &mut stream_parser,
                token_events_scratch: &mut token_events_scratch,
                events_queue: &mut events_queue,
                buffer_events: turn.buffer_events,
                stopped_by_caller,
            },
            &mut on_token,
        );
        self.checkin_session(turn.req.session_id.clone(), token_history, sess);
        if turn.buffer_events {
            events_queue.push_back(TokenEvent::Finish);
        }
        Ok(WebGenerationHandle::new(events_queue).with_tool_calls(stream_parser.into_tool_calls()))
    }

    fn finish_strata_stream<T>(mut state: StrataStreamFlush<'_>, on_token: &mut T)
    where
        T: FnMut(TokenEvent) -> bool,
    {
        if !state.stopped_by_caller {
            let trailing_utf8 = state.decode_stream.finish();
            if !trailing_utf8.is_empty() {
                state.token_events_scratch.clear();
                state.stream_parser.push_token_into(
                    &trailing_utf8,
                    None,
                    state.token_events_scratch,
                );
                if Self::emit_strata_token_events(
                    state.token_events_scratch,
                    state.buffer_events,
                    state.events_queue,
                    on_token,
                ) {
                    state.stopped_by_caller = true;
                }
            }
        }
        flush_trailing_stream_events(
            state.stream_parser,
            state.buffer_events.then_some(state.events_queue),
            state.stopped_by_caller,
            on_token,
        );
    }
}
