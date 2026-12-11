//! High-level `StrataEngine` and `StrataSession` generation API (`L189.A`, `L191.C`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

use flm_common::{
    Error, Instant, Result,
    memory_budget::{StrataDuChoice, StrataFitPlan, StrataResidencyMode},
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_tokenizer::Utf8StreamDecoder;
use gpu_compute::device::ComputeDevice;
use serde::{Deserialize, Serialize};

pub use super::sampling::{
    StrataParsedToolCall, StrataProcessMemory, StrataSampler, StrataSamplingParams,
    argmax_tie_lowest, parse_proc_status_memory, parse_strata_tool_calls, sample_process_memory,
};
use super::{
    StrataByteSources, StrataChatMessage, StrataExpertFormat, StrataGeometry, StrataGpuPolicy,
    StrataLoopSessionState, StrataModel, StrataModelOpenOptions, StrataReasoningEffort,
    StrataSessionState, StrataStageProfile, StrataTokenizer, THINK_CLOSE_TAG, THINK_OPEN_TAG,
    format_strata_chat_prompt,
};

/// Milliseconds per second (`1000.0`).
const MS_PER_SEC: f64 = 1_000.0;
/// Fallback total RAM when OS memory probing is unavailable (`4 GiB` on `wasm32`, `16 GiB` native).
#[cfg(target_arch = "wasm32")]
const DEFAULT_FALLBACK_TOTAL_RAM_BYTES: u64 = 4 << 30;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_FALLBACK_TOTAL_RAM_BYTES: u64 = 16 << 30;
/// Fallback available RAM when OS memory probing is unavailable (`2 GiB` on `wasm32`, `8 GiB` native).
#[cfg(target_arch = "wasm32")]
const DEFAULT_FALLBACK_AVAIL_RAM_BYTES: u64 = 2 << 30;
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_FALLBACK_AVAIL_RAM_BYTES: u64 = 8 << 30;

/// Reason a [`StrataSession::generate_chat`] or raw-token generation run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrataStopReason {
    /// Model emitted `<|im_end|>`, `<|endoftext|>`, or a configured stop token.
    StopToken(u32),
    /// Reached requested `max_new_tokens`.
    MaxTokens,
    /// Reached session `context_len`.
    ContextLimit,
    /// Streaming callback requested early cancellation.
    Cancelled,
}

/// Segment classification for streamed UTF-8 token pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrataStreamKind {
    /// Inside a `<think>...</think>` reasoning block.
    Thinking,
    /// Visible final assistant response (or `<tool_call>` block).
    Content,
}

/// Parameters for a single [`StrataSession::generate_tokens`] or [`StrataSession::generate_chat`] turn.
#[derive(Debug, Clone)]
pub struct StrataGenerateRequest {
    /// Maximum new tokens to generate (`>= 1`).
    pub max_new_tokens: usize,
    /// Sampling parameters (greedy or stochastic).
    pub sampling: StrataSamplingParams,
    /// Whether the prompt opened an active `<think>\n` block (for chat reasoning separation).
    pub starts_in_thinking: bool,
    /// Collect fine-grained per-operator stage timings (`StrataStageProfile`).
    pub collect_stage_profile: bool,
}

impl Default for StrataGenerateRequest {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            sampling: StrataSamplingParams::greedy(),
            starts_in_thinking: false,
            collect_stage_profile: false,
        }
    }
}

/// Complete output and real measured latency/throughput/memory metrics of one generation call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrataGenerateOutput {
    /// Generated token IDs (excluding trailing stop token).
    pub token_ids: Vec<u32>,
    /// Extracted `<think>...</think>` reasoning text (empty when thinking disabled).
    pub thinking_text: String,
    /// Final visible assistant response text.
    pub content_text: String,
    /// Raw combined decoded text.
    pub raw_text: String,
    /// Any parsed Qwen3.8 `<tool_call><function=...>` calls found in `content_text`.
    pub tool_calls: Vec<StrataParsedToolCall>,
    /// Termination reason.
    pub stop_reason: StrataStopReason,
    /// Number of prompt tokens prefilled in this turn.
    pub prompt_tokens: usize,
    /// Number of tokens generated (including the first token emitted from prefill logits).
    pub generated_tokens: usize,
    /// Time to first token in milliseconds (prefill + first sample).
    pub ttft_ms: f64,
    /// Total autoregressive decode step time in milliseconds (excluding prefill).
    pub decode_ms: f64,
    /// Number of autoregressive decode forward passes (`generated_tokens.saturating_sub(1)`).
    pub decode_steps: usize,
    /// Prompt processing throughput (`prompt_tokens / (ttft_ms / 1000)`).
    pub pp_tok_s: f64,
    /// Autoregressive decode throughput (`decode_steps / (decode_ms / 1000)`).
    pub tg_tok_s: f64,
    /// PLE cache hit ratio in `[0.0, 1.0]` since model open.
    pub ple_cache_hit_rate: f64,
    /// Peak process memory sampled across prefill and decode (`/proc/self/status`).
    pub peak_memory: StrataProcessMemory,
    /// Optional per-stage nanosecond breakdown when `collect_stage_profile == true`.
    pub prefill_profile: Option<StrataStageProfile>,
    /// Optional per-stage nanosecond breakdown of decode when `collect_stage_profile == true`.
    pub decode_profile: Option<StrataStageProfile>,
}

/// Options for [`StrataEngine::load`] and [`StrataEngine::from_byte_sources`].
#[derive(Clone, Debug, Default)]
pub struct StrataLoadOptions {
    /// Desired residency tier (`Auto`, `ResidentFast`, or `LowRamStream`).
    pub residency_mode: StrataResidencyMode,
    /// Desired latent `D`/`U` format (`Auto`, `Q8`, or `Q4`).
    pub du_choice: StrataDuChoice,
    /// Requested maximum context length (`0` uses mode default).
    pub max_context_len: usize,
    /// Optional explicit host/device RAM cap in bytes.
    pub memory_budget_bytes: Option<u64>,
    /// Optional explicit [`DeviceProfile`] (when `None`, probed live from OS/browser & GPU caps).
    pub device_profile: Option<DeviceProfile>,
    /// Optional Vulkan / WebGPU compute device.
    pub gpu_device: Option<Arc<dyn ComputeDevice>>,
    /// GPU dispatch policy (`Auto`, `Disabled`, or `ForceLmHead`).
    pub gpu_policy: StrataGpuPolicy,
}

/// Probe live host/browser RAM and optional GPU VRAM into a [`DeviceProfile`] (`L189.A`, `L191.C`).
#[must_use]
pub fn probe_strata_device_profile(gpu: Option<&dyn ComputeDevice>) -> DeviceProfile {
    const NO_REPORTED_VRAM: u64 = 0;
    let (total_ram, avail_ram) = read_linux_meminfo()
        .or_else(|| {
            flm_common::sys_mem::host_reported_memory().map(|m| (m.total_bytes, m.available_bytes))
        })
        .unwrap_or((
            DEFAULT_FALLBACK_TOTAL_RAM_BYTES,
            DEFAULT_FALLBACK_AVAIL_RAM_BYTES,
        ));
    let (vram, arch) = if let Some(dev) = gpu {
        let caps = dev.caps();
        let is_uma = cfg!(target_os = "android")
            || cfg!(target_os = "macos")
            || cfg!(target_arch = "wasm32")
            || caps.upload_strategy == gpu_compute::caps::UploadStrategy::DirectUnified;
        let reported_vram = dev
            .memory_usage()
            .and_then(|m| m.available_bytes)
            .unwrap_or(NO_REPORTED_VRAM);
        let dev_bytes = if is_uma { avail_ram } else { reported_vram };
        let mem_arch = if is_uma {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        };
        (dev_bytes, mem_arch)
    } else {
        let mem_arch = if cfg!(target_os = "android") || cfg!(target_arch = "wasm32") {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        };
        (0, mem_arch)
    };
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: total_ram,
            available_budget_bytes: avail_ram,
            device_local_budget_bytes: vram,
            pressure: MemoryPressure::Normal,
            architecture: arch,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn read_linux_meminfo() -> Option<(u64, u64)> {
    const KIB: u64 = 1_024;
    const KEY_MEM_TOTAL: &str = "MemTotal:";
    const KEY_MEM_AVAILABLE: &str = "MemAvailable:";
    let text = match std::fs::read_to_string("/proc/meminfo") {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "failed reading /proc/meminfo");
            return None;
        }
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(kib) = v.parse::<u64>() else {
            continue;
        };
        match k {
            KEY_MEM_TOTAL => total = kib.saturating_mul(KIB),
            KEY_MEM_AVAILABLE => avail = kib.saturating_mul(KIB),
            _ => {}
        }
    }
    if total > 0 {
        Some((total, if avail > 0 { avail } else { total >> 1 }))
    } else {
        None
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) const fn read_linux_meminfo() -> Option<(u64, u64)> {
    None
}

/// Thread-safe loaded `StrataModel` handle creating independent [`StrataSession`]s (`L189.A`, `L191.C`).
#[derive(Clone, Debug)]
pub struct StrataEngine {
    model: Arc<StrataModel>,
}

impl StrataEngine {
    /// Returns `true` when `dir` is a local Strata latent-MoE pack (`model-skeleton.gguf` + `native_experts.txt`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn is_strata_pack_dir(dir: &Path) -> bool {
        dir.is_dir()
            && dir.join("model-skeleton.gguf").is_file()
            && dir.join("native_experts.txt").is_file()
    }

    /// Load and validate a local `strata` pack directory (`L189.A`).
    ///
    /// # Errors
    /// Fails loudly on any missing/corrupt pack file, invalid shape/dtype, or insufficient budget.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(pack_dir: impl AsRef<Path>, opts: StrataLoadOptions) -> Result<Self> {
        let profile = opts
            .device_profile
            .unwrap_or_else(|| probe_strata_device_profile(opts.gpu_device.as_deref()));
        let profile_is_uma = profile.memory.architecture == MemoryArchitecture::Unified;
        let deferred_uma_gpu = if profile_is_uma && opts.gpu_policy != StrataGpuPolicy::Disabled {
            opts.gpu_device.clone()
        } else {
            None
        };
        let mut model = StrataModel::open(
            pack_dir,
            StrataModelOpenOptions {
                device_profile: profile,
                residency_mode: opts.residency_mode,
                du_choice: opts.du_choice,
                requested_context_len: opts.max_context_len,
                explicit_memory_budget_bytes: opts.memory_budget_bytes,
                gpu_device: if deferred_uma_gpu.is_some() {
                    None
                } else {
                    opts.gpu_device
                },
                gpu_policy: opts.gpu_policy,
            },
        )?;
        if let Some(gpu_dev) = deferred_uma_gpu {
            model.gpu = Some(
                super::gpu_accel::StrataGpuAccel::open_from_backend_with_uma(
                    gpu_dev,
                    opts.gpu_policy,
                    model.fit_plan.gpu_hot_weight_budget_bytes,
                    &model.backend,
                    &model.layout,
                    super::gpu_accel::HotWeightPackSpec {
                        du: &model.du_spec,
                        profile_is_uma: true,
                    },
                )?,
            );
        }
        Ok(Self {
            model: Arc::new(model),
        })
    }

    /// Load and validate a `strata` pack over 64-bit [`flm_safetensors::ByteSource`] handles (`L191.C`).
    ///
    /// # Errors
    /// Fails loudly on any invalid header, shape/dtype mismatch, truncated source, or budget shortfall.
    pub fn from_byte_sources(sources: StrataByteSources, opts: StrataLoadOptions) -> Result<Self> {
        let profile = opts
            .device_profile
            .unwrap_or_else(|| probe_strata_device_profile(opts.gpu_device.as_deref()));
        let profile_is_uma = profile.memory.architecture == MemoryArchitecture::Unified;
        let deferred_uma_gpu = if profile_is_uma && opts.gpu_policy != StrataGpuPolicy::Disabled {
            opts.gpu_device.clone()
        } else {
            None
        };
        let mut model = StrataModel::from_byte_sources(
            sources,
            StrataModelOpenOptions {
                device_profile: profile,
                residency_mode: opts.residency_mode,
                du_choice: opts.du_choice,
                requested_context_len: opts.max_context_len,
                explicit_memory_budget_bytes: opts.memory_budget_bytes,
                gpu_device: if deferred_uma_gpu.is_some() {
                    None
                } else {
                    opts.gpu_device
                },
                gpu_policy: opts.gpu_policy,
            },
        )?;
        if let Some(gpu_dev) = deferred_uma_gpu {
            model.gpu = Some(
                super::gpu_accel::StrataGpuAccel::open_from_backend_with_uma(
                    gpu_dev,
                    opts.gpu_policy,
                    model.fit_plan.gpu_hot_weight_budget_bytes,
                    &model.backend,
                    &model.layout,
                    super::gpu_accel::HotWeightPackSpec {
                        du: &model.du_spec,
                        profile_is_uma: true,
                    },
                )?,
            );
        }
        Ok(Self {
            model: Arc::new(model),
        })
    }

    /// Underlying [`StrataModel`].
    #[must_use]
    pub fn model(&self) -> &StrataModel {
        &self.model
    }

    /// Validated `qwen4exp` model geometry.
    #[must_use]
    pub fn geometry(&self) -> &StrataGeometry {
        self.model.geometry()
    }

    /// Expert quantization format (`Q3kIq4Nl` or `Nvfp4`).
    #[must_use]
    pub fn expert_format(&self) -> StrataExpertFormat {
        self.model.expert_format()
    }

    /// Solved memory & residency plan (`ResidentFast` vs `LowRamStream`, `Q8` vs `Q4` D/U).
    #[must_use]
    pub fn fit_plan(&self) -> &StrataFitPlan {
        self.model.fit_plan()
    }

    /// Loaded tokenizer and chat-template metadata.
    #[must_use]
    pub fn tokenizer(&self) -> &StrataTokenizer {
        self.model.tokenizer()
    }

    /// Wall-clock load time in milliseconds.
    #[must_use]
    pub fn load_elapsed_ms(&self) -> f64 {
        self.model.load_elapsed_ms()
    }

    /// Reclaim clean file-backed page cache and evict the PLE LRU cache (`L191.C`).
    #[must_use]
    pub fn trim_memory(&self) -> u64 {
        self.model.trim_memory()
    }

    /// Cumulative GPU compute kernel dispatches executed by this engine (`L191.C`).
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.model.gpu_dispatch_count()
    }

    /// Create a new isolated conversation/generation session.
    ///
    /// # Errors
    /// Returns an error if workspace initialization fails.
    pub fn new_session(&self) -> Result<StrataSession> {
        let state = self.model.new_session_state()?;
        let loop_state = self.model.new_loop_session_state();
        let logits = vec![0.0f32; self.model.geometry().n_vocab];
        Ok(StrataSession {
            model: Arc::clone(&self.model),
            state,
            loop_state,
            logits,
        })
    }
}

/// Stateful per-conversation execution session over a [`StrataEngine`] (`L189.A`, `L191.C`).
#[derive(Debug)]
pub struct StrataSession {
    model: Arc<StrataModel>,
    state: StrataSessionState,
    loop_state: Option<StrataLoopSessionState>,
    logits: Vec<f32>,
}

impl StrataSession {
    /// Current sequence token count.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> usize {
        self.state.position()
    }

    /// Reset sequence state (GDN recurrent state, QSA KV + indexer caches, PLE history, and any
    /// mounted loop-adapter per-pass states) to position `0`.
    pub fn reset(&mut self) {
        self.state.reset();
        if let Some(ls) = &mut self.loop_state {
            ls.reset();
        }
    }

    fn ensure_loop_state(&mut self) {
        if self.loop_state.is_none() && self.model.has_loop_adapter() {
            self.loop_state = self.model.new_loop_session_state();
        }
    }

    /// Prefill `tokens` and return a slice of the final token's vocabulary logits.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, or storage error.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.ensure_loop_state();
        if let Some(ls) = &mut self.loop_state {
            self.model.prefill_tokens_with_loop_state(
                &mut self.state,
                ls,
                tokens,
                &mut self.logits,
                None,
            )?;
        } else {
            self.model
                .prefill_tokens(&mut self.state, tokens, &mut self.logits, None)?;
        }
        Ok(&self.logits)
    }

    /// Run a single autoregressive decode step on `token_id` and return the resulting logits.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, or storage error.
    pub fn decode_step(&mut self, token_id: u32) -> Result<&[f32]> {
        self.ensure_loop_state();
        if let Some(ls) = &mut self.loop_state {
            self.model.decode_token_with_loop_state(
                &mut self.state,
                ls,
                token_id,
                &mut self.logits,
                None,
            )?;
        } else {
            self.model
                .decode_token(&mut self.state, token_id, &mut self.logits, None)?;
        }
        Ok(&self.logits)
    }

    /// Asynchronously prefill intermediate prompt `tokens` without computing the `LM` head or
    /// reading back vocabulary logits (`wasm32`, `L191.C`).
    ///
    /// When a [`StrataLoopAdapter`](super::loop_adapter::StrataLoopAdapter) is mounted, routes
    /// through the looped multi-pass path while still skipping the final `LM` head projection.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, storage, or GPU error.
    pub async fn prefill_intermediate_async(&mut self, tokens: &[u32]) -> Result<()> {
        self.ensure_loop_state();
        if let Some(ls) = &mut self.loop_state {
            self.model.prefill_tokens_intermediate_with_loop_state(
                &mut self.state,
                ls,
                tokens,
                None,
            )?;
        } else {
            self.model
                .prefill_tokens_intermediate_async(&mut self.state, tokens)
                .await?;
        }
        Ok(())
    }

    /// Asynchronously prefill `tokens` executing WebGPU / GPU hot-matrix kernels (`wasm32`, `L191.C`).
    ///
    /// When a [`StrataLoopAdapter`](super::loop_adapter::StrataLoopAdapter) is mounted, routes
    /// through the looped multi-pass path instead of bypassing into single-pass inference.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, storage, or GPU error.
    pub async fn prefill_async(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.ensure_loop_state();
        if let Some(ls) = &mut self.loop_state {
            self.model.prefill_tokens_with_loop_state(
                &mut self.state,
                ls,
                tokens,
                &mut self.logits,
                None,
            )?;
        } else {
            self.model
                .prefill_tokens_async(&mut self.state, tokens, &mut self.logits)
                .await?;
        }
        Ok(&self.logits)
    }

    /// Asynchronously run one autoregressive decode step executing WebGPU / GPU kernels (`wasm32`, `L191.C`).
    ///
    /// When a [`StrataLoopAdapter`](super::loop_adapter::StrataLoopAdapter) is mounted, routes
    /// through the looped multi-pass path instead of bypassing into single-pass inference.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, storage, or GPU error.
    pub async fn decode_step_async(&mut self, token_id: u32) -> Result<&[f32]> {
        self.ensure_loop_state();
        if let Some(ls) = &mut self.loop_state {
            self.model.decode_token_with_loop_state(
                &mut self.state,
                ls,
                token_id,
                &mut self.logits,
                None,
            )?;
        } else {
            self.model
                .decode_token_async(&mut self.state, token_id, &mut self.logits)
                .await?;
        }
        Ok(&self.logits)
    }

    /// Format `messages` with Qwen3.8 `chat_template.jinja` (`enable_thinking`, `effort`), encode,
    /// prefill, and stream generated UTF-8 chunks to `on_piece(kind, text) -> bool` (`false` cancels).
    ///
    /// # Errors
    /// Propagates formatting, tokenization, or inference errors.
    pub fn generate_chat<F>(
        &mut self,
        messages: &[StrataChatMessage],
        enable_thinking: bool,
        effort: StrataReasoningEffort,
        mut req: StrataGenerateRequest,
        on_piece: F,
    ) -> Result<StrataGenerateOutput>
    where
        F: FnMut(StrataStreamKind, &str) -> bool,
    {
        let prompt = format_strata_chat_prompt(messages, enable_thinking, effort, true)?;
        let prompt_ids = self.model.tokenizer().encode(&prompt)?;
        req.starts_in_thinking = enable_thinking;
        self.generate_tokens(&prompt_ids, &req, on_piece)
    }

    /// Prefill `prompt_ids` and autoregressively generate up to `req.max_new_tokens`, invoking
    /// `on_piece(kind, utf8_chunk) -> continue_bool` incrementally as UTF-8 scalars complete.
    ///
    /// # Errors
    /// Propagates any shape, context-limit, tokenization, or storage error.
    pub fn generate_tokens<F>(
        &mut self,
        prompt_ids: &[u32],
        req: &StrataGenerateRequest,
        mut on_piece: F,
    ) -> Result<StrataGenerateOutput>
    where
        F: FnMut(StrataStreamKind, &str) -> bool,
    {
        if prompt_ids.is_empty() || req.max_new_tokens == 0 {
            return Err(Error::InvalidShape(
                "generate_tokens requires non-empty prompt_ids and max_new_tokens >= 1".to_owned(),
            ));
        }

        let mut sampler = StrataSampler::new(req.sampling);
        let mut prefill_prof = StrataStageProfile::default();
        let mut decode_prof = StrataStageProfile::default();
        let mut peak_mem = sample_process_memory();

        let t_prefill = Instant::now();
        let prefill_prof_opt = req.collect_stage_profile.then_some(&mut prefill_prof);
        if let Some(ls) = &mut self.loop_state {
            self.model.prefill_tokens_with_loop_state(
                &mut self.state,
                ls,
                prompt_ids,
                &mut self.logits,
                prefill_prof_opt,
            )?;
        } else {
            self.model.prefill_tokens(
                &mut self.state,
                prompt_ids,
                &mut self.logits,
                prefill_prof_opt,
            )?;
        }
        let mut next_tok = sampler.sample(&mut self.logits);
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * MS_PER_SEC;
        merge_peak_memory(&mut peak_mem, sample_process_memory());

        let tok_ref = self.model.tokenizer();
        let (think_open_id, think_close_id) = tok_ref.think_token_ids();
        let mut in_thinking = req.starts_in_thinking;
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut piece_buf = String::new();
        let mut token_ids = Vec::with_capacity(req.max_new_tokens);
        let mut thinking_text = String::new();
        let mut content_text = String::new();
        let mut raw_text = String::new();
        let mut decode_ms = 0.0f64;
        let mut decode_steps = 0usize;
        let max_ctx = self.model.fit_plan().context_len;

        let stop_reason = loop {
            if tok_ref.is_stop_token(next_tok) {
                break StrataStopReason::StopToken(next_tok);
            }
            token_ids.push(next_tok);

            if Some(next_tok) == think_open_id {
                piece_buf.clear();
                utf8_dec.finish_into(&mut piece_buf);
                if !piece_buf.is_empty()
                    && !emit_piece(
                        in_thinking,
                        &piece_buf,
                        &mut thinking_text,
                        &mut content_text,
                        &mut on_piece,
                    )
                {
                    break StrataStopReason::Cancelled;
                }
                utf8_dec = Utf8StreamDecoder::new();
                in_thinking = true;
                raw_text.push_str(THINK_OPEN_TAG);
            } else if Some(next_tok) == think_close_id {
                piece_buf.clear();
                utf8_dec.finish_into(&mut piece_buf);
                if !piece_buf.is_empty()
                    && !emit_piece(
                        in_thinking,
                        &piece_buf,
                        &mut thinking_text,
                        &mut content_text,
                        &mut on_piece,
                    )
                {
                    break StrataStopReason::Cancelled;
                }
                utf8_dec = Utf8StreamDecoder::new();
                in_thinking = false;
                raw_text.push_str(THINK_CLOSE_TAG);
            } else {
                let raw_bytes = tok_ref.inner().decode_bytes(&[next_tok], false)?;
                piece_buf.clear();
                utf8_dec.push_into(&raw_bytes, &mut piece_buf);
                if !piece_buf.is_empty() {
                    raw_text.push_str(&piece_buf);
                    if !emit_piece(
                        in_thinking,
                        &piece_buf,
                        &mut thinking_text,
                        &mut content_text,
                        &mut on_piece,
                    ) {
                        break StrataStopReason::Cancelled;
                    }
                }
            }

            if token_ids.len() >= req.max_new_tokens {
                break StrataStopReason::MaxTokens;
            }
            if self.state.position() >= max_ctx {
                break StrataStopReason::ContextLimit;
            }

            let t_step = Instant::now();
            let decode_prof_opt = req.collect_stage_profile.then_some(&mut decode_prof);
            if let Some(ls) = &mut self.loop_state {
                self.model.decode_token_with_loop_state(
                    &mut self.state,
                    ls,
                    next_tok,
                    &mut self.logits,
                    decode_prof_opt,
                )?;
            } else {
                self.model.decode_token(
                    &mut self.state,
                    next_tok,
                    &mut self.logits,
                    decode_prof_opt,
                )?;
            }
            next_tok = sampler.sample(&mut self.logits);
            decode_ms += t_step.elapsed().as_secs_f64() * MS_PER_SEC;
            decode_steps += 1;
            if decode_steps.is_multiple_of(4) || decode_steps == 1 {
                merge_peak_memory(&mut peak_mem, sample_process_memory());
            }
        };

        piece_buf.clear();
        utf8_dec.finish_into(&mut piece_buf);
        if !piece_buf.is_empty() {
            raw_text.push_str(&piece_buf);
            if !emit_piece(
                in_thinking,
                &piece_buf,
                &mut thinking_text,
                &mut content_text,
                &mut on_piece,
            ) {
                tracing::trace!("stream consumer stopped on final trailing UTF-8 flush");
            }
        }
        merge_peak_memory(&mut peak_mem, sample_process_memory());

        let (hits, misses, _pread_b) = self.model.ple_io_stats();
        let total_ple = hits + misses;
        let ple_cache_hit_rate = if total_ple > 0 {
            super::num::u64_to_f64(hits) / super::num::u64_to_f64(total_ple)
        } else {
            0.0
        };
        let pp_tok_s = if ttft_ms > 0.0 {
            super::num::usize_to_f64(prompt_ids.len()) / (ttft_ms / MS_PER_SEC)
        } else {
            0.0
        };
        let tg_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
            super::num::usize_to_f64(decode_steps) / (decode_ms / MS_PER_SEC)
        } else {
            0.0
        };
        let tool_calls = parse_strata_tool_calls(&content_text);
        let generated_tokens = token_ids.len();

        Ok(StrataGenerateOutput {
            token_ids,
            thinking_text: thinking_text.trim().to_owned(),
            content_text: content_text.trim_start_matches('\n').to_owned(),
            raw_text,
            tool_calls,
            stop_reason,
            prompt_tokens: prompt_ids.len(),
            generated_tokens,
            ttft_ms,
            decode_ms,
            decode_steps,
            pp_tok_s,
            tg_tok_s,
            ple_cache_hit_rate,
            peak_memory: peak_mem,
            prefill_profile: if req.collect_stage_profile {
                Some(prefill_prof)
            } else {
                None
            },
            decode_profile: if req.collect_stage_profile {
                Some(decode_prof)
            } else {
                None
            },
        })
    }
}

fn emit_piece<F: FnMut(StrataStreamKind, &str) -> bool>(
    in_thinking: bool,
    piece: &str,
    thinking_buf: &mut String,
    content_buf: &mut String,
    on_piece: &mut F,
) -> bool {
    if in_thinking {
        thinking_buf.push_str(piece);
        on_piece(StrataStreamKind::Thinking, piece)
    } else {
        content_buf.push_str(piece);
        on_piece(StrataStreamKind::Content, piece)
    }
}

fn merge_peak_memory(peak: &mut StrataProcessMemory, cur: StrataProcessMemory) {
    peak.vm_rss_bytes = peak.vm_rss_bytes.max(cur.vm_rss_bytes);
    peak.vm_hwm_bytes = peak.vm_hwm_bytes.max(cur.vm_hwm_bytes);
    peak.rss_anon_bytes = peak.rss_anon_bytes.max(cur.rss_anon_bytes);
    peak.rss_file_bytes = peak.rss_file_bytes.max(cur.rss_file_bytes);
    peak.vm_swap_bytes = peak.vm_swap_bytes.max(cur.vm_swap_bytes);
}
