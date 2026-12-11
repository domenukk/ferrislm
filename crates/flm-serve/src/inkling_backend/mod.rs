//! Unified CPU and native GPU [`crate::InferenceBackend`] for `Inkling-2-Mini` (`inkling2_loop`).
//!
//! Supports both `GGUF` and `SafeTensors` checkpoints (`Tracks L199.C, L200 & L202`).

#![forbid(unsafe_code)]

pub mod discovery;
mod stream;

use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

pub use discovery::{
    InklingCheckpointSource, is_inkling_checkpoint, is_inkling_gguf_model,
    is_inkling_safetensors_model, resolve_inkling_checkpoint, resolve_primary_gguf_path,
};
use discovery::{
    build_descriptor, collect_eos_token_ids, derive_model_name, load_inkling_tokenizer,
    quant_label_for_reader,
};
use flm_common::{Error, GenerationConfig, KvPrecision, Result, sampling::f64_to_f32_lossy};
use flm_engine::ComputeDevice;
use flm_model::{
    arch::inkling::GGUF_ARCH_INKLING2_LOOP,
    modules::looped_core::{
        InklingGgufRunner, InklingGpuMemoryStats, InklingGpuOptions, InklingGpuRunner,
    },
};
use flm_tokenizer::Tokenizer;
pub use stream::{InklingBenchStats, validate_inkling_kv_precision};
use stream::{
    InklingRunnerKind, InklingStateKind, ZERO_TEMP_EPS, allocate_cpu_state, allocate_gpu_state,
    emit_streamed_token_bytes, execution_path_for_platform, has_active_repetition_penalty,
    select_token, step_next_greedy, step_next_logits, step_prefill_greedy, step_prefill_logits,
    step_prefill_with_embeddings_greedy, step_prefill_with_embeddings_logits,
};

use crate::{
    api::tool_dto::Platform,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
};

const DEFAULT_MAX_TOKENS: usize = 512;
const DEFAULT_TEMPERATURE: f64 = 0.0;
const DEFAULT_TOP_P: f64 = 1.0;
const DEFAULT_TOP_K: usize = 40;
const MS_PER_SEC: f64 = 1_000.0;
const BYTES_PER_MIB_U64: u64 = 1_048_576;
const IMAGE_PLACEHOLDER_CANDIDATES: [&str; 3] = ["<|content_image|>", "<|image|>", "<|image_pad|>"];

/// Thread-safe backend wrapping CPU [`InklingGgufRunner`] or GPU [`InklingGpuRunner`] +
/// [`Tokenizer`] for `flm run`, `flm serve`, and `flm bench` (`GGUF` & `SafeTensors`).
#[derive(Debug)]
pub struct InklingBackend {
    runner: InklingRunnerKind,
    tokenizer: Arc<dyn Tokenizer>,
    state: Mutex<InklingStateKind>,
    kv_precision: KvPrecision,
    eos_token_ids: Vec<u32>,
    model_name: String,
    descriptor: ModelDescriptor,
    adapter: String,
    platform: Platform,
    quant_label: &'static str,
    vision_encoder: Option<Arc<flm_model::vision::Inkling2VisionEncoder>>,
}

impl InklingBackend {
    /// Opens an `inkling2_loop` checkpoint (`GGUF` or `SafeTensors`) on CPU ([`InklingGgufRunner`]).
    ///
    /// # Errors
    /// Returns [`Error`] if `kv_precision` is unsupported, no checkpoint exists, validation fails,
    /// or the tokenizer fails.
    pub fn open(model_path: &Path, kv_precision: KvPrecision) -> Result<Self> {
        validate_inkling_kv_precision(kv_precision)?;
        let source = resolve_inkling_checkpoint(model_path)?;
        let runner = InklingGgufRunner::open(source.runner_path())?;
        let tokenizer = load_inkling_tokenizer(&source)?;
        let eos_token_ids = collect_eos_token_ids(source.model_dir(), tokenizer.as_ref());
        let state = allocate_cpu_state(&runner, kv_precision)?;
        let model_name = derive_model_name(model_path, &source);
        let quant_label = quant_label_for_reader(runner.weight_reader());
        let descriptor = build_descriptor(&source, quant_label);
        let adapter = format!(
            "cpu-{}-{}t",
            std::env::consts::ARCH,
            runner.worker_threads()
        );
        Ok(Self {
            runner: InklingRunnerKind::Cpu(Arc::new(runner)),
            tokenizer,
            state: Mutex::new(InklingStateKind::Cpu(state)),
            kv_precision,
            eos_token_ids,
            model_name,
            descriptor,
            adapter,
            platform: Platform::Cpu,
            quant_label,
            vision_encoder: None,
        })
    }

    /// Opens an `inkling2_loop` checkpoint (`GGUF` or `SafeTensors`) on a native GPU
    /// [`ComputeDevice`] (`Vulkan` or `wgpu`, failing loudly with zero silent CPU fallback).
    ///
    /// # Errors
    /// Returns [`Error`] if `kv_precision` is unsupported, no checkpoint exists, validation/upload
    /// fails, or the tokenizer fails.
    pub fn open_with_device(
        model_path: &Path,
        kv_precision: KvPrecision,
        device: Arc<dyn ComputeDevice>,
        gpu_options: InklingGpuOptions,
    ) -> Result<Self> {
        validate_inkling_kv_precision(kv_precision)?;
        let source = resolve_inkling_checkpoint(model_path)?;
        let platform = match flm_engine::device::backend_kind_of(device.as_ref()) {
            flm_engine::device::DeviceBackendKind::Vulkan => Platform::Vulkan,
            flm_engine::device::DeviceBackendKind::Wgpu => Platform::Webgpu,
            flm_engine::device::DeviceBackendKind::Cpu => {
                return Err(Error::Config(
                    "InklingBackend::open_with_device requires a GPU ComputeDevice (Vulkan or Wgpu); use InklingBackend::open for CPU execution".to_owned(),
                ));
            }
        };
        let runner = InklingGpuRunner::open(source.runner_path(), device, gpu_options)?;
        let tokenizer = load_inkling_tokenizer(&source)?;
        let eos_token_ids = collect_eos_token_ids(source.model_dir(), tokenizer.as_ref());
        let state = allocate_gpu_state(&runner, kv_precision)?;
        let model_name = derive_model_name(model_path, &source);
        let quant_label = quant_label_for_reader(runner.weight_reader());
        let descriptor = build_descriptor(&source, quant_label);
        let mem = runner.memory_stats();
        let adapter = format!(
            "{} ({}, spine={}MiB, experts={}MiB)",
            runner.adapter_label(),
            mem.residency_mode.as_str(),
            mem.spine_bytes.div_euclid(BYTES_PER_MIB_U64),
            mem.resident_expert_bytes.div_euclid(BYTES_PER_MIB_U64),
        );
        Ok(Self {
            runner: InklingRunnerKind::Gpu(Arc::new(runner)),
            tokenizer,
            state: Mutex::new(InklingStateKind::Gpu(Box::new(state))),
            kv_precision,
            eos_token_ids,
            model_name,
            descriptor,
            adapter,
            platform,
            quant_label,
            vision_encoder: None,
        })
    }

    /// Mount an [`flm_model::vision::Inkling2VisionEncoder`] so `OpenAI` `image_url` inputs are encoded cleanly.
    #[must_use]
    pub fn with_vision_encoder(
        mut self,
        encoder: Arc<flm_model::vision::Inkling2VisionEncoder>,
    ) -> Self {
        self.vision_encoder = Some(encoder);
        self
    }

    /// Return `true` when `Inkling-2` vision encoder weights are mounted.
    #[must_use]
    pub const fn has_vision_encoder(&self) -> bool {
        self.vision_encoder.is_some()
    }

    /// Resolve an optional single-token image placeholder ID from the active tokenizer.
    fn resolve_image_token_id(&self) -> Option<u32> {
        for tag in IMAGE_PLACEHOLDER_CANDIDATES {
            match self.tokenizer.encode(tag, true) {
                Ok(ids) if ids.len() == 1 => return ids.first().copied(),
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(tag, error = %err, "image placeholder tag not in tokenizer");
                }
            }
        }
        None
    }

    /// Construct an [`InklingBackend`] from an existing CPU [`InklingGgufRunner`] and [`Tokenizer`].
    ///
    /// # Errors
    /// Returns [`Error`] if `kv_precision` is unsupported or state allocation fails.
    pub fn from_cpu_runner(
        runner: InklingGgufRunner,
        tokenizer: Arc<dyn Tokenizer>,
        kv_precision: KvPrecision,
        model_name: impl Into<String>,
    ) -> Result<Self> {
        validate_inkling_kv_precision(kv_precision)?;
        let eos_token_ids = collect_eos_token_ids(Path::new(""), tokenizer.as_ref());
        let state = allocate_cpu_state(&runner, kv_precision)?;
        let quant_label = quant_label_for_reader(runner.weight_reader());
        let adapter = format!(
            "cpu-{}-{}t",
            std::env::consts::ARCH,
            runner.worker_threads()
        );
        Ok(Self {
            runner: InklingRunnerKind::Cpu(Arc::new(runner)),
            tokenizer,
            state: Mutex::new(InklingStateKind::Cpu(state)),
            kv_precision,
            eos_token_ids,
            model_name: model_name.into(),
            descriptor: ModelDescriptor::unknown(),
            adapter,
            platform: Platform::Cpu,
            quant_label,
            vision_encoder: None,
        })
    }

    /// Prefill `prompt` and any encoded images from `prompt_plan` through the live looped runner,
    /// returning the final next-token logits vector (useful for multimodal diagnostics and Gate-R tests).
    ///
    /// # Errors
    /// Returns an error string if image weights are missing, visual hidden dim mismatches, or prefill fails.
    pub fn prefill_logits_with_plan(
        &self,
        prompt: &str,
        prompt_plan: &flm_tokenizer::PromptPlan,
    ) -> std::result::Result<Vec<f32>, String> {
        let encoded_images =
            validate_and_encode_prompt_plan_images(self.vision_encoder.as_deref(), prompt_plan)?;
        let prompt_ids = self.encode(prompt, true)?;
        if prompt_ids.is_empty() {
            return Err("Inkling prompt encoded to zero tokens".to_owned());
        }
        let expected_hidden = self.runner.config().hidden_size;
        let visual_slices = collect_visual_embedding_slices(&encoded_images, expected_hidden)?;
        let image_token_id = self.resolve_image_token_id();
        let mut state = self.lock_state();
        state.reset().map_err(|err| err.to_string())?;
        let logits_res = if visual_slices.is_empty() {
            step_prefill_logits(&self.runner, &mut state, &prompt_ids).map_err(|e| e.to_string())
        } else {
            step_prefill_with_embeddings_logits(
                &self.runner,
                &mut state,
                &prompt_ids,
                &visual_slices,
                image_token_id,
            )
            .map_err(|e| e.to_string())
        };
        drop(state);
        logits_res
    }

    fn run_generation_with_visuals(
        &self,
        prompt: &str,
        visual_slices: &[&[f32]],
        opts: InklingGenOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let prompt_ids = self.encode(prompt, true)?;
        if prompt_ids.is_empty() {
            return Err("Inkling prompt encoded to zero tokens".to_owned());
        }
        let max_new = opts.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).max(1);
        let temp = opts
            .config
            .map_or(0.0_f32, |cfg| f64_to_f32_lossy(cfg.temperature, 0.0));
        let has_rep_penalty = has_active_repetition_penalty(opts.config);
        let fast_gpu_greedy =
            self.is_gpu() && !has_rep_penalty && (opts.greedy || temp <= ZERO_TEMP_EPS);
        let image_token_id = (!visual_slices.is_empty())
            .then(|| self.resolve_image_token_id())
            .flatten();

        let mut state = self.lock_state();
        state.reset().map_err(|err| err.to_string())?;
        let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
        let mut emitted_text = String::new();
        let mut last_token_id: Option<u32> = None;
        let mut stopped_early = false;

        if fast_gpu_greedy {
            let mut next_id = if visual_slices.is_empty() {
                step_prefill_greedy(&self.runner, &mut state, &prompt_ids)
            } else {
                step_prefill_with_embeddings_greedy(
                    &self.runner,
                    &mut state,
                    &prompt_ids,
                    visual_slices,
                    image_token_id,
                )
            }
            .map_err(|err| err.to_string())?;
            for step in 0..max_new {
                if self.eos_token_ids.contains(&next_id) {
                    break;
                }
                last_token_id = Some(next_id);
                let token_bytes = self
                    .tokenizer
                    .decode_bytes(&[next_id], false)
                    .map_err(|err| err.to_string())?;
                if !emit_streamed_token_bytes(
                    &mut stream_decoder,
                    &token_bytes,
                    next_id,
                    &mut emitted_text,
                    callback,
                )? {
                    stopped_early = true;
                    break;
                }
                if step.saturating_add(1) < max_new {
                    next_id = step_next_greedy(&self.runner, &mut state, next_id)
                        .map_err(|err| err.to_string())?;
                }
            }
        } else {
            let mut logits = if visual_slices.is_empty() {
                step_prefill_logits(&self.runner, &mut state, &prompt_ids)
            } else {
                step_prefill_with_embeddings_logits(
                    &self.runner,
                    &mut state,
                    &prompt_ids,
                    visual_slices,
                    image_token_id,
                )
            }
            .map_err(|err| err.to_string())?;
            let mut history = prompt_ids;
            for step in 0..max_new {
                let step_u64 = u64::try_from(step).map_err(|err| err.to_string())?;
                let next_id = select_token(
                    &mut logits,
                    &history,
                    opts.config,
                    opts.seed,
                    opts.greedy,
                    step_u64,
                )?;
                if self.eos_token_ids.contains(&next_id) {
                    break;
                }
                last_token_id = Some(next_id);
                history.push(next_id);
                let token_bytes = self
                    .tokenizer
                    .decode_bytes(&[next_id], false)
                    .map_err(|err| err.to_string())?;
                if !emit_streamed_token_bytes(
                    &mut stream_decoder,
                    &token_bytes,
                    next_id,
                    &mut emitted_text,
                    callback,
                )? {
                    stopped_early = true;
                    break;
                }
                if step.saturating_add(1) < max_new {
                    logits = step_next_logits(&self.runner, &mut state, next_id)
                        .map_err(|err| err.to_string())?;
                }
            }
        }
        drop(state);
        if !stopped_early {
            let tail = stream_decoder.finish();
            if !tail.is_empty() {
                let flush_id = last_token_id
                    .or_else(|| self.eos_token_ids.first().copied())
                    .unwrap_or(0);
                let keep = callback(&tail, flush_id)?;
                if keep {
                    emitted_text.push_str(&tail);
                }
            }
        }
        Ok(emitted_text)
    }

    /// Returns `true` when executing on native GPU (`Vulkan` / `wgpu`).
    #[must_use]
    pub const fn is_gpu(&self) -> bool {
        matches!(self.runner, InklingRunnerKind::Gpu(_))
    }

    /// Static GPU weight memory statistics when running on GPU.
    #[must_use]
    pub fn gpu_memory_stats(&self) -> Option<InklingGpuMemoryStats> {
        match &self.runner {
            InklingRunnerKind::Gpu(r) => Some(r.memory_stats()),
            InklingRunnerKind::Cpu(_) => None,
        }
    }

    /// Total GPU bytes allocated for static weights plus live KV, short-conv, scratch, and
    /// streamed-expert slot pool buffers (`0` for CPU mode).
    #[must_use]
    pub fn gpu_allocated_bytes(&self) -> u64 {
        let weight_bytes = self
            .gpu_memory_stats()
            .map_or(0, InklingGpuMemoryStats::total_weight_bytes);
        let state_bytes = match &*self.lock_state() {
            InklingStateKind::Gpu(gs) => gs.gpu_state_allocated_bytes(),
            InklingStateKind::Cpu(_) => 0,
        };
        weight_bytes.saturating_add(state_bytes)
    }

    /// Active residency mode label (`AllResident`, `StreamedExperts`, or `cpu`).
    #[must_use]
    pub fn residency_label(&self) -> &'static str {
        match &self.runner {
            InklingRunnerKind::Gpu(r) => r.residency_mode().as_str(),
            InklingRunnerKind::Cpu(_) => "cpu",
        }
    }

    /// Active KV cache precision (`WhtKv4` or `F32`).
    #[must_use]
    pub const fn kv_precision(&self) -> KvPrecision {
        self.kv_precision
    }

    /// Physical decoder layer count in the loaded checkpoint.
    #[must_use]
    pub fn physical_layers(&self) -> usize {
        self.runner.config().num_physical_layers
    }

    /// Logical decoder layer count across all looped passes.
    #[must_use]
    pub fn logical_layers(&self) -> usize {
        self.runner.config().logical_layer_count()
    }

    /// Unpadded vocabulary size.
    #[must_use]
    pub fn unpadded_vocab_size(&self) -> usize {
        self.runner.unpadded_vocab_size()
    }

    /// Concise banner summary for CLI startup output.
    #[must_use]
    pub fn banner_summary(&self) -> String {
        let kv = match self.kv_precision {
            KvPrecision::WhtKv4 => "WhtKv4",
            KvPrecision::F32 => "F32",
            KvPrecision::Bf16 => "Bf16",
            KvPrecision::Fp8E4m3 => "Fp8E4m3",
        };
        format!(
            "{GGUF_ARCH_INKLING2_LOOP} | phys={} logical={} (passes={}) | kv={kv} | {}",
            self.physical_layers(),
            self.logical_layers(),
            self.runner.config().schedule.num_passes,
            self.adapter
        )
    }

    /// Runs a greedy warmup + timed prefill/decode benchmark and returns latency and memory telemetry.
    ///
    /// # Errors
    /// Returns [`Error`] if tokenization or forward execution fails.
    pub fn benchmark_tokens(
        &self,
        prompt: &str,
        warmup_tokens: usize,
        timed_tokens: usize,
        enable_gpu_timestamps: bool,
    ) -> Result<InklingBenchStats> {
        let prompt_ids = self.tokenizer.encode(prompt, true)?;
        if prompt_ids.is_empty() {
            return Err(Error::InvalidArgument(
                "Inkling benchmark prompt encoded to zero tokens".to_owned(),
            ));
        }
        let mut state = self.lock_state();
        if warmup_tokens > 0 {
            state.reset()?;
            let mut tok = step_prefill_greedy(&self.runner, &mut state, &prompt_ids)?;
            for _ in 1..warmup_tokens {
                tok = step_next_greedy(&self.runner, &mut state, tok)?;
            }
        }
        state.reset()?;
        if let InklingStateKind::Gpu(ref mut gs) = *state {
            gs.profiling_enabled = false;
            gs.reset_streamed_cache_stats();
        }
        let t_pp = Instant::now();
        let mut cur_tok = step_prefill_greedy(&self.runner, &mut state, &prompt_ids)?;
        let prefill_ms = t_pp.elapsed().as_secs_f64() * MS_PER_SEC;

        if let InklingStateKind::Gpu(ref mut gs) = *state {
            gs.reset_streamed_cache_stats();
        }
        let n_timed = timed_tokens.max(1);
        let mut generated = Vec::with_capacity(n_timed);
        generated.push(cur_tok);
        let mut decode_latencies_ms = Vec::with_capacity(n_timed.saturating_sub(1));
        for step in 1..n_timed {
            if enable_gpu_timestamps
                && step + 1 == n_timed
                && let InklingStateKind::Gpu(ref mut gs) = *state
            {
                gs.profiling_enabled = true;
            }
            let t_step = Instant::now();
            cur_tok = step_next_greedy(&self.runner, &mut state, cur_tok)?;
            decode_latencies_ms.push(t_step.elapsed().as_secs_f64() * MS_PER_SEC);
            generated.push(cur_tok);
        }
        let (gpu_kv_bytes, gpu_pool_bytes, gpu_state_bytes, stage_profile, streamed_stats) =
            match &*state {
                InklingStateKind::Gpu(gs) => (
                    gs.kv_bytes_allocated(),
                    gs.gpu_streamed_pool_bytes(),
                    gs.gpu_state_allocated_bytes(),
                    gs.last_profile,
                    gs.streamed_cache_stats(),
                ),
                InklingStateKind::Cpu(_) => (0, 0, 0, None, None),
            };
        drop(state);
        let generated_text = self.tokenizer.decode(&generated, false)?;
        let (gpu_weight_bytes, device_peak_allocated_bytes, slot_pool_capacity) = match &self.runner
        {
            InklingRunnerKind::Gpu(r) => (
                r.memory_stats().total_weight_bytes(),
                r.device_peak_allocated_bytes(),
                r.streamed_slots_per_pool(),
            ),
            InklingRunnerKind::Cpu(_) => (0, None, 0),
        };
        Ok(InklingBenchStats {
            prompt_tokens: prompt_ids.len(),
            prefill_ms,
            decode_latencies_ms,
            generated_text,
            gpu_weight_bytes,
            gpu_kv_bytes,
            gpu_pool_bytes,
            gpu_state_bytes,
            device_peak_allocated_bytes,
            slot_pool_capacity,
            residency: self.residency_label(),
            stage_profile,
            streamed_stats,
        })
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, InklingStateKind> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("InklingBackend state mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }
}

/// Validate and encode all `MediaKind::Image` slots in `prompt_plan` using `vision_encoder`.
///
/// Never silently drops images: returns an explicit error if image inputs are sent when
/// `vision_encoder` is `None`, or if an image slot has missing/corrupt image bytes.
///
/// # Errors
/// Returns a descriptive error string when vision weights are absent or image decoding fails.
pub fn validate_and_encode_prompt_plan_images(
    vision_encoder: Option<&flm_model::vision::Inkling2VisionEncoder>,
    prompt_plan: &flm_tokenizer::PromptPlan,
) -> std::result::Result<Vec<flm_model::vision::Inkling2EncodedImage>, String> {
    let image_slots: Vec<&flm_tokenizer::MediaSlot> = prompt_plan
        .media()
        .iter()
        .filter(|slot| slot.kind == flm_tokenizer::MediaKind::Image)
        .collect();
    if image_slots.is_empty() {
        return Ok(Vec::new());
    }
    let Some(encoder) = vision_encoder else {
        return Err(format!(
            "Inkling-2-Mini received {} image input(s) via image_url, but no Inkling2VisionEncoder vision weights are loaded; cannot process images without vision weights",
            image_slots.len()
        ));
    };
    let mut visual_outputs = Vec::with_capacity(image_slots.len());
    for (idx, slot) in image_slots.iter().enumerate() {
        let flm_tokenizer::MediaSource::Bytes(ref raw_bytes) = slot.source else {
            return Err(format!(
                "Inkling-2-Mini image input #{idx} must supply inline encoded image bytes (data:image/...;base64,...)"
            ));
        };
        let vis = encoder
            .encode_image_bytes(raw_bytes)
            .map_err(|err| format!("Inkling2VisionEncoder failed on image #{idx}: {err}"))?;
        visual_outputs.push(vis);
    }
    Ok(visual_outputs)
}

fn collect_visual_embedding_slices(
    encoded_images: &[flm_model::vision::Inkling2EncodedImage],
    expected_hidden_size: usize,
) -> std::result::Result<Vec<&[f32]>, String> {
    let mut slices = Vec::new();
    for (img_idx, img) in encoded_images.iter().enumerate() {
        if img.text_hidden_size != expected_hidden_size {
            return Err(format!(
                "Inkling2VisionEncoder output text_hidden_size {} != runner hidden_size {expected_hidden_size} on image #{img_idx}",
                img.text_hidden_size
            ));
        }
        if img.embeddings.len() != img.num_visual_tokens.saturating_mul(expected_hidden_size) {
            return Err(format!(
                "Inkling2EncodedImage #{img_idx} embedding len {} != {} * {expected_hidden_size}",
                img.embeddings.len(),
                img.num_visual_tokens
            ));
        }
        for tok_emb in img.embeddings.chunks_exact(expected_hidden_size) {
            slices.push(tok_emb);
        }
    }
    Ok(slices)
}

#[derive(Debug, Clone, Copy)]
struct InklingGenOptions<'a> {
    config: Option<&'a GenerationConfig>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    greedy: bool,
}

impl InferenceBackend for InklingBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(
        &self,
    ) -> std::result::Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Inkling2)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }

    fn encode(&self, prompt: &str, add_special: bool) -> std::result::Result<Vec<u32>, String> {
        self.tokenizer
            .encode(prompt, add_special)
            .map_err(|err| err.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> std::result::Result<String, String> {
        self.tokenizer
            .decode(tokens, false)
            .map_err(|err| err.to_string())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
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
        self.run_generation_with_visuals(
            prompt,
            &[],
            InklingGenOptions {
                config,
                max_tokens,
                seed,
                greedy,
            },
            callback,
        )
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &crate::backend::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let encoded_images = validate_and_encode_prompt_plan_images(
            self.vision_encoder.as_deref(),
            opts.prompt_plan,
        )?;
        let expected_hidden = self.runner.config().hidden_size;
        let visual_slices = collect_visual_embedding_slices(&encoded_images, expected_hidden)?;
        if !visual_slices.is_empty() {
            tracing::debug!(
                images = encoded_images.len(),
                visual_tokens = visual_slices.len(),
                "Injecting Inkling2VisionEncoder embeddings into Inkling-2 looped runner prefill"
            );
        }
        self.run_generation_with_visuals(
            prompt,
            &visual_slices,
            InklingGenOptions {
                config: opts.config,
                max_tokens: opts.max_tokens,
                seed: opts.seed,
                greedy: opts.greedy,
            },
            callback,
        )
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(self.runner.config().max_position_embeddings)
    }

    fn quantization_method(&self) -> &str {
        self.quant_label
    }

    fn adapter_name(&self) -> String {
        self.adapter.clone()
    }

    fn platform(&self) -> Platform {
        self.platform
    }

    fn execution_path(&self) -> &'static str {
        execution_path_for_platform(self.platform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_backend::stream::EXECUTION_PATH_WEBGPU;

    #[test]
    fn validate_kv_precision_rejects_bf16_and_fp8_e4m3() {
        assert!(validate_inkling_kv_precision(KvPrecision::F32).is_ok());
        assert!(validate_inkling_kv_precision(KvPrecision::WhtKv4).is_ok());
        for unsupported in [KvPrecision::Bf16, KvPrecision::Fp8E4m3] {
            let err = validate_inkling_kv_precision(unsupported)
                .expect_err("unsupported KV precision must fail loudly");
            assert!(
                matches!(
                    err,
                    Error::Config(ref msg) if msg.contains("f32") && msg.contains("wht-kv4")
                ),
                "expected Error::Config mentioning f32/wht-kv4 for {unsupported:?}, got {err:?}"
            );
            let open_err = InklingBackend::open(Path::new("/nonexistent.gguf"), unsupported)
                .expect_err("open must reject unsupported KV precision before loading weights");
            assert!(
                matches!(
                    open_err,
                    Error::Config(ref msg) if msg.contains("f32") && msg.contains("wht-kv4")
                ),
                "expected open Error::Config for {unsupported:?}, got {open_err:?}"
            );
        }
    }

    #[test]
    fn select_token_honors_repetition_penalty_when_greedy() {
        let cfg = GenerationConfig {
            temperature: 0.0,
            repetition_penalty: Some(2.0),
            ..GenerationConfig::default()
        };
        assert!(has_active_repetition_penalty(Some(&cfg)));
        assert!(!has_active_repetition_penalty(None));
        assert!(!has_active_repetition_penalty(Some(&GenerationConfig {
            repetition_penalty: Some(1.0),
            ..GenerationConfig::default()
        })));

        let history = [0u32];
        let mut baseline = [10.0_f32, 8.0, 1.0];
        let no_pen =
            select_token(&mut baseline, &history, None, None, true, 0).expect("greedy baseline");
        assert_eq!(no_pen, 0);

        let mut greedy_logits = [10.0_f32, 8.0, 1.0];
        let penalized = select_token(&mut greedy_logits, &history, Some(&cfg), None, true, 0)
            .expect("greedy with repetition penalty");
        assert_eq!(penalized, 1);

        let mut zero_temp_logits = [10.0_f32, 8.0, 1.0];
        let penalized_zero_temp =
            select_token(&mut zero_temp_logits, &history, Some(&cfg), None, false, 0)
                .expect("temp=0 with repetition penalty");
        assert_eq!(penalized_zero_temp, 1);

        let sampled_cfg = GenerationConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: Some(2.0),
            ..GenerationConfig::default()
        };
        let mut sampled_logits = [10.0_f32, 8.0];
        let picked = select_token(
            &mut sampled_logits,
            &history,
            Some(&sampled_cfg),
            Some(42),
            false,
            0,
        )
        .expect("non-greedy with repetition penalty");
        assert!(picked <= 1);
        assert!((sampled_logits[0] - 5.0_f32).abs() < 1.0e-4);
    }

    #[test]
    fn emit_streamed_token_bytes_handles_utf8_splits_and_omits_rejected_stop_chunk() {
        let mut decoder = flm_tokenizer::Utf8StreamDecoder::new();
        let mut emitted = "Hello".to_owned();
        let mut seen = Vec::new();
        let keep = emit_streamed_token_bytes(
            &mut decoder,
            b" STOP",
            7,
            &mut emitted,
            &mut |chunk, _tok| {
                seen.push(chunk.to_owned());
                Ok(false)
            },
        )
        .expect("stop rejection must succeed");
        assert!(!keep);
        assert_eq!(seen, vec![" STOP"]);
        assert_eq!(emitted, "Hello");

        let rocket = "🚀".as_bytes();
        assert!(
            emit_streamed_token_bytes(
                &mut decoder,
                &rocket[..2],
                8,
                &mut emitted,
                &mut |_chunk, _tok| Ok(true)
            )
            .expect("first half of utf8")
        );
        assert_eq!(emitted, "Hello");
        assert!(
            emit_streamed_token_bytes(
                &mut decoder,
                &rocket[2..],
                9,
                &mut emitted,
                &mut |_chunk, _tok| Ok(true)
            )
            .expect("second half of utf8")
        );
        assert_eq!(emitted, "Hello🚀");
    }

    #[test]
    fn execution_path_distinguishes_webgpu_from_vulkan_and_cpu() {
        assert_eq!(
            execution_path_for_platform(Platform::Webgpu),
            EXECUTION_PATH_WEBGPU
        );
        assert_ne!(
            execution_path_for_platform(Platform::Webgpu),
            crate::names::EXECUTION_PATH_VULKAN
        );
        assert_eq!(
            execution_path_for_platform(Platform::Vulkan),
            crate::names::EXECUTION_PATH_VULKAN
        );
        assert_eq!(
            execution_path_for_platform(Platform::Cpu),
            crate::names::EXECUTION_PATH_CPU_REF
        );
    }

    #[test]
    fn collect_eos_and_special_tokens_encode_atomically() {
        let synth_tok_json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 6, "content": "<|message_user|>", "special": true},
                {"id": 7, "content": "<|message_model|>", "special": true},
                {"id": 8, "content": "<|message_system|>", "special": true},
                {"id": 9, "content": "<|content_text|>", "special": true},
                {"id": 10, "content": "<|content_model_end_sampling|>", "special": true},
                {"id": 11, "content": "<|content_thinking|>", "special": true},
                {"id": 12, "content": "<|end_message|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {"<": 0, "|": 1, ">": 2, "H": 3, "i": 4, "0": 5},
                "merges": []
            }
        }"#;
        let tok = flm_tokenizer::BpeTokenizer::from_json_bytes(synth_tok_json.as_bytes())
            .expect("synth bpe");
        let eos_ids = collect_eos_token_ids(Path::new("/nonexistent"), &tok);
        assert!(
            eos_ids.contains(&10),
            "collect_eos_token_ids must include <|content_model_end_sampling|>: {eos_ids:?}"
        );
        let encoded = tok
            .encode(
                "<|message_system|><|content_text|>0<|end_message|><|message_user|><|content_text|>Hi<|end_message|>",
                true,
            )
            .expect("encode synth");
        assert_eq!(encoded, vec![8, 9, 5, 12, 6, 9, 3, 4, 12]);
    }
}
