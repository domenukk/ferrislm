//! Head-side [`InferenceBackend`] that runs generation through a
//! [`LayerRangePipeline`] (`docs/design/llama_cpp_parity.md` §2.7, `L148.B.1`).
//!
//! Supports zero-hop native in-model `MTP` (with automatic `draftVocab = 65_536` row slicing),
//! zero-cost suffix prompt-lookup continuation drafting, network-share-aware adaptive draft depth
//! `K` ([`adaptive_spec`]), and 2-window overlapping speculative ring laps ([`overlap`]).

#![forbid(unsafe_code)]

pub mod adaptive_spec;
pub mod overlap;

use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
};

pub use adaptive_spec::{
    AdaptiveDraftDepthController, AdaptiveDraftDepthSnapshot, CANDIDATE_DRAFT_DEPTHS,
    DEFAULT_ADAPTIVE_MAX_CAP, FAST_LINK_MAX_DRAFT_DEPTH,
};
use flm_common::{GenerationConfig, sampling::SamplingOptions};
use flm_engine::{
    Engine,
    device::{DevicePlacementPlan, LayerRangePipeline},
    sampling::SamplingWorkspace,
    speculative::{Drafter, PromptLookupConfig},
};
use flm_tokenizer::Tokenizer;
pub use overlap::{DraftSource, SpeculativeLapOverlapMode};

use self::overlap::HybridStreamSpec;
use crate::backend::{
    ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
};

/// Adapter name reported by [`LayerRangePipelineBackend::adapter_name`].
pub const LAYER_RANGE_PIPELINE_ADAPTER_NAME: &str = "layer-range-pipeline";
/// Default number of speculative draft tokens (`K = 4`) proposed per batched pipeline step (`L162.C.3`).
pub const DEFAULT_PIPELINE_SPECULATIVE_DRAFT_TOKENS: usize = 4;
/// Default number of native in-model `MTP` draft tokens (`K = 2`) proposed per ring step on Phone 0.
pub const DEFAULT_NATIVE_MTP_DRAFT_TOKENS: usize = 2;
/// Maximum default native in-model `MTP` draft tokens (`K = 4`) when `mtp_layers >= 4`.
pub const MAX_DEFAULT_NATIVE_MTP_DRAFT_TOKENS: usize = 4;
/// Default prompt-lookup draft token ceiling when running without a loaded `MTP` head.
pub const DEFAULT_LOOKUP_ONLY_DRAFT_TOKENS: usize = 3;
/// Error text when the prompt tokenises to nothing.
pub const MSG_LAYER_RANGE_EMPTY_PROMPT: &str = "prompt tokenised to zero tokens";
/// Error text when the pipeline mutex is poisoned by a panicking generation.
pub const MSG_LAYER_RANGE_PIPELINE_POISONED: &str = "layer-range pipeline lock is poisoned";
/// Error text when the speculative drafter mutex is poisoned.
pub const MSG_LAYER_RANGE_DRAFTER_POISONED: &str =
    "layer-range speculative drafter lock is poisoned";

const OVERLAP_MODE_OFF: u8 = 0;
const OVERLAP_MODE_AUTO: u8 = 1;
const OVERLAP_MODE_FORCE_ON: u8 = 2;

static CLI_NATIVE_MTP_DRAFT_OVERRIDE: RwLock<Option<usize>> = RwLock::new(None);

/// Installs or clears a process-wide `--mtp-draft-tokens` override consumed by newly created
/// [`LayerRangePipelineBackend`] instances (`Some(0)` disables native `MTP`).
pub fn set_default_native_mtp_draft_tokens_override(override_tokens: Option<usize>) {
    match CLI_NATIVE_MTP_DRAFT_OVERRIDE.write() {
        Ok(mut guard) => *guard = override_tokens,
        Err(poisoned) => *poisoned.into_inner() = override_tokens,
    }
}

/// Reads the current process-wide `--mtp-draft-tokens` override, if set.
#[must_use]
pub fn default_native_mtp_draft_tokens_override() -> Option<usize> {
    match CLI_NATIVE_MTP_DRAFT_OVERRIDE.read() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Computes the default native `MTP` draft token count for a model (`0` when `!has_mtp()`).
#[must_use]
pub fn default_native_mtp_draft_tokens_for_model(model: &flm_engine::Model) -> usize {
    if model.has_mtp() {
        model.mtp_layer_count().clamp(
            DEFAULT_NATIVE_MTP_DRAFT_TOKENS,
            MAX_DEFAULT_NATIVE_MTP_DRAFT_TOKENS,
        )
    } else {
        0
    }
}

/// Snapshot of cumulative speculative drafting (`MTP` + prompt-lookup), adaptive depth `K`, and
/// 2-lap overlap telemetry on a [`LayerRangePipelineBackend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpPipelineStats {
    /// Number of batched ring verification cycles executed during decode.
    pub verify_steps: u64,
    /// Total speculative draft tokens proposed locally on Phone 0 (`MTP` + prompt-lookup).
    pub draft_tokens_proposed: u64,
    /// Total speculative draft tokens accepted across all verification cycles.
    pub draft_tokens_accepted: u64,
    /// Subset of [`Self::draft_tokens_proposed`] produced by zero-cost suffix prompt-lookup.
    pub lookup_drafts_proposed: u64,
    /// Subset of [`Self::draft_tokens_accepted`] produced by zero-cost suffix prompt-lookup.
    pub lookup_drafts_accepted: u64,
    /// Total output tokens emitted to the caller (including the first post-prefill token).
    pub emitted_tokens: u64,
    /// Number of continuation windows `w1` launched concurrently in flight with `w0`.
    pub overlap_launched: u64,
    /// Number of in-flight `w1` windows that matched `w0`'s exact causal prefix and bonus token.
    pub overlap_hits: u64,
    /// Number of in-flight `w1` windows cancelled and rolled back after a mismatch or stop token.
    pub overlap_cancels: u64,
    /// Largest speculative draft depth `K` selected during decode since creation or reset.
    pub max_draft_depth_used: usize,
}

#[derive(Debug, Default)]
struct AtomicMtpPipelineStats {
    verify_steps: AtomicU64,
    draft_tokens_proposed: AtomicU64,
    draft_tokens_accepted: AtomicU64,
    lookup_drafts_proposed: AtomicU64,
    lookup_drafts_accepted: AtomicU64,
    emitted_tokens: AtomicU64,
    overlap_launched: AtomicU64,
    overlap_hits: AtomicU64,
    overlap_cancels: AtomicU64,
    max_draft_depth_used: AtomicUsize,
}

impl AtomicMtpPipelineStats {
    fn snapshot(&self) -> MtpPipelineStats {
        MtpPipelineStats {
            verify_steps: self.verify_steps.load(Ordering::Relaxed),
            draft_tokens_proposed: self.draft_tokens_proposed.load(Ordering::Relaxed),
            draft_tokens_accepted: self.draft_tokens_accepted.load(Ordering::Relaxed),
            lookup_drafts_proposed: self.lookup_drafts_proposed.load(Ordering::Relaxed),
            lookup_drafts_accepted: self.lookup_drafts_accepted.load(Ordering::Relaxed),
            emitted_tokens: self.emitted_tokens.load(Ordering::Relaxed),
            overlap_launched: self.overlap_launched.load(Ordering::Relaxed),
            overlap_hits: self.overlap_hits.load(Ordering::Relaxed),
            overlap_cancels: self.overlap_cancels.load(Ordering::Relaxed),
            max_draft_depth_used: self.max_draft_depth_used.load(Ordering::Relaxed),
        }
    }

    fn reset(&self) {
        self.verify_steps.store(0, Ordering::Relaxed);
        self.draft_tokens_proposed.store(0, Ordering::Relaxed);
        self.draft_tokens_accepted.store(0, Ordering::Relaxed);
        self.lookup_drafts_proposed.store(0, Ordering::Relaxed);
        self.lookup_drafts_accepted.store(0, Ordering::Relaxed);
        self.emitted_tokens.store(0, Ordering::Relaxed);
        self.overlap_launched.store(0, Ordering::Relaxed);
        self.overlap_hits.store(0, Ordering::Relaxed);
        self.overlap_cancels.store(0, Ordering::Relaxed);
        self.max_draft_depth_used.store(0, Ordering::Relaxed);
    }

    fn record_window(&self, source: DraftSource, proposed: usize, accepted: usize) {
        self.draft_tokens_proposed
            .fetch_add(proposed as u64, Ordering::Relaxed);
        self.draft_tokens_accepted
            .fetch_add(accepted as u64, Ordering::Relaxed);
        if source == DraftSource::PromptLookup {
            self.lookup_drafts_proposed
                .fetch_add(proposed as u64, Ordering::Relaxed);
            self.lookup_drafts_accepted
                .fetch_add(accepted as u64, Ordering::Relaxed);
        }
    }

    fn record_depth(&self, depth: usize) {
        self.max_draft_depth_used
            .fetch_max(depth, Ordering::Relaxed);
    }
}

/// [`InferenceBackend`] whose forward pass is a [`LayerRangePipeline`].
#[derive(Debug)]
pub struct LayerRangePipelineBackend {
    engine: Arc<Engine>,
    model_name: String,
    chat_template_style: ChatTemplateStyle,
    model_descriptor: ModelDescriptor,
    pipeline: Mutex<LayerRangePipeline>,
    workspace: Mutex<SamplingWorkspace>,
    adaptive_ctrl: Mutex<AdaptiveDraftDepthController>,
    max_body_bytes: Option<usize>,
    layer_range_chunk_tokens: Option<usize>,
    speculative_drafter: Option<(Mutex<Box<dyn Drafter>>, usize)>,
    native_mtp_draft_tokens: AtomicUsize,
    native_mtp_pinned: AtomicBool,
    adaptive_draft_depth: AtomicBool,
    prompt_lookup_enabled: AtomicBool,
    prompt_lookup_forced: AtomicBool,
    prompt_lookup_config: PromptLookupConfig,
    lap_overlap_mode: AtomicU8,
    mtp_stats: AtomicMtpPipelineStats,
    extra_stop_tokens: Vec<u32>,
}

impl LayerRangePipelineBackend {
    /// Wraps `pipeline` (built over `engine.model`) as a serving backend.
    ///
    /// Enables native `MTP` when loaded, suffix prompt-lookup drafting, multi-hop adaptive draft
    /// depth `K`, and [`SpeculativeLapOverlapMode::Auto`].
    #[must_use]
    pub fn new(
        engine: Arc<Engine>,
        mut pipeline: LayerRangePipeline,
        model_name: String,
        chat_template_style: ChatTemplateStyle,
        model_descriptor: ModelDescriptor,
    ) -> Self {
        let workspace = SamplingWorkspace::new(engine.model.config.vocab_size);
        let cli_override = default_native_mtp_draft_tokens_override();
        let initial_mtp_k = if engine.model.has_mtp() {
            cli_override.unwrap_or_else(|| default_native_mtp_draft_tokens_for_model(&engine.model))
        } else {
            0
        };
        let remote_stages = pipeline.remote_stage_count();
        let auto_adaptive = remote_stages >= 2 && cli_override.is_none();
        let seed_depth = if initial_mtp_k > 0 {
            initial_mtp_k
        } else {
            DEFAULT_NATIVE_MTP_DRAFT_TOKENS
        };
        pipeline.set_mtp_enabled(initial_mtp_k > 0);
        let extra_stop_tokens = crate::inference::template::resolve_runtime_stop_tokens(
            engine.tokenizer.as_ref(),
            Some(chat_template_style),
            &[],
        );
        Self {
            engine,
            model_name,
            chat_template_style,
            model_descriptor,
            pipeline: Mutex::new(pipeline),
            workspace: Mutex::new(workspace),
            adaptive_ctrl: Mutex::new(AdaptiveDraftDepthController::new(
                seed_depth,
                DEFAULT_ADAPTIVE_MAX_CAP,
                remote_stages,
            )),
            max_body_bytes: None,
            layer_range_chunk_tokens: None,
            speculative_drafter: None,
            native_mtp_draft_tokens: AtomicUsize::new(initial_mtp_k),
            native_mtp_pinned: AtomicBool::new(cli_override.is_some()),
            adaptive_draft_depth: AtomicBool::new(auto_adaptive),
            prompt_lookup_enabled: AtomicBool::new(true),
            prompt_lookup_forced: AtomicBool::new(false),
            prompt_lookup_config: PromptLookupConfig::default(),
            lap_overlap_mode: AtomicU8::new(OVERLAP_MODE_AUTO),
            mtp_stats: AtomicMtpPipelineStats::default(),
            extra_stop_tokens,
        }
    }

    /// Pins how many speculative tokens native `MTP` drafts per step (`0` disables native `MTP`),
    /// disabling automatic adaptive overrides unless [`Self::with_adaptive_draft_depth`] is called.
    #[must_use]
    pub fn with_native_mtp_draft_tokens(self, max_draft_tokens: usize) -> Self {
        self.set_native_mtp_draft_tokens(max_draft_tokens);
        self
    }

    /// Pins the native in-model `MTP` draft token budget in place (`0` disables native `MTP`).
    pub fn set_native_mtp_draft_tokens(&self, max_draft_tokens: usize) {
        let effective = if self.engine.model.has_mtp() {
            max_draft_tokens
        } else {
            0
        };
        self.native_mtp_draft_tokens
            .store(effective, Ordering::Relaxed);
        self.native_mtp_pinned.store(true, Ordering::Relaxed);
        self.adaptive_draft_depth.store(false, Ordering::Relaxed);
        match self.pipeline.lock() {
            Ok(mut guard) => {
                guard.set_mtp_enabled(effective > 0 && self.speculative_drafter.is_none());
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking pipeline to update native MTP state");
            }
        }
    }

    /// Enables or disables network-share-aware adaptive draft depth `K` (`[1, 2, 3, 5, 7]`).
    #[must_use]
    pub fn with_adaptive_draft_depth(self, enabled: bool) -> Self {
        self.set_adaptive_draft_depth(enabled);
        self
    }

    /// Updates adaptive draft depth activation in place.
    pub fn set_adaptive_draft_depth(&self, enabled: bool) {
        self.adaptive_draft_depth.store(enabled, Ordering::Relaxed);
        if enabled {
            self.native_mtp_pinned.store(false, Ordering::Relaxed);
        }
    }

    /// Returns `true` when adaptive speculative draft depth selection is active.
    #[must_use]
    pub fn is_adaptive_draft_depth_enabled(&self) -> bool {
        self.adaptive_draft_depth.load(Ordering::Relaxed)
            && !self.native_mtp_pinned.load(Ordering::Relaxed)
    }

    /// Sets the upper candidate bound (`max_cap >= 1`) for [`AdaptiveDraftDepthController`].
    #[must_use]
    pub fn with_adaptive_max_draft_tokens(self, max_cap: usize) -> Self {
        match self.adaptive_ctrl.lock() {
            Ok(mut ctrl) => ctrl.set_max_cap(max_cap),
            Err(err) => tracing::warn!(error = %err, "Adaptive draft controller mutex poisoned"),
        }
        self
    }

    /// Returns the latest diagnostic snapshot of the adaptive draft depth controller.
    #[must_use]
    pub fn adaptive_depth_snapshot(&self) -> Option<AdaptiveDraftDepthSnapshot> {
        match self.adaptive_ctrl.lock() {
            Ok(ctrl) => Some(ctrl.snapshot()),
            Err(err) => {
                tracing::warn!(error = %err, "Adaptive draft controller mutex poisoned");
                None
            }
        }
    }

    /// Enables or disables zero-cost suffix prompt-lookup drafting alongside or in lieu of `MTP`.
    #[must_use]
    pub fn with_prompt_lookup(self, enabled: bool) -> Self {
        self.prompt_lookup_enabled.store(enabled, Ordering::Relaxed);
        self.prompt_lookup_forced.store(enabled, Ordering::Relaxed);
        self
    }

    /// Overrides the [`PromptLookupConfig`] used for zero-cost suffix continuation drafting.
    #[must_use]
    pub const fn with_prompt_lookup_config(mut self, config: PromptLookupConfig) -> Self {
        self.prompt_lookup_config = config;
        self
    }

    /// Configures the 2-lap overlapping speculative verification mode (`Off`, `Auto`, `ForceOn`).
    #[must_use]
    pub fn with_lap_overlap_mode(self, mode: SpeculativeLapOverlapMode) -> Self {
        self.set_lap_overlap_mode(mode);
        self
    }

    /// Updates the 2-lap overlapping speculative verification mode in place.
    pub fn set_lap_overlap_mode(&self, mode: SpeculativeLapOverlapMode) {
        let code = match mode {
            SpeculativeLapOverlapMode::Off => OVERLAP_MODE_OFF,
            SpeculativeLapOverlapMode::Auto => OVERLAP_MODE_AUTO,
            SpeculativeLapOverlapMode::ForceOn => OVERLAP_MODE_FORCE_ON,
        };
        self.lap_overlap_mode.store(code, Ordering::Relaxed);
    }

    /// Returns the active [`SpeculativeLapOverlapMode`].
    #[must_use]
    pub fn lap_overlap_mode(&self) -> SpeculativeLapOverlapMode {
        match self.lap_overlap_mode.load(Ordering::Relaxed) {
            OVERLAP_MODE_OFF => SpeculativeLapOverlapMode::Off,
            OVERLAP_MODE_FORCE_ON => SpeculativeLapOverlapMode::ForceOn,
            _ => SpeculativeLapOverlapMode::Auto,
        }
    }

    /// Configures the head's sliced `draftVocab` limit (`0` = full vocab; default `65_536`).
    #[must_use]
    pub fn with_mtp_draft_vocab(self, draft_vocab: usize) -> Self {
        match self.pipeline.lock() {
            Ok(mut guard) => guard.set_mtp_draft_vocab(draft_vocab),
            Err(err) => {
                tracing::warn!(error = %err, "Pipeline lock poisoned in with_mtp_draft_vocab");
            }
        }
        self
    }

    /// Saves checkpoint `slot` across all pipeline stages and the head state.
    ///
    /// # Errors
    /// Returns an error string if the pipeline mutex is poisoned or a stage snapshot fails.
    pub fn save_checkpoint_slot(&self, slot: u16) -> Result<(), String> {
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        pipeline
            .save_checkpoint_slot(slot)
            .map_err(|e| e.to_string())
    }

    /// Restores checkpoint `slot` across all pipeline stages and the head state (`true` on hit).
    ///
    /// # Errors
    /// Returns an error string if the pipeline mutex is poisoned or signature validation fails.
    pub fn load_checkpoint_slot(&self, slot: u16) -> Result<bool, String> {
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        pipeline
            .load_checkpoint_slot(slot)
            .map_err(|e| e.to_string())
    }

    /// Drops checkpoint `slot` (or all slots for `CHECKPOINT_DROP_ALL_SLOTS`) across all stages.
    ///
    /// # Errors
    /// Returns an error string if the pipeline mutex is poisoned or a worker drop fails.
    pub fn drop_checkpoint_slot(&self, slot: u16) -> Result<(), String> {
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        pipeline
            .drop_checkpoint_slot(slot)
            .map_err(|e| e.to_string())
    }

    /// Returns the configured native `MTP` draft token count (`0` when disabled or unsupported).
    #[must_use]
    pub fn native_mtp_draft_tokens(&self) -> usize {
        self.native_mtp_draft_tokens.load(Ordering::Relaxed)
    }

    /// Returns cumulative speculative drafting, prompt-lookup, and overlap telemetry.
    #[must_use]
    pub fn mtp_stats(&self) -> MtpPipelineStats {
        self.mtp_stats.snapshot()
    }

    /// Resets cumulative speculative statistics to zero.
    pub fn reset_mtp_stats(&self) {
        self.mtp_stats.reset();
    }

    /// Returns the committed sequence position of the underlying pipeline.
    ///
    /// # Errors
    /// Returns an error string if the pipeline mutex is poisoned.
    pub fn committed_seq_pos(&self) -> Result<usize, String> {
        let pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        Ok(pipeline.seq_pos())
    }

    /// Sets maximum allowed body bytes for layer-range forward requests (`L148.B.2`).
    #[must_use]
    pub const fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = Some(max_body_bytes);
        self
    }

    /// Sets explicit prefill chunk tokens for layer-range transport (`L148.B.2`).
    #[must_use]
    pub const fn with_layer_range_chunk_tokens(mut self, chunk_tokens: usize) -> Self {
        self.layer_range_chunk_tokens = Some(chunk_tokens);
        self
    }

    /// Attaches an external speculative [`Drafter`] proposing up to `max_draft_tokens` per step.
    #[must_use]
    pub fn with_speculative_drafter(
        mut self,
        drafter: Box<dyn Drafter>,
        max_draft_tokens: usize,
    ) -> Self {
        self.speculative_drafter = Some((Mutex::new(drafter), max_draft_tokens));
        match self.pipeline.lock() {
            Ok(mut guard) => guard.set_mtp_enabled(false),
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking pipeline when attaching external drafter");
            }
        }
        self
    }

    /// The placement plan the pipeline executes.
    ///
    /// # Errors
    /// Returns an error string if the pipeline mutex is poisoned.
    pub fn placement_plan(&self) -> Result<DevicePlacementPlan, String> {
        let pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        Ok(pipeline.plan().clone())
    }

    fn effective_chunk_tokens(&self, pipeline: &LayerRangePipeline) -> Result<usize, String> {
        let max_body = self
            .max_body_bytes
            .unwrap_or(crate::config::DEFAULT_MAX_BODY_BYTES);
        let max_for_body = pipeline
            .max_tokens_for_body_bytes(max_body)
            .map_err(|e| e.to_string())?;
        if let Some(explicit) = self.layer_range_chunk_tokens {
            if explicit == 0 {
                return Err("layer_range_chunk_tokens must be at least 1".to_owned());
            }
            return Ok(explicit.min(max_for_body).max(1));
        }
        if pipeline.plan().ranges.len() > 1 {
            Ok(
                flm_config::placement::DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS
                    .min(max_for_body)
                    .max(1),
            )
        } else {
            Ok(max_for_body.max(1))
        }
    }

    /// Runs generation with explicit [`SamplingOptions`], combining native `MTP`, zero-cost suffix
    /// prompt-lookup, adaptive draft depth `K`, and 2-lap speculative overlap when active.
    ///
    /// # Errors
    /// Returns an error string if tokenisation, pipeline execution, or `callback` fails.
    pub fn generate_stream_with_options(
        &self,
        prompt: &str,
        max_tokens: Option<usize>,
        base_options: &SamplingOptions,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let budget = max_tokens
            .or(self.engine.default_gen_config.max_new_tokens)
            .unwrap_or(crate::config::DEFAULT_MAX_TOKENS);
        if let Some((ref drafter_mutex, max_draft_tokens)) = self.speculative_drafter
            && max_draft_tokens > 0
        {
            let mut drafter = drafter_mutex
                .lock()
                .map_err(|e| format!("{MSG_LAYER_RANGE_DRAFTER_POISONED}: {e}"))?;
            drafter.reset();
            let result = self.generate_stream_speculative_with_options(
                prompt,
                Some(budget),
                max_draft_tokens,
                base_options,
                &mut |history, k| drafter.draft(history, k),
                callback,
            );
            drop(drafter);
            return result;
        }

        let mtp_draft_k = self.native_mtp_draft_tokens();
        let use_mtp =
            self.speculative_drafter.is_none() && self.engine.model.has_mtp() && mtp_draft_k > 0;
        let pinned_zero = self.native_mtp_pinned.load(Ordering::Relaxed) && mtp_draft_k == 0;
        let use_lookup = self.speculative_drafter.is_none()
            && self.prompt_lookup_enabled.load(Ordering::Relaxed)
            && (!pinned_zero || self.prompt_lookup_forced.load(Ordering::Relaxed));

        if use_mtp || use_lookup {
            let fixed_k = if use_mtp {
                mtp_draft_k
            } else {
                DEFAULT_LOOKUP_ONLY_DRAFT_TOKENS
            };
            return self.generate_stream_hybrid_speculative(
                HybridStreamSpec {
                    prompt,
                    budget,
                    fixed_k,
                    use_mtp,
                    use_lookup,
                },
                base_options,
                callback,
            );
        }

        self.generate_stream_plain_single_token(prompt, budget, base_options, callback)
    }

    /// Resumes a saved worker checkpoint `slot` without re-prefilling its prefix, evaluates only
    /// `suffix_tokens` (`>= 1` new turn tokens appended after the saved prefix), and greedily
    /// generates up to `budget` output tokens.
    ///
    /// # Errors
    /// Returns an error string if `slot` is missing, `suffix_tokens` is empty, or execution fails.
    pub fn continue_from_checkpoint_slot(
        &self,
        slot: u16,
        suffix_tokens: &[u32],
        budget: usize,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<Vec<u32>, String> {
        if suffix_tokens.is_empty() {
            return Err("suffix_tokens must contain at least 1 token".to_owned());
        }
        let eos_id = self.engine.eos_token_id().map_err(|e| e.to_string())?;
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        let hit = pipeline
            .load_checkpoint_slot(slot)
            .map_err(|e| e.to_string())?;
        if !hit {
            return Err(format!(
                "checkpoint slot {slot} not found on pipeline stages"
            ));
        }
        let chunk_tokens = self.effective_chunk_tokens(&pipeline)?;
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|e| format!("sampling workspace lock is poisoned: {e}"))?;
        let mut logits = vec![0.0_f32; self.engine.model.config.vocab_size];
        pipeline
            .forward_prefill_pipelined(suffix_tokens, chunk_tokens, &mut logits)
            .map_err(|e| e.to_string())?;
        let greedy_opts = SamplingOptions::greedy();
        let mut emitted = Vec::with_capacity(budget);
        for step in 0..budget {
            let tok = workspace
                .sample_token_step(
                    &mut logits,
                    pipeline.token_history(),
                    &greedy_opts,
                    None,
                    None,
                )
                .map_err(|e| e.to_string())?;
            if self.is_stop_token(tok, eos_id) {
                break;
            }
            let piece = self.decode(&[tok])?;
            emitted.push(tok);
            if !callback(&piece, tok)? {
                break;
            }
            if step.saturating_add(1) < budget {
                pipeline
                    .forward(&[tok], &mut logits)
                    .map_err(|e| e.to_string())?;
            }
        }
        drop(workspace);
        drop(pipeline);
        Ok(emitted)
    }

    pub(super) fn is_stop_token(&self, tok: u32, eos_id: u32) -> bool {
        tok == eos_id || self.engine.tokenizer.is_eos(tok) || self.extra_stop_tokens.contains(&tok)
    }
}

#[must_use]
pub(super) fn is_unpenalized_greedy(opts: &SamplingOptions) -> bool {
    let is_greedy = opts.greedy || opts.temperature <= 0.0 || opts.top_k == Some(1);
    let has_penalty = opts
        .repetition_penalty
        .is_some_and(|p| (p - 1.0).abs() > f32::EPSILON);
    is_greedy && !has_penalty
}

impl InferenceBackend for LayerRangePipelineBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(self.chat_template_style)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.model_descriptor.clone()
    }

    fn tokenizer(&self) -> Option<Arc<dyn Tokenizer>> {
        Some(Arc::clone(&self.engine.tokenizer))
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.engine
            .tokenizer
            .encode(prompt, add_special)
            .map_err(|e| e.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.engine
            .tokenizer
            .decode(tokens, false)
            .map_err(|e| e.to_string())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.engine.default_gen_config.clone()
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
        let gen_config = config.unwrap_or(&self.engine.default_gen_config);
        let budget = max_tokens
            .or(gen_config.max_new_tokens)
            .unwrap_or(crate::config::DEFAULT_MAX_TOKENS);
        let base_options =
            SamplingOptions::from_generation_config(gen_config, seed, greedy).with_resolved_seed();
        self.generate_stream_with_options(prompt, Some(budget), &base_options, callback)
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(self.engine.model.config.max_position_embeddings)
    }

    fn adapter_name(&self) -> String {
        LAYER_RANGE_PIPELINE_ADAPTER_NAME.to_owned()
    }
}
