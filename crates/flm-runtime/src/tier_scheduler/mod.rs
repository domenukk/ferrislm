#![forbid(unsafe_code)]
//! Smart Lightweight Model Tier Scheduler (`SmartTierScheduler`), In-Flight Prefill Coalescing,
//! and Dynamic Free-Prefill Upgrade Engine.
//!
//! Coordinates turn admission across the 5 active model tier slots:
//! - `Tiny` (local `0.5B–2B`)
//! - `Small` (local `3B–9B`)
//! - `Large` (local `14B–35B+`)
//! - `SmallCloud` (remote fast API)
//! - `LargeCloud` (remote frontier API)

use std::collections::{BTreeMap, BTreeSet};

use flm_common::tiers::{
    ActiveTierRoster, ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
    TurnCloudPolicy, TurnRoutingDirective, TurnScheduleTrace,
};
use serde::{Deserialize, Serialize};

/// Default prefill batch window capacity (`2,048` tokens) used for multi-agent prefill coalescing.
pub const DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS: usize = 2048;

/// Live snapshot of accelerator and multi-agent state at the moment a new turn arrives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerRuntimeSnapshot {
    /// Active model roster mapping each [`ModelTierSlot`] to at most one model ID.
    pub roster: ActiveTierRoster,
    /// Whether smart pre-agent scheduling is enabled.
    pub smart_scheduler_enabled: bool,
    /// Whether to coalesce/batch onto an already-running local model's prefill when `in_flight_agent_count > 0`.
    pub coalesce_in_flight_prefill: bool,
    /// Whether to dynamically upgrade a local tier to an already-active larger local tier with free prefill capacity.
    pub dynamic_free_prefill_upgrade: bool,
    /// Whether an idle turn starts on the already-loaded local model instead of spinning down to `Tiny`.
    #[serde(default)]
    pub reuse_resident_model: bool,
    /// Whether the currently `Active` local model is only partially loaded in GPU memory
    /// (e.g. streaming MoE experts or dense trunk weights from storage, or running under a tight/reduced memory fit).
    #[serde(default)]
    pub active_local_model_is_partially_loaded: bool,
    /// Currently `Active` local model ID in `ModelSlot` on the GPU/compute engine, if any.
    pub active_local_model_id: Option<String>,
    /// Model ID that served the most recent assistant turn in the target conversation, if any.
    #[serde(default)]
    pub conversation_last_local_model_id: Option<String>,
    /// Number of agents/turns currently in flight on the local runtime.
    pub in_flight_agent_count: usize,
    /// Number of prompt tokens currently occupying the active prefill batch window.
    pub in_flight_prefill_tokens: usize,
    /// Total token capacity of a single coalesced prefill batch window (e.g. `2048`).
    pub prefill_chunk_capacity: usize,
    /// Whether the host is currently offline (disabling `SmallCloud` and `LargeCloud`).
    pub is_offline: bool,
    /// Set of model IDs (typically cloud/remote endpoints) currently known to be quota-exhausted
    /// or unavailable due to billing/rate-limit circuit breaker trips.
    #[serde(default)]
    pub quota_exhausted_models: BTreeSet<String>,
    /// Model capabilities mapping from model ID to whether it supports vision understanding / OCR.
    #[serde(default)]
    pub model_supports_vision: BTreeMap<String, bool>,
    /// Model capabilities mapping from model ID to whether it supports audio / speech input.
    #[serde(default)]
    pub model_supports_audio: BTreeMap<String, bool>,
    /// Model capabilities mapping from model ID to whether it supports video input.
    #[serde(default)]
    pub model_supports_video: BTreeMap<String, bool>,
    /// Model capabilities mapping from model ID to whether it supports speech / audio output (TTS / omni voice).
    #[serde(default)]
    pub model_supports_speech_output: BTreeMap<String, bool>,
    /// Model capabilities mapping from model ID to whether it supports image generation output.
    #[serde(default)]
    pub model_supports_image_output: BTreeMap<String, bool>,
    /// Whether the current turn includes vision inputs (e.g. images) or requires vision OCR.
    #[serde(default)]
    pub requires_vision: bool,
    /// Whether the current turn includes audio inputs or requires speech recognition.
    #[serde(default)]
    pub requires_audio: bool,
    /// Whether the current turn includes video inputs.
    #[serde(default)]
    pub requires_video: bool,
    /// Whether the current turn requires synthesized speech / audio output.
    #[serde(default)]
    pub requires_speech_output: bool,
    /// Whether the current turn requires image generation output.
    #[serde(default)]
    pub requires_image_output: bool,
}

impl Default for SchedulerRuntimeSnapshot {
    fn default() -> Self {
        Self {
            roster: ActiveTierRoster::default(),
            smart_scheduler_enabled: true,
            coalesce_in_flight_prefill: true,
            dynamic_free_prefill_upgrade: true,
            reuse_resident_model: true,
            active_local_model_is_partially_loaded: false,
            active_local_model_id: None,
            conversation_last_local_model_id: None,
            in_flight_agent_count: 0,
            in_flight_prefill_tokens: 0,
            prefill_chunk_capacity: DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
            is_offline: false,
            quota_exhausted_models: BTreeSet::new(),
            model_supports_vision: BTreeMap::new(),
            model_supports_audio: BTreeMap::new(),
            model_supports_video: BTreeMap::new(),
            model_supports_speech_output: BTreeMap::new(),
            model_supports_image_output: BTreeMap::new(),
            requires_vision: false,
            requires_audio: false,
            requires_video: false,
            requires_speech_output: false,
            requires_image_output: false,
        }
    }
}

impl SchedulerRuntimeSnapshot {
    /// Returns the remaining free token capacity in the current prefill batch window.
    #[must_use]
    pub const fn remaining_prefill_tokens(&self) -> usize {
        self.prefill_chunk_capacity
            .saturating_sub(self.in_flight_prefill_tokens)
    }

    /// Resolves which [`ModelTierSlot`] the currently `Active` local model belongs to, if any.
    #[must_use]
    pub fn active_local_tier(&self) -> Option<ModelTierSlot> {
        let active_id = self.active_local_model_id.as_deref()?;
        ModelTierSlot::LOCAL_TIERS.into_iter().find(|&slot| {
            self.roster
                .get(slot)
                .is_some_and(|id| id.eq_ignore_ascii_case(active_id))
        })
    }

    /// Returns `true` if `model_id` / `slot` is partially loaded in GPU memory or is a heavy
    /// `Large` / `XLarge` (`14B–35B+`) model when a smaller local tier (`< slot`) is configured.
    ///
    /// A 35B or partially-loaded model is slow to prefill and decode even when already mounted,
    /// so idle turns should spin down to a fast small tier (`Tiny` / `Small`) for triage rather
    /// than staying pinned to the heavy or partially-loaded model.
    #[must_use]
    pub fn is_heavy_or_partially_loaded_local_model(
        &self,
        slot: ModelTierSlot,
        model_id: &str,
    ) -> bool {
        if self.active_local_model_is_partially_loaded {
            return true;
        }
        let has_smaller_local_tier = ModelTierSlot::LOCAL_TIERS
            .into_iter()
            .any(|s| s.rank() < slot.rank() && self.roster.get(s).is_some());
        if !has_smaller_local_tier {
            return false;
        }
        let lower = model_id.to_ascii_lowercase();
        matches!(slot, ModelTierSlot::Large | ModelTierSlot::XLarge)
            || lower.contains("14b")
            || lower.contains("27b")
            || lower.contains("32b")
            || lower.contains("35b")
            || lower.contains("70b")
    }

    /// Returns `true` if `model_id` is currently marked as quota-exhausted.
    #[must_use]
    pub fn is_model_quota_exhausted(&self, model_id: &str) -> bool {
        let trimmed = model_id.trim();
        self.quota_exhausted_models.iter().any(|m| {
            m.eq_ignore_ascii_case(trimmed)
                || trimmed
                    .split_once('/')
                    .is_some_and(|(_, bare)| m.eq_ignore_ascii_case(bare))
        })
    }

    /// Returns `true` if `model_id` satisfies the turn's multimodal input and output requirements.
    #[must_use]
    pub fn model_satisfies_multimodal_requirements(
        &self,
        model_id: &str,
        slot: ModelTierSlot,
    ) -> bool {
        let lower = model_id.to_ascii_lowercase();
        if self.requires_vision {
            let supports_vis = self
                .model_supports_vision
                .get(model_id)
                .copied()
                .unwrap_or_else(|| {
                    slot.is_cloud()
                        || lower.contains("vision")
                        || lower.contains("vl")
                        || lower.contains("3.5")
                        || lower.contains("3.8")
                        || lower.contains("gemma-4")
                        || lower.contains("edge0-8b")
                        || lower.contains("edge0-35b")
                        || lower.contains("mimo")
                        || lower.contains("scout")
                });
            if !supports_vis {
                return false;
            }
        }
        if self.requires_audio {
            let supports_aud = self
                .model_supports_audio
                .get(model_id)
                .copied()
                .unwrap_or_else(|| {
                    lower.contains("audio")
                        || lower.contains("whisper")
                        || lower.contains("voice")
                        || lower.contains("edge0-8b")
                        || lower.contains("edge0-35b")
                        || lower.contains("e2b")
                        || lower.contains("e4b")
                        || lower.contains("gemma-3n")
                        || lower.contains("mimo")
                        || lower.contains("gemini")
                        || lower.contains("gpt-6")
                });
            if !supports_aud {
                return false;
            }
        }
        if self.requires_video {
            let supports_vid = self
                .model_supports_video
                .get(model_id)
                .copied()
                .unwrap_or_else(|| {
                    lower.contains("video")
                        || lower.contains("3.5")
                        || lower.contains("3.8")
                        || lower.contains("gemma-4")
                        || lower.contains("edge0-8b")
                        || lower.contains("edge0-35b")
                        || lower.contains("gemini")
                });
            if !supports_vid {
                return false;
            }
        }
        if self.requires_speech_output {
            let supports_tts = self
                .model_supports_speech_output
                .get(model_id)
                .copied()
                .unwrap_or_else(|| {
                    lower.contains("tts")
                        || lower.contains("speech")
                        || lower.contains("edge0-8b")
                        || lower.contains("edge0-35b")
                        || lower.contains("e2b")
                        || lower.contains("mimo")
                        || lower.contains("gemini")
                        || lower.contains("gpt-6")
                });
            if !supports_tts {
                return false;
            }
        }
        if self.requires_image_output {
            let supports_img_out = self
                .model_supports_image_output
                .get(model_id)
                .copied()
                .unwrap_or_else(|| {
                    lower.contains("imagen")
                        || lower.contains("flux")
                        || lower.contains("dall-e")
                        || lower.contains("gpt-image")
                        || lower.contains("omni")
                });
            if !supports_img_out {
                return false;
            }
        }
        true
    }
}

/// Phase-1 admission plan produced before running the pre-agent triage step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitialAdmissionPlan {
    /// User routing directive for this turn.
    pub directive: TurnRoutingDirective,
    /// Initial [`ModelTierSlot`] selected (if routed via tier).
    pub initial_tier: Option<ModelTierSlot>,
    /// Concrete model ID that will execute the pre-agent triage (or the full turn if `needs_pre_agent_triage == false`).
    pub initial_model_id: String,
    /// Whether this turn should first run the structured Pre-Agent Triage prompt on `initial_model_id`.
    pub needs_pre_agent_triage: bool,
    /// Candidate higher tiers (`> initial_tier`) that are both configured in `roster` and permitted by `cloud_policy` / `is_offline`.
    pub available_higher_tiers: Vec<(ModelTierSlot, String)>,
    /// `true` if another agent was in flight and this turn batched onto the active local model's prefill.
    pub coalesced_into_active_prefill: bool,
    /// Initial thinking mode override (if pinned by user).
    pub pinned_thinking_mode: Option<RecommendedThinkingMode>,
}

/// Milliseconds per second for microsecond timing helpers (`L178.B.1`).
const MILLIS_PER_SECOND: f32 = 1_000.0;

/// A trivial request answered directly by pre-agent triage (`L178.B.1`).
///
/// Carries the triage call's token usage and microsecond wall-clock timings.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DirectReplyShortcut {
    /// Reply text the triage model produced.
    pub text: String,
    /// Prompt tokens the triage call consumed, summed over its attempts.
    pub prompt_tokens: u32,
    /// Tokens the triage call generated, summed over its attempts.
    pub completion_tokens: u32,
    /// Microseconds from triage start to the first token of the answering attempt.
    #[serde(default)]
    pub ttft_us: u64,
    /// Microseconds elapsed decoding after the first token (`0` if single-chunk).
    #[serde(default)]
    pub decode_duration_us: u64,
    /// Total wall-clock microseconds across the triage call(s).
    #[serde(default)]
    pub total_duration_us: u64,
}

impl DirectReplyShortcut {
    /// Attach measured microsecond timings (`L178.B.1`).
    #[must_use]
    pub const fn with_timings_us(
        mut self,
        ttft_us: u64,
        decode_duration_us: u64,
        total_duration_us: u64,
    ) -> Self {
        self.ttft_us = ttft_us;
        self.decode_duration_us = decode_duration_us;
        self.total_duration_us = total_duration_us;
        self
    }

    /// Convert [`Self::ttft_us`] into milliseconds (`f32`) (`L178.B.1`).
    #[must_use]
    pub fn ttft_ms(&self) -> f32 {
        std::time::Duration::from_micros(self.ttft_us).as_secs_f32() * MILLIS_PER_SECOND
    }

    /// Convert [`Self::total_duration_us`] into milliseconds (`f32`) (`L178.B.1`).
    #[must_use]
    pub fn total_duration_ms(&self) -> f32 {
        std::time::Duration::from_micros(self.total_duration_us).as_secs_f32() * MILLIS_PER_SECOND
    }

    /// Compute decode throughput (`tokens / sec`) (`L178.B.1`).
    ///
    /// Uses [`Self::decode_duration_us`], or [`Self::total_duration_us`] when single-chunk.
    #[must_use]
    pub fn decode_tok_s(&self) -> f32 {
        if self.completion_tokens == 0 {
            return 0.0;
        }
        let dur_s = if self.decode_duration_us > 0 {
            std::time::Duration::from_micros(self.decode_duration_us).as_secs_f32()
        } else {
            std::time::Duration::from_micros(self.total_duration_us).as_secs_f32()
        };
        if dur_s > 0.0 {
            let tokens_f32 = match u16::try_from(self.completion_tokens) {
                Ok(tokens_u16) => f32::from(tokens_u16),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        completion_tokens = self.completion_tokens,
                        "Clamping completion_tokens to u16::MAX for decode_tok_s conversion"
                    );
                    f32::from(u16::MAX)
                }
            };
            tokens_f32 / dur_s
        } else {
            0.0
        }
    }
}

/// Final execution plan produced after pre-agent triage (or immediately when triage is skipped).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalTurnExecutionPlan {
    /// When set, the pre-agent answered the trivial request directly in `(a) DirectReply`, so no
    /// further LLM execution is needed. The caller fills in the triage token usage.
    pub direct_reply_shortcut: Option<DirectReplyShortcut>,
    /// Final [`ModelTierSlot`] that will execute the agent turn (or that produced `direct_reply_shortcut`).
    pub final_tier: Option<ModelTierSlot>,
    /// Final model ID that will execute the agent turn.
    pub final_model_id: String,
    /// Thinking intensity mode to configure on the final model.
    pub applied_thinking_mode: RecommendedThinkingMode,
    /// Complete provenance trace for UI badges, CLI output, and HTTP response headers.
    pub trace: TurnScheduleTrace,
}

/// Stateless, deterministic policy engine for smart model tier scheduling, prefill coalescing,
/// and dynamic free-prefill upgrades.
#[derive(Debug, Default, Clone, Copy)]
pub struct SmartTierScheduler;

impl SmartTierScheduler {
    /// Computes the Phase-1 [`InitialAdmissionPlan`] given the live [`SchedulerRuntimeSnapshot`],
    /// user [`TurnRoutingDirective`], and estimated `prompt_tokens`.
    ///
    /// # Errors
    /// Returns an error string if no model is configured in any permitted tier slot.
    pub fn plan_initial_admission(
        snapshot: &SchedulerRuntimeSnapshot,
        directive: TurnRoutingDirective,
        prompt_tokens: usize,
    ) -> Result<InitialAdmissionPlan, String> {
        match &directive {
            TurnRoutingDirective::PinModel {
                model_id,
                thinking_override,
            } => {
                let tier = ModelTierSlot::ALL.into_iter().find(|&slot| {
                    snapshot
                        .roster
                        .get(slot)
                        .is_some_and(|id| id.eq_ignore_ascii_case(model_id))
                });
                let coalesced = snapshot.in_flight_agent_count > 0
                    && snapshot
                        .active_local_model_id
                        .as_deref()
                        .is_some_and(|active| active.eq_ignore_ascii_case(model_id))
                    && snapshot.remaining_prefill_tokens() >= prompt_tokens;
                let initial_model_id = model_id.clone();
                let pinned_thinking_mode = *thinking_override;
                Ok(InitialAdmissionPlan {
                    directive,
                    initial_tier: tier,
                    initial_model_id,
                    needs_pre_agent_triage: false,
                    available_higher_tiers: Vec::new(),
                    coalesced_into_active_prefill: coalesced,
                    pinned_thinking_mode,
                })
            }
            TurnRoutingDirective::PinTier {
                tier,
                thinking_override,
            } => {
                let tier = *tier;
                let pinned_thinking_mode = *thinking_override;
                if tier.is_cloud() && snapshot.is_offline {
                    return Err(format!(
                        "cannot run pinned cloud tier '{tier}' while device is offline"
                    ));
                }
                let model_id = snapshot.roster.get(tier).ok_or_else(|| {
                    format!("no active model is configured for pinned tier '{tier}'")
                })?;
                let coalesced = snapshot.in_flight_agent_count > 0
                    && snapshot
                        .active_local_model_id
                        .as_deref()
                        .is_some_and(|active| active.eq_ignore_ascii_case(model_id))
                    && snapshot.remaining_prefill_tokens() >= prompt_tokens;
                Ok(InitialAdmissionPlan {
                    directive,
                    initial_tier: Some(tier),
                    initial_model_id: model_id.to_owned(),
                    needs_pre_agent_triage: false,
                    available_higher_tiers: Vec::new(),
                    coalesced_into_active_prefill: coalesced,
                    pinned_thinking_mode,
                })
            }
            TurnRoutingDirective::SmartSchedule { cloud_policy } => {
                let cloud_policy = *cloud_policy;
                Self::plan_smart_schedule_admission(
                    snapshot,
                    directive,
                    cloud_policy,
                    prompt_tokens,
                )
            }
        }
    }

    fn plan_smart_schedule_admission(
        snapshot: &SchedulerRuntimeSnapshot,
        directive: TurnRoutingDirective,
        cloud_policy: TurnCloudPolicy,
        prompt_tokens: usize,
    ) -> Result<InitialAdmissionPlan, String> {
        // If smart scheduler is disabled globally, pick the default workhorse tier
        if !snapshot.smart_scheduler_enabled {
            let order = [
                ModelTierSlot::Medium,
                ModelTierSlot::Small,
                ModelTierSlot::Large,
                ModelTierSlot::XLarge,
                ModelTierSlot::Tiny,
                ModelTierSlot::SmallCloud,
                ModelTierSlot::LargeCloud,
            ];
            for slot in order {
                if slot.is_cloud() && (snapshot.is_offline || !cloud_policy.allows_cloud()) {
                    continue;
                }
                if let Some(model_id) = snapshot.roster.get(slot)
                    && !snapshot.is_model_quota_exhausted(model_id)
                    && snapshot.model_satisfies_multimodal_requirements(model_id, slot)
                {
                    return Ok(InitialAdmissionPlan {
                        directive,
                        initial_tier: Some(slot),
                        initial_model_id: model_id.to_owned(),
                        needs_pre_agent_triage: false,
                        available_higher_tiers: Vec::new(),
                        coalesced_into_active_prefill: false,
                        pinned_thinking_mode: None,
                    });
                }
            }
            return Err(
                "no active model configured in any permitted tier slot satisfying requirements"
                    .to_owned(),
            );
        }

        // Warm Model Affinity:
        // - in flight (`in_flight_agent_count > 0`, `coalesce_in_flight_prefill`): batch onto the
        //   running model's prefill instead of swapping it out from under the other turn;
        // - idle (`reuse_resident_model`): start on the model that is already loaded ONLY when it is
        //   fully GPU-resident and not a heavy `Large`/`XLarge` (14B–35B+) model with a smaller fast tier available.
        let mut selected_initial: Option<(ModelTierSlot, String, bool)> = None;
        if let (Some(active_tier), Some(active_id)) = (
            snapshot.active_local_tier(),
            snapshot.active_local_model_id.as_ref(),
        ) {
            let affinity_enabled = if snapshot.in_flight_agent_count > 0 {
                snapshot.coalesce_in_flight_prefill
            } else {
                snapshot.reuse_resident_model
                    && !snapshot.is_heavy_or_partially_loaded_local_model(active_tier, active_id)
            };
            let allowed_by_policy = match cloud_policy {
                TurnCloudPolicy::Auto | TurnCloudPolicy::DisableCloud => true,
                TurnCloudPolicy::ForceCloudWithPreAgent => active_tier == ModelTierSlot::Tiny,
                TurnCloudPolicy::ForceCloudDirect => false,
            };
            if affinity_enabled
                && allowed_by_policy
                && snapshot.model_satisfies_multimodal_requirements(active_id, active_tier)
            {
                let coalesced = snapshot.in_flight_agent_count > 0
                    && snapshot.remaining_prefill_tokens() >= prompt_tokens;
                selected_initial = Some((active_tier, active_id.clone(), coalesced));
            }
        }

        // Smallest-first fallback:
        // Nothing usable is loaded (or affinity is disabled), so start on the smallest configured
        // model that satisfies the turn's multimodal requirements and is not quota-exhausted.
        if selected_initial.is_none() {
            for candidate_slot in
                ModelTierSlot::initial_fallback_sequence(cloud_policy, snapshot.is_offline)
            {
                if let Some(model_id) = snapshot.roster.get(candidate_slot) {
                    if snapshot.is_model_quota_exhausted(model_id)
                        || !snapshot
                            .model_satisfies_multimodal_requirements(model_id, candidate_slot)
                    {
                        continue;
                    }
                    let is_already_active = snapshot
                        .active_local_model_id
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(model_id));
                    let coalesced = is_already_active
                        && snapshot.in_flight_agent_count > 0
                        && snapshot.remaining_prefill_tokens() >= prompt_tokens;
                    selected_initial = Some((candidate_slot, model_id.to_owned(), coalesced));
                    break;
                }
            }
        }

        let (initial_tier, initial_model_id, coalesced_into_active_prefill) = selected_initial
            .ok_or_else(|| {
                format!(
                    "no active model available for cloud_policy={} (offline={}, requires_vision={}, requires_audio={})",
                    cloud_policy.as_str(),
                    snapshot.is_offline,
                    snapshot.requires_vision,
                    snapshot.requires_audio,
                )
            })?;

        // Collect all higher tiers (`> initial_tier`) that are both permitted, healthy, and satisfy multimodal requirements.
        let available_higher_tiers: Vec<(ModelTierSlot, String)> = initial_tier
            .permitted_higher_tiers(cloud_policy, snapshot.is_offline)
            .into_iter()
            .filter_map(|slot| {
                snapshot.roster.get(slot).and_then(|id| {
                    if !snapshot.is_model_quota_exhausted(id)
                        && snapshot.model_satisfies_multimodal_requirements(id, slot)
                    {
                        Some((slot, id.to_owned()))
                    } else {
                        None
                    }
                })
            })
            .collect();

        // Triage runs iff at least one larger or cloud model is available above `initial_tier`.
        let needs_pre_agent_triage = !available_higher_tiers.is_empty();

        Ok(InitialAdmissionPlan {
            directive,
            initial_tier: Some(initial_tier),
            initial_model_id,
            needs_pre_agent_triage,
            available_higher_tiers,
            coalesced_into_active_prefill,
            pinned_thinking_mode: None,
        })
    }

    /// Whether a turn whose pre-agent triage is skipped because the triage model is not resident
    /// runs on the already-`Active` larger local model instead of the untriaged initial tier.
    ///
    /// Mounting the triage model would evict the active model, and falling back to the initial
    /// tier would both swap weights and lose the escalation triage exists for. Serving on the
    /// active model costs no swap and keeps its warm KV prefix, provided it is one of the
    /// `available_higher_tiers` the triage could have routed to. Heavy `Large` / `XLarge` models
    /// are excluded: their decode is slow enough that mounting the small triage model wins.
    #[must_use]
    pub fn serves_untriaged_turn_on_active_model(
        snapshot: &SchedulerRuntimeSnapshot,
        admission: &InitialAdmissionPlan,
        prompt_tokens: usize,
    ) -> bool {
        let (Some(initial_tier), Some(active_tier), Some(active_id)) = (
            admission.initial_tier,
            snapshot.active_local_tier(),
            snapshot.active_local_model_id.as_deref(),
        ) else {
            return false;
        };
        admission.needs_pre_agent_triage
            && snapshot.dynamic_free_prefill_upgrade
            && initial_tier.is_local()
            && active_tier.is_local()
            && active_tier.rank() > initial_tier.rank()
            && !matches!(active_tier, ModelTierSlot::Large | ModelTierSlot::XLarge)
            && snapshot
                .conversation_last_local_model_id
                .as_deref()
                .is_some_and(|last| last.eq_ignore_ascii_case(active_id))
            && admission
                .available_higher_tiers
                .iter()
                .any(|(slot, id)| *slot == active_tier && id.eq_ignore_ascii_case(active_id))
            && snapshot.remaining_prefill_tokens() >= prompt_tokens
    }

    /// Purely structural complexity-floor calibration for pre-agent `RouteToTier` decisions (`L194.A`).
    ///
    /// Small pre-agent routers (`0.5B–2B`) often emit `target_tier: "small"` even when they
    /// themselves classify a task as `Moderate`, `High`, or `Frontier` with `Normal`/`Deep`/`Max`
    /// thinking. This helper promotes undersized `Small` local route requests based solely on
    /// `(complexity, thinking_mode)` and the local slots actually present in `available_higher_tiers`:
    /// - Never alters non-`Small` requests (`Medium`, `Large`, `XLarge`, or cloud tiers).
    /// - Never promotes a local request to a cloud tier (`SmallCloud` / `LargeCloud`).
    /// - Preserves `Small` for `Trivial`/`Low` complexity or `Off`/`Light` thinking.
    /// - Promotes `Small` + `Frontier` + `Deep`/`Max` to the highest available `>= Large` local
    ///   tier (`XLarge` -> `Large` -> `Medium` -> `Small`).
    /// - Promotes `Small` + `High` + `Deep`/`Max` to `Large` (or `XLarge` if `Large` is absent,
    ///   falling back to `Medium` -> `Small`).
    /// - Promotes `Small` + `High` (non-deep) or `Moderate` + `Normal`/`Deep`/`Max` to `Medium`
    ///   when `Medium` is available in `available_higher_tiers`.
    #[must_use]
    pub fn calibrate_route_target_for_complexity(
        requested_slot: ModelTierSlot,
        complexity: TaskComplexity,
        thinking_mode: RecommendedThinkingMode,
        available_higher_tiers: &[(ModelTierSlot, String)],
    ) -> ModelTierSlot {
        if requested_slot != ModelTierSlot::Small {
            return requested_slot;
        }

        let has_local_slot = |target: ModelTierSlot| {
            target.is_local()
                && available_higher_tiers
                    .iter()
                    .any(|(slot, _)| *slot == target)
        };
        let is_deep_thinking = matches!(
            thinking_mode,
            RecommendedThinkingMode::Deep | RecommendedThinkingMode::Max
        );

        match complexity {
            TaskComplexity::Frontier if is_deep_thinking => {
                for candidate in [
                    ModelTierSlot::XLarge,
                    ModelTierSlot::Large,
                    ModelTierSlot::Medium,
                    ModelTierSlot::Small,
                ] {
                    if has_local_slot(candidate) {
                        return candidate;
                    }
                }
                requested_slot
            }
            TaskComplexity::High if is_deep_thinking => {
                for candidate in [
                    ModelTierSlot::Large,
                    ModelTierSlot::XLarge,
                    ModelTierSlot::Medium,
                    ModelTierSlot::Small,
                ] {
                    if has_local_slot(candidate) {
                        return candidate;
                    }
                }
                requested_slot
            }
            TaskComplexity::Frontier => {
                for candidate in [
                    ModelTierSlot::Large,
                    ModelTierSlot::XLarge,
                    ModelTierSlot::Medium,
                    ModelTierSlot::Small,
                ] {
                    if has_local_slot(candidate) {
                        return candidate;
                    }
                }
                requested_slot
            }
            TaskComplexity::High => {
                if has_local_slot(ModelTierSlot::Medium) {
                    ModelTierSlot::Medium
                } else {
                    requested_slot
                }
            }
            TaskComplexity::Moderate
                if matches!(
                    thinking_mode,
                    RecommendedThinkingMode::Normal
                        | RecommendedThinkingMode::Deep
                        | RecommendedThinkingMode::Max
                ) =>
            {
                if has_local_slot(ModelTierSlot::Medium) {
                    ModelTierSlot::Medium
                } else {
                    requested_slot
                }
            }
            TaskComplexity::Trivial | TaskComplexity::Low | TaskComplexity::Moderate => {
                requested_slot
            }
        }
    }

    /// Resolves the [`FinalTurnExecutionPlan`] after the pre-agent returns `triage_decision`
    /// (or when `triage_decision` is `None` because triage was skipped), applying structural
    /// complexity-tier calibration and dynamic free-prefill upgrades when an even larger local
    /// model is already `Active` with free prefill capacity.
    #[must_use]
    pub fn finalize_execution_plan(
        snapshot: &SchedulerRuntimeSnapshot,
        admission: &InitialAdmissionPlan,
        triage_decision: Option<TriageDecision>,
        triage_attempts: u8,
        prompt_tokens: usize,
    ) -> FinalTurnExecutionPlan {
        let is_pinned_override = matches!(
            admission.directive,
            TurnRoutingDirective::PinModel { .. } | TurnRoutingDirective::PinTier { .. }
        );
        let cloud_policy = match &admission.directive {
            TurnRoutingDirective::SmartSchedule { cloud_policy } => *cloud_policy,
            TurnRoutingDirective::PinModel { .. } | TurnRoutingDirective::PinTier { .. } => {
                TurnCloudPolicy::Auto
            }
        };

        let mut direct_reply_shortcut: Option<DirectReplyShortcut> = None;
        let mut target_tier = admission.initial_tier;
        let mut target_model_id = admission.initial_model_id.clone();
        let mut applied_thinking = admission
            .pinned_thinking_mode
            .unwrap_or(RecommendedThinkingMode::Normal);
        let mut triage_requested_local_tier: Option<ModelTierSlot> = None;

        if let Some(ref decision) = triage_decision {
            match decision {
                TriageDecision::DirectReply { response, .. } => {
                    direct_reply_shortcut = Some(DirectReplyShortcut {
                        text: response.clone(),
                        ..DirectReplyShortcut::default()
                    });
                    applied_thinking = RecommendedThinkingMode::Off;
                }
                TriageDecision::ContinueWithTools { thinking_mode, .. } => {
                    applied_thinking = admission.pinned_thinking_mode.unwrap_or(*thinking_mode);
                }
                TriageDecision::RouteToTier {
                    complexity,
                    target_tier: requested_tier,
                    thinking_mode,
                    ..
                } => {
                    applied_thinking = admission.pinned_thinking_mode.unwrap_or(*thinking_mode);
                    let calibrated_tier = if is_pinned_override {
                        *requested_tier
                    } else {
                        Self::calibrate_route_target_for_complexity(
                            *requested_tier,
                            *complexity,
                            *thinking_mode,
                            &admission.available_higher_tiers,
                        )
                    };
                    if requested_tier.is_local()
                        && admission.available_higher_tiers.iter().any(|(slot, id)| {
                            *slot == *requested_tier && !snapshot.is_model_quota_exhausted(id)
                        })
                    {
                        triage_requested_local_tier = Some(*requested_tier);
                    }
                    if let Some((_, routed_id)) =
                        admission.available_higher_tiers.iter().find(|(slot, id)| {
                            *slot == calibrated_tier && !snapshot.is_model_quota_exhausted(id)
                        })
                    {
                        target_tier = Some(calibrated_tier);
                        target_model_id.clone_from(routed_id);
                    } else if let Some((fallback_slot, fallback_id)) = admission
                        .available_higher_tiers
                        .iter()
                        .filter(|(_, id)| !snapshot.is_model_quota_exhausted(id))
                        .min_by_key(|(slot, _)| {
                            let locality_mismatch =
                                u8::from(slot.is_cloud() != calibrated_tier.is_cloud());
                            (
                                locality_mismatch,
                                slot.rank().abs_diff(calibrated_tier.rank()),
                            )
                        })
                    {
                        target_tier = Some(*fallback_slot);
                        target_model_id.clone_from(fallback_id);
                    }
                }
            }
        }

        // Dynamic Free-Prefill Upgrade:
        // If we are about to run an agent turn on a local tier `T_target`, AND an even larger local tier
        // `T_active > T_target` is ALREADY `Active` on the GPU with free prefill capacity and multimodal support,
        // upgrading to `T_active` avoids a model weight swap AND gives higher model quality for free!
        // A partially loaded `T_active` only qualifies when triage was skipped to keep it mounted.
        let mut dynamically_upgraded_from_tier: Option<ModelTierSlot> = None;
        let mut coalesced = admission.coalesced_into_active_prefill;
        let serves_untriaged_on_active = triage_decision.is_none()
            && Self::serves_untriaged_turn_on_active_model(snapshot, admission, prompt_tokens);

        if direct_reply_shortcut.is_none()
            && snapshot.dynamic_free_prefill_upgrade
            && (!snapshot.active_local_model_is_partially_loaded || serves_untriaged_on_active)
            && cloud_policy != TurnCloudPolicy::ForceCloudWithPreAgent
            && let (Some(cur_tier), Some(active_tier), Some(active_id)) = (
                target_tier,
                snapshot.active_local_tier(),
                snapshot.active_local_model_id.as_ref(),
            )
            && cur_tier.is_local()
            && active_tier.is_local()
            && active_tier.rank() > cur_tier.rank()
            && snapshot.model_satisfies_multimodal_requirements(active_id, active_tier)
            && snapshot.remaining_prefill_tokens() >= prompt_tokens
        {
            let upgrade_origin = triage_requested_local_tier
                .filter(|origin| origin.is_local() && active_tier.rank() > origin.rank())
                .unwrap_or(cur_tier);
            dynamically_upgraded_from_tier = Some(upgrade_origin);
            target_tier = Some(active_tier);
            target_model_id.clone_from(active_id);
            if snapshot.in_flight_agent_count > 0 {
                coalesced = true;
            }
        }

        let pre_agent_id = admission
            .needs_pre_agent_triage
            .then(|| admission.initial_model_id.clone());
        let badge = TurnScheduleTrace::format_summary_badge(
            pre_agent_id.as_deref(),
            triage_decision.as_ref(),
            coalesced,
            dynamically_upgraded_from_tier,
            target_tier,
            &target_model_id,
            applied_thinking,
        );

        let trace = TurnScheduleTrace {
            directive: admission.directive.clone(),
            in_flight_agents_at_admission: snapshot.in_flight_agent_count,
            initial_tier: admission.initial_tier,
            pre_agent_model_id: pre_agent_id,
            triage_decision,
            triage_attempts,
            coalesced_into_active_prefill: coalesced,
            dynamically_upgraded_from_tier,
            final_tier: target_tier,
            final_model_id: target_model_id.clone(),
            applied_thinking_mode: applied_thinking,
            routing_summary_badge: badge,
        };

        FinalTurnExecutionPlan {
            direct_reply_shortcut,
            final_tier: target_tier,
            final_model_id: target_model_id,
            applied_thinking_mode: applied_thinking,
            trace,
        }
    }

    /// Plans an optimal multi-request prefill schedule across $K$ concurrent requests targeting the same model/server:
    /// 1. **Longest Common Prefix (`LCP`) Deduplication**: Extracts the shared token prefix `shared_prefix_tokens`
    ///    (`[0..L_common]`) across all requests so the common prefix (system prompt, tool schemas, shared history)
    ///    is prefilled **at most ONCE (`1x` compute)** and forked via `RadixKvCache` `CoW` (`0 B` duplicate MLA KV pages).
    /// 2. **Packed Super-Sequence Suffix Batching**: Packs the remaining uncached suffixes `tokens[L_i..]`
    ///    from all $K$ requests into contiguous super-sequence chunks of size $\le \text{chunk\_capacity}$ (`2048` tokens),
    ///    where each segment records its independent `(request_id, start_in_super_chunk, len, rope_pos_offset)`
    ///    so linear/MoE projections (`QKV`, `DenseMlp`, `gather_qmm`) execute in **1 batched GEMM dispatch per layer**
    ///    while attention (`MLA`/`GQA`/`KDA`) maintains strict block-diagonal session isolation!
    #[must_use]
    pub fn plan_optimal_multi_request_prefill(
        requests: &[PrefillBatchInput],
        chunk_capacity: usize,
    ) -> CoalescedPrefillBatchPlan {
        let effective_cap = chunk_capacity.max(1);
        if requests.is_empty() {
            return CoalescedPrefillBatchPlan {
                shared_prefix_tokens: Vec::new(),
                total_raw_tokens: 0,
                total_coalesced_tokens_evaluated: 0,
                saved_prefix_tokens: 0,
                super_chunks: Vec::new(),
            };
        }

        let total_raw_tokens: usize = requests.iter().map(|r| r.tokens.len()).sum();

        // Compute the Longest Common Prefix (LCP) across all requests that do not already have a longer cached prefix.
        let shared_prefix_len = if let Some((first_req, rest)) = requests.split_first()
            && !rest.is_empty()
        {
            let first = &first_req.tokens;
            let mut lcp = first.len();
            for req in rest {
                let common = first
                    .iter()
                    .zip(req.tokens.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                lcp = lcp.min(common);
            }
            lcp
        } else {
            0
        };

        let shared_prefix_tokens = if shared_prefix_len > 0
            && let Some(first_req) = requests.first()
            && let Some(prefix) = first_req.tokens.get(..shared_prefix_len)
        {
            prefix.to_vec()
        } else {
            Vec::new()
        };

        // Determine how many shared prefix tokens actually need to be evaluated (if all requests already cached >= shared_prefix_len, 0).
        let min_already_cached = match requests
            .iter()
            .map(|r| r.already_cached_prefix_len)
            .min()
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let shared_eval_tokens = shared_prefix_len.saturating_sub(min_already_cached);

        // Pack the per-request diverging suffixes into contiguous super-sequence chunks of `<= effective_cap` tokens.
        let mut super_chunks: Vec<PackedPrefillSuperChunk> = Vec::new();
        let mut current_tokens: Vec<u32> = Vec::new();
        let mut current_segments: Vec<PackedPrefillSegment> = Vec::new();
        let mut total_suffix_tokens = 0usize;

        for req in requests {
            let start_offset = req
                .already_cached_prefix_len
                .max(shared_prefix_len)
                .min(req.tokens.len());
            let mut suffix = req.tokens.get(start_offset..).unwrap_or(&[]);
            let mut rope_pos = start_offset;
            total_suffix_tokens = total_suffix_tokens.saturating_add(suffix.len());

            while !suffix.is_empty() {
                let space_left = effective_cap.saturating_sub(current_tokens.len());
                if space_left == 0 {
                    super_chunks.push(PackedPrefillSuperChunk {
                        packed_tokens: std::mem::take(&mut current_tokens),
                        segments: std::mem::take(&mut current_segments),
                    });
                    continue;
                }
                let take_n = suffix.len().min(space_left);
                let seg_start = current_tokens.len();
                if let Some(chunk) = suffix.get(..take_n) {
                    current_tokens.extend_from_slice(chunk);
                }
                current_segments.push(PackedPrefillSegment {
                    request_id: req.request_id.clone(),
                    offset_in_chunk: seg_start,
                    token_count: take_n,
                    rope_pos_offset: rope_pos,
                });
                suffix = suffix.get(take_n..).unwrap_or(&[]);
                rope_pos = rope_pos.saturating_add(take_n);
            }
        }

        if !current_tokens.is_empty() {
            super_chunks.push(PackedPrefillSuperChunk {
                packed_tokens: current_tokens,
                segments: current_segments,
            });
        }

        let total_coalesced_tokens_evaluated =
            shared_eval_tokens.saturating_add(total_suffix_tokens);
        let saved_prefix_tokens = total_raw_tokens.saturating_sub(total_coalesced_tokens_evaluated);

        CoalescedPrefillBatchPlan {
            shared_prefix_tokens,
            total_raw_tokens,
            total_coalesced_tokens_evaluated,
            saved_prefix_tokens,
            super_chunks,
        }
    }
}

/// One request's tokenized prompt entering the multi-request prefill batch coalescer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillBatchInput {
    /// Unique request or session identifier.
    pub request_id: String,
    /// Full prompt token sequence.
    pub tokens: Vec<u32>,
    /// Number of leading tokens already matched in `RadixKvCache` for this session.
    pub already_cached_prefix_len: usize,
}

/// One session's contiguous slice within a [`PackedPrefillSuperChunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedPrefillSegment {
    /// Request or session identifier owning this token slice.
    pub request_id: String,
    /// Starting index within `PackedPrefillSuperChunk::packed_tokens`.
    pub offset_in_chunk: usize,
    /// Number of tokens in this segment.
    pub token_count: usize,
    /// Starting RoPE position offset (`L_i`) for causal attention in this segment.
    pub rope_pos_offset: usize,
}

/// A single super-sequence batch chunk (`M_total <= chunk_capacity`) combining diverging suffixes
/// from multiple concurrent agents/requests into one GPU/SIMD `QMM` prefill pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedPrefillSuperChunk {
    /// Concatenated token IDs across all packed request segments in this chunk.
    pub packed_tokens: Vec<u32>,
    /// Per-request segment descriptors providing `rope_pos_offset` and block-diagonal causal mask boundaries.
    pub segments: Vec<PackedPrefillSegment>,
}

/// Complete multi-request prefill execution plan factoring out the shared `LCP` prefix (`1x` compute)
/// and packing diverging suffixes into super-sequence chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedPrefillBatchPlan {
    /// Longest Common Prefix (`[0..L_common]`) shared across all requests in the batch.
    pub shared_prefix_tokens: Vec<u32>,
    /// Sum of `tokens.len()` across all input requests if prefilled naively without coalescing.
    pub total_raw_tokens: usize,
    /// Actual number of tokens evaluated after `LCP` deduplication and prefix cache reuse.
    pub total_coalesced_tokens_evaluated: usize,
    /// Number of redundant prefix token evaluations eliminated (`total_raw_tokens - total_coalesced_tokens_evaluated`).
    pub saved_prefix_tokens: usize,
    /// Packed super-sequence suffix chunks (`<= chunk_capacity` tokens each).
    pub super_chunks: Vec<PackedPrefillSuperChunk>,
}

pub mod orchestrator;
pub use orchestrator::*;

#[cfg(test)]
mod tests;
