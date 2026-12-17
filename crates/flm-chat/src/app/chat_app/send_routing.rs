//! Per-turn send model routing, tier slot resolution, and live orchestrator runtime state wiring.

#[cfg(feature = "local-inference")]
use std::sync::Arc;

use flm_agent::InferenceBackend;

#[cfg(feature = "local-inference")]
use super::ChatAppInner;
use super::{ChatApp, tier_sync};
use crate::{
    error::ChatError,
    types::{PresetId, UserInput},
};

#[cfg(feature = "local-inference")]
const ESTIMATED_IN_FLIGHT_PREFILL_TOKENS_PER_AGENT: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SendModelRoutingKind {
    AutoOrUnpinned,
    ExplicitPinned,
}

#[derive(Debug, Clone, Copy)]
enum NonAutoSelector<'a> {
    ModelOverride(&'a str),
    PresetModel(&'a str),
    Unpinned,
}

#[derive(Debug)]
pub(super) struct ResolvedSendModel {
    pub(super) model_id: String,
    pub(super) routing_kind: SendModelRoutingKind,
    #[cfg(feature = "local-inference")]
    pub(super) direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut>,
}

impl ChatApp {
    #[cfg(feature = "local-inference")]
    const fn apply_plan_thinking_mode_if_unset(
        input: &mut UserInput,
        mode: flm_config::tiers::RecommendedThinkingMode,
    ) {
        if input.enable_thinking.is_none() {
            input.enable_thinking = match mode {
                flm_config::tiers::RecommendedThinkingMode::Off => Some(false),
                flm_config::tiers::RecommendedThinkingMode::Deep
                | flm_config::tiers::RecommendedThinkingMode::Max => Some(true),
                flm_config::tiers::RecommendedThinkingMode::Light
                | flm_config::tiers::RecommendedThinkingMode::Normal => None,
            };
        }
    }

    async fn resolve_non_auto_send_model(
        &self,
        preset_id: &PresetId,
        selector: NonAutoSelector<'_>,
        #[cfg(feature = "local-inference")] input: &mut UserInput,
        #[cfg(not(feature = "local-inference"))] _input: &mut UserInput,
        #[cfg(feature = "local-inference")] est_tokens: usize,
        #[cfg(not(feature = "local-inference"))] _est_tokens: usize,
    ) -> Result<ResolvedSendModel, ChatError> {
        let (raw, from_override) = match selector {
            NonAutoSelector::ModelOverride(m) => (m, true),
            NonAutoSelector::PresetModel(m) => (m, false),
            NonAutoSelector::Unpinned => {
                return Ok(ResolvedSendModel {
                    model_id: self.resolve_target_model(preset_id).await,
                    routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                    #[cfg(feature = "local-inference")]
                    direct_reply_shortcut: None,
                });
            }
        };
        if raw.starts_with(crate::backend::MODEL_SELECTOR_TIER_PREFIX) {
            let slot_str = raw
                .trim_start_matches(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
                .trim();
            return match slot_str.parse::<flm_config::ModelTierSlot>() {
                Ok(slot) => {
                    #[cfg(feature = "local-inference")]
                    {
                        let plan = self
                            .schedule_turn_with_pre_agent_for_input(
                                input,
                                flm_config::tiers::TurnRoutingDirective::PinTier {
                                    tier: slot,
                                    thinking_override: None,
                                },
                                est_tokens,
                            )
                            .await?;
                        Self::apply_plan_thinking_mode_if_unset(input, plan.applied_thinking_mode);
                        Ok(ResolvedSendModel {
                            model_id: plan.final_model_id,
                            routing_kind: SendModelRoutingKind::ExplicitPinned,
                            direct_reply_shortcut: plan.direct_reply_shortcut,
                        })
                    }
                    #[cfg(not(feature = "local-inference"))]
                    {
                        let resolved = self
                            .inner
                            .effective_tier_config()
                            .model_tiers
                            .active
                            .get(slot)
                            .map_or_else(|| raw.to_owned(), str::to_owned);
                        Ok(ResolvedSendModel {
                            model_id: resolved,
                            routing_kind: SendModelRoutingKind::ExplicitPinned,
                        })
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, slot = slot_str, "unrecognized tier slot override; treating as literal model id");
                    Ok(ResolvedSendModel {
                        model_id: raw.to_owned(),
                        routing_kind: SendModelRoutingKind::ExplicitPinned,
                        #[cfg(feature = "local-inference")]
                        direct_reply_shortcut: None,
                    })
                }
            };
        }
        if tier_sync::is_unpinned_or_auto_model_selector(raw) {
            return Ok(ResolvedSendModel {
                model_id: self.resolve_unpinned_target_model(None).await,
                routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                #[cfg(feature = "local-inference")]
                direct_reply_shortcut: None,
            });
        }
        if from_override
            || !self.is_anonymous_mock_test_harness()
            || self.model_status(raw).await.is_ready()
        {
            return Ok(ResolvedSendModel {
                model_id: raw.to_owned(),
                routing_kind: SendModelRoutingKind::ExplicitPinned,
                #[cfg(feature = "local-inference")]
                direct_reply_shortcut: None,
            });
        }
        Ok(ResolvedSendModel {
            model_id: self
                .resolve_unpinned_target_model(Some(raw.to_owned()))
                .await,
            routing_kind: SendModelRoutingKind::AutoOrUnpinned,
            #[cfg(feature = "local-inference")]
            direct_reply_shortcut: None,
        })
    }

    pub(super) async fn resolve_send_model_and_shortcut(
        &self,
        preset_id: &PresetId,
        input: &mut UserInput,
        history_tokens: usize,
        conversation_last_model: Option<&str>,
    ) -> Result<ResolvedSendModel, ChatError> {
        const CHARS_PER_ESTIMATED_TOKEN: usize = 4;
        const MIN_ESTIMATED_PROMPT_TOKENS: usize = 16;
        const MAX_ESTIMATED_CONTEXT_TOKENS: u32 = 16_777_216;
        const MIN_AUTO_PICK_MODELS: usize = 2;
        #[cfg(feature = "local-inference")]
        const FALLBACK_REASON_PREFIX: &str = "fallback";
        let est_tokens = input
            .text
            .len()
            .div_ceil(CHARS_PER_ESTIMATED_TOKEN)
            .max(MIN_ESTIMATED_PROMPT_TOKENS);
        let est_total_tokens = history_tokens.saturating_add(est_tokens);
        let est_total_u32 = match u32::try_from(est_total_tokens) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "clamping estimated context tokens to domain cap");
                MAX_ESTIMATED_CONTEXT_TOKENS
            }
        };
        #[cfg(feature = "local-inference")]
        let mut direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut> = None;
        let (default_cloud_policy, has_configured_tiers) = self
            .inner
            .config_service
            .snapshot()
            .map_or((flm_config::TurnCloudPolicy::Auto, false), |s| {
                let active = &s.config.model_tiers.active;
                let any_tier = flm_config::ModelTierSlot::ALL
                    .into_iter()
                    .any(|slot| active.get(slot).is_some());
                (s.config.model_tiers.default_cloud_policy, any_tier)
            });
        let override_selector = input
            .model_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let preset_selector = if override_selector.is_none() {
            self.inner
                .presets
                .read()
                .await
                .get(preset_id)
                .and_then(|p| p.model.clone())
                .map(|m| m.trim().to_owned())
                .filter(|m| !m.is_empty())
        } else {
            None
        };
        let has_override = override_selector.is_some();
        let effective_selector = override_selector.or(preset_selector);
        let auto_policy = effective_selector.as_deref().and_then(|raw| {
            if raw.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO)
                || raw.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_TIER_AUTO)
            {
                Some(default_cloud_policy)
            } else {
                match flm_config::tiers::ModelSelector::parse(raw) {
                    Ok(flm_config::tiers::ModelSelector::Auto(policy)) => Some(policy),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::trace!(selector = %raw, error = %err, "non-auto model selector");
                        None
                    }
                }
            }
        });
        let Some(cloud_policy) = auto_policy else {
            let selector = match effective_selector.as_deref() {
                Some(raw) if has_override => NonAutoSelector::ModelOverride(raw),
                Some(raw) => NonAutoSelector::PresetModel(raw),
                None => NonAutoSelector::Unpinned,
            };
            return self
                .resolve_non_auto_send_model(preset_id, selector, input, est_tokens)
                .await;
        };
        let try_auto_pick = |prompt_text: &str| {
            let router = &self.inner.backend_router;
            if router.registered_models_sorted_by_capacity().len() >= MIN_AUTO_PICK_MODELS {
                router.auto_pick_model_for_turn(prompt_text, est_total_u32)
            } else {
                None
            }
        };
        let is_preset_auto_without_override = !has_override
            && effective_selector
                .as_deref()
                .is_some_and(|sel| sel.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO));
        if !has_configured_tiers && is_preset_auto_without_override {
            let router = &self.inner.backend_router;
            if router.caps().execution_path == flm_agent::ExecutionPath::Remote {
                let mounted_remote = router.model_id().trim();
                if !mounted_remote.is_empty()
                    && mounted_remote != crate::names::MODEL_ID_UNCONFIGURED
                {
                    return Ok(ResolvedSendModel {
                        model_id: mounted_remote.to_owned(),
                        routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                        #[cfg(feature = "local-inference")]
                        direct_reply_shortcut: None,
                    });
                }
            }
            if let Some(auto_picked) = try_auto_pick(&input.text) {
                return Ok(ResolvedSendModel {
                    model_id: auto_picked,
                    routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                    #[cfg(feature = "local-inference")]
                    direct_reply_shortcut: None,
                });
            }
        }
        #[cfg(feature = "local-inference")]
        let requested_model = match self
            .schedule_conversation_turn_with_pre_agent(
                input,
                conversation_last_model,
                flm_config::tiers::TurnRoutingDirective::SmartSchedule { cloud_policy },
                est_tokens,
            )
            .await
        {
            Ok(plan) => {
                direct_reply_shortcut = plan.direct_reply_shortcut;
                let is_format_fallback = matches!(
                    plan.trace.triage_decision,
                    Some(flm_config::TriageDecision::ContinueWithTools { ref reason, .. })
                        if reason.starts_with(FALLBACK_REASON_PREFIX)
                );
                if !is_format_fallback {
                    Self::apply_plan_thinking_mode_if_unset(input, plan.applied_thinking_mode);
                }
                if is_format_fallback && let Some(auto_picked) = try_auto_pick(&input.text) {
                    auto_picked
                } else {
                    plan.final_model_id
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "pre-agent turn schedule failed; falling back to auto_pick or unpinned target model");
                if let Some(auto_picked) = try_auto_pick(&input.text) {
                    auto_picked
                } else {
                    self.resolve_unpinned_target_model(None).await
                }
            }
        };
        #[cfg(not(feature = "local-inference"))]
        let requested_model = {
            tracing::trace!(
                ?cloud_policy,
                conversation_last_model,
                "local-inference disabled; routing auto turn via remote/auto-pick fallback"
            );
            if let Some(auto_picked) = try_auto_pick(&input.text) {
                auto_picked
            } else {
                self.resolve_unpinned_target_model(None).await
            }
        };
        Ok(ResolvedSendModel {
            model_id: requested_model,
            routing_kind: SendModelRoutingKind::AutoOrUnpinned,
            #[cfg(feature = "local-inference")]
            direct_reply_shortcut,
        })
    }
}

#[cfg(feature = "local-inference")]
impl ChatAppInner {
    pub(super) fn install_live_orchestrator_state_provider(&self) {
        let backend_router = Arc::clone(&self.backend_router);
        let config_service = Arc::clone(&self.config_service);
        let caller_default_mode = self
            .caller_model_tiers
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .orchestrator_subagent_mode;
        let caller_override_mode = *self
            .caller_orchestrator_mode_override
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let startup_cfg = self.config.agent_config.clone();
        let active_turns = Arc::clone(&self.active_turns);
        let step_scheduler = Arc::clone(&self.step_scheduler);
        let session_registry = Arc::clone(&self.session_registry);
        let weak_exec_ctx = Arc::downgrade(&self.execution_context);

        let provider: flm_agent::subagent::LiveOrchestratorStateFn = Arc::new(move || {
            let cfg_snap = match config_service.snapshot() {
                Ok(snap) => snap.config,
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        "config_service snapshot unavailable in live orchestrator state provider; using startup config"
                    );
                    startup_cfg.clone()
                }
            };
            let active_b = backend_router.active_backend();
            let raw_mid = active_b.model_id().trim();
            let active_mid_opt =
                if !raw_mid.is_empty() && raw_mid != crate::names::MODEL_ID_UNCONFIGURED {
                    Some(raw_mid.to_owned())
                } else {
                    backend_router.mounted_local_model_id()
                };
            let (measured_pp_tok_s, measured_tg_tok_s) = match active_b.measured_throughput() {
                Some((pp, tg)) => (
                    (pp.is_finite() && pp > 0.0).then_some(pp),
                    (tg.is_finite() && tg > 0.0).then_some(tg),
                ),
                None => (None, None),
            };
            let default_mode = if let Some(explicit_mode) = caller_override_mode {
                explicit_mode
            } else if cfg_snap.model_tiers.orchestrator_subagent_mode
                == flm_config::OrchestratorSubagentMode::Auto
            {
                caller_default_mode
            } else {
                cfg_snap.model_tiers.orchestrator_subagent_mode
            };
            let peer_turns = match active_turns.try_lock() {
                Ok(guard) => guard.len().saturating_sub(1),
                Err(err) => {
                    tracing::trace!(error = %err, "active_turns mutex busy during orchestrator snapshot");
                    1
                }
            };
            let running_subs = weak_exec_ctx
                .upgrade()
                .map_or(0, |ctx| ctx.subagent_supervisor.running_subagent_count());
            let waiting_steps = step_scheduler.waiting_count();
            let in_flight = peer_turns.saturating_add(running_subs).max(waiting_steps);
            let parent_cached = match session_registry.lock() {
                Ok(mut reg) => {
                    flm_runtime::tier_scheduler::max_cached_prefix_tokens_in_registry(&mut reg)
                }
                Err(poisoned) => {
                    let mut reg = poisoned.into_inner();
                    flm_runtime::tier_scheduler::max_cached_prefix_tokens_in_registry(&mut reg)
                }
            };
            flm_runtime::tier_scheduler::build_live_orchestrator_runtime_state(
                flm_runtime::tier_scheduler::LiveOrchestratorSnapshotParams {
                    roster: &cfg_snap.model_tiers.active,
                    active_model_id: active_mid_opt.as_deref(),
                    coalesce_in_flight_prefill: cfg_snap.model_tiers.coalesce_in_flight_prefill,
                    in_flight_agent_count: in_flight,
                    in_flight_prefill_tokens: in_flight
                        .saturating_mul(ESTIMATED_IN_FLIGHT_PREFILL_TOKENS_PER_AGENT),
                    prefill_chunk_capacity: flm_runtime::DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
                    parent_cached_prefix_tokens: parent_cached,
                    measured_pp_tok_s,
                    measured_tg_tok_s,
                    default_mode,
                },
            )
        });
        self.execution_context
            .subagent_supervisor
            .set_live_orchestrator_state_fn(Some(provider));
    }
}
