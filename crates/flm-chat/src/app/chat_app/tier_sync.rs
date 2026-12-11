#![forbid(unsafe_code)]
//! Cloud/local subagent backend synchronization, live `/advisor` backend resolution,
//! and race-free per-turn tier backend resolution (`Wave R3`).

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{ExecutionPath, InferenceBackend};
use flm_config::{
    CloudProviderPreset, FlmConfig, ModelTierSlot, RemoteBackendConfig, RemoteModelEntryConfig,
    patch::validation::SubagentRole,
};

use super::{ChatApp, ChatAppInner, secret_vault::SecretResolver};
use crate::{
    error::ChatError,
    remote_providers::ApiProviderProtocol,
    remote_transport::{RemoteHttpBackend, ReqwestTransport},
};

/// Estimated in-flight prompt prefill tokens reserved per concurrent agent in the coalesced batch window (`L194.B`).
const ESTIMATED_IN_FLIGHT_PREFILL_TOKENS_PER_AGENT: usize = 256;
const MODEL_SELECTOR_DEFAULT: &str = "default";
const MODEL_PREFIX_CLOUD: &str = "cloud:";

/// Returns `true` when `raw` selects automatic or default routing rather than an explicit pinned model or tier.
#[must_use]
pub(crate) fn is_unpinned_or_auto_model_selector(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO)
        || trimmed.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_TIER_AUTO)
        || trimmed.eq_ignore_ascii_case(MODEL_SELECTOR_DEFAULT)
        || trimmed.eq_ignore_ascii_case(crate::names::MODEL_ID_LOCAL_DEFAULT)
        || trimmed.eq_ignore_ascii_case(crate::names::MODEL_ID_REMOTE_DEFAULT)
    {
        return true;
    }
    matches!(
        flm_config::tiers::ModelSelector::parse(trimmed),
        Ok(flm_config::tiers::ModelSelector::Auto(_))
    )
}

fn resolve_backend_throughput_estimate(
    backend: &dyn InferenceBackend,
    slot: ModelTierSlot,
) -> flm_agent::subagent::SubagentThroughputEstimate {
    match backend.measured_throughput() {
        Some((pp, tg)) if pp.is_finite() && pp > 0.0 && tg.is_finite() && tg > 0.0 => {
            flm_agent::subagent::SubagentThroughputEstimate::new(pp, tg)
        }
        _ => flm_agent::subagent::SubagentThroughputEstimate::for_tier_slot(slot),
    }
}

fn is_loopback_http_endpoint(endpoint: &str) -> bool {
    endpoint.starts_with("http://127.0.0.1")
        || endpoint.starts_with("http://localhost")
        || endpoint.starts_with("http://[::1]")
}

fn is_explicit_custom_endpoint(entry: &RemoteModelEntryConfig) -> bool {
    let trimmed = entry.endpoint_url.trim();
    !trimmed.is_empty() && trimmed != entry.preset.default_endpoint()
}

const fn protocol_and_flm_serve_for_preset(
    preset: CloudProviderPreset,
) -> (ApiProviderProtocol, Option<bool>) {
    match preset {
        CloudProviderPreset::Google => (ApiProviderProtocol::GeminiNative, Some(false)),
        CloudProviderPreset::Anthropic => (ApiProviderProtocol::AnthropicMessages, Some(false)),
        CloudProviderPreset::FlmServe => (ApiProviderProtocol::OpenAiCompatible, Some(true)),
        CloudProviderPreset::Custom => (ApiProviderProtocol::Auto, None),
        CloudProviderPreset::OpenAi
        | CloudProviderPreset::Mistral
        | CloudProviderPreset::OpenRouter
        | CloudProviderPreset::Groq
        | CloudProviderPreset::DeepSeek => (ApiProviderProtocol::OpenAiCompatible, Some(false)),
    }
}

impl ChatAppInner {
    /// Returns a clone of the registered [`SecretResolver`], if any.
    #[must_use]
    pub fn secret_resolver(&self) -> Option<SecretResolver> {
        self.secret_resolver
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Resolves a secret reference (`vault:...` / `env:...` / `keychain:...`) via [`Self::secret_resolver`].
    #[must_use]
    pub fn resolve_secret(&self, secret_ref: &str) -> Option<String> {
        let resolver = self.secret_resolver()?;
        resolver(secret_ref)
    }

    /// Resolves the API key for a [`RemoteModelEntryConfig`] using the registered [`SecretResolver`].
    #[must_use]
    pub fn resolve_remote_entry_api_key(&self, entry: &RemoteModelEntryConfig) -> Option<String> {
        let resolver_opt = self.secret_resolver();
        entry.resolve_api_key_with(resolver_opt.as_deref())
    }

    /// Constructs a configured [`RemoteHttpBackend`] (`endpoint_url`, `ApiProviderProtocol`,
    /// `explicit_flm_serve`, `remote_model_id`, and resolved vault/`env:` API key) for `remote_entry`.
    #[must_use]
    pub fn construct_remote_model_backend(
        &self,
        remote_entry: &RemoteModelEntryConfig,
        allow_on_mock_worker: bool,
    ) -> Option<Arc<RemoteHttpBackend>> {
        let remote_model_id = remote_entry.resolved_remote_model_id();
        if remote_model_id.is_empty() {
            return None;
        }
        let endpoint = remote_entry.resolved_endpoint_url();
        if endpoint.trim().is_empty() {
            return None;
        }
        let is_local_test_http = is_loopback_http_endpoint(&endpoint);
        if !allow_on_mock_worker
            && self.backend_router.caps().execution_path == ExecutionPath::Mock
            && !is_local_test_http
            && !is_explicit_custom_endpoint(remote_entry)
        {
            return None;
        }
        let (protocol, explicit_flm_serve) = protocol_and_flm_serve_for_preset(remote_entry.preset);
        let transport = Arc::new(ReqwestTransport::new());
        let mut backend = RemoteHttpBackend::new(endpoint, remote_model_id.to_owned(), transport)
            .with_protocol(protocol);
        if let Some(flm_serve_flag) = explicit_flm_serve {
            backend = backend.with_flm_serve_mode(flm_serve_flag);
        }
        if let Some(key) = self.resolve_remote_entry_api_key(remote_entry) {
            backend = backend.with_api_key(key);
        }
        Some(Arc::new(backend))
    }

    /// Constructs a [`RemoteHttpBackend`] from a `[backends.remote]` configuration entry.
    #[must_use]
    pub fn construct_legacy_remote_backend(
        &self,
        remote_cfg: &RemoteBackendConfig,
    ) -> Option<Arc<RemoteHttpBackend>> {
        let mut effective = remote_cfg.clone();
        if effective.api_key.is_none()
            && let Some(ref sec_ref) = effective.api_key_ref
            && let Some(resolved) = self.resolve_secret(&sec_ref.to_string())
        {
            effective.api_key = Some(resolved);
        }
        let transport = Arc::new(ReqwestTransport::new());
        match RemoteHttpBackend::from_remote_config(&effective, transport) {
            Ok(backend) => Some(Arc::new(backend)),
            Err(err) => {
                tracing::debug!(
                    id = %remote_cfg.id,
                    error = %err,
                    "skipping incomplete legacy backends.remote entry during backend sync"
                );
                None
            }
        }
    }

    /// Overlays programmatic `[model_tiers]` and `[backends.remote]` entries supplied on [`crate::ChatConfig`]
    /// at open time onto `base` without overwriting live `ConfigService` persistence.
    #[must_use]
    pub(crate) fn merge_caller_tier_overrides(&self, base: &FlmConfig) -> FlmConfig {
        let mut merged = base.clone();
        let caller_tiers = self
            .caller_model_tiers
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        for entry in &caller_tiers.remote_models {
            let resolved_id = entry.resolved_id();
            let slug = entry.resolved_remote_model_id();
            if merged.model_tiers.find_remote_model(&resolved_id).is_none()
                && (slug.is_empty() || merged.model_tiers.find_remote_model(slug).is_none())
            {
                merged.model_tiers.remote_models.push(entry.clone());
            }
        }
        let dst = &mut merged.model_tiers.active;
        let src = &caller_tiers.active;
        for (target, fallback) in [
            (&mut dst.tiny, &src.tiny),
            (&mut dst.small, &src.small),
            (&mut dst.medium, &src.medium),
            (&mut dst.large, &src.large),
            (&mut dst.xlarge, &src.xlarge),
            (&mut dst.small_cloud, &src.small_cloud),
            (&mut dst.large_cloud, &src.large_cloud),
        ] {
            if target.is_none() {
                target.clone_from(fallback);
            }
        }
        let explicit_orchestrator_override = *self
            .caller_orchestrator_mode_override
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        if let Some(explicit_mode) = explicit_orchestrator_override {
            merged.model_tiers.orchestrator_subagent_mode = explicit_mode;
        } else if merged.model_tiers.orchestrator_subagent_mode
            == flm_config::OrchestratorSubagentMode::Auto
            && caller_tiers.orchestrator_subagent_mode != flm_config::OrchestratorSubagentMode::Auto
        {
            merged.model_tiers.orchestrator_subagent_mode = caller_tiers.orchestrator_subagent_mode;
        }
        for (model_id, tag) in &caller_tiers.local_tags {
            merged
                .model_tiers
                .local_tags
                .entry(model_id.clone())
                .or_insert_with(|| tag.clone());
        }
        drop(caller_tiers);

        let caller_remotes = self
            .caller_remote_backends
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        for rem in caller_remotes.iter() {
            if !merged
                .backends
                .remote
                .iter()
                .any(|b| b.id.eq_ignore_ascii_case(&rem.id))
            {
                merged.backends.remote.push(rem.clone());
            }
        }
        drop(caller_remotes);
        merged
    }

    /// Returns the live `ConfigService` snapshot merged with any caller-supplied programmatic tier overrides.
    #[must_use]
    pub fn effective_tier_config(&self) -> FlmConfig {
        match self.config_service.snapshot() {
            Ok(s) => self.merge_caller_tier_overrides(&s.config),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot failed during tier resolution; using startup agent_config"
                );
                self.config.agent_config.clone()
            }
        }
    }

    /// Removes any matching programmatic remote model override when `remove_remote_catalogue_model` is invoked.
    pub(crate) fn remove_caller_remote_model(&self, id_or_slug: &str) -> bool {
        let trimmed = id_or_slug.trim();
        if trimmed.is_empty() {
            return false;
        }
        let mut guard = self
            .caller_model_tiers
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let before = guard.remote_models.len();
        guard.remote_models.retain(|entry| {
            !entry.id.eq_ignore_ascii_case(trimmed)
                && !entry.resolved_id().eq_ignore_ascii_case(trimmed)
                && !entry
                    .resolved_remote_model_id()
                    .eq_ignore_ascii_case(trimmed)
        });
        let removed = guard.remote_models.len() < before;
        if removed {
            let active = &mut guard.active;
            for slot in [&mut active.small_cloud, &mut active.large_cloud] {
                if slot
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case(trimmed))
                {
                    *slot = None;
                }
            }
        }
        drop(guard);
        removed
    }

    fn populate_remote_subagent_backends(
        &self,
        cfg: &FlmConfig,
        local_map: &BTreeMap<String, Arc<dyn InferenceBackend>>,
        model_backends: &mut BTreeMap<String, Arc<dyn InferenceBackend>>,
        remote_http_by_id: &mut BTreeMap<String, Arc<RemoteHttpBackend>>,
    ) {
        for entry in &cfg.model_tiers.remote_models {
            if let Some(rem_http) = self.construct_remote_model_backend(entry, false) {
                let id = entry.resolved_id();
                let slug = entry.resolved_remote_model_id().to_owned();
                remote_http_by_id.insert(id.to_ascii_lowercase(), Arc::clone(&rem_http));
                let dyn_rem: Arc<dyn InferenceBackend> = rem_http;
                model_backends.insert(id.clone(), Arc::clone(&dyn_rem));
                model_backends.insert(format!("cloud:{id}"), Arc::clone(&dyn_rem));
                if !local_map.contains_key(&slug.to_ascii_lowercase()) {
                    model_backends
                        .entry(slug)
                        .or_insert_with(|| Arc::clone(&dyn_rem));
                }
            }
        }

        for rem_cfg in &cfg.backends.remote {
            if let Some(rem_http) = self.construct_legacy_remote_backend(rem_cfg) {
                let id = rem_cfg.id.trim().to_owned();
                if !id.is_empty() {
                    remote_http_by_id
                        .entry(id.to_ascii_lowercase())
                        .or_insert_with(|| Arc::clone(&rem_http));
                    let dyn_rem: Arc<dyn InferenceBackend> = rem_http;
                    model_backends
                        .entry(id)
                        .or_insert_with(|| Arc::clone(&dyn_rem));
                    if let Some(def_mod) = rem_cfg.resolved_default_model()
                        && !local_map.contains_key(&def_mod.to_ascii_lowercase())
                    {
                        model_backends.entry(def_mod.to_owned()).or_insert(dyn_rem);
                    }
                }
            }
        }
    }

    fn populate_cloud_tier_slot_backends(
        cfg: &FlmConfig,
        active_parent: (&Arc<dyn InferenceBackend>, &str),
        is_offline: bool,
        quota_exhausted: &std::collections::BTreeSet<String>,
        model_backends: &mut BTreeMap<String, Arc<dyn InferenceBackend>>,
        co_resident_backends: &mut BTreeMap<String, flm_agent::subagent::CoResidentBackendInfo>,
    ) {
        let (active_parent_b, active_parent_mid) = active_parent;
        for cloud_slot in [ModelTierSlot::SmallCloud, ModelTierSlot::LargeCloud] {
            let assigned = cfg.model_tiers.active.get(cloud_slot).or_else(|| {
                cfg.model_tiers
                    .remote_models
                    .iter()
                    .find(|e| e.candidate_tiers.contains(&cloud_slot))
                    .map(|e| e.id.as_str())
                    .filter(|s| !s.trim().is_empty())
            });
            if let Some(target_id) = assigned
                && let Some(b) = model_backends
                    .get(target_id)
                    .or_else(|| model_backends.get(&target_id.to_ascii_lowercase()))
                    .cloned()
            {
                let slot_str = cloud_slot.as_str().to_owned();
                if cloud_slot == ModelTierSlot::SmallCloud
                    && !is_offline
                    && !quota_exhausted
                        .iter()
                        .any(|m| m.eq_ignore_ascii_case(target_id))
                    && !Arc::ptr_eq(&b, active_parent_b)
                    && (active_parent_mid.is_empty()
                        || !target_id.eq_ignore_ascii_case(active_parent_mid))
                {
                    co_resident_backends.insert(
                        slot_str.clone(),
                        flm_agent::subagent::CoResidentBackendInfo {
                            model_id: target_id.to_owned(),
                            tier: Some(ModelTierSlot::SmallCloud),
                            throughput: Some(resolve_backend_throughput_estimate(
                                b.as_ref(),
                                ModelTierSlot::SmallCloud,
                            )),
                            can_co_reside_without_eviction: true,
                            backend: Arc::clone(&b),
                        },
                    );
                }
                model_backends.insert(format!("tier:{slot_str}"), Arc::clone(&b));
                model_backends.insert(slot_str, b);
            }
        }
    }

    /// Synchronizes `SubagentSupervisor` model/tier/role backends and `BackendRouter` remote subagent
    /// backend from `cfg`, clearing any removed remote models or stale credentials (`Wave R3`).
    pub fn sync_model_tier_and_subagent_backends(&self, cfg: &FlmConfig) {
        let effective_cfg = self.merge_caller_tier_overrides(cfg);
        let cfg = &effective_cfg;
        let mut model_backends: BTreeMap<String, Arc<dyn InferenceBackend>> = BTreeMap::new();
        let mut remote_http_by_id: BTreeMap<String, Arc<RemoteHttpBackend>> = BTreeMap::new();

        let local_map = self.backend_router.local_backends_snapshot();
        for (local_key, local_b) in &local_map {
            model_backends.insert(local_key.clone(), Arc::clone(local_b));
        }
        let fallback_local = self.backend_router.local_fallback_backend().filter(|b| {
            b.caps().execution_path != ExecutionPath::Remote
                && !b.model_id().trim().is_empty()
                && b.model_id().trim() != crate::names::MODEL_ID_UNCONFIGURED
        });

        self.populate_remote_subagent_backends(
            cfg,
            &local_map,
            &mut model_backends,
            &mut remote_http_by_id,
        );

        let active_parent_b = self.backend_router.active_backend();
        let active_parent_mid = active_parent_b.model_id().trim().to_owned();
        let is_offline = matches!(
            self.backend_router.connection_state(),
            crate::remote_transport::RemoteConnectionState::Offline { .. }
        );
        let quota_exhausted = self.backend_router.quota_exhausted_models();
        let mut co_resident_backends: BTreeMap<String, flm_agent::subagent::CoResidentBackendInfo> =
            BTreeMap::new();
        let mut fallback_alias_keys: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();

        Self::populate_cloud_tier_slot_backends(
            cfg,
            (&active_parent_b, &active_parent_mid),
            is_offline,
            &quota_exhausted,
            &mut model_backends,
            &mut co_resident_backends,
        );

        let primary_remote_http = [ModelTierSlot::SmallCloud, ModelTierSlot::LargeCloud]
            .into_iter()
            .filter_map(|slot| cfg.model_tiers.active.get(slot))
            .find_map(|id| remote_http_by_id.get(&id.to_ascii_lowercase()).cloned())
            .or_else(|| remote_http_by_id.values().next().cloned());

        self.backend_router
            .set_remote_subagent_backend(primary_remote_http.clone());
        if let Some(rem_http) = primary_remote_http {
            let dyn_rem: Arc<dyn InferenceBackend> = rem_http;
            model_backends.insert("remote".to_owned(), dyn_rem);
        }

        for local_slot in ModelTierSlot::LOCAL_TIERS {
            let slot_str = local_slot.as_str().to_owned();
            let tier_key = format!("tier:{slot_str}");
            let assigned_mid = cfg
                .model_tiers
                .active
                .get(local_slot)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let explicit_slot_pair = assigned_mid.and_then(|mid| {
                if flm_config::is_os_system_model_id(mid) {
                    self.resolve_os_system_backend(mid)
                        .map(|b| (mid.to_owned(), b))
                } else {
                    local_map
                        .get(&mid.to_ascii_lowercase())
                        .cloned()
                        .or_else(|| {
                            fallback_local
                                .as_ref()
                                .filter(|fb| fb.model_id().trim().eq_ignore_ascii_case(mid))
                                .cloned()
                        })
                        .map(|b| (mid.to_owned(), b))
                }
            });
            if let Some((mid, lb)) = explicit_slot_pair {
                if matches!(local_slot, ModelTierSlot::Tiny | ModelTierSlot::Small)
                    && !Arc::ptr_eq(&lb, &active_parent_b)
                    && (active_parent_mid.is_empty()
                        || !mid.eq_ignore_ascii_case(&active_parent_mid))
                {
                    co_resident_backends.insert(
                        slot_str.clone(),
                        flm_agent::subagent::CoResidentBackendInfo {
                            model_id: mid,
                            tier: Some(local_slot),
                            throughput: Some(resolve_backend_throughput_estimate(
                                lb.as_ref(),
                                local_slot,
                            )),
                            can_co_reside_without_eviction: true,
                            backend: Arc::clone(&lb),
                        },
                    );
                }
                model_backends.insert(tier_key, Arc::clone(&lb));
                model_backends.insert(slot_str, lb);
            } else if assigned_mid.is_none()
                && let Some(ref fb) = fallback_local
            {
                fallback_alias_keys.insert(tier_key.clone());
                fallback_alias_keys.insert(slot_str.clone());
                model_backends.insert(tier_key, Arc::clone(fb));
                model_backends.insert(slot_str, Arc::clone(fb));
            } else if let Some(mid) = assigned_mid {
                tracing::debug!(
                    slot = %local_slot,
                    model_id = %mid,
                    "skipping fallback_local alias for tier slot bound to deleted or unmounted model"
                );
            }
        }
        if let Some(distinct_compact) = co_resident_backends
            .get("tiny")
            .or_else(|| co_resident_backends.get("small"))
            .or_else(|| co_resident_backends.get("small_cloud"))
            .cloned()
        {
            model_backends.insert("compact".to_owned(), Arc::clone(&distinct_compact.backend));
            co_resident_backends.insert("compact".to_owned(), distinct_compact);
        } else if let Some(compact_fb) = fallback_local.clone()
            && !model_backends.contains_key("compact")
        {
            fallback_alias_keys.insert("compact".to_owned());
            model_backends.insert("compact".to_owned(), compact_fb);
        }
        if let Some(heavy_b) = model_backends
            .get("large")
            .or_else(|| model_backends.get("xlarge"))
            .cloned()
            .or_else(|| fallback_local.clone())
        {
            model_backends
                .entry("local_heavy".to_owned())
                .or_insert(heavy_b);
        }

        let mut role_backends: BTreeMap<String, (String, Arc<dyn InferenceBackend>)> =
            BTreeMap::new();
        for role in SubagentRole::ALL {
            let role_slug = role.slug();
            let (slot, active_model_opt) =
                cfg.model_tiers.resolve_model_for_subagent_role(role_slug);
            let resolved_pair = if let Some(mid) = active_model_opt {
                model_backends
                    .get(mid)
                    .or_else(|| model_backends.get(&mid.to_ascii_lowercase()))
                    .cloned()
                    .map(|b| (mid.to_owned(), b))
            } else {
                model_backends.get(slot.as_str()).cloned().map(|b| {
                    let bid = b.model_id().trim();
                    let label = if bid.is_empty() {
                        slot.as_str().to_owned()
                    } else {
                        bid.to_owned()
                    };
                    (label, b)
                })
            };
            if let Some(pair) = resolved_pair {
                role_backends.insert(role_slug.to_owned(), pair);
            }
        }

        self.execution_context
            .subagent_supervisor
            .sync_configured_backends(model_backends, role_backends);
        self.execution_context
            .subagent_supervisor
            .sync_co_resident_backends(co_resident_backends, fallback_alias_keys);
        self.install_live_orchestrator_state_provider();

        if let Some(active_adv) = self.execution_context.advisor_tracker.advisor_model()
            && self
                .resolve_strict_advisor_backend_with_config(&active_adv, cfg)
                .is_err()
        {
            self.execution_context.advisor_tracker.clear_backend();
            self.execution_context
                .advisor_tracker
                .set_advisor_model(None);
        }
    }

    fn install_live_orchestrator_state_provider(&self) {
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

    /// Strictly resolves an `/advisor <model_or_tier>` target to `(resolved_model_id, Arc<dyn InferenceBackend>)`,
    /// failing loudly if the target model/tier is neither configured nor mounted (`Wave R3`).
    ///
    /// # Errors
    /// Returns an actionable error string when `selector` is unconfigured.
    pub fn resolve_strict_advisor_backend(
        &self,
        selector: &str,
    ) -> Result<(String, Arc<dyn InferenceBackend>), String> {
        let cfg = self.effective_tier_config();
        self.resolve_strict_advisor_backend_with_config(selector, &cfg)
    }

    fn resolve_strict_advisor_backend_with_config(
        &self,
        selector: &str,
        cfg: &FlmConfig,
    ) -> Result<(String, Arc<dyn InferenceBackend>), String> {
        let trimmed = selector.trim();
        if trimmed.is_empty() {
            return Err("advisor model selector must not be empty".to_owned());
        }

        let clean = trimmed
            .strip_prefix(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
            .unwrap_or(trimmed)
            .trim();
        let unprefixed_cloud = clean.strip_prefix("cloud:").unwrap_or(clean).trim();

        if unprefixed_cloud.eq_ignore_ascii_case("remote") {
            let slot_model = cfg.model_tiers.active.large_cloud.as_deref().or(cfg
                .model_tiers
                .active
                .small_cloud
                .as_deref());
            if let Some(mid) = slot_model {
                return self.resolve_strict_advisor_backend_with_config(mid, cfg);
            }
            if let Some(first_rem) = cfg.model_tiers.remote_models.first()
                && let Some(b) = self.construct_remote_model_backend(first_rem, true)
            {
                let dyn_b: Arc<dyn InferenceBackend> = b;
                return Ok((first_rem.resolved_id(), dyn_b));
            }
            return Err(
                "advisor selector `remote` has no configured remote model; register a cloud model first"
                    .to_owned(),
            );
        }

        match clean.parse::<ModelTierSlot>() {
            Ok(slot) => {
                let active_id = cfg
                    .model_tiers
                    .active
                    .get(slot)
                    .map(str::to_owned)
                    .or_else(|| {
                        if slot.is_cloud() {
                            cfg.model_tiers
                                .remote_models
                                .iter()
                                .find(|e| e.candidate_tiers.contains(&slot))
                                .map(RemoteModelEntryConfig::resolved_id)
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| {
                        format!(
                            "advisor tier `{slot}` has no active model assigned; configure `[model_tiers.active.{slot}]` first"
                        )
                    })?;
                return self.resolve_strict_advisor_backend_with_config(&active_id, cfg);
            }
            Err(_not_a_tier_slot) => {}
        }

        if let Some(remote_entry) = cfg.model_tiers.find_remote_model(unprefixed_cloud) {
            let rem_http = self
                .construct_remote_model_backend(remote_entry, true)
                .ok_or_else(|| {
                    format!(
                        "advisor remote model `{}` has an empty endpoint or model slug",
                        remote_entry.resolved_id()
                    )
                })?;
            let dyn_b: Arc<dyn InferenceBackend> = rem_http;
            return Ok((remote_entry.resolved_id(), dyn_b));
        }

        if let Some(dyn_b) = self.resolve_legacy_remote_backend_by_name(cfg, unprefixed_cloud) {
            return Ok((unprefixed_cloud.to_owned(), dyn_b));
        }

        if flm_config::is_os_system_model_id(unprefixed_cloud) {
            let os_b = self
                .resolve_os_system_backend(unprefixed_cloud)
                .ok_or_else(|| {
                    format!(
                        "OS system advisor model `{unprefixed_cloud}` is not enabled or available"
                    )
                })?;
            return Ok((unprefixed_cloud.to_owned(), os_b));
        }

        if let Some(reg_b) = self
            .backend_router
            .registered_backend_for_model(unprefixed_cloud)
        {
            return Ok((unprefixed_cloud.to_owned(), reg_b));
        }

        let active_b = self.backend_router.active_backend();
        let active_mid = active_b.model_id().trim();
        if !active_mid.is_empty()
            && active_mid != crate::names::MODEL_ID_UNCONFIGURED
            && active_mid.eq_ignore_ascii_case(unprefixed_cloud)
        {
            return Ok((active_mid.to_owned(), active_b));
        }

        if let Some(peer_b) = self.resolve_explicit_peer_advisor_backend(cfg, unprefixed_cloud) {
            return Ok((unprefixed_cloud.to_owned(), peer_b));
        }

        // Preserve compatibility with standalone anonymous Mock unit tests (`model_id == ""`, 0 configured models),
        // while refusing deleted cloud/provider-qualified selectors (`provider/model` or `cloud:...`).
        let looks_cloud_qualified = unprefixed_cloud.contains('/') || trimmed.starts_with("cloud:");
        if !looks_cloud_qualified
            && active_b.caps().execution_path == ExecutionPath::Mock
            && active_mid.is_empty()
            && cfg.model_tiers.remote_models.is_empty()
            && self.backend_router.local_backends_snapshot().is_empty()
        {
            return Ok((trimmed.to_owned(), active_b));
        }

        Err(format!(
            "advisor model `{trimmed}` is not configured or mounted; add it to `[[model_tiers.remote_models]]`, assign the tier slot, or mount the local checkpoint first"
        ))
    }

    fn resolve_explicit_peer_advisor_backend(
        &self,
        cfg: &FlmConfig,
        target: &str,
    ) -> Option<Arc<dyn InferenceBackend>> {
        let lower_target = target.to_ascii_lowercase();
        for peer in cfg
            .placement
            .peers
            .iter()
            .chain(self.config.agent_config.placement.peers.iter())
        {
            if !peer.roles.request_routing {
                continue;
            }
            let base_url = peer.url.trim().trim_end_matches('/');
            if base_url.is_empty() {
                continue;
            }
            let prefix = format!("{}/", peer.name.to_ascii_lowercase());
            let remote_model_id = if peer.name.eq_ignore_ascii_case(target) {
                target.to_owned()
            } else if lower_target.starts_with(&prefix) {
                target[prefix.len()..].to_owned()
            } else {
                continue;
            };
            let endpoint = if base_url.ends_with("/v1/chat/completions") {
                base_url.to_owned()
            } else {
                format!("{base_url}/v1/chat/completions")
            };
            let mut backend = RemoteHttpBackend::new(
                endpoint,
                remote_model_id,
                Arc::new(ReqwestTransport::new()),
            )
            .with_protocol(ApiProviderProtocol::OpenAiCompatible);
            if let Some(ref sec_ref) = peer.token_ref {
                let resolved_tok =
                    self.resolve_secret(&sec_ref.to_string())
                        .or_else(|| match sec_ref.resolve() {
                            Ok(val) => val,
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    "peer token_ref fallback resolution failed"
                                );
                                None
                            }
                        });
                if let Some(tok) = resolved_tok
                    && !tok.trim().is_empty()
                {
                    backend = backend.with_api_key(tok);
                }
            }
            return Some(Arc::new(backend));
        }
        None
    }

    /// Wires the live [`flm_agent::tools::advisor::AdvisorBackendResolver`] onto `advisor_tracker` and
    /// hydrates any startup advisor configuration (`Wave R3`).
    pub fn install_advisor_backend_resolver(self: &Arc<Self>) {
        let weak_inner = Arc::downgrade(self);
        let resolver: flm_agent::tools::advisor::AdvisorBackendResolver =
            Arc::new(move |selector: &str| {
                let inner = weak_inner
                    .upgrade()
                    .ok_or_else(|| "ChatApp has been dropped".to_owned())?;
                inner.resolve_strict_advisor_backend(selector)
            });
        self.execution_context
            .advisor_tracker
            .set_backend_resolver(Some(resolver));

        let startup_cfg = match self.config_service.snapshot() {
            Ok(s) => s.config,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot failed during advisor startup hydration; using startup agent_config"
                );
                self.config.agent_config.clone()
            }
        };
        let advisor_ext_key = flm_config::ExtKey::<String>::new("advisor.model");
        match advisor_ext_key.get(&startup_cfg.ext) {
            Ok(Some(configured_model)) => {
                let trimmed = configured_model.trim();
                if !trimmed.is_empty() {
                    self.execution_context
                        .advisor_tracker
                        .set_advisor_model(Some(trimmed.to_owned()));
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "ignoring malformed [ext] advisor.model entry during startup hydration"
                );
            }
        }
    }

    fn pin_turn_backend(&self, primary: Arc<dyn InferenceBackend>) -> Arc<dyn InferenceBackend> {
        self.backend_router.pinned_to(primary)
    }

    fn resolve_legacy_remote_backend_by_name(
        &self,
        cfg: &FlmConfig,
        name: &str,
    ) -> Option<Arc<dyn InferenceBackend>> {
        let rem_cfg = cfg.backends.remote.iter().find(|b| {
            b.id.eq_ignore_ascii_case(name)
                || b.resolved_default_model()
                    .is_some_and(|m| m.eq_ignore_ascii_case(name))
                || b.models.iter().any(|m| m.eq_ignore_ascii_case(name))
        })?;
        let dyn_rem: Arc<dyn InferenceBackend> = self.construct_legacy_remote_backend(rem_cfg)?;
        Some(dyn_rem)
    }

    /// Strictly resolves a turn-scoped [`InferenceBackend`] for `requested` without silently
    /// substituting an unrelated mounted backend when `requested` is an explicit pinned model or tier.
    ///
    /// # Errors
    /// Returns [`ChatError::BackendError`] naming `requested` when an explicit pinned model or tier
    /// does not match any mounted local backend, enabled OS system model, or configured remote/peer model.
    pub fn try_resolve_strict_model_backend(
        &self,
        requested: &str,
    ) -> Result<Arc<dyn InferenceBackend>, ChatError> {
        let mut current = requested.trim().to_owned();
        let mut visited_slots: Vec<ModelTierSlot> = Vec::new();
        loop {
            if is_unpinned_or_auto_model_selector(&current) {
                if current == crate::names::MODEL_ID_LOCAL_DEFAULT
                    && let Some(local_fb) = self.backend_router.local_fallback_backend()
                {
                    return Ok(self.pin_turn_backend(local_fb));
                }
                return Ok(Arc::clone(&self.backend));
            }
            let Some(slot_raw) = current.strip_prefix(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
            else {
                break;
            };
            let Ok(slot) = slot_raw.trim().parse::<ModelTierSlot>() else {
                tracing::debug!(selector = %current, "unrecognized tier slot prefix; treating as literal model id");
                break;
            };
            if visited_slots.contains(&slot) {
                let origin = requested.trim();
                return Err(ChatError::BackendError {
                    details: format!(
                        "cyclic model tier assignment detected while resolving '{origin}' at slot '{slot}'"
                    ),
                });
            }
            visited_slots.push(slot);
            current = self
                .effective_tier_config()
                .model_tiers
                .active
                .get(slot)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| ChatError::BackendError {
                    details: format!(
                        "explicit pinned tier '{current}' has no model assigned in `[model_tiers.active.{slot}]`"
                    ),
                })?;
        }
        let trimmed = current.as_str();
        let has_cloud_prefix = trimmed.to_ascii_lowercase().starts_with(MODEL_PREFIX_CLOUD);
        let clean = if has_cloud_prefix {
            trimmed
                .get(MODEL_PREFIX_CLOUD.len()..)
                .map_or(trimmed, str::trim)
        } else {
            trimmed
        };
        if flm_config::is_os_system_model_id(clean) {
            return self
                .resolve_os_system_backend(clean)
                .map(|os_b| self.pin_turn_backend(os_b))
                .ok_or_else(|| ChatError::BackendError {
                    details: format!(
                        "explicit pinned OS system model '{trimmed}' is not enabled or available"
                    ),
                });
        }
        let active_b = self.backend_router.active_backend();
        let active_mid = active_b.model_id().trim();
        let active_matches = !active_mid.is_empty()
            && active_mid != crate::names::MODEL_ID_UNCONFIGURED
            && active_mid.eq_ignore_ascii_case(clean);
        if active_matches && self.backend_router.caps().execution_path == ExecutionPath::Remote {
            return Ok(self.pin_turn_backend(Arc::clone(&active_b)));
        }
        if let Some(reg_b) = self.backend_router.registered_backend_for_model(clean) {
            return Ok(self.pin_turn_backend(reg_b));
        }
        if active_matches {
            return Ok(self.pin_turn_backend(Arc::clone(&active_b)));
        }
        if let Some(rem_b) = self.resolve_remote_or_peer_backend(clean) {
            return Ok(self.pin_turn_backend(rem_b));
        }
        let cfg = self.effective_tier_config();
        if let Some(rem_b) = self.resolve_legacy_remote_backend_by_name(&cfg, clean) {
            return Ok(self.pin_turn_backend(rem_b));
        }
        let looks_cloud_qualified = clean.contains('/') || has_cloud_prefix;
        if !looks_cloud_qualified
            && active_mid.is_empty()
            && active_b.caps().execution_path != ExecutionPath::Remote
            && self.backend_router.local_backends_snapshot().is_empty()
        {
            let (ready_in_catalogue, catalogue_is_empty) = match self.catalogue.try_read() {
                Ok(cat) => (
                    cat.get_model(clean).is_some_and(|e| e.status.is_ready()),
                    cat.list_models().is_empty(),
                ),
                Err(err) => {
                    tracing::trace!(model = %clean, error = %err, "catalogue lock busy during strict backend resolution");
                    (false, false)
                }
            };
            let is_anonymous_mock_only = active_b.caps().execution_path == ExecutionPath::Mock
                && cfg.model_tiers.remote_models.is_empty()
                && cfg.backends.remote.is_empty()
                && catalogue_is_empty;
            if ready_in_catalogue || is_anonymous_mock_only {
                return Ok(Arc::clone(&self.backend));
            }
        }
        let mounted_note =
            if active_mid.is_empty() || active_mid == crate::names::MODEL_ID_UNCONFIGURED {
                String::from("no model is currently mounted")
            } else {
                format!("currently mounted model is '{active_mid}'")
            };
        Err(ChatError::BackendError {
            details: format!(
                "explicitly pinned model '{trimmed}' is not mounted or configured ({mounted_note}); mount, install, or configure '{trimmed}' before sending"
            ),
        })
    }

    /// Resolves a turn-scoped [`InferenceBackend`] for `target_id` without mutating global
    /// `self.backend_router.active` or clobbering [`crate::backend::FailoverPolicy`] (`Wave R3`).
    #[must_use]
    pub fn resolve_turn_tier_backend(&self, target_id: &str) -> Arc<dyn InferenceBackend> {
        match self.try_resolve_strict_model_backend(target_id) {
            Ok(backend) => backend,
            Err(err) => {
                let trimmed = target_id.trim();
                let clean = trimmed
                    .strip_prefix(MODEL_PREFIX_CLOUD)
                    .unwrap_or(trimmed)
                    .trim();
                if clean == crate::catalogue::DEFAULT_MODEL_NAME
                    && let Some(local_fb) = self.backend_router.local_fallback_backend()
                {
                    return self.backend_router.pinned_to(local_fb);
                }
                tracing::debug!(
                    target_id = %target_id,
                    error = %err,
                    "non-strict resolve_turn_tier_backend falling back to active router backend"
                );
                Arc::clone(&self.backend)
            }
        }
    }
}

impl ChatApp {
    /// Strictly resolves a turn-scoped [`InferenceBackend`] for `requested` without silently
    /// substituting an unrelated mounted backend for explicit pinned models.
    ///
    /// # Errors
    /// Returns [`ChatError::BackendError`] naming `requested` when an explicit pinned model or tier
    /// is neither mounted nor configured.
    pub fn try_resolve_strict_model_backend(
        &self,
        requested: &str,
    ) -> Result<Arc<dyn InferenceBackend>, ChatError> {
        self.inner.try_resolve_strict_model_backend(requested)
    }

    /// Resolves a turn-scoped [`InferenceBackend`] for `target_id` without mutating global
    /// `BackendRouter.active` or overwriting `FailoverPolicy::StrictRemote` (`Wave R3`).
    #[must_use]
    pub fn resolve_turn_tier_backend(&self, target_id: &str) -> Arc<dyn InferenceBackend> {
        self.inner.resolve_turn_tier_backend(target_id)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_config::{
        ConfigLayer, ConfigLoader, ConfigStore as _, FlmConfig, MemoryConfigStore,
        OrchestratorSubagentMode,
    };

    use crate::{ChatApp, ChatConfig, ConfigService, HeadlessNoopBackend};

    #[tokio::test]
    async fn test_cli_orchestrator_mode_override_beats_agent_toml() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let mut toml_cfg = FlmConfig::default();
        toml_cfg.model_tiers.orchestrator_subagent_mode =
            OrchestratorSubagentMode::PreferSmallSubagents;
        let toml_text = toml_cfg.to_toml().expect("serialize agent.toml");
        let store = Arc::new(MemoryConfigStore::new());
        store
            .write_atomic(ConfigLayer::User, &toml_text)
            .expect("write user layer");
        let loader = ConfigLoader::with_store(store);
        let cfg_svc = Arc::new(ConfigService::new(loader).expect("create config service"));

        // Explicit CLI override to `Disabled` must beat `agent.toml` (`PreferSmallSubagents`).
        let chat_cfg = ChatConfig::new(tmp.path().join("store_disabled"))
            .with_config_service(Arc::clone(&cfg_svc))
            .with_orchestrator_mode_override(Some(OrchestratorSubagentMode::Disabled));
        let app = ChatApp::open(chat_cfg, Arc::new(HeadlessNoopBackend::new()))
            .await
            .expect("open chat app with Disabled override");
        assert_eq!(
            app.inner
                .effective_tier_config()
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::Disabled
        );

        // Explicit CLI override to `Auto` must also beat `agent.toml` (`PreferSmallSubagents`).
        let chat_cfg_auto = ChatConfig::new(tmp.path().join("store_auto"))
            .with_config_service(Arc::clone(&cfg_svc))
            .with_orchestrator_mode_override(Some(OrchestratorSubagentMode::Auto));
        let app_auto = ChatApp::open(chat_cfg_auto, Arc::new(HeadlessNoopBackend::new()))
            .await
            .expect("open chat app with Auto override");
        assert_eq!(
            app_auto
                .inner
                .effective_tier_config()
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::Auto
        );

        // Without explicit override (`None`), `agent.toml` (`PreferSmallSubagents`) takes effect.
        let chat_cfg_none =
            ChatConfig::new(tmp.path().join("store_none")).with_config_service(cfg_svc);
        let app_none = ChatApp::open(chat_cfg_none, Arc::new(HeadlessNoopBackend::new()))
            .await
            .expect("open chat app without override");
        assert_eq!(
            app_none
                .inner
                .effective_tier_config()
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::PreferSmallSubagents
        );
    }
}
