#![forbid(unsafe_code)]
//! Tail section-merge helpers for [`super::layer_merge::LayerCursor`].

use super::layer_merge::{
    EXT_DECLARED_PREFIX, EXT_UNDECLARED_PREFIX, KEY_SEPARATOR, LayerCursor, Section,
};
use crate::{
    error::ConfigError,
    keybindings::KeybindingConfig,
    memory::{
        KEY_EXPERT_CACHE_FRACTION, KEY_EXPERT_CACHE_MAX_BYTES, KEY_HOST_RESERVE_BYTES,
        KEY_IO_STAGING_BYTES, KEY_KV_CACHE_MAX_BYTES, KEY_SESSIONS, MemoryConfig,
    },
    notifications::NotificationConfig,
    sampling::{
        SAMPLING_MAX_OUTPUT_TOKENS_KEY, SAMPLING_REASONING_BUDGET_KEY, SAMPLING_SEED_KEY,
        SAMPLING_TEMPERATURE_KEY, SAMPLING_TOP_K_KEY, SAMPLING_TOP_P_KEY, SamplingConfig,
    },
    schema::{CpuConfig, HubConfig, SpeculativeConfig},
};

impl LayerCursor<'_> {
    pub(super) fn sampling(&mut self, s: &Section<'_>, v: SamplingConfig, t: &mut SamplingConfig) {
        let SamplingConfig {
            temperature: temp,
            top_p,
            top_k,
            max_output_tokens: max_tok,
            seed,
            reasoning_budget: budget,
            per_model,
        } = v;
        self.leaf_keyed(
            s,
            "temperature",
            SAMPLING_TEMPERATURE_KEY,
            &mut t.temperature,
            temp,
        );
        self.leaf_keyed(s, "top_p", SAMPLING_TOP_P_KEY, &mut t.top_p, top_p);
        self.leaf_keyed(s, "top_k", SAMPLING_TOP_K_KEY, &mut t.top_k, top_k);
        self.leaf_keyed(
            s,
            "max_output_tokens",
            SAMPLING_MAX_OUTPUT_TOKENS_KEY,
            &mut t.max_output_tokens,
            max_tok,
        );
        self.leaf_keyed(s, "seed", SAMPLING_SEED_KEY, &mut t.seed, seed);
        self.leaf_keyed(
            s,
            "reasoning_budget",
            SAMPLING_REASONING_BUDGET_KEY,
            &mut t.reasoning_budget,
            budget,
        );
        let per_model_sec = s.child("per_model");
        if per_model_sec.table.is_some() {
            for (model_id, incoming) in per_model {
                let model_sec = per_model_sec.child(&model_id);
                let entry = t.per_model.entry(model_id.clone()).or_default();
                if model_sec.has("temperature") {
                    entry.temperature = incoming.temperature;
                }
                if model_sec.has("top_p") {
                    entry.top_p = incoming.top_p;
                }
                if model_sec.has("top_k") {
                    entry.top_k = incoming.top_k;
                }
                if model_sec.has("max_output_tokens") {
                    entry.max_output_tokens = incoming.max_output_tokens;
                }
                if model_sec.has("seed") {
                    entry.seed = incoming.seed;
                }
                if model_sec.has("reasoning_budget") {
                    entry.reasoning_budget = incoming.reasoning_budget;
                }
                self.record(&per_model_sec.key(&model_id));
            }
        }
    }

    pub(super) fn memory(&mut self, s: &Section<'_>, v: &MemoryConfig, t: &mut MemoryConfig) {
        let MemoryConfig {
            mode,
            max_total_bytes: max_tot,
            expert_cache_max_bytes: exp_max,
            expert_cache_fraction: exp_frac,
            kv_cache_max_bytes: kv_max,
            host_reserve_bytes: host_res,
            io_staging_bytes: io_stg,
            sessions,
        } = *v;
        self.leaf_keyed(s, "mode", "mode", &mut t.mode, mode);
        self.leaf_keyed(
            s,
            "max_total_bytes",
            "max_total_bytes",
            &mut t.max_total_bytes,
            max_tot,
        );
        self.leaf_keyed(
            s,
            "expert_cache_max_bytes",
            KEY_EXPERT_CACHE_MAX_BYTES,
            &mut t.expert_cache_max_bytes,
            exp_max,
        );
        self.leaf_keyed(
            s,
            "expert_cache_fraction",
            KEY_EXPERT_CACHE_FRACTION,
            &mut t.expert_cache_fraction,
            exp_frac,
        );
        self.leaf_keyed(
            s,
            "kv_cache_max_bytes",
            KEY_KV_CACHE_MAX_BYTES,
            &mut t.kv_cache_max_bytes,
            kv_max,
        );
        self.leaf_keyed(
            s,
            "host_reserve_bytes",
            KEY_HOST_RESERVE_BYTES,
            &mut t.host_reserve_bytes,
            host_res,
        );
        self.leaf_keyed(
            s,
            "io_staging_bytes",
            KEY_IO_STAGING_BYTES,
            &mut t.io_staging_bytes,
            io_stg,
        );
        self.leaf_keyed(s, "sessions", KEY_SESSIONS, &mut t.sessions, sessions);
    }

    pub(super) fn hub(&mut self, s: &Section<'_>, v: HubConfig, t: &mut HubConfig) {
        let HubConfig {
            token_ref,
            endpoint,
            max_parallel_files,
        } = v;
        self.leaf(s, "token_ref", &mut t.token_ref, token_ref);
        self.leaf(s, "endpoint", &mut t.endpoint, endpoint);
        self.leaf(
            s,
            "max_parallel_files",
            &mut t.max_parallel_files,
            max_parallel_files,
        );
    }

    pub(super) fn keybindings(
        &mut self,
        s: &Section<'_>,
        value: KeybindingConfig,
        t: &mut KeybindingConfig,
    ) {
        let KeybindingConfig {
            vim_mode,
            leader_key,
            chord_timeout_ms: chord_ms,
            double_tap_window_ms: tap_ms,
            double_sigint_exit_window_ms: sigint_ms,
            global,
            chat,
            autocomplete,
            confirmation,
            history_search,
            diff_and_rewind,
            modal_picker,
        } = value;
        self.leaf(s, "vim_mode", &mut t.vim_mode, vim_mode);
        self.leaf(s, "leader_key", &mut t.leader_key, leader_key);
        self.leaf(s, "chord_timeout_ms", &mut t.chord_timeout_ms, chord_ms);
        self.leaf(
            s,
            "double_tap_window_ms",
            &mut t.double_tap_window_ms,
            tap_ms,
        );
        self.leaf(
            s,
            "double_sigint_exit_window_ms",
            &mut t.double_sigint_exit_window_ms,
            sigint_ms,
        );
        self.merge_map(&s.child("global"), global, &mut t.global);
        self.merge_map(&s.child("chat"), chat, &mut t.chat);
        self.merge_map(&s.child("autocomplete"), autocomplete, &mut t.autocomplete);
        self.merge_map(&s.child("confirmation"), confirmation, &mut t.confirmation);
        self.merge_map(
            &s.child("history_search"),
            history_search,
            &mut t.history_search,
        );
        self.merge_map(
            &s.child("diff_and_rewind"),
            diff_and_rewind,
            &mut t.diff_and_rewind,
        );
        self.merge_map(&s.child("modal_picker"), modal_picker, &mut t.modal_picker);
    }

    pub(super) fn notifications(
        &mut self,
        s: &Section<'_>,
        v: &NotificationConfig,
        t: &mut NotificationConfig,
    ) {
        let NotificationConfig {
            notify_on_decision_required: d_req,
            notify_on_background_turn_complete: bg,
            min_background_duration_secs: min_bg,
            redact_preview_in_os_notifications: red,
            in_app_decision_banners: ia_dec,
            in_app_completion_banners: ia_done,
            os_notifications_on_decision: os_dec,
            os_notifications_on_completion: os_done,
            cli_terminal_bell_on_decision: bell,
        } = *v;
        self.leaf(
            s,
            "notify_on_decision_required",
            &mut t.notify_on_decision_required,
            d_req,
        );
        self.leaf(
            s,
            "notify_on_background_turn_complete",
            &mut t.notify_on_background_turn_complete,
            bg,
        );
        self.leaf(
            s,
            "redact_preview_in_os_notifications",
            &mut t.redact_preview_in_os_notifications,
            red,
        );
        self.leaf(
            s,
            "in_app_decision_banners",
            &mut t.in_app_decision_banners,
            ia_dec,
        );
        self.leaf(
            s,
            "in_app_completion_banners",
            &mut t.in_app_completion_banners,
            ia_done,
        );
        self.leaf(
            s,
            "os_notifications_on_decision",
            &mut t.os_notifications_on_decision,
            os_dec,
        );
        self.leaf(
            s,
            "os_notifications_on_completion",
            &mut t.os_notifications_on_completion,
            os_done,
        );
        self.leaf(
            s,
            "cli_terminal_bell_on_decision",
            &mut t.cli_terminal_bell_on_decision,
            bell,
        );
        self.leaf(
            s,
            "min_background_duration_secs",
            &mut t.min_background_duration_secs,
            min_bg,
        );
    }

    pub(super) fn cpu(
        &mut self,
        s: &Section<'_>,
        v: CpuConfig,
        t: &mut CpuConfig,
    ) -> Result<(), ConfigError> {
        v.validate()?;
        let CpuConfig {
            threads,
            threads_batch,
            poll_us,
            affinity,
            priority,
            repack,
            mlock,
        } = v;
        self.leaf(s, "threads", &mut t.threads, threads);
        self.leaf(s, "threads_batch", &mut t.threads_batch, threads_batch);
        self.leaf(s, "poll_us", &mut t.poll_us, poll_us);
        self.leaf(s, "affinity", &mut t.affinity, affinity);
        self.leaf(s, "priority", &mut t.priority, priority);
        self.leaf(s, "repack", &mut t.repack, repack);
        self.leaf(s, "mlock", &mut t.mlock, mlock);
        Ok(())
    }

    pub(super) fn speculative(
        &mut self,
        s: &Section<'_>,
        v: SpeculativeConfig,
        t: &mut SpeculativeConfig,
    ) {
        let SpeculativeConfig {
            ngram_static,
            draft_model,
            draft_max,
            draft_min,
            draft_p_min,
        } = v;
        self.leaf(s, "ngram_static", &mut t.ngram_static, ngram_static);
        self.leaf(s, "draft_model", &mut t.draft_model, draft_model);
        self.leaf(s, "draft_max", &mut t.draft_max, draft_max);
        self.leaf(s, "draft_min", &mut t.draft_min, draft_min);
        self.leaf(s, "draft_p_min", &mut t.draft_p_min, draft_p_min);
    }

    /// `[ext]` entries are merged per key; declared keys are recorded under `ext.<key>`.
    pub(super) fn ext(
        &mut self,
        value: &crate::ext::ExtTable,
        target: &mut crate::ext::ExtTable,
    ) -> Result<(), ConfigError> {
        for (key, val) in value.iter() {
            target.insert(key.clone(), val.clone())?;
            let prefix = if crate::ext_registry::declared_ext_key(key.as_str()).is_some() {
                EXT_DECLARED_PREFIX
            } else {
                EXT_UNDECLARED_PREFIX
            };
            self.record(&format!("{prefix}{KEY_SEPARATOR}{}", key.as_str()));
        }
        Ok(())
    }

    /// Merges `[model_tiers]` per explicitly declared field and upserts `remote_models` /
    /// `os_system_models` by canonical ID so `agent.local.toml` overrides never clobber `agent.toml`.
    pub(super) fn model_tiers(
        &mut self,
        s: &Section<'_>,
        v: crate::model_tiers::ModelTiersConfig,
        t: &mut crate::model_tiers::ModelTiersConfig,
    ) {
        if s.table.is_none() {
            return;
        }
        let crate::model_tiers::ModelTiersConfig {
            smart_scheduler_enabled,
            default_cloud_policy,
            orchestrator_subagent_mode,
            coalesce_in_flight_prefill,
            dynamic_free_prefill_upgrade,
            reuse_resident_model,
            max_triage_retries,
            include_os_system_models,
            os_system_models,
            active,
            remote_models,
            local_tags,
            special_use_case_active,
            subagent_role_tiers,
        } = v;
        self.leaf(
            s,
            "smart_scheduler_enabled",
            &mut t.smart_scheduler_enabled,
            smart_scheduler_enabled,
        );
        self.leaf(
            s,
            "default_cloud_policy",
            &mut t.default_cloud_policy,
            default_cloud_policy,
        );
        self.leaf(
            s,
            "orchestrator_subagent_mode",
            &mut t.orchestrator_subagent_mode,
            orchestrator_subagent_mode,
        );
        self.leaf(
            s,
            "coalesce_in_flight_prefill",
            &mut t.coalesce_in_flight_prefill,
            coalesce_in_flight_prefill,
        );
        self.leaf(
            s,
            "dynamic_free_prefill_upgrade",
            &mut t.dynamic_free_prefill_upgrade,
            dynamic_free_prefill_upgrade,
        );
        self.leaf(
            s,
            "reuse_resident_model",
            &mut t.reuse_resident_model,
            reuse_resident_model,
        );
        self.leaf(
            s,
            "max_triage_retries",
            &mut t.max_triage_retries,
            max_triage_retries,
        );
        self.leaf(
            s,
            "include_os_system_models",
            &mut t.include_os_system_models,
            include_os_system_models,
        );

        let active_sec = s.child("active");
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::Tiny,
            &mut t.active,
            active.tiny,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::Small,
            &mut t.active,
            active.small,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::Medium,
            &mut t.active,
            active.medium,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::Large,
            &mut t.active,
            active.large,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::XLarge,
            &mut t.active,
            active.xlarge,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::SmallCloud,
            &mut t.active,
            active.small_cloud,
        );
        self.merge_active_tier_slot(
            &active_sec,
            crate::tiers::ModelTierSlot::LargeCloud,
            &mut t.active,
            active.large_cloud,
        );

        if s.has("os_system_models") {
            for os_entry in os_system_models {
                let oid = os_entry.resolved_id();
                if let Some(existing) = t.os_system_models.iter_mut().find(|e| {
                    e.preset == os_entry.preset || e.resolved_id().eq_ignore_ascii_case(&oid)
                }) {
                    *existing = os_entry;
                } else {
                    t.os_system_models.push(os_entry);
                }
            }
            self.record(&s.key("os_system_models"));
        }

        if s.has("remote_models") {
            for rem_entry in remote_models {
                let rid = rem_entry.resolved_id();
                if let Some(existing) = t
                    .remote_models
                    .iter_mut()
                    .find(|r| r.resolved_id().eq_ignore_ascii_case(&rid))
                {
                    *existing = rem_entry;
                } else {
                    t.remote_models.push(rem_entry);
                }
            }
            self.record(&s.key("remote_models"));
        }

        self.merge_map(&s.child("local_tags"), local_tags, &mut t.local_tags);

        let special_sec = s.child("special_use_case_active");
        if special_sec.table.is_some() {
            for (tag, model_id) in special_use_case_active {
                let tag_key = special_sec.key(tag.as_str());
                t.special_use_case_active.insert(tag, model_id);
                self.record(&tag_key);
            }
        }

        let roles_sec = s.child("subagent_role_tiers");
        if let Some(raw_roles) = roles_sec.table {
            for raw_k in raw_roles.keys() {
                if let Some(role_enum) =
                    crate::patch::validation::SubagentRole::from_role_or_alias(raw_k)
                {
                    let canonical = role_enum.slug();
                    if let Some(&slot) = subagent_role_tiers.get(canonical) {
                        t.subagent_role_tiers.insert(canonical.to_owned(), slot);
                        self.record(&roles_sec.key(canonical));
                    }
                }
            }
        }
    }

    fn merge_active_tier_slot(
        &mut self,
        active_sec: &Section<'_>,
        slot: crate::tiers::ModelTierSlot,
        roster: &mut crate::tiers::ActiveTierRoster,
        raw_value: Option<String>,
    ) {
        let field = slot.as_str();
        if active_sec.has(field) {
            roster.assign_exclusive_slot(slot, raw_value);
            self.record(&active_sec.key(field));
        }
    }
}
