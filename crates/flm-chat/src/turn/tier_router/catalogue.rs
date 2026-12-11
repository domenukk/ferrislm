#![forbid(unsafe_code)]
//! Unified model catalogue and active tier roster mutations persisted through surgical `ConfigPatch`es.

use flm_config::{
    ConfigPatch, ModelTiersConfig, RemoteModelEntryConfig,
    tiers::{ActiveTierRoster, ModelTierSlot},
};

use super::snapshot_config_or_default;
use crate::{app::ChatApp, error::ChatError};

impl ChatApp {
    /// Enables or disables an on-device OS system model (`os/apple-foundation-models`,
    /// `os/android-gemini-nano`, `os/web-prompt-api`) in the unified model catalogue.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `id` is not a recognized OS system model.
    pub async fn set_os_system_catalogue_model_enabled(
        &self,
        id: &str,
        enabled: bool,
    ) -> Result<bool, ChatError> {
        let mut dry_run_tiers = ModelTiersConfig::default();
        dry_run_tiers
            .set_os_system_model_enabled(id, enabled)
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        self.inner
            .config_service
            .apply(ConfigPatch::SetOsSystemCatalogueModelEnabled {
                id: id.to_owned(),
                enabled,
            })
            .await
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?;
        Ok(enabled)
    }

    /// Registers or updates a remote cloud model directly in the unified model catalogue (`[model_tiers.remote_models]`).
    ///
    /// Automatically migrates any raw plaintext `entry.api_key` into the AES-256-GCM keystore vault
    /// (`<store_dir>/keystore_vault.enc`) so zero plaintext keys are ever written into `agent.toml`.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `assign_active_tier` is a local tier slot.
    pub async fn upsert_remote_catalogue_model(
        &self,
        mut entry: RemoteModelEntryConfig,
        assign_active_tier: Option<ModelTierSlot>,
    ) -> Result<String, ChatError> {
        let mut dry_run_tiers = ModelTiersConfig::default();
        let id = dry_run_tiers
            .upsert_remote_model(entry.clone(), assign_active_tier)
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        if let Some(raw_secret) = entry.api_key.take() {
            let trimmed = raw_secret.trim();
            if !trimmed.is_empty() {
                match trimmed.parse::<flm_config::model_tiers::RemoteApiKeyRef>() {
                    Ok(parsed_ref) => {
                        entry.api_key_ref = Some(parsed_ref);
                    }
                    Err(_raw_literal) => {
                        let wire_key = flm_config::model_tiers::remote_model_vault_wire_key(&id);
                        self.write_vault_secret(&wire_key, trimmed)?;
                        entry.api_key_ref =
                            Some(flm_config::model_tiers::RemoteApiKeyRef::Vault(wire_key));
                    }
                }
            }
        }
        let updated = self
            .inner
            .config_service
            .apply(ConfigPatch::UpsertRemoteCatalogueModel {
                entry: Box::new(entry),
                assign_active_tier,
            })
            .await
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?;
        self.inner
            .sync_model_tier_and_subagent_backends(&updated.config);
        Ok(id)
    }

    /// Removes a remote cloud model from the unified model catalogue (`[model_tiers.remote_models]`)
    /// and deletes its associated vault entry (`flm_remote_model_api_key:<canonical_id>`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the updated configuration fails.
    pub async fn remove_remote_catalogue_model(&self, id: &str) -> Result<bool, ChatError> {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        let canonical_before = self
            .inner
            .effective_tier_config()
            .model_tiers
            .find_remote_model(trimmed)
            .map_or_else(|| trimmed.to_owned(), RemoteModelEntryConfig::resolved_id);
        let caller_removed = self.inner.remove_caller_remote_model(trimmed)
            || self.inner.remove_caller_remote_model(&canonical_before);
        let (store_removed, updated_snapshot) = self
            .inner
            .config_service
            .hot_reload()
            .remove_remote_catalogue_model(trimmed)
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?;
        let removed = store_removed || caller_removed;
        if removed {
            let wire_key = flm_config::model_tiers::remote_model_vault_wire_key(&canonical_before);
            if let Err(err) = self.delete_vault_secret(&wire_key) {
                tracing::warn!(
                    wire_key = %wire_key,
                    error = %err,
                    "failed deleting remote model secret from keystore_vault.enc after catalogue removal"
                );
            }
            self.inner
                .sync_model_tier_and_subagent_backends(&updated_snapshot.config);
            {
                let mut presets_guard = self.inner.presets.write().await;
                let mut mutated_presets = Vec::new();
                for mut preset in presets_guard.list() {
                    if let Some(ref adv_ref) = preset.advisor_model
                        && (adv_ref.model.eq_ignore_ascii_case(trimmed)
                            || adv_ref.model.eq_ignore_ascii_case(&canonical_before)
                            || self
                                .inner
                                .resolve_strict_advisor_backend(&adv_ref.model)
                                .is_err())
                    {
                        preset.advisor_model = None;
                        mutated_presets.push(preset);
                    }
                }
                for cleared in mutated_presets {
                    presets_guard.register(cleared);
                }
            }
            tokio::task::yield_now().await;
        }
        Ok(removed)
    }

    /// Assigns (or clears when `model_id` is `None`) the single active model for `tier`.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if a remote model is assigned to a local slot or vice versa.
    pub async fn assign_active_tier_model(
        &self,
        tier: ModelTierSlot,
        model_id: Option<String>,
    ) -> Result<ActiveTierRoster, ChatError> {
        let mut cfg = snapshot_config_or_default(&self.inner);
        let is_remote = model_id.as_deref().is_some_and(|id| {
            let trimmed = id.trim();
            cfg.model_tiers.classify_model_runtime_family(trimmed)
                == flm_config::ModelRuntimeFamily::CloudApi
                || flm_config::ModelRuntimeFamily::from_model_id(trimmed)
                    == flm_config::ModelRuntimeFamily::CloudApi
                || cfg
                    .backends
                    .remote
                    .iter()
                    .any(|b| b.id.eq_ignore_ascii_case(trimmed))
        });
        cfg.model_tiers
            .active
            .set_active(tier, model_id, is_remote)
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        let normalized_id = cfg.model_tiers.active.get(tier).map(str::to_owned);
        let updated_snapshot = self
            .inner
            .config_service
            .apply(ConfigPatch::ModelTierSlotActive {
                slot: tier,
                model_id: normalized_id,
            })
            .await
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?;
        self.inner
            .sync_model_tier_and_subagent_backends(&updated_snapshot.config);
        Ok(updated_snapshot.config.model_tiers.active)
    }

    /// Tags `model_id` with a size tier (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`) in the persistent configuration.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if locality rules are violated.
    pub async fn set_model_size_tier_tag(
        &self,
        model_id: &str,
        tier: ModelTierSlot,
    ) -> Result<(), ChatError> {
        let mut cfg = snapshot_config_or_default(&self.inner);
        cfg.model_tiers
            .set_model_size_tier_tag(model_id, tier)
            .map_err(|reason| ChatError::InvalidArgument { reason })?;
        self.inner
            .config_service
            .apply(ConfigPatch::SetModelSizeTierTag {
                model_id: model_id.trim().to_owned(),
                tier,
            })
            .await
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?;
        Ok(())
    }
}
