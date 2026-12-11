mod models_alias_meta;

use std::path::Path;

use flm_agent::InferenceBackend;
use flm_get::{
    ModelModalityCapabilities,
    constants::{
        ALIAS_REPO_8B, ALIAS_REPO_35B, ALIAS_REPO_120B, ALIAS_REPO_145B, ALIAS_REPO_GEMMA4_E2B,
        ALIAS_REPO_GEMMA4_E4B, ALIAS_REPO_GIGACHAT4_37B, ALIAS_REPO_INKLING2_MINI,
        ALIAS_REPO_QWEN35_0_8B, ALIAS_REPO_QWEN35_2B, ALIAS_REPO_QWEN35_4B, ALIAS_REPO_QWEN35_9B,
        ALIAS_REPO_QWEN38_27B, SHORT_ALIAS_8B, SHORT_ALIAS_35B, SHORT_ALIAS_120B, SHORT_ALIAS_145B,
        SHORT_ALIAS_GEMMA4_E2B, SHORT_ALIAS_GEMMA4_E4B, SHORT_ALIAS_GIGACHAT4_37B,
        SHORT_ALIAS_INKLING2_MINI, SHORT_ALIAS_QWEN35_0_8B, SHORT_ALIAS_QWEN35_2B,
        SHORT_ALIAS_QWEN35_4B, SHORT_ALIAS_QWEN35_9B, SHORT_ALIAS_QWEN38_27B,
    },
};
pub use models_alias_meta::{
    derive_model_tier_slot_for_alias, effective_weight_bytes_for_alias,
    estimated_weight_bytes_for_alias, infer_parameter_tenths_billions,
    parse_hub_siblings_weight_bytes, probe_hub_weight_bytes_for_alias,
    record_probed_hub_weight_bytes, try_probed_weight_bytes_for_alias, weight_size_tag_for_model,
};

use crate::{
    app::ChatApp,
    catalogue::{FILE_CONFIG_JSON, ModelCard, ModelEntry},
    error::ChatError,
};

/// Known `flm-get` short alias paired with its canonical hub repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownHubAlias {
    /// Short alias accepted by `flm_get::HubSource::parse` (e.g. `qwen3.5-4b`, `edge0-8b`).
    pub alias: &'static str,
    /// Canonical `owner/name` hub repository the alias resolves to.
    pub repo: &'static str,
}

/// First-party curated short aliases synchronized with `flm-get`'s alias table (`L173`, `L202`).
pub const KNOWN_HUB_ALIASES: [KnownHubAlias; 13] = [
    KnownHubAlias {
        alias: SHORT_ALIAS_QWEN35_0_8B,
        repo: ALIAS_REPO_QWEN35_0_8B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_QWEN35_2B,
        repo: ALIAS_REPO_QWEN35_2B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_GEMMA4_E2B,
        repo: ALIAS_REPO_GEMMA4_E2B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_QWEN35_4B,
        repo: ALIAS_REPO_QWEN35_4B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_8B,
        repo: ALIAS_REPO_8B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_GEMMA4_E4B,
        repo: ALIAS_REPO_GEMMA4_E4B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_QWEN35_9B,
        repo: ALIAS_REPO_QWEN35_9B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_INKLING2_MINI,
        repo: ALIAS_REPO_INKLING2_MINI,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_35B,
        repo: ALIAS_REPO_35B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_QWEN38_27B,
        repo: ALIAS_REPO_QWEN38_27B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_GIGACHAT4_37B,
        repo: ALIAS_REPO_GIGACHAT4_37B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_120B,
        repo: ALIAS_REPO_120B,
    },
    KnownHubAlias {
        alias: SHORT_ALIAS_145B,
        repo: ALIAS_REPO_145B,
    },
];

/// One row of the merged model catalogue.
///
/// Represents an on-device OS NPU/ANE system model (`[[model_tiers.os_system_models]]`),
/// an installed local checkpoint, a known downloadable alias, or a registered remote/cloud endpoint (`[[model_tiers.remote_models]]`).
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogueListing {
    /// Catalogue identifier (`os/apple-foundation-models`, `os/android-gemini-nano`, short alias, installed directory name, or `{preset}/{remote_model_id}`).
    pub id: String,
    /// User-facing display name (`Apple Intelligence (iOS ANE)`, `Gemini Nano (Android AICore NPU)`, `id` for local models, or `{host}/{model_id}` for remote endpoints).
    pub display_name: String,
    /// Canonical hub repository when the row maps to a known alias.
    pub hub_repo: Option<String>,
    /// On-disk catalogue entry when the checkpoint is present locally (or synthetic OS NPU descriptor).
    pub installed: Option<ModelEntry>,
    /// Remote/cloud endpoint descriptor when the row is a remote API model (`Google`, `Anthropic`, `OpenAi`, `Mistral`, etc.).
    pub remote_endpoint: Option<flm_config::RemoteModelEntryConfig>,
    /// On-device OS NPU/ANE system model descriptor when the row is an OS system runtime (`Apple FoundationModels`, `Android AICore`).
    pub os_system_model: Option<flm_config::OsSystemModelEntryConfig>,
    /// Unified algebraic descriptor (`OsSystem`, `LocalWeights`, or `CloudApi`).
    pub runtime_descriptor: crate::os_system_backend::ModelRuntimeDescriptor,
    /// Modality flags resolved from `config.json`, OS bridge, remote metadata probe, or known alias table.
    pub modality: ModelModalityCapabilities,
    /// Active [`flm_config::ModelTierSlot`]s currently assigned to this model (at most one active model per slot).
    pub active_tiers: Vec<flm_config::ModelTierSlot>,
    /// Candidate [`flm_config::ModelTierSlot`]s this model is tagged with for filtering (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`).
    pub candidate_tiers: Vec<flm_config::ModelTierSlot>,
    /// Special use-case tags (`GeneralChat`, `Coding`, `VisionUnderstanding`, `VoiceRecognition`, `SpeechSynthesis`, `ImageGeneration`, etc.).
    pub use_case_tags: Vec<flm_config::ModelUseCaseTag>,
    /// Maximum context window in tokens.
    pub context_window: u32,
    /// Installed disk usage or estimated weight size in bytes (`0` for `OsSystem` and `CloudApi`).
    pub weight_bytes: u64,
    /// Suggested size tag categorized by model weight bytes or OS/Cloud family.
    pub size_tag: String,
}

impl CatalogueListing {
    /// Returns the canonical 3-way [`flm_config::ModelRuntimeFamily`] (`OsSystem`, `LocalWeights`, or `CloudApi`).
    #[must_use]
    pub const fn runtime_family(&self) -> flm_config::ModelRuntimeFamily {
        self.runtime_descriptor.family()
    }

    /// Returns the concise provider label (`"Apple FoundationModels (ANE)"`, `"Google AICore (NPU)"`, `"Local Weights (Installed)"`, etc.).
    #[must_use]
    pub fn provider_label(&self) -> String {
        self.runtime_descriptor.provider_label()
    }

    /// Resident memory overhead inside the `ferrisLM` app process (`0` for `OsSystem` and `CloudApi`).
    #[must_use]
    pub const fn app_ram_overhead_bytes(&self) -> u64 {
        self.runtime_descriptor.app_ram_overhead_bytes()
    }

    /// Returns `true` if inference executes strictly on the user's device (`OsSystem` or `LocalWeights`).
    #[must_use]
    pub const fn executes_on_device(&self) -> bool {
        self.runtime_descriptor.executes_on_device()
    }
}

/// Per-download hub overrides supplied by the CLI flags or FFI parameters (`L84.D.2`).
///
/// Precedence (highest first): these overrides → `[hub]` section of `agent.toml` →
/// `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HF_ENDPOINT` process environment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HubDownloadOptions {
    /// Name of an environment variable holding the hub Bearer token (`--token-env`); the token
    /// itself never travels through argv or the FFI boundary.
    pub token_env: Option<String>,
    /// Absolute `http(s)` base URL of a Hugging Face compatible mirror (`--mirror`).
    pub endpoint: Option<String>,
}

/// Catalogue status message recorded when a download is stopped through [`ChatApp::cancel_download`].
pub const DOWNLOAD_CANCELLED_MESSAGE: &str = "Download cancelled";

const KEY_NAME_OR_PATH: &str = "_name_or_path";

async fn resolve_hub_repo_for_installed_entry(id: &str, dir: &Path) -> Option<String> {
    match flm_get::HubSource::parse(id) {
        Ok(source) => return Some(source.repo_id.to_string()),
        Err(err) => {
            tracing::trace!("id `{id}` is not a direct hub alias or repo id: {err}");
        }
    }
    for entry in flm_get::PinnedModelCatalog::official_models() {
        match flm_get::RepoId::parse(&entry.repo_id) {
            Ok(repo_id) if repo_id.folder_name().eq_ignore_ascii_case(id) => {
                return Some(entry.repo_id.clone());
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!("skipping invalid pinned repo_id `{}`: {err}", entry.repo_id);
            }
        }
    }
    let config_path = dir.join(FILE_CONFIG_JSON);
    let raw = match tokio::fs::read_to_string(&config_path).await {
        Ok(content) => content,
        Err(err) => {
            tracing::trace!("no readable {} for {id}: {err}", config_path.display());
            return None;
        }
    };
    let val = match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!("invalid JSON in {} for {id}: {err}", config_path.display());
            return None;
        }
    };
    if let Some(name_or_path) = val
        .get(KEY_NAME_OR_PATH)
        .and_then(serde_json::Value::as_str)
        && name_or_path.contains('/')
        && !name_or_path.starts_with('/')
        && !name_or_path.starts_with('.')
    {
        return Some(name_or_path.to_owned());
    }
    None
}

pub(crate) async fn resolve_modality(id: &str, dir: &Path) -> ModelModalityCapabilities {
    if let Some(cached) = crate::catalogue::lookup_cached_modality(id, dir) {
        return cached;
    }
    let config_path = dir.join(FILE_CONFIG_JSON);
    let modality = match tokio::fs::read_to_string(&config_path).await {
        Ok(config_json) => ModelModalityCapabilities::from_config_json(&config_json, id, ""),
        Err(err) => {
            tracing::debug!(
                "no readable {} for model {id}: {err}",
                config_path.display()
            );
            ModelModalityCapabilities::from_metadata(id, "")
        }
    };
    crate::catalogue::record_cached_modality(id, dir, modality);
    modality
}

pub(crate) fn derive_local_candidate_tier(id: &str, disk_bytes: u64) -> flm_config::ModelTierSlot {
    ModelCard::resolve_local_candidate_tier(id, disk_bytes, None)
}

/// Maps one `flm-get` progress event onto the `(done, total, stage)` triple of a
/// [`crate::events::OperationProgress`] for [`crate::events::OperationKind::Download`].
fn map_hub_progress_to_operation(
    hub_prog: &flm_get::HubDownloadProgress,
) -> (u64, u64, crate::events::OperationStage) {
    match hub_prog {
        flm_get::HubDownloadProgress::FetchingManifest { .. } => {
            (0, 0, crate::events::OperationStage::FetchingManifest)
        }
        flm_get::HubDownloadProgress::Resuming {
            done_bytes,
            total_bytes,
            ..
        } => (
            *done_bytes,
            *total_bytes,
            crate::events::OperationStage::Resuming {
                detail: hub_prog.format_status_line(),
            },
        ),
        flm_get::HubDownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            ..
        } => (
            *done_bytes,
            *total_bytes,
            crate::events::OperationStage::Transferring,
        ),
        flm_get::HubDownloadProgress::Retrying {
            attempt,
            max_retries,
            next_retry_in_ms,
            done_bytes,
            total_bytes,
            reason,
            ..
        } => (
            *done_bytes,
            *total_bytes,
            crate::events::OperationStage::Retrying {
                attempt: *attempt,
                max_attempts: *max_retries,
                next_retry_in_ms: *next_retry_in_ms,
                reason: reason.clone(),
            },
        ),
        flm_get::HubDownloadProgress::Verifying {
            bytes_done,
            bytes_total,
            ..
        } => (
            *bytes_done,
            *bytes_total,
            crate::events::OperationStage::Verifying,
        ),
        flm_get::HubDownloadProgress::Ready { bytes_on_disk, .. } => (
            *bytes_on_disk,
            *bytes_on_disk,
            crate::events::OperationStage::Completed,
        ),
        flm_get::HubDownloadProgress::Failed { error } => (
            0,
            0,
            crate::events::OperationStage::Failed {
                reason: error.clone(),
            },
        ),
    }
}

impl ChatApp {
    /// Rescans the models directory and merges installed entries, [`KNOWN_HUB_ALIASES`],
    /// and registered remote/cloud endpoints (`[model_tiers.remote_models]`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the models directory cannot be scanned or an alias repository is malformed.
    pub async fn list_catalogue(&self) -> Result<Vec<CatalogueListing>, ChatError> {
        let installed = self.scan_catalogue_if_stale_unlocked().await?;
        let cfg = match self.inner.config_service.snapshot() {
            Ok(s) => s.config,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "config snapshot unavailable in list_catalogue; using default config"
                );
                flm_config::FlmConfig::default()
            }
        };
        let tiers_cfg = &cfg.model_tiers;

        let mut rows = Vec::with_capacity(
            installed.len() + KNOWN_HUB_ALIASES.len() + tiers_cfg.remote_models.len(),
        );
        for entry in installed {
            rows.push(Self::build_installed_catalogue_row(entry, tiers_cfg).await);
        }

        Self::merge_aliases_os_and_remote_models(&mut rows, tiers_cfg)?;

        rows.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(rows)
    }

    async fn build_installed_catalogue_row(
        entry: ModelEntry,
        tiers_cfg: &flm_config::ModelTiersConfig,
    ) -> CatalogueListing {
        let modality = resolve_modality(&entry.id, &entry.path).await;
        let resolved_hub_repo = resolve_hub_repo_for_installed_entry(&entry.id, &entry.path).await;
        let ctx_window = match entry.spec.as_ref() {
            Some(s) => match u32::try_from(s.max_position_embeddings()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(
                        model_id = %entry.id,
                        error = %err,
                        "max_position_embeddings exceeds u32::MAX; clamping to u32::MAX"
                    );
                    u32::MAX
                }
            },
            None => 32_768,
        };
        let active_tiers = tiers_cfg.active.active_slots_for_model(&entry.id);
        let mut candidate_set = match tiers_cfg.local_tags.get(&entry.id) {
            Some(t) => t.candidate_tiers.clone(),
            None => std::collections::BTreeSet::new(),
        };
        let weight_bytes = if entry.disk_usage_bytes > 0 {
            entry.disk_usage_bytes
        } else {
            let by_id = estimated_weight_bytes_for_alias(&entry.id);
            if by_id > 0 {
                by_id
            } else {
                resolved_hub_repo
                    .as_deref()
                    .map_or(0, estimated_weight_bytes_for_alias)
            }
        };
        let size_tag = weight_size_tag_for_model(&entry.id, weight_bytes).to_owned();
        if candidate_set.is_empty() {
            candidate_set.insert(ModelCard::resolve_local_candidate_tier(
                &entry.id,
                weight_bytes,
                Some(&entry),
            ));
        }
        for &act in &active_tiers {
            candidate_set.insert(act);
        }
        let mut use_cases = tiers_cfg
            .local_tags
            .get(&entry.id)
            .map_or_else(std::collections::BTreeSet::new, |t| t.use_case_tags.clone());
        if use_cases.is_empty() {
            use_cases = flm_config::ModelUseCaseTag::derive_default_tags(
                &entry.id,
                modality.supports_vision,
                modality.supports_audio,
                modality.supports_tools,
            );
        }
        let resident_ram_bytes =
            ModelCard::structural_resident_min_bytes(&entry).unwrap_or(weight_bytes);
        CatalogueListing {
            id: entry.id.clone(),
            display_name: entry.id.clone(),
            hub_repo: resolved_hub_repo.clone(),
            installed: Some(entry.clone()),
            remote_endpoint: None,
            os_system_model: None,
            runtime_descriptor: crate::os_system_backend::ModelRuntimeDescriptor::LocalWeights {
                hub_repo: resolved_hub_repo,
                installed: Some(entry),
                weight_bytes: resident_ram_bytes,
            },
            modality,
            active_tiers,
            candidate_tiers: candidate_set.into_iter().collect(),
            use_case_tags: use_cases.into_iter().collect(),
            context_window: ctx_window,
            weight_bytes,
            size_tag,
        }
    }

    fn merge_aliases_os_and_remote_models(
        rows: &mut Vec<CatalogueListing>,
        tiers_cfg: &flm_config::ModelTiersConfig,
    ) -> Result<(), ChatError> {
        Self::merge_known_hub_aliases_into_rows(rows, tiers_cfg)?;

        // Merge first-class on-device OS NPU/ANE system models (`Apple FoundationModels`, `Android AICore Gemini Nano`),
        // only when the host OS NPU/ANE runtime reports Ready.
        let os_registry = crate::os_system_backend::global_os_system_runtime_registry();
        for os_entry in tiers_cfg.effective_os_system_models() {
            if !os_registry.status_for(os_entry.preset).is_ready() {
                continue;
            }
            let listing = crate::os_system_backend::build_os_system_catalogue_listing(
                &os_entry,
                tiers_cfg,
                os_registry,
            );
            rows.push(listing);
        }

        Self::merge_remote_models_into_rows(rows, tiers_cfg);
        Ok(())
    }

    fn merge_known_hub_aliases_into_rows(
        rows: &mut Vec<CatalogueListing>,
        tiers_cfg: &flm_config::ModelTiersConfig,
    ) -> Result<(), ChatError> {
        for known in KNOWN_HUB_ALIASES {
            let repo_id = flm_get::RepoId::parse(known.repo)?;
            let existing = rows.iter_mut().find(|row: &&mut CatalogueListing| {
                row.id.eq_ignore_ascii_case(known.alias)
                    || row.id.eq_ignore_ascii_case(repo_id.folder_name())
            });
            if let Some(row) = existing {
                row.hub_repo = Some(known.repo.to_owned());
                if row.weight_bytes == 0 {
                    row.weight_bytes = estimated_weight_bytes_for_alias(known.alias);
                    weight_size_tag_for_model(known.alias, row.weight_bytes)
                        .clone_into(&mut row.size_tag);
                }
                if let crate::os_system_backend::ModelRuntimeDescriptor::LocalWeights {
                    hub_repo,
                    weight_bytes: wb,
                    ..
                } = &mut row.runtime_descriptor
                {
                    *hub_repo = Some(known.repo.to_owned());
                    if *wb == 0 {
                        *wb = row.weight_bytes;
                    }
                }
            } else {
                let weight_bytes = estimated_weight_bytes_for_alias(known.alias);
                let size_tag = weight_size_tag_for_model(known.alias, weight_bytes).to_owned();
                let modality = ModelModalityCapabilities::from_metadata(known.alias, known.repo);
                let active_tiers = tiers_cfg.active.active_slots_for_model(known.alias);
                let mut candidate_set = std::collections::BTreeSet::new();
                candidate_set.insert(derive_local_candidate_tier(known.alias, weight_bytes));
                for &act in &active_tiers {
                    candidate_set.insert(act);
                }
                let use_cases = flm_config::ModelUseCaseTag::derive_default_tags(
                    known.alias,
                    modality.supports_vision,
                    modality.supports_audio,
                    modality.supports_tools,
                );
                rows.push(CatalogueListing {
                    id: known.alias.to_owned(),
                    display_name: known.alias.to_owned(),
                    hub_repo: Some(known.repo.to_owned()),
                    installed: None,
                    remote_endpoint: None,
                    os_system_model: None,
                    runtime_descriptor:
                        crate::os_system_backend::ModelRuntimeDescriptor::LocalWeights {
                            hub_repo: Some(known.repo.to_owned()),
                            installed: None,
                            weight_bytes,
                        },
                    modality,
                    active_tiers,
                    candidate_tiers: candidate_set.into_iter().collect(),
                    use_case_tags: use_cases.into_iter().collect(),
                    context_window: 131_072,
                    weight_bytes,
                    size_tag,
                });
            }
        }
        Ok(())
    }

    fn merge_remote_models_into_rows(
        rows: &mut Vec<CatalogueListing>,
        tiers_cfg: &flm_config::ModelTiersConfig,
    ) {
        for remote in &tiers_cfg.remote_models {
            let id = remote.resolved_id();
            let display_name = remote.resolved_display_name();
            let active_tiers = tiers_cfg.active.active_slots_for_model(&id);
            let mut candidate_set = remote.candidate_tiers.clone();
            if candidate_set.is_empty() {
                let inferred = flm_config::infer_known_cloud_model_metadata(
                    remote.preset,
                    remote.resolved_remote_model_id(),
                );
                candidate_set.insert(inferred.suggested_tier);
            }
            for &act in &active_tiers {
                candidate_set.insert(act);
            }
            let mut use_cases = remote.use_case_tags.clone();
            if use_cases.is_empty() {
                use_cases = flm_config::ModelUseCaseTag::derive_default_tags(
                    remote.resolved_remote_model_id(),
                    remote.resolved_supports_vision(),
                    remote.resolved_supports_audio(),
                    remote.resolved_supports_tools(),
                );
            }
            let modality = ModelModalityCapabilities {
                supports_vision: remote.resolved_supports_vision(),
                supports_audio: remote.resolved_supports_audio(),
                supports_video: remote.resolved_supports_video(),
                supports_audio_out: false,
                supports_image_out: false,
                supports_thinking: remote.resolved_supports_thinking(),
                supports_tools: remote.resolved_supports_tools(),
            };
            rows.push(CatalogueListing {
                id,
                display_name,
                hub_repo: None,
                installed: None,
                remote_endpoint: Some(remote.clone()),
                os_system_model: None,
                runtime_descriptor: crate::os_system_backend::ModelRuntimeDescriptor::CloudApi {
                    endpoint: remote.clone(),
                },
                modality,
                active_tiers,
                candidate_tiers: candidate_set.into_iter().collect(),
                use_case_tags: use_cases.into_iter().collect(),
                context_window: remote.resolved_context_window(),
                weight_bytes: 0,
                size_tag: "Cloud API · 0 GB Local".to_owned(),
            });
        }
    }

    /// Constructs a first-class `OsSystemInferenceBackend` (`impl InferenceBackend`) for an OS system model
    /// (`"os/apple-foundation-models"`, `"os/android-gemini-nano"`, `"os/web-prompt-api"`), if matched.
    #[must_use]
    pub fn resolve_os_system_backend(
        &self,
        id_or_slug: &str,
    ) -> Option<std::sync::Arc<dyn InferenceBackend>> {
        self.inner.resolve_os_system_backend(id_or_slug)
    }

    /// Mounts an on-device OS NPU/ANE [`crate::os_system_backend::OsSystemInferenceBackend`]
    /// into the active [`crate::backend::BackendRouter`] if `id_or_slug` is a recognized OS system model.
    ///
    /// # Errors
    /// Returns [`ChatError`] if switching the backend router fails.
    pub fn mount_os_system_backend(&self, id_or_slug: &str) -> Result<bool, ChatError> {
        let Some(os_backend) = self.resolve_os_system_backend(id_or_slug) else {
            return Ok(false);
        };
        self.inner
            .backend_router
            .switch_backend(crate::backend::BackendTarget::Local(os_backend))
            .map_err(|e| ChatError::Internal {
                details: format!("failed to mount OS system backend `{id_or_slug}`: {e}"),
            })?;
        Ok(true)
    }

    /// Resolves a [`crate::remote_transport::RemoteHttpBackend`] for a `[placement].peers` cluster peer model
    /// or a `[model_tiers.remote_models]` cloud endpoint when `id_or_slug` targets a remote endpoint.
    #[must_use]
    pub fn resolve_remote_or_peer_backend(
        &self,
        id_or_slug: &str,
    ) -> Option<std::sync::Arc<dyn InferenceBackend>> {
        self.inner.resolve_remote_or_peer_backend(id_or_slug)
    }

    /// Mounts the appropriate execution backend (`OsSystem` or `RemoteHttpBackend` for cloud/cluster peers)
    /// when an explicit model switch selects `target_model`, preserving configured [`crate::backend::FailoverPolicy`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if switching the backend router fails.
    pub fn mount_tier_target_backend(&self, target_model: &str) -> Result<bool, ChatError> {
        if flm_config::is_os_system_model_id(target_model) {
            return self.mount_os_system_backend(target_model);
        }
        if self.inner.backend_router.caps().execution_path == flm_agent::ExecutionPath::Remote
            && self
                .inner
                .backend_router
                .model_id()
                .trim()
                .eq_ignore_ascii_case(target_model.trim())
        {
            return Ok(true);
        }
        if let Some(remote_backend) = self.resolve_remote_or_peer_backend(target_model) {
            self.inner
                .backend_router
                .switch_backend(crate::backend::BackendTarget::Remote(remote_backend))
                .map_err(|e| ChatError::Internal {
                    details: format!("failed to mount remote/peer backend `{target_model}`: {e}"),
                })?;
            return Ok(true);
        }
        if self.inner.backend_router.caps().execution_path == flm_agent::ExecutionPath::Remote
            && target_model == crate::catalogue::DEFAULT_MODEL_NAME
        {
            let active_id = self.inner.backend_router.model_id();
            let is_ad_hoc_peer = !active_id.is_empty()
                && active_id != target_model
                && self
                    .inner
                    .config_service
                    .snapshot()
                    .is_ok_and(|s| s.config.model_tiers.find_remote_model(active_id).is_none())
                && self.resolve_remote_or_peer_backend(active_id).is_some();
            if is_ad_hoc_peer {
                return Ok(false);
            }
        }
        self.inner
            .backend_router
            .switch_to_local_model(target_model)
    }

    /// Returns the [`ModelCard`] for an installed model identifier, if present (`L100.B.1`, `L168.A.3`).
    pub async fn get_model_card(&self, id: &str) -> Option<ModelCard> {
        let entry = self.inner.catalogue.read().await.get_model(id).cloned()?;
        Some(ModelCard::from_entry(
            &entry,
            flm_common::model_card::ModelResidency::Unloaded,
            crate::catalogue::ModelMeasurements::Unmeasured,
            flm_agent::capabilities::ModelCapabilities::local_default(flm_agent::TokenCount(0)),
        ))
    }

    /// Returns [`ModelCard`] descriptors for all installed models (`L100.B.1`, `L168.A.3`).
    pub async fn list_model_cards(&self) -> Vec<ModelCard> {
        let entries = self.inner.catalogue.read().await.list_models();
        entries
            .into_iter()
            .map(|entry| {
                ModelCard::from_entry(
                    &entry,
                    flm_common::model_card::ModelResidency::Unloaded,
                    crate::catalogue::ModelMeasurements::Unmeasured,
                    flm_agent::capabilities::ModelCapabilities::local_default(
                        flm_agent::TokenCount(0),
                    ),
                )
            })
            .collect()
    }

    /// Constructs a [`ModelCard`] from an on-disk model directory (`L100.B.1`, `L168.A.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] or [`ChatError::Serialization`] if reading or parsing fails.
    pub async fn model_card_from_dir(&self, dir: &Path) -> Result<ModelCard, ChatError> {
        let config_path = dir.join(FILE_CONFIG_JSON);
        let content = tokio::fs::read_to_string(&config_path)
            .await
            .map_err(|err| ChatError::Io {
                details: format!("failed to read {}: {err}", config_path.display()),
            })?;
        let id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        ModelCard::from_config_json_and_dir(id, &content, Some(dir))
    }
}

mod hub_download;

mod operation_progress;
pub use operation_progress::{
    cancel_registered_download, clear_operation_progress_history, recent_operation_progress,
    record_global_operation_progress, register_download_cancellation, subscribe_operation_progress,
    unregister_download_cancellation,
};

/// Returns the static descriptor slice for all [`flm_get::ModelSizeBucket`] filter chips (`L98.B.1`).
#[must_use]
pub const fn list_model_size_buckets() -> &'static [flm_get::ModelSizeBucketDescriptor] {
    flm_get::ModelSizeBucket::all_descriptors()
}

impl crate::app::ChatAppInner {
    /// Resolves a turn-isolated [`InferenceBackend`] for `model_id` without mutating the shared
    /// `BackendRouter.active` slot across concurrent turns.
    #[must_use]
    pub fn backend_for_model(&self, model_id: &str) -> std::sync::Arc<dyn InferenceBackend> {
        self.resolve_turn_tier_backend(model_id)
    }

    /// Constructs a first-class `OsSystemInferenceBackend` (`impl InferenceBackend`) for an OS system model
    /// (`"os/apple-foundation-models"`, `"os/android-gemini-nano"`, `"os/web-prompt-api"`), if matched.
    #[must_use]
    pub fn resolve_os_system_backend(
        &self,
        id_or_slug: &str,
    ) -> Option<std::sync::Arc<dyn InferenceBackend>> {
        let snap = match self.config_service.snapshot() {
            Ok(snap) => snap,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "config snapshot unavailable in resolve_os_system_backend"
                );
                return None;
            }
        };
        let cfg = snap.config;
        let entry = cfg.model_tiers.find_os_system_model(id_or_slug)?;
        let registry =
            std::sync::Arc::clone(crate::os_system_backend::global_os_system_runtime_registry());
        Some(std::sync::Arc::new(
            crate::os_system_backend::OsSystemInferenceBackend::new(entry, registry),
        ))
    }

    /// Resolves a [`crate::remote_transport::RemoteHttpBackend`] for a `[placement].peers` cluster peer model
    /// or a `[model_tiers.remote_models]` cloud endpoint when `id_or_slug` targets a remote endpoint.
    #[must_use]
    pub fn resolve_remote_or_peer_backend(
        &self,
        id_or_slug: &str,
    ) -> Option<std::sync::Arc<dyn InferenceBackend>> {
        let cfg = self.effective_tier_config();
        let trimmed_input = id_or_slug.trim();
        let clean = trimmed_input
            .strip_prefix("cloud:")
            .unwrap_or(trimmed_input)
            .trim();
        if let Some(peer_backend) = self.resolve_cluster_peer_backend(&cfg, clean) {
            return Some(peer_backend);
        }

        if let Some(remote_entry) = cfg.model_tiers.find_remote_model(clean)
            && let Some(rem_http) = self.construct_remote_model_backend(remote_entry, false)
        {
            let dyn_rem: std::sync::Arc<dyn InferenceBackend> = rem_http;
            return Some(dyn_rem);
        }
        None
    }

    fn resolve_cluster_peer_backend(
        &self,
        cfg: &flm_config::FlmConfig,
        id_or_slug: &str,
    ) -> Option<std::sync::Arc<dyn InferenceBackend>> {
        let lower_target = id_or_slug.to_ascii_lowercase();
        let is_present_locally = self.catalogue.try_read().is_ok_and(|cat| {
            cat.get_model(id_or_slug)
                .is_some_and(|e| e.status.is_ready())
        });
        let is_in_active_tier = !cfg
            .model_tiers
            .active
            .active_slots_for_model(id_or_slug)
            .is_empty()
            || !self
                .config
                .agent_config
                .model_tiers
                .active
                .active_slots_for_model(id_or_slug)
                .is_empty();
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
            let peer_prefix = format!("{}/", peer.name.to_ascii_lowercase());
            let is_local_test_peer = base_url.starts_with("http://127.0.0.1")
                || base_url.starts_with("http://localhost")
                || base_url.starts_with("http://[::1]");
            let matched_model = if peer.name.eq_ignore_ascii_case(id_or_slug) {
                Some(id_or_slug.to_owned())
            } else if lower_target.starts_with(&peer_prefix) {
                Some(id_or_slug[peer_prefix.len()..].to_owned())
            } else if !is_present_locally
                && (is_in_active_tier || is_local_test_peer)
                && cfg.model_tiers.find_remote_model(id_or_slug).is_none()
                && !flm_config::is_os_system_model_id(id_or_slug)
            {
                if self.backend_router.caps().execution_path != flm_agent::ExecutionPath::Mock
                    || is_local_test_peer
                {
                    Some(id_or_slug.to_owned())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(remote_model_id) = matched_model {
                let endpoint = if base_url.ends_with("/v1/chat/completions") {
                    base_url.to_owned()
                } else {
                    format!("{base_url}/v1/chat/completions")
                };
                let transport =
                    std::sync::Arc::new(crate::remote_transport::ReqwestTransport::new());
                let mut backend = crate::remote_transport::RemoteHttpBackend::new(
                    endpoint,
                    remote_model_id,
                    transport,
                )
                .with_protocol(crate::remote_providers::ApiProviderProtocol::OpenAiCompatible);
                if let Some(secret_ref) = &peer.token_ref
                    && let Ok(Some(tok)) = secret_ref.resolve()
                    && !tok.trim().is_empty()
                {
                    backend = backend.with_api_key(tok);
                }
                return Some(std::sync::Arc::new(backend));
            }
        }
        None
    }
}
