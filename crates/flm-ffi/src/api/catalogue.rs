//! FFI boundary for live Hugging Face Hub model discovery and hardware fitness evaluation (`search_huggingface_hub`, `evaluate_model_fitness`, `L115.A.2`, `L150.D.2`).
#![forbid(unsafe_code)]

pub use flm_chat::remote_providers::ProbedRemoteModelCapabilities;
pub use flm_common::{
    model_fitness::{
        CLASS_S_STREAMED_MOE_RESIDENT_WEIGHT_BYTES, COMFORTABLE_FIT_UTILIZATION_DENOMINATOR,
        COMFORTABLE_FIT_UTILIZATION_NUMERATOR, DEFAULT_FITNESS_RAM_BUDGET_BYTES,
        FRONTIER_MODEL_WEIGHT_FLOOR_BYTES, FitnessVerdict,
    },
    tiers::{ActiveTierRoster, ModelTierSlot, TurnRoutingDirective, TurnScheduleTrace},
};
use flm_get::{
    DeviceFitSummary, HubClient, HubModalityFilter, HubModelSummary, HubSearchQuery, HubSortOrder,
    ModelSizeBucket,
};
use serde::{Deserialize, Serialize};

pub use crate::names::{
    BYTES_PER_MIB, FIT_BADGE_COMFORTABLE, FIT_BADGE_EXCEEDS_RAM, FIT_BADGE_TIGHT,
};

/// Hardware memory fit verdict derived from [`flm_common::memory_budget::FitPlan::solve`] (`L150.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFitVerdict {
    /// Model fits comfortably within available accelerator/host memory budget (`"Fits comfortably"`).
    Fit,
    /// Model fits with reduced context/chunk/precision or tight memory headroom (`"Tight fit"`).
    Tight,
    /// Model exceeds available device memory budget even at the minimum session floor (`"Exceeds RAM"`).
    Oom,
}

impl ModelFitVerdict {
    /// Returns the canonical UI badge label for this verdict (`"Fits comfortably"`, `"Tight fit"`, `"Exceeds RAM"`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::Fit => FIT_BADGE_COMFORTABLE,
            Self::Tight => FIT_BADGE_TIGHT,
            Self::Oom => FIT_BADGE_EXCEEDS_RAM,
        }
    }
}

/// Input descriptor for evaluating a candidate model's hardware fitness (`L150.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFitnessCandidateDto {
    /// Canonical model identifier (e.g. `"qwen3.5-4b"`).
    pub model_id: String,
    /// Resident weight footprint in bytes (`0` to infer from model specification).
    pub weight_bytes: u64,
    /// Optional transformer hidden layer count from `ModelSpec`.
    pub num_hidden_layers: Option<usize>,
}

/// Hardware fitness evaluation DTO returned by [`evaluate_model_fitness`] (`L150.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFitnessDto {
    /// Canonical model identifier (e.g. `"qwen3.5-4b"`, `"edge0-8b"`, `"qwen3.5-0.8b"`).
    pub model_id: String,
    /// Resolved fit verdict (`Fit`, `Tight`, or `Oom`).
    pub verdict: ModelFitVerdict,
    /// Canonical UI fit badge (`"Fits comfortably"`, `"Tight fit"`, or `"Exceeds RAM"`).
    pub badge_label: String,
    /// Planned context length in tokens from [`flm_common::memory_budget::FitPlan`].
    pub planned_context_len: usize,
    /// Planned prefill chunk size in tokens from [`flm_common::memory_budget::FitPlan`].
    pub planned_prefill_chunk: usize,
    /// Resident weight footprint in bytes.
    pub resident_weight_bytes: u64,
    /// Planned KV + recurrent cache allocation in bytes.
    pub kv_cache_bytes: u64,
    /// Total planned memory footprint in bytes (`resident_weight_bytes + kv_cache_bytes + io_staging_bytes + expert_cache_bytes`).
    pub total_planned_bytes: u64,
    /// Available device memory budget in bytes after host reserve safety margin.
    pub available_budget_bytes: u64,
    /// Shortfall in bytes when `verdict == ModelFitVerdict::Oom` (`0` otherwise).
    pub shortfall_bytes: u64,
    /// Deterministic recommendation rank (`0`-indexed, lower is higher priority for the active RAM budget).
    pub recommendation_rank: u32,
}

impl From<FitnessVerdict> for ModelFitVerdict {
    fn from(v: FitnessVerdict) -> Self {
        match v {
            FitnessVerdict::Fit => Self::Fit,
            FitnessVerdict::Tight => Self::Tight,
            FitnessVerdict::Oom => Self::Oom,
        }
    }
}

/// Evaluates hardware memory fitness for a candidate model using [`flm_common::model_fitness::evaluate_model_fitness`] (`L150.D.2`).
#[must_use]
pub fn evaluate_model_fitness(
    model_id: &str,
    weight_bytes: u64,
    num_hidden_layers: Option<usize>,
    available_ram_bytes: u64,
) -> ModelFitnessDto {
    let trimmed_id = model_id.trim();
    let fit = flm_common::model_fitness::evaluate_model_fitness(
        trimmed_id,
        weight_bytes,
        num_hidden_layers,
        available_ram_bytes,
    );
    let verdict = ModelFitVerdict::from(fit.verdict);
    ModelFitnessDto {
        model_id: trimmed_id.to_owned(),
        verdict,
        badge_label: verdict.badge_label().to_owned(),
        planned_context_len: fit.planned_context_len,
        planned_prefill_chunk: fit.planned_prefill_chunk,
        resident_weight_bytes: fit.resident_weight_bytes,
        kv_cache_bytes: fit.kv_cache_bytes,
        total_planned_bytes: fit.total_planned_bytes,
        available_budget_bytes: fit.available_budget_bytes,
        shortfall_bytes: fit.shortfall_bytes,
        recommendation_rank: 0,
    }
}

struct EvaluatedFitnessCandidate {
    dto: ModelFitnessDto,
    capability_score: u32,
    is_frontier: bool,
}

/// Evaluates and ranks candidate models for `available_ram_bytes` using [`evaluate_model_fitness`] (`L150.D.2`).
#[must_use]
pub fn recommend_models_for_ram_bytes(
    candidates: &[ModelFitnessCandidateDto],
    available_ram_bytes: u64,
) -> Vec<ModelFitnessDto> {
    let mut evaluated: Vec<EvaluatedFitnessCandidate> = candidates
        .iter()
        .map(|cand| {
            let trimmed_id = cand.model_id.trim();
            let fit = flm_common::model_fitness::evaluate_model_fitness(
                trimmed_id,
                cand.weight_bytes,
                cand.num_hidden_layers,
                available_ram_bytes,
            );
            let verdict = ModelFitVerdict::from(fit.verdict);
            let dto = ModelFitnessDto {
                model_id: trimmed_id.to_owned(),
                verdict,
                badge_label: verdict.badge_label().to_owned(),
                planned_context_len: fit.planned_context_len,
                planned_prefill_chunk: fit.planned_prefill_chunk,
                resident_weight_bytes: fit.resident_weight_bytes,
                kv_cache_bytes: fit.kv_cache_bytes,
                total_planned_bytes: fit.total_planned_bytes,
                available_budget_bytes: fit.available_budget_bytes,
                shortfall_bytes: fit.shortfall_bytes,
                recommendation_rank: 0,
            };
            EvaluatedFitnessCandidate {
                dto,
                capability_score: fit.capability_score,
                is_frontier: fit.is_frontier,
            }
        })
        .collect();

    evaluated.sort_by(|a, b| {
        a.dto
            .verdict
            .cmp(&b.dto.verdict)
            .then_with(|| a.is_frontier.cmp(&b.is_frontier))
            .then_with(|| match a.dto.verdict {
                ModelFitVerdict::Fit => b
                    .capability_score
                    .cmp(&a.capability_score)
                    .then_with(|| b.dto.total_planned_bytes.cmp(&a.dto.total_planned_bytes)),
                ModelFitVerdict::Tight | ModelFitVerdict::Oom => a
                    .dto
                    .total_planned_bytes
                    .cmp(&b.dto.total_planned_bytes)
                    .then_with(|| b.capability_score.cmp(&a.capability_score)),
            })
            .then_with(|| a.dto.model_id.cmp(&b.dto.model_id))
    });

    evaluated
        .into_iter()
        .enumerate()
        .map(|(idx, mut item)| {
            item.dto.recommendation_rank = match u32::try_from(idx).as_ref() {
                Ok(&v) => v,
                Err(_overflow) => u32::MAX,
            };
            item.dto
        })
        .collect()
}

/// Query parameters passed from Flutter UI (`ModelHubScreen` / `HfBrowserDownloadCard`) to `flm-get`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSearchQueryDto {
    /// Free-text search query (`&search=...`).
    pub search: Option<String>,
    /// Sort key (`"trending"`, `"stars"`, `"novelty"`, `"downloads"`, `"velocity"`).
    pub sort: String,
    /// Modality filter (`"all"`, `"multimodal"`, `"vision"`, `"audio"`, `"video"`, `"omni"`, `"reasoning"`, `"tools"`).
    pub modality: String,
    /// Parameter count size bucket (`"all"`, `"<1b"`, `"1b-3b"`, `"4b"`, `"8b"`, `"10b-20b"`, `"20b+"`).
    pub size_bucket: String,
    /// Maximum number of models to return (`20` by default).
    pub limit: usize,
    /// Device RAM/VRAM budget in MiB for computing live [`DeviceFitSummary`] badges.
    pub device_budget_mb: u64,
}

impl Default for HubSearchQueryDto {
    fn default() -> Self {
        Self {
            search: None,
            sort: "trending".to_owned(),
            modality: "all".to_owned(),
            size_bucket: "all".to_owned(),
            limit: 20,
            device_budget_mb: DeviceFitSummary::probed_device_budget_mb(),
        }
    }
}

/// Enriched Hugging Face Hub model card DTO returned to Flutter UI (`L115.A.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HubModelSummaryDto {
    /// Canonical repository identifier (`"owner/name"`).
    pub repo_id: String,
    /// Repository owner / organization.
    pub author: String,
    /// Short model name.
    pub model_name: String,
    /// Total download count.
    pub downloads: u64,
    /// Total community stars / likes.
    pub likes: u64,
    /// Activity / trending score.
    pub trending_score: f64,
    /// Formatted parameter count (e.g. `"4.0B"`).
    pub formatted_params: String,
    /// Estimated total disk footprint in bytes.
    pub estimated_disk_bytes: Option<u64>,
    /// ISO-8601 creation timestamp (`createdAt`).
    pub created_at: Option<String>,
    /// True if model supports vision (images).
    pub supports_vision: bool,
    /// True if model supports audio.
    pub supports_audio: bool,
    /// True if model supports video.
    pub supports_video: bool,
    /// True if model supports `<think>` reasoning.
    pub supports_thinking: bool,
    /// True if model supports tool calling.
    pub supports_tools: bool,
    /// Hardware fit badge string (`"Fits in RAM • ~32 tok/s"` or `"Class S MoE • 1.4 GB SlotPool"`).
    pub device_fit_badge: String,
    /// Compatibility badge (`"Supported (qwen3, 4-bit)"`).
    pub compatibility_badge: String,
    /// Whether this repository is a curated official preset.
    pub is_pinned_official: bool,
    /// Closed-form memory fitness evaluation (`Fit`, `Tight`, `Oom`) from [`evaluate_model_fitness`] (`L150.D.2`).
    pub fitness: ModelFitnessDto,
    /// Composite pure-Rust `Optimal` score (`0.0..=100.0`) computed by `flm-get` (`L198.F`).
    pub optimal_score: Option<f64>,
}

impl HubModelSummaryDto {
    /// Converts a [`HubModelSummary`] into a UI-ready [`HubModelSummaryDto`].
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn from_summary(summary: HubModelSummary, device_budget_mb: u64) -> Self {
        let resolved_budget_mb = if device_budget_mb > 0 {
            device_budget_mb
        } else {
            DeviceFitSummary::probed_device_budget_mb()
        };
        let fit = if device_budget_mb > 0 {
            DeviceFitSummary::estimate(
                summary.parameter_count,
                summary.estimated_disk_bytes,
                &summary.repo_id,
                &summary.tags,
                resolved_budget_mb,
            )
        } else {
            summary.device_fit.unwrap_or_else(|| {
                DeviceFitSummary::estimate(
                    summary.parameter_count,
                    summary.estimated_disk_bytes,
                    &summary.repo_id,
                    &summary.tags,
                    resolved_budget_mb,
                )
            })
        };
        let available_ram_bytes = resolved_budget_mb.saturating_mul(BYTES_PER_MIB);
        let weight_bytes = match summary.estimated_disk_bytes.as_ref() {
            Some(&b) => b,
            None => 0,
        };
        let fitness =
            evaluate_model_fitness(&summary.repo_id, weight_bytes, None, available_ram_bytes);
        let optimal_score = summary.optimal_rank.map(|r| r.total_score);
        Self {
            repo_id: summary.repo_id,
            author: summary.author,
            model_name: summary.model_name,
            downloads: summary.downloads,
            likes: summary.likes,
            trending_score: summary.trending_score,
            formatted_params: summary.formatted_params,
            estimated_disk_bytes: summary.estimated_disk_bytes,
            created_at: summary.created_at,
            supports_vision: summary.modalities.supports_vision,
            supports_audio: summary.modalities.supports_audio,
            supports_video: summary.modalities.supports_video,
            supports_thinking: summary.modalities.supports_thinking,
            supports_tools: summary.modalities.supports_tools,
            device_fit_badge: fit.badge(),
            compatibility_badge: summary.compatibility.badge(),
            is_pinned_official: summary.is_pinned_official,
            fitness,
            optimal_score,
        }
    }
}

/// Queries the Hugging Face Hub `/api/models` endpoint (`L115.A.2`).
///
/// Supports sorting (`Trending`, `Stars`, `Novelty`, `Downloads`, `BreakoutVelocity`),
/// modality filtering (`Multimodal`, `Vision`, `Audio`, `Video`, `Omni`), and live device-fit estimation.
///
/// # Errors
/// Returns a string error if query parsing or Hub discovery fails.
pub async fn search_huggingface_hub(
    query: HubSearchQueryDto,
) -> Result<Vec<HubModelSummaryDto>, String> {
    let sort = HubSortOrder::from_cli_str(&query.sort).map_err(|e| e.to_string())?;
    let modality_filter =
        HubModalityFilter::from_cli_str(&query.modality).map_err(|e| e.to_string())?;
    let size_bucket =
        ModelSizeBucket::from_cli_str(&query.size_bucket).map_err(|e| e.to_string())?;
    let max_len = query.limit.max(1);
    let hub_query = HubSearchQuery {
        search: query.search,
        author: None,
        size_bucket,
        modality_filter,
        sort,
        limit: max_len,
        pipeline_tag: None,
        filter_tags: Vec::new(),
        compatible_only: true,
        include_pinned: true,
    };
    let cfg = flm_get::HubClientConfig {
        connect_timeout_secs: crate::names::DEFAULT_HUB_SEARCH_CONNECT_TIMEOUT_SECS,
        request_timeout_ms: Some(crate::names::DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS),
        chunk_idle_timeout_ms: crate::names::DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS,
        max_retries: crate::names::DEFAULT_HUB_SEARCH_MAX_RETRIES,
        retry_backoff_ms: crate::names::DEFAULT_HUB_SEARCH_RETRY_BACKOFF_MS,
        ..Default::default()
    };
    let available_ram_bytes = query.device_budget_mb.saturating_mul(BYTES_PER_MIB);
    let rank_ctx = flm_get::OptimalRankContext::for_ram_budget(
        (available_ram_bytes > 0).then_some(available_ram_bytes),
        flm_get::DEFAULT_CLUSTER_NODE_COUNT,
    );
    let client = HubClient::with_config(cfg);
    let summaries = match client
        .search_models_with_rank_context(&hub_query, &rank_ctx)
        .await
    {
        Ok(list) => list,
        Err(err) => {
            tracing::warn!("search_huggingface_hub falling back to pinned official models: {err}");
            let mut fallback = flm_get::PinnedModelCatalog::official_models();
            let q_norm = hub_query.search.as_deref().map(str::to_ascii_lowercase);
            fallback.retain(|item| {
                size_bucket.matches(item.parameter_count)
                    && modality_filter.matches(&item.modalities)
                    && q_norm.as_ref().is_none_or(|q| {
                        item.repo_id.to_ascii_lowercase().contains(q)
                            || item.tags.iter().any(|t| t.to_ascii_lowercase().contains(q))
                    })
            });
            flm_get::sort_summaries_with_rank_context(&mut fallback, sort, &rank_ctx);
            fallback.truncate(max_len);
            fallback
        }
    };
    let candidates: Vec<ModelFitnessCandidateDto> = summaries
        .iter()
        .map(|s| ModelFitnessCandidateDto {
            model_id: s.repo_id.clone(),
            weight_bytes: match s.estimated_disk_bytes.as_ref() {
                Some(&b) => b,
                None => 0,
            },
            num_hidden_layers: None,
        })
        .collect();
    let ranked = recommend_models_for_ram_bytes(&candidates, available_ram_bytes);
    let rank_by_id: std::collections::HashMap<String, ModelFitnessDto> = ranked
        .into_iter()
        .map(|dto| (dto.model_id.clone(), dto))
        .collect();
    Ok(summaries
        .into_iter()
        .map(|s| {
            let mut dto = HubModelSummaryDto::from_summary(s, query.device_budget_mb);
            if let Some(ranked_fit) = rank_by_id.get(&dto.repo_id) {
                dto.fitness = ranked_fit.clone();
            }
            dto
        })
        .collect())
}

/// DTO for adding or updating a remote/cloud model entry directly in the unified model catalogue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteModelRegistrationDto {
    /// Pre-filled provider preset (`"google"`, `"anthropic"`, `"openai"`, `"mistral"`, `"openrouter"`, `"groq"`, `"deepseek"`, `"flm_serve"`, `"custom"`).
    pub preset: String,
    /// Endpoint URL (if empty, uses `preset.default_endpoint()`).
    pub endpoint_url: String,
    /// Explicit provider model slug configured by the user.
    pub remote_model_id: String,
    /// Optional user-assigned friendly name (defaults to `{host}/{remote_model_id}` if omitted).
    pub display_name: Option<String>,
    /// API key or `env:VAR` reference.
    pub api_key: Option<String>,
    /// Optional context window override (auto-probed from API if `None`).
    pub context_window: Option<u32>,
    /// Optional vision support override.
    pub supports_vision: Option<bool>,
    /// Optional audio support override.
    pub supports_audio: Option<bool>,
    /// Optional video support override.
    pub supports_video: Option<bool>,
    /// Optional tool-calling support override.
    pub supports_tools: Option<bool>,
    /// Optional thinking/reasoning support override.
    pub supports_thinking: Option<bool>,
    /// Optional active cloud tier slot (`"small_cloud"` or `"large_cloud"`) to assign immediately.
    pub assign_active_tier: Option<String>,
    /// Special use-case tags (`"general_chat"`, `"coding"`, `"vision_understanding"`, `"voice_recognition"`, `"speech_synthesis"`, `"image_generation"`).
    pub use_case_tags: Vec<String>,
}

#[flutter_rust_bridge::frb(ignore)]
pub(crate) fn parse_cloud_preset(raw: &str) -> flm_common::tiers::CloudProviderPreset {
    match raw.trim().to_ascii_lowercase().as_str() {
        "google" | "gemini" => flm_common::tiers::CloudProviderPreset::Google,
        "anthropic" | "claude" => flm_common::tiers::CloudProviderPreset::Anthropic,
        "openai" | "gpt" => flm_common::tiers::CloudProviderPreset::OpenAi,
        "mistral" | "pixtral" | "codestral" => flm_common::tiers::CloudProviderPreset::Mistral,
        "openrouter" => flm_common::tiers::CloudProviderPreset::OpenRouter,
        "groq" => flm_common::tiers::CloudProviderPreset::Groq,
        "deepseek" => flm_common::tiers::CloudProviderPreset::DeepSeek,
        "flm_serve" | "flm-serve" | "peer" => flm_common::tiers::CloudProviderPreset::FlmServe,
        _ => flm_common::tiers::CloudProviderPreset::Custom,
    }
}

#[flutter_rust_bridge::frb(ignore)]
fn resolve_probe_secret_if_ref(raw_api_key: Option<String>) -> Option<String> {
    let raw = raw_api_key?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<flm_config::model_tiers::RemoteApiKeyRef>() {
        Ok(parsed_ref) => {
            match crate::state::get_app() {
                Ok(app) => {
                    if let Some(resolved) = app.resolve_secret(trimmed) {
                        return Some(resolved);
                    }
                }
                Err(_uninitialized_app) => {}
            }
            parsed_ref.resolve_with(None)
        }
        Err(_literal_secret) => Some(trimmed.to_owned()),
    }
}

/// Probes a remote/cloud endpoint to auto-discover model capabilities.
///
/// Queries `Google Gemini`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, or `flm-serve`
/// to discover `context_window`, multimodal flags, and suggested cloud tier (`SmallCloud` vs `LargeCloud`).
///
/// # Errors
/// Returns a descriptive error string when `remote_model_id` is empty, the endpoint violates
/// transport or SSRF policy, the live `/models` request fails, or the model cannot be verified.
pub async fn probe_remote_model_endpoint(
    preset: String,
    endpoint_url: String,
    remote_model_id: String,
    api_key: Option<String>,
    custom_display_name: Option<String>,
) -> Result<ProbedRemoteModelCapabilities, String> {
    if remote_model_id.trim().is_empty() {
        return Err("remote_model_id must not be empty".to_owned());
    }
    let parsed_preset = parse_cloud_preset(&preset);
    let resolved_api_key = resolve_probe_secret_if_ref(api_key);
    flm_chat::remote_providers::model_probe::probe_remote_model_capabilities_strict(
        parsed_preset,
        &endpoint_url,
        &remote_model_id,
        resolved_api_key.as_deref(),
        custom_display_name.as_deref(),
    )
    .await
}

/// Registers a remote/cloud model (`Google`, `Anthropic`, `OpenAI`, `Mistral`, etc.) directly in the unified model list.
///
/// # Errors
/// Returns an error string if the tier assignment violates locality rules or persistence fails.
pub async fn add_remote_catalogue_model(dto: RemoteModelRegistrationDto) -> Result<String, String> {
    let app = crate::state::get_app().map_err(|e| e.to_string())?;
    if app.secret_resolver().is_none() {
        app.set_secret_resolver(Some(
            flm_chat::app::secret_vault::build_store_dir_secret_resolver(app.store_dir()),
        ));
    }
    let preset = parse_cloud_preset(&dto.preset);
    let mut entry = flm_config::RemoteModelEntryConfig::from_preset(
        preset,
        &dto.remote_model_id,
        None,
        dto.display_name,
    )
    .map_err(|e| e.to_string())?;
    if !dto.endpoint_url.trim().is_empty() {
        entry.endpoint_url = dto.endpoint_url.trim().to_owned();
    }
    if let Some(ctx) = dto.context_window {
        entry.context_window = Some(ctx);
    }
    if let Some(v) = dto.supports_vision {
        entry.supports_vision = Some(v);
    }
    if let Some(a) = dto.supports_audio {
        entry.supports_audio = Some(a);
    }
    if let Some(vid) = dto.supports_video {
        entry.supports_video = Some(vid);
    }
    if let Some(t) = dto.supports_tools {
        entry.supports_tools = Some(t);
    }
    if let Some(th) = dto.supports_thinking {
        entry.supports_thinking = Some(th);
    }
    if !dto.use_case_tags.is_empty() {
        let mut parsed_tags = std::collections::BTreeSet::new();
        for raw_tag in &dto.use_case_tags {
            parsed_tags.insert(raw_tag.parse::<flm_common::tiers::ModelUseCaseTag>()?);
        }
        entry.use_case_tags = parsed_tags;
    }
    if let Some(raw_secret) = dto.api_key {
        let trimmed = raw_secret.trim();
        if !trimmed.is_empty() {
            match trimmed.parse::<flm_config::model_tiers::RemoteApiKeyRef>() {
                Ok(parsed_ref) => {
                    entry.api_key_ref = Some(parsed_ref);
                }
                Err(_raw_literal) => {
                    let canonical_id = entry.resolved_id();
                    let wire_key =
                        flm_config::model_tiers::remote_model_vault_wire_key(&canonical_id);
                    let vault_path = app
                        .store_dir()
                        .join(flm_config::model_tiers::KEYSTORE_VAULT_FILE_NAME)
                        .to_string_lossy()
                        .into_owned();
                    crate::api::vault::vault_write_secret(
                        vault_path,
                        wire_key.clone(),
                        trimmed.to_owned(),
                        None,
                    )
                    .map_err(|e| e.to_string())?;
                    entry.api_key_ref =
                        Some(flm_config::model_tiers::RemoteApiKeyRef::Vault(wire_key));
                }
            }
        }
    }
    entry.api_key = None;
    let active_slot = match dto
        .assign_active_tier
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(s) => Some(s.parse::<ModelTierSlot>()?),
        None => None,
    };
    app.upsert_remote_catalogue_model(entry, active_slot)
        .await
        .map_err(|e| e.to_string())
}

/// Removes a remote/cloud model entry from `[[model_tiers.remote_models]]` in `agent.toml` / `agent.local.toml`.
///
/// Returns `true` if a matching model entry was found and removed.
///
/// # Errors
/// Returns an error string if `id` is empty, the app is uninitialized, or persisting the updated config fails.
pub async fn remove_remote_catalogue_model(id: String) -> Result<bool, String> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err("remote catalogue model id must not be empty".to_owned());
    }
    let app = crate::state::get_app().map_err(|e| e.to_string())?;
    let canonical_id = app
        .config_snapshot()
        .model_tiers
        .find_remote_model(trimmed)
        .map_or_else(
            || trimmed.to_owned(),
            flm_config::RemoteModelEntryConfig::resolved_id,
        );
    let removed = app
        .remove_remote_catalogue_model(trimmed)
        .await
        .map_err(|e| e.to_string())?;
    let vault_path = app
        .store_dir()
        .join(flm_config::model_tiers::KEYSTORE_VAULT_FILE_NAME)
        .to_string_lossy()
        .into_owned();
    let wire_key = flm_config::model_tiers::remote_model_vault_wire_key(&canonical_id);
    if let Err(err) = crate::api::vault::vault_delete_secret(vault_path, wire_key.clone(), None) {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            wire_key = %wire_key,
            error = %err,
            "failed deleting remote model secret from keystore_vault.enc"
        );
    }
    Ok(removed)
}

/// Enables or disables an on-device OS system model (`os/apple-foundation-models`,
/// `os/android-gemini-nano`, `os/web-prompt-api`) in the unified model catalogue.
///
/// # Errors
/// Returns an error string if `id` is unknown or persisting the updated configuration fails.
pub async fn set_os_system_model_enabled(id: String, enabled: bool) -> Result<bool, String> {
    let app = crate::state::get_app().map_err(|e| e.to_string())?;
    app.set_os_system_catalogue_model_enabled(&id, enabled)
        .await
        .map_err(|e| e.to_string())
}

/// Assigns the single active model for a [`flm_common::tiers::ModelTierSlot`] (`tiny`, `small`, `large`, `small_cloud`, `large_cloud`).
///
/// # Errors
/// Returns an error string if `tier` is unknown or if a remote model is placed in a local tier slot (or vice versa).
pub async fn set_active_tier_model(
    tier: String,
    model_id: Option<String>,
) -> Result<ActiveTierRoster, String> {
    let app = crate::state::get_app().map_err(|e| e.to_string())?;
    let slot = tier.parse::<ModelTierSlot>()?;
    app.assign_active_tier_model(slot, model_id)
        .await
        .map_err(|e| e.to_string())
}

/// Parses a per-turn routing directive from optional CLI/UI override fields (`L116.D.1`).
///
/// # Errors
/// Returns an error string if `pin_tier` or `cloud_policy` is invalid.
pub fn parse_turn_routing_directive(
    cloud_policy: Option<String>,
    pin_model_id: Option<String>,
    pin_tier: Option<String>,
) -> Result<TurnRoutingDirective, String> {
    if let Some(model_id) = pin_model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    {
        drop(cloud_policy);
        drop(pin_tier);
        return Ok(TurnRoutingDirective::PinModel {
            model_id,
            thinking_override: None,
        });
    }
    drop(pin_model_id);
    if let Some(tier_str) = pin_tier.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let tier = tier_str.parse::<ModelTierSlot>()?;
        drop(pin_tier);
        drop(cloud_policy);
        return Ok(TurnRoutingDirective::PinTier {
            tier,
            thinking_override: None,
        });
    }
    drop(pin_tier);
    let policy = match cloud_policy
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some("auto") | None => flm_common::tiers::TurnCloudPolicy::Auto,
        Some("disable_cloud" | "disable-cloud" | "local" | "local_only") => {
            flm_common::tiers::TurnCloudPolicy::DisableCloud
        }
        Some(
            "force_cloud_with_pre_agent"
            | "force-cloud-with-pre-agent"
            | "force_cloud"
            | "force-cloud",
        ) => flm_common::tiers::TurnCloudPolicy::ForceCloudWithPreAgent,
        Some(other) => {
            let err = format!(
                "unknown cloud policy `{other}`; expected `auto`, `disable_cloud`, or `force_cloud_with_pre_agent`"
            );
            drop(cloud_policy);
            return Err(err);
        }
    };
    drop(cloud_policy);
    Ok(TurnRoutingDirective::SmartSchedule {
        cloud_policy: policy,
    })
}

/// Plans and executes the full two-stage Smart Tier Scheduling + Pre-Agent Triage workflow (`L116.D.1`).
///
/// # Errors
/// Returns an error string if directive arguments are invalid or no model is available in any permitted tier slot.
pub async fn schedule_turn_with_pre_agent(
    user_request: String,
    cloud_policy: Option<String>,
    pin_model_id: Option<String>,
    pin_tier: Option<String>,
    estimated_prompt_tokens: usize,
) -> Result<TurnScheduleTrace, String> {
    let app = crate::state::get_app().map_err(|e| e.to_string())?;
    let directive = parse_turn_routing_directive(cloud_policy, pin_model_id, pin_tier)?;
    let plan = app
        .schedule_turn_with_pre_agent(&user_request, directive, estimated_prompt_tokens)
        .await
        .map_err(|e| e.to_string())?;
    Ok(plan.trace)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_candidates() -> Vec<ModelFitnessCandidateDto> {
        vec![
            ModelFitnessCandidateDto {
                model_id: "edge0-35b".to_owned(),
                weight_bytes: 19_250_000_000,
                num_hidden_layers: Some(40),
            },
            ModelFitnessCandidateDto {
                model_id: "edge0-8b".to_owned(),
                weight_bytes: 4_500_000_000,
                num_hidden_layers: Some(32),
            },
            ModelFitnessCandidateDto {
                model_id: "qwen3.5-4b".to_owned(),
                weight_bytes: 2_650_000_000,
                num_hidden_layers: Some(36),
            },
            ModelFitnessCandidateDto {
                model_id: "qwen3-0.6b".to_owned(),
                weight_bytes: 420_000_000,
                num_hidden_layers: Some(28),
            },
        ]
    }

    #[test]
    fn test_evaluate_model_fitness_verdicts_and_badges() {
        let ram_8gb = 8 * 1_024 * 1_024 * 1_024;
        let fit_4b = evaluate_model_fitness("qwen3.5-4b", 2_650_000_000, Some(36), ram_8gb);
        assert_eq!(fit_4b.verdict, ModelFitVerdict::Fit);
        assert_eq!(fit_4b.badge_label, FIT_BADGE_COMFORTABLE);
        assert_eq!(fit_4b.shortfall_bytes, 0);

        let tight_8b = evaluate_model_fitness("edge0-8b", 4_500_000_000, Some(32), ram_8gb);
        assert_eq!(tight_8b.verdict, ModelFitVerdict::Tight);
        assert_eq!(tight_8b.badge_label, FIT_BADGE_TIGHT);

        // Class S Streamed MoE (`edge0-35b`) streams experts with a 3.1 GB resident spine + SlotPool on 8 GiB phones (`Tight fit`),
        // while exceeding RAM on ultra-low 3.5 GiB devices (`Exceeds RAM`).
        let streamed_35b = evaluate_model_fitness("edge0-35b", 19_250_000_000, Some(40), ram_8gb);
        assert_eq!(streamed_35b.verdict, ModelFitVerdict::Tight);
        assert_eq!(streamed_35b.badge_label, FIT_BADGE_TIGHT);
        assert_eq!(streamed_35b.shortfall_bytes, 0);

        let ram_3_5gb = 3_500 * BYTES_PER_MIB;
        let oom_35b = evaluate_model_fitness("edge0-35b", 19_250_000_000, Some(40), ram_3_5gb);
        assert_eq!(oom_35b.verdict, ModelFitVerdict::Oom);
        assert_eq!(oom_35b.badge_label, FIT_BADGE_EXCEEDS_RAM);
        assert!(oom_35b.shortfall_bytes > 0);
    }

    #[test]
    fn test_recommend_models_for_ram_bytes_across_hardware_tiers() {
        let candidates = standard_candidates();

        let low_ram = 4 * 1_024 * 1_024 * 1_024;
        let low_ranked = recommend_models_for_ram_bytes(&candidates, low_ram);
        assert_eq!(low_ranked[0].model_id, "qwen3-0.6b");
        assert_eq!(low_ranked[0].verdict, ModelFitVerdict::Fit);
        assert!(
            low_ranked
                .iter()
                .any(|m| m.model_id == "edge0-8b" && m.verdict == ModelFitVerdict::Oom)
        );

        let mid_ram = 8 * 1_024 * 1_024 * 1_024;
        let mid_ranked = recommend_models_for_ram_bytes(&candidates, mid_ram);
        assert_eq!(mid_ranked[0].model_id, "qwen3.5-4b");
        assert_eq!(mid_ranked[0].verdict, ModelFitVerdict::Fit);

        let high_ram = 16 * 1_024 * 1_024 * 1_024;
        let high_ranked = recommend_models_for_ram_bytes(&candidates, high_ram);
        assert_eq!(high_ranked[0].model_id, "edge0-8b");
        assert_eq!(high_ranked[0].verdict, ModelFitVerdict::Fit);
    }
}
