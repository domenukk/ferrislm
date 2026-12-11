//! Flm specific capabilities and SSE stats endpoints.
//!
//! Enforces `docs/design/serve.md` §16.2 and TODO L14.13: `GET /v1/flm/capabilities` and `GET /v1/flm/stats` (SSE).

#![forbid(unsafe_code)]

use std::{convert::Infallible, sync::Arc, time::Duration};

use axum::{
    extract::State,
    response::{
        Json,
        sse::{Event, KeepAlive, Sse},
    },
};
use flm_chat::StatsFrame;
use futures::stream;

use crate::{
    api::tool_dto::{CapabilitiesResponse, LayerRangeCapabilitiesInfo},
    state::AppState,
};

/// Handle `GET /v1/flm/capabilities` requests.
pub async fn handle_capabilities(State(state): State<Arc<AppState>>) -> Json<CapabilitiesResponse> {
    let backend = &state.backend;
    let worker_info = backend
        .layer_range_executor()
        .and_then(|exec| exec.worker_info())
        .or_else(|| {
            backend
                .strata_layer_range_worker()
                .map(|worker| worker.worker_info())
        });
    let layer_range_info = worker_info.map(|info| LayerRangeCapabilitiesInfo {
        start_layer: info.start_layer,
        end_layer: info.end_layer,
        active_layer_weight_bytes: info.active_layer_weight_bytes,
        active_sessions: info.active_sessions,
        max_sessions: info.max_sessions,
        gpu_enabled: info.gpu_enabled,
        max_ring_hops: crate::api::layer_range::MAX_RING_HOPS,
    });
    let free_disk_bytes = state
        .config
        .free_disk_bytes_override
        .or_else(|| probe_capabilities_free_disk_bytes(&state));
    Json(CapabilitiesResponse {
        model: backend.model_name().to_owned(),
        supports_reasoning: backend.supports_reasoning(),
        supports_tools: backend.supports_tools(),
        constrained_decoding: backend.has_constrained_decoding(),
        max_context_length: backend.max_context_length(),
        quantization: backend.quantization_method().to_owned(),
        device: backend.device_info(),
        free_disk_bytes,
        max_storage_binding_bytes: state.config.max_storage_binding_bytes_snapshot(),
        load_crash_cap: state.config.load_crash_cap_snapshot(),
        layer_range_info,
        device_power: state.config.device_power_snapshot(),
    })
}

fn probe_capabilities_free_disk_bytes(state: &AppState) -> Option<u64> {
    let probe_root = match state.config.workspace_root {
        Some(ref root) => root.clone(),
        None => match std::env::current_dir() {
            Ok(cwd) => cwd,
            Err(err) => {
                tracing::trace!(error = %err, "skipping free_disk_bytes probe without cwd");
                return None;
            }
        },
    };
    flm_common::host_os::probe_in_process_disk_space_bytes(&probe_root).map(|d| d.free_bytes)
}

fn f64_metric_to_f32(val: f64) -> f32 {
    const METRIC_ROUND_SCALE: f32 = 100.0;
    let Ok(finite) = flm_config::sampling::FiniteF64::new(val) else {
        return 0.0;
    };
    let v = finite.as_f32();
    (v * METRIC_ROUND_SCALE).round() / METRIC_ROUND_SCALE
}

fn build_stats_frame(st: &AppState) -> StatsFrame {
    StatsFrame {
        tokens_per_second: f64_metric_to_f32(st.live_tokens_per_second()),
        ttft_ms: f64_metric_to_f32(st.live_ttft_ms()),
        inter_token_latency_ms: f64_metric_to_f32(st.live_inter_token_latency_ms()),
        active_sessions: st.active_requests_count(),
        queue_depth: st.queue_depth(),
        ..Default::default()
    }
}

/// Query parameters for `GET /v1/flm/stats`.
#[derive(Debug, Default, serde::Deserialize)]
pub struct StatsQuery {
    /// Optional stream flag (`"false"` or `"0"` returns a single JSON `StatsFrame`).
    #[serde(default)]
    pub stream: Option<String>,
}

/// Handle `GET /v1/flm/stats` SSE stream requests (or one-shot JSON when `?stream=false`).
pub async fn handle_stats(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(params): axum::extract::Query<StatsQuery>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if params
        .stream
        .as_deref()
        .is_some_and(|v| matches!(v.trim(), "false" | "0"))
    {
        return Json(build_stats_frame(&state)).into_response();
    }
    let interval = Duration::from_secs_f64(1.0 / f64::from(state.config.stats_hz.max(1)));
    let state_clone = Arc::clone(&state);
    let stream = stream::unfold((true, state_clone), move |(is_first, st)| async move {
        if !is_first {
            tokio::time::sleep(interval).await;
        }
        let frame = build_stats_frame(&st);
        let json = match serde_json::to_string(&frame) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("Failed to serialize StatsFrame JSON: {e}");
                "{}".to_owned()
            }
        };
        Some((
            Ok::<Event, Infallible>(Event::default().data(json)),
            (false, st),
        ))
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Handle `GET /v1/flm/quotas` requests returning per-token policies and live token usage.
pub async fn handle_quotas(
    State(state): State<Arc<AppState>>,
) -> Json<crate::quota::QuotasOverviewResponse> {
    let default_ring = crate::auth_keys::ApiKeyRing::default();
    let ring = state.key_ring().unwrap_or(&default_ring);
    Json(state.quota_tracker.snapshot(ring))
}

pub use crate::api::flm_workspace::{
    RunScriptRequest, RunScriptResponse, WorkspaceDirEntryDto, WorkspaceListDirResponse,
    WorkspacePathRequest, WorkspaceReadFileResponse, WorkspaceRootsResponse,
    WorkspaceWriteFileResponse, client_allows_mcp_or_scripts, effective_workspace_root,
    handle_run_script, handle_workspace_list_dir, handle_workspace_read_file,
    handle_workspace_roots, handle_workspace_write_file, resolve_contained_workspace_path,
    workspace_list_dir, workspace_read_file, workspace_write_file,
};

/// Union item representing either a persisted [`flm_chat::scripts::ScheduledScriptTask`] or an active [`flm_agent::durable::DurableTimerRecord`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum ScheduledTaskItemDto {
    /// Persisted scheduled workspace/Python script task.
    ScriptTask(flm_chat::scripts::ScheduledScriptTask),
    /// Active durable timer record from the execution context timer wheel.
    TimerRecord(flm_agent::durable::DurableTimerRecord),
}

/// Response payload for `GET /v1/flm/scripts/tasks` (`L113.D.3`).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ScheduledTasksListResponse {
    /// Scheduled tasks and active timer wheel records.
    pub tasks: Vec<ScheduledTaskItemDto>,
}

/// Handle `GET /v1/flm/scripts/tasks` (`L113.D.3`).
pub async fn handle_list_scheduled_tasks(
    State(state): State<Arc<AppState>>,
) -> Json<ScheduledTasksListResponse> {
    let mut tasks = Vec::new();
    let store_dir = match &state.trajectory_store {
        crate::state::TrajectoryStoreAttachment::Attached(app) => app.store_dir().to_path_buf(),
        crate::state::TrajectoryStoreAttachment::NotAttached => {
            match effective_workspace_root(&state) {
                Some(ws) => ws.join(".ferrislm"),
                None => return Json(ScheduledTasksListResponse { tasks }),
            }
        }
    };
    if store_dir.is_dir() {
        match flm_chat::scripts::ScriptScheduler::open(&store_dir) {
            Ok(scheduler) => {
                for task in scheduler.list() {
                    tasks.push(ScheduledTaskItemDto::ScriptTask(task));
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, dir = %store_dir.display(), "Failed opening ScriptScheduler in handle_list_scheduled_tasks");
            }
        }
    }
    if let crate::state::TrajectoryStoreAttachment::Attached(app) = &state.trajectory_store {
        for timer in app.inner().execution_context.timer_wheel.list_timers() {
            tasks.push(ScheduledTaskItemDto::TimerRecord(timer));
        }
    }
    Json(ScheduledTasksListResponse { tasks })
}

/// Query parameters for `GET /v1/flm/hub/search` (`L115.A.2`).
#[derive(Debug, Default, serde::Deserialize)]
pub struct HubSearchHttpQuery {
    /// Free-text query (`?search=...` or `?query=...`).
    #[serde(default, alias = "query")]
    pub search: Option<String>,
    /// Author filter (`?author=...`).
    #[serde(default)]
    pub author: Option<String>,
    /// Sort order (`trending`, `downloads`, `likes`, `stars`, `novelty`, `velocity`).
    #[serde(default)]
    pub sort: Option<String>,
    /// Modality filter (`all`, `multimodal`, `vision`, `audio`, `video`, `omni`, `reasoning`, `tools`).
    #[serde(default)]
    pub modality: Option<String>,
    /// Size bucket (`all`, `<1b`, `1b-3b`, `4b`, `8b`, `10b-20b`, `20b+`).
    #[serde(default, alias = "size_bucket")]
    pub size: Option<String>,
    /// Result count limit (`1..=100`).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Filter out incompatible models (`default = true`).
    #[serde(default)]
    pub compatible_only: Option<bool>,
}

/// Handle `GET /v1/flm/hub/search` (`L115.A.2`).
///
/// Queries `flm_get::HubClient::search_models` with bounded timeouts and falls back to
/// `flm_get::PinnedModelCatalog::official_models` when offline.
pub async fn handle_hub_search(
    axum::extract::Query(params): axum::extract::Query<HubSearchHttpQuery>,
) -> Json<Vec<flm_get::HubModelSummary>> {
    let sort = match params.sort.as_deref() {
        Some(s) => match flm_get::HubSortOrder::from_cli_str(s) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(raw = %s, error = %err, "invalid sort order in hub search; using default");
                flm_get::HubSortOrder::Trending
            }
        },
        None => flm_get::HubSortOrder::Trending,
    };
    let modality_filter = match params.modality.as_deref() {
        Some(m) => match flm_get::HubModalityFilter::from_cli_str(m) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(raw = %m, error = %err, "invalid modality filter in hub search; using default");
                flm_get::HubModalityFilter::All
            }
        },
        None => flm_get::HubModalityFilter::All,
    };
    let size_bucket = match params.size.as_deref() {
        Some(b) => match flm_get::ModelSizeBucket::from_cli_str(b) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(raw = %b, error = %err, "invalid size bucket in hub search; using default");
                flm_get::ModelSizeBucket::All
            }
        },
        None => flm_get::ModelSizeBucket::All,
    };
    let max_len = params.limit.unwrap_or(24).clamp(1, 100);
    let compatible_only = matches!(params.compatible_only, Some(true) | None);
    let query = flm_get::HubSearchQuery {
        search: params
            .search
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        author: params
            .author
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        size_bucket,
        modality_filter,
        sort,
        limit: max_len,
        pipeline_tag: None,
        filter_tags: Vec::new(),
        compatible_only,
        include_pinned: true,
    };
    let cfg = flm_get::HubClientConfig {
        connect_timeout_secs: 4,
        request_timeout_ms: Some(6_000),
        max_retries: 1,
        ..flm_get::HubClientConfig::default()
    };
    let client = flm_get::HubClient::with_config(cfg);
    let summaries = match client.search_models(&query).await {
        Ok(list) => list,
        Err(err) => {
            tracing::warn!("handle_hub_search falling back to pinned official models: {err}");
            let mut fallback = flm_get::PinnedModelCatalog::official_models();
            let q_norm = query.search.as_deref().map(str::to_ascii_lowercase);
            let a_norm = query.author.as_deref().map(str::to_ascii_lowercase);
            fallback.retain(|item| {
                size_bucket.matches(item.parameter_count)
                    && modality_filter.matches(&item.modalities)
                    && (!compatible_only || item.compatibility.is_compatible())
                    && q_norm.as_ref().is_none_or(|q| {
                        item.repo_id.to_ascii_lowercase().contains(q)
                            || item.tags.iter().any(|t| t.to_ascii_lowercase().contains(q))
                    })
                    && a_norm
                        .as_ref()
                        .is_none_or(|a| item.author.to_ascii_lowercase().contains(a))
            });
            fallback.truncate(max_len);
            fallback
        }
    };
    Json(summaries)
}

/// Default TTL in seconds for the `GET /v1/flm/recommendations` SWR cache (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
pub const RECOMMENDATIONS_CACHE_FRESH_TTL_SECS: u64 = 60;

/// Single device-fit model recommendation returned by `GET /v1/flm/recommendations` (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelRecommendationItem {
    /// Model repository identifier (`org/name`).
    pub repo_id: String,
    /// Approximate parameter count (`B`).
    pub parameter_count: u64,
    /// Closed-form [`flm_common::memory_budget::FitStatus`] evaluated against the host/query memory budget.
    pub fit_status: flm_common::memory_budget::FitStatus,
    /// Fitted context length in tokens returned by [`flm_common::memory_budget::FitPlan::solve`].
    pub fitted_context_len: usize,
    /// Fitted prefill chunk size in tokens returned by [`flm_common::memory_budget::FitPlan::solve`].
    pub fitted_prefill_chunk: usize,
    /// Total planned footprint in bytes for the fitted configuration.
    pub total_planned_bytes: u64,
    /// Available memory budget in bytes used for fitting.
    pub available_bytes: u64,
    /// Estimated Q4 weight size in bytes from [`flm_get::DeviceFitSummary`].
    pub estimated_q4_bytes: u64,
    /// Supported modalities (e.g. `["text"]`, `["text", "vision"]`).
    pub modalities: Vec<String>,
    /// Model tags from the catalog.
    pub tags: Vec<String>,
}

/// Response payload for `GET /v1/flm/recommendations` (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RecommendationsResponse {
    /// Ranked model recommendations ordered `Fits` < `FitsReduced` < `DoesNotFit`.
    pub recommendations: Vec<ModelRecommendationItem>,
    /// Available memory budget in bytes evaluated for these recommendations.
    pub available_budget_bytes: u64,
    /// Target context length in tokens requested before step-down.
    pub target_context_len: usize,
    /// Cache status for this response (`"miss"`, `"fresh"`, `"stale_revalidated"`, or `"refreshed"`).
    pub cache_status: String,
    /// Unix timestamp in milliseconds when the recommendation snapshot was computed.
    pub computed_at_ms: u64,
}

/// Query parameters for `GET /v1/flm/recommendations` (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct RecommendationsQuery {
    /// Optional explicit available memory budget in bytes (overrides host `DeviceProfile` probe for deterministic evaluation).
    #[serde(default)]
    pub available_budget_bytes: Option<u64>,
    /// Optional target context length in tokens (`default = 8192`).
    #[serde(default)]
    pub target_context_len: Option<usize>,
    /// Force synchronous cache invalidation and recomputation when `true`.
    #[serde(default)]
    pub refresh: Option<bool>,
    /// Optional result count limit (`1..=50`).
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone)]
struct SwrCacheEntry {
    response: RecommendationsResponse,
    computed_at: std::time::Instant,
    force_stale: bool,
}

/// Stale-while-revalidate (SWR) in-memory cache for `GET /v1/flm/recommendations` (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
#[derive(Debug, Default)]
pub struct RecommendationsSwrCache {
    entries: std::sync::Mutex<std::collections::HashMap<(u64, usize), SwrCacheEntry>>,
}

static RECOMMENDATIONS_CACHES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<u64, Arc<RecommendationsSwrCache>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Retrieve or initialize the [`RecommendationsSwrCache`] associated with `state`.
#[must_use]
pub fn recommendations_cache_for_state(state: &Arc<AppState>) -> Arc<RecommendationsSwrCache> {
    let key = state.state_id();
    let mut guard = RECOMMENDATIONS_CACHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        guard
            .entry(key)
            .or_insert_with(|| Arc::new(RecommendationsSwrCache::default())),
    )
}

pub(crate) fn remove_recommendations_cache_for_state_id(state_id: u64) {
    RECOMMENDATIONS_CACHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&state_id);
}

/// Mark all cached entries in `state`'s [`RecommendationsSwrCache`] as stale so the next request triggers SWR revalidation (`L137.F.2`).
pub fn mark_recommendations_cache_stale_for_state(state: &Arc<AppState>) {
    let cache = recommendations_cache_for_state(state);
    let mut guard = cache
        .entries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for entry in guard.values_mut() {
        entry.force_stale = true;
    }
}

/// Clear all cached entries in `state`'s [`RecommendationsSwrCache`] (`L137.F.2`).
pub fn clear_recommendations_cache_for_state(state: &Arc<AppState>) {
    let cache = recommendations_cache_for_state(state);
    cache
        .entries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

const fn fit_status_rank(status: &flm_common::memory_budget::FitStatus) -> u8 {
    match status {
        flm_common::memory_budget::FitStatus::Fits => 0,
        flm_common::memory_budget::FitStatus::FitsReduced { .. } => 1,
        flm_common::memory_budget::FitStatus::DoesNotFit { .. } => 2,
    }
}

fn build_synthetic_spec_for_recommendation(
    param_count: u64,
    target_context_len: usize,
) -> flm_common::spec::ModelSpec {
    use flm_common::{
        plan::{AttentionKind, LayerPlan, MlpKind},
        spec::{
            ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaRopeMode,
            GqaSpec, MlpSpec, ModelSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
            RopeScaling, RopeSpec, RopeStyle,
        },
        types::{HeadCount, LayerIdx},
    };

    let (num_layers, hidden_size, num_heads, num_kv_heads) = if param_count <= 2_000_000_000 {
        (24, 2048, 16, 4)
    } else if param_count <= 9_000_000_000 {
        (32, 4096, 32, 8)
    } else if param_count <= 35_000_000_000 {
        (48, 5120, 40, 8)
    } else {
        (80, 8192, 64, 8)
    };
    let intermediate_size = hidden_size * 3;
    let dims = Dims {
        hidden_size,
        vocab_size: 32_000,
        num_hidden_layers: num_layers,
        max_position_embeddings: target_context_len.max(4096),
        tie_word_embeddings: false,
    };
    let attention = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_heads),
        kv_heads: HeadCount::new(num_kv_heads),
        head_dim: 128,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: GqaRopeMode::Rotary,
    });
    let mlp = MlpSpec::Dense(DenseMlpSpec {
        intermediate: intermediate_size,
        act: ActKind::Swiglu,
    });
    let rope = RopeSpec {
        theta: 10_000.0,
        style: RopeStyle::Neox,
        partial_rotary_factor: 1.0,
        scaling: RopeScaling::None,
    };
    let norm = NormSpec {
        eps: 1e-5,
        kind: NormKind::RmsNorm,
    };
    let layers = (0..num_layers)
        .map(|i| {
            LayerPlan::new(
                LayerIdx::new(i),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Dense,
                CfgIdx::new(0),
            )
        })
        .collect();
    ModelSpec {
        arch: ArchId::LLAMA,
        dims,
        layers,
        attn_cfgs: vec![attention],
        mlp_cfgs: vec![mlp],
        rope,
        norm,
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    }
}

fn build_recommendation_item(
    model: flm_get::HubModelSummary,
    profile: &flm_common::policy::DeviceProfile,
    budget_mb: u64,
    target_context_len: usize,
) -> ModelRecommendationItem {
    let param_count = model.parameter_count.unwrap_or(8_000_000_000);
    let fit_summary = flm_get::DeviceFitSummary::estimate(
        model.parameter_count,
        model.estimated_disk_bytes,
        &model.repo_id,
        &model.tags,
        budget_mb,
    );
    let estimated_q4_bytes = match fit_summary {
        flm_get::DeviceFitSummary::ClassADenseResident {
            required_ram_mb, ..
        }
        | flm_get::DeviceFitSummary::ExceedsBudget {
            required_ram_mb, ..
        } => model.estimated_disk_bytes.unwrap_or_else(|| {
            required_ram_mb
                .saturating_sub(512)
                .saturating_mul(1024 * 1024)
        }),
        flm_get::DeviceFitSummary::ClassSStreamedMoe { slot_pool_mb, .. } => model
            .estimated_disk_bytes
            .unwrap_or_else(|| slot_pool_mb.saturating_mul(1024 * 1024)),
    };
    let spec = build_synthetic_spec_for_recommendation(param_count, target_context_len);
    let mut fit_target = flm_common::memory_budget::FitTarget::for_model(&spec);
    fit_target.target_context_len = target_context_len;
    fit_target.resident_weight_bytes = estimated_q4_bytes;
    let plan = flm_common::memory_budget::FitPlan::solve(profile, &spec, &fit_target);

    let mut modalities = vec!["text".to_owned()];
    if model.modalities.supports_vision {
        modalities.push("vision".to_owned());
    }
    if model.modalities.supports_audio {
        modalities.push("audio".to_owned());
    }
    if model.modalities.supports_video {
        modalities.push("video".to_owned());
    }
    if model.modalities.supports_audio_out {
        modalities.push("audio_out".to_owned());
    }
    if model.modalities.supports_image_out {
        modalities.push("image_out".to_owned());
    }

    ModelRecommendationItem {
        repo_id: model.repo_id,
        parameter_count: param_count,
        fit_status: plan.status,
        fitted_context_len: plan.context_len,
        fitted_prefill_chunk: plan.prefill_chunk,
        total_planned_bytes: plan.total_planned_bytes,
        available_bytes: plan.available_bytes,
        estimated_q4_bytes,
        modalities,
        tags: model.tags,
    }
}

const CURATED_FALLBACK_REPOS: [(&str, u64); 5] = [
    (flm_get::constants::ALIAS_REPO_QWEN35_0_8B, 800_000_000),
    (flm_get::constants::ALIAS_REPO_QWEN35_2B, 2_000_000_000),
    (flm_get::constants::ALIAS_REPO_QWEN35_4B, 4_000_000_000),
    (flm_get::constants::ALIAS_REPO_8B, 8_000_000_000),
    (flm_get::constants::ALIAS_REPO_35B, 35_000_000_000),
];
const ARCH_FALLBACK_TAG: &str = "qwen3_5";
const QUANT_4BIT_HINT: &str = "4-bit";
const DOMAIN_FALLBACK_SEP: char = '/';

fn default_curated_recommendation_candidates() -> Vec<flm_get::HubModelSummary> {
    CURATED_FALLBACK_REPOS
        .into_iter()
        .map(|(repo, params)| {
            let (author, model_name) = repo.split_once(DOMAIN_FALLBACK_SEP).unwrap_or(("", repo));
            flm_get::HubModelSummary {
                repo_id: repo.to_owned(),
                author: author.to_owned(),
                model_name: model_name.to_owned(),
                downloads: 0,
                likes: 0,
                trending_score: 0.0,
                parameter_count: Some(params),
                formatted_params: flm_get::format_parameter_count(Some(params)),
                estimated_disk_bytes: None,
                quantization_hint: Some(QUANT_4BIT_HINT.to_owned()),
                pipeline_tag: None,
                tags: Vec::new(),
                last_modified: None,
                created_at: None,
                modalities: flm_get::ModelModalityCapabilities::from_metadata(model_name, repo),
                device_fit: None,
                is_pinned_official: author
                    .eq_ignore_ascii_case(flm_get::constants::DEFAULT_HF_OWNER),
                compatibility: flm_get::FlmCompatibilityVerdict::SupportedQuantized {
                    arch: ARCH_FALLBACK_TAG.to_owned(),
                    bits: 4,
                },
                optimal_rank: None,
                repo_access: flm_get::HubRepoAccessMetadata::default(),
            }
        })
        .collect()
}

fn compute_recommendations_snapshot(
    state: &Arc<AppState>,
    available_budget_bytes: u64,
    target_context_len: usize,
    limit: usize,
    cache_status: &str,
) -> RecommendationsResponse {
    let mut profile = flm_common::policy::DeviceProfile::default();
    profile.memory.architecture = if state.backend.unified_memory() {
        flm_common::policy::MemoryArchitecture::Unified
    } else {
        flm_common::policy::MemoryArchitecture::Discrete
    };
    profile.memory.total_ram_bytes = available_budget_bytes;
    profile.memory.available_budget_bytes = available_budget_bytes;
    profile.memory.device_local_budget_bytes = available_budget_bytes;
    profile.memory.reclaimable_breakdown = None;

    let mut catalog = flm_get::PinnedModelCatalog::official_models();
    if catalog.is_empty() {
        catalog = default_curated_recommendation_candidates();
    }
    let budget_mb = available_budget_bytes.div_euclid(1024 * 1024).max(1024);

    let mut items: Vec<ModelRecommendationItem> = catalog
        .into_iter()
        .map(|model| build_recommendation_item(model, &profile, budget_mb, target_context_len))
        .collect();

    items.sort_by(|a, b| {
        fit_status_rank(&a.fit_status)
            .cmp(&fit_status_rank(&b.fit_status))
            .then_with(|| b.fitted_context_len.cmp(&a.fitted_context_len))
            .then_with(|| b.parameter_count.cmp(&a.parameter_count))
    });
    items.truncate(limit);

    let computed_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| {
            d.as_secs()
                .saturating_mul(1000)
                .saturating_add(u64::from(d.subsec_millis()))
        });

    RecommendationsResponse {
        recommendations: items,
        available_budget_bytes,
        target_context_len,
        cache_status: cache_status.to_owned(),
        computed_at_ms,
    }
}

const RECOMMENDATIONS_HUB_SEED_TIMEOUT_SECS: u64 = 2;

async fn ensure_recommendations_catalog_seeded(force_refresh: bool) {
    if !force_refresh && !flm_get::PinnedModelCatalog::official_models().is_empty() {
        return;
    }
    let query = flm_get::HubSearchQuery::default();
    let client = flm_get::HubClient::new();
    match tokio::time::timeout(
        Duration::from_secs(RECOMMENDATIONS_HUB_SEED_TIMEOUT_SECS),
        client.search_models(&query),
    )
    .await
    {
        Ok(Ok(discovered)) => {
            flm_get::PinnedModelCatalog::record_discovered_models(&discovered);
        }
        Ok(Err(err)) => {
            tracing::debug!(error = %err, "Hub recommendations discovery skipped or offline");
        }
        Err(_elapsed) => {
            tracing::debug!("Hub recommendations discovery timed out; using cached catalog");
        }
    }
}

/// Handle `GET /v1/flm/recommendations` (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
///
/// Ranks candidate models by [`flm_common::memory_budget::FitStatus`] (`Fits` < `FitsReduced` < `DoesNotFit`)
/// using [`flm_common::memory_budget::FitPlan::solve`] and caches results in a stale-while-revalidate
/// in-memory cache.
pub async fn handle_recommendations(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(query): axum::extract::Query<RecommendationsQuery>,
) -> Json<RecommendationsResponse> {
    let default_budget = 8 * 1024 * 1024 * 1024_u64;
    let available_budget_bytes = query.available_budget_bytes.unwrap_or(default_budget);
    let target_context_len = query.target_context_len.unwrap_or(8192).max(512);
    let limit = query.limit.unwrap_or(50).clamp(1, 100);
    let force_refresh = query.refresh.is_some_and(|b| b);

    ensure_recommendations_catalog_seeded(force_refresh).await;

    let cache = recommendations_cache_for_state(&state);
    let cache_key = (available_budget_bytes, target_context_len);

    if !force_refresh {
        let cached_opt = {
            let guard = cache
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get(&cache_key).cloned()
        };
        if let Some(entry) = cached_opt {
            let is_stale = entry.force_stale
                || entry.computed_at.elapsed()
                    >= Duration::from_secs(RECOMMENDATIONS_CACHE_FRESH_TTL_SECS);
            if !is_stale {
                let mut resp = entry.response;
                resp.recommendations.truncate(limit);
                "fresh".clone_into(&mut resp.cache_status);
                return Json(resp);
            }
            // Stale-while-revalidate: serve cached response immediately while refreshing cache entry.
            let refreshed = compute_recommendations_snapshot(
                &state,
                available_budget_bytes,
                target_context_len,
                50,
                "fresh",
            );
            {
                let mut guard = cache
                    .entries
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.insert(
                    cache_key,
                    SwrCacheEntry {
                        response: refreshed,
                        computed_at: std::time::Instant::now(),
                        force_stale: false,
                    },
                );
            }
            let mut stale_resp = entry.response;
            stale_resp.recommendations.truncate(limit);
            "stale_revalidated".clone_into(&mut stale_resp.cache_status);
            return Json(stale_resp);
        }
    }

    let status_label = if force_refresh { "refreshed" } else { "miss" };
    let full_snapshot = compute_recommendations_snapshot(
        &state,
        available_budget_bytes,
        target_context_len,
        50,
        status_label,
    );
    {
        let mut guard = cache
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(
            cache_key,
            SwrCacheEntry {
                response: full_snapshot.clone(),
                computed_at: std::time::Instant::now(),
                force_stale: false,
            },
        );
    }
    let mut out = full_snapshot;
    out.recommendations.truncate(limit);
    Json(out)
}

pub use crate::api::flm_slash::{
    self, ForkConversationRequest, ForkConversationResponse, RemoteSlashCommandOutcomeDto,
    SlashCommandRequest, handle_fork_conversation, handle_slash_command,
};
