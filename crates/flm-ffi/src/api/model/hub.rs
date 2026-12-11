#![forbid(unsafe_code)]
//! Hugging Face Model Hub search, size bucket, and info sheet DTO derivation API.

use flm_chat::ChatError;
use flm_get::constants::{DEFAULT_HF_BASE_URL, ENV_HF_ENDPOINT, ENV_HF_TOKEN};

use crate::{
    api::{
        catalogue::HubModelSummaryDto,
        dto::{
            HubSearchRequestDto, HubSortOrderDto, ModelSizeBucketDescriptorDto, ModelSizeBucketDto,
        },
    },
    names::{
        BUCKET_ID_1B_3B, BUCKET_ID_3B_5B, BUCKET_ID_7B_10B, BUCKET_ID_10B_20B, BUCKET_ID_OVER_20B,
        BUCKET_ID_SUB_1B, DEFAULT_ARCH_TRANSFORMER, DEFAULT_HUB_SEARCH_CONNECT_TIMEOUT_SECS,
        DEFAULT_HUB_SEARCH_MAX_RETRIES, DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS,
        DEFAULT_HUB_SEARCH_RETRY_BACKOFF_MS, TARGET_FLM_FFI, UNKNOWN_PARAMS_LABEL,
    },
    state::run_boundary_async,
};

/// FFI error alias shared by Hub and model inspection endpoints.
#[flutter_rust_bridge::frb(ignore)]
pub type FfiError = ChatError;

/// Returns the canonical parameter-count size buckets (`All`, `<1B`, `1B–3B`, `4B (3B–5B)`, `8B (7B–10B)`, `10B–20B`, `20B+`) (`L98.C.1`).
#[must_use]
pub fn list_model_size_buckets() -> Vec<ModelSizeBucketDescriptorDto> {
    flm_get::ModelSizeBucket::all_descriptors()
        .iter()
        .filter_map(|desc| {
            let (bucket, id) = match desc.bucket {
                flm_get::ModelSizeBucket::All => (ModelSizeBucketDto::All, desc.id),
                flm_get::ModelSizeBucket::Sub1B => (ModelSizeBucketDto::Sub1B, BUCKET_ID_SUB_1B),
                flm_get::ModelSizeBucket::B1To3 => (ModelSizeBucketDto::B1To3, BUCKET_ID_1B_3B),
                flm_get::ModelSizeBucket::B3To5 => (ModelSizeBucketDto::B3To5, BUCKET_ID_3B_5B),
                flm_get::ModelSizeBucket::B7To10 => (ModelSizeBucketDto::B7To10, BUCKET_ID_7B_10B),
                flm_get::ModelSizeBucket::B10To20 => {
                    (ModelSizeBucketDto::B10To20, BUCKET_ID_10B_20B)
                }
                flm_get::ModelSizeBucket::Over20B => {
                    (ModelSizeBucketDto::Over20B, BUCKET_ID_OVER_20B)
                }
                flm_get::ModelSizeBucket::Custom { .. } => return None,
            };
            let (min_params, max_params) = bucket.param_bounds();
            let label = if matches!(
                desc.bucket,
                flm_get::ModelSizeBucket::All | flm_get::ModelSizeBucket::Sub1B
            ) {
                desc.short_label
            } else {
                desc.label
            };
            Some(ModelSizeBucketDescriptorDto {
                bucket,
                id: id.to_owned(),
                label: label.to_owned(),
                short_label: desc.short_label.to_owned(),
                min_params,
                max_params,
                recommended_vram_gb: desc.recommended_vram_gb,
            })
        })
        .collect()
}

fn filter_pinned_fallback_models(
    req: &HubSearchRequestDto,
    query: &flm_get::HubSearchQuery,
    rank_ctx: &flm_get::OptimalRankContext,
    max_len: usize,
) -> Vec<flm_get::HubModelSummary> {
    let mut fallback = flm_get::PinnedModelCatalog::official_models();
    let query_norm = query.search.as_deref().map(str::to_ascii_lowercase);
    let author_norm = query.author.as_deref().map(str::to_ascii_lowercase);
    fallback.retain(|item| {
        if !req.size_bucket.matches(item.parameter_count) {
            return false;
        }
        if req.compatible_only && !item.compatibility.is_compatible() {
            return false;
        }
        if let Some(ref q) = query_norm {
            let matches_repo = item.repo_id.to_ascii_lowercase().contains(q);
            let matches_tag = item.tags.iter().any(|t| t.to_ascii_lowercase().contains(q));
            if !matches_repo && !matches_tag {
                return false;
            }
        }
        if let Some(ref a) = author_norm
            && !item.author.to_ascii_lowercase().contains(a)
        {
            return false;
        }
        true
    });
    flm_get::sort_summaries_with_rank_context(&mut fallback, query.sort, rank_ctx);
    fallback.truncate(max_len);
    fallback
}

/// Resolves the Hub base URL: explicit request endpoint, then `HF_ENDPOINT`, then the default.
fn resolve_hub_base_url(explicit_endpoint: Option<&str>) -> String {
    let env_endpoint = match std::env::var(ENV_HF_ENDPOINT) {
        Ok(val) if !val.trim().is_empty() => Some(val),
        Ok(_) => None,
        Err(err) => {
            tracing::trace!(target: TARGET_FLM_FFI, error = %err, "HF_ENDPOINT not set");
            None
        }
    };
    explicit_endpoint
        .or(env_endpoint.as_deref())
        .unwrap_or(DEFAULT_HF_BASE_URL)
        .trim_end_matches('/')
        .to_owned()
}

/// Builds a [`flm_get::HubClient`] tuned for short metadata queries (search, model cards).
fn hub_query_client(
    base_url: &str,
    hub_token_env: Option<&str>,
) -> Result<flm_get::HubClient, ChatError> {
    hub_query_client_with_options(base_url, hub_token_env, false)
}

fn hub_query_client_with_options(
    base_url: &str,
    hub_token_env: Option<&str>,
    offline: bool,
) -> Result<flm_get::HubClient, ChatError> {
    let mut cfg = flm_get::HubClientConfig::default()
        .with_endpoint(base_url)
        .map_err(|err| ChatError::BackendError {
            details: format!("Invalid Hugging Face Hub endpoint '{base_url}': {err}"),
        })?;
    cfg.connect_timeout_secs = DEFAULT_HUB_SEARCH_CONNECT_TIMEOUT_SECS;
    cfg.request_timeout_ms = Some(DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS);
    cfg.chunk_idle_timeout_ms = DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS;
    cfg.max_retries = DEFAULT_HUB_SEARCH_MAX_RETRIES;
    cfg.retry_backoff_ms = DEFAULT_HUB_SEARCH_RETRY_BACKOFF_MS;
    cfg.offline |= offline;
    cfg = cfg.with_hub_token(resolve_hub_token(hub_token_env));
    Ok(flm_get::HubClient::with_config(cfg))
}

/// Queries the Hugging Face Hub `/api/models` endpoint via [`flm_get::HubClient`] with parameter extraction, size-bucket filtering, and pinned official model merging (`L98.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if the HTTP query fails when `include_pinned` is `false` and a custom `hub_endpoint` is specified.
pub async fn search_hub_models(
    req: HubSearchRequestDto,
) -> Result<Vec<HubModelSummaryDto>, ChatError> {
    run_boundary_async(|| async move {
        let explicit_endpoint = req
            .hub_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let base_url = resolve_hub_base_url(explicit_endpoint);
        let client = hub_query_client(&base_url, req.hub_token_env.as_deref())?;

        let size_bucket = match req.size_bucket {
            ModelSizeBucketDto::All => flm_get::ModelSizeBucket::All,
            other => {
                let (min_params, max_params) = other.param_bounds();
                flm_get::ModelSizeBucket::Custom {
                    min_params,
                    max_params,
                }
            }
        };
        let sort = match req.sort {
            HubSortOrderDto::Optimal => flm_get::HubSortOrder::Optimal,
            HubSortOrderDto::Trending => flm_get::HubSortOrder::Trending,
            HubSortOrderDto::Downloads => flm_get::HubSortOrder::Downloads,
            HubSortOrderDto::Likes => flm_get::HubSortOrder::Likes,
            HubSortOrderDto::LastModified => flm_get::HubSortOrder::LastModified,
            HubSortOrderDto::CreatedAt => flm_get::HubSortOrder::CreatedAt,
            HubSortOrderDto::SizeAsc => flm_get::HubSortOrder::SizeAsc,
            HubSortOrderDto::SizeDesc => flm_get::HubSortOrder::SizeDesc,
        };
        let rank_ctx = flm_get::OptimalRankContext::from_probed_device();
        let max_len = req.limit.clamp(1, 100) as usize;
        let query = flm_get::HubSearchQuery {
            search: req
                .query
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            author: req
                .author
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            size_bucket,
            modality_filter: flm_get::HubModalityFilter::All,
            sort,
            limit: max_len,
            pipeline_tag: None,
            filter_tags: Vec::new(),
            compatible_only: req.compatible_only,
            include_pinned: req.include_pinned,
        };

        let summaries = match client
            .search_models_with_rank_context(&query, &rank_ctx)
            .await
        {
            Ok(mut list) => {
                client
                    .enrich_summaries(&mut list, flm_get::model_card::DEFAULT_SUMMARY_ENRICH_LIMIT)
                    .await;
                if req.compatible_only {
                    list.retain(|item| item.compatibility.is_compatible());
                }
                flm_get::sort_summaries_with_rank_context(&mut list, query.sort, &rank_ctx);
                list
            }
            Err(err) => {
                if explicit_endpoint.is_some() && !req.include_pinned {
                    return Err(ChatError::BackendError {
                        details: format!("Hugging Face Hub search failed ({base_url}): {err}"),
                    });
                }
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    "Hub search HTTP fallback to pinned official models ({base_url}): {err}"
                );
                filter_pinned_fallback_models(&req, &query, &rank_ctx, max_len)
            }
        };

        Ok(summaries.into_iter().map(map_hub_summary_to_dto).collect())
    })
    .await
}

/// Fetches the one-line description of a Hugging Face repository (`"owner/name"`) from its
/// `README.md` model card. Returns `None` when the repository has no card or no prose paragraph.
///
/// # Errors
/// Returns [`ChatError`] for invalid repository ids, offline mode, or network/HTTP failures.
pub async fn fetch_hub_model_card_summary(repo_id: String) -> Result<Option<String>, ChatError> {
    run_boundary_async(|| async move {
        let source =
            flm_get::HubSource::parse(repo_id.trim()).map_err(|err| ChatError::BackendError {
                details: format!("Invalid Hugging Face repository '{repo_id}': {err}"),
            })?;
        let client = hub_query_client(&resolve_hub_base_url(None), None)?;
        client
            .fetch_model_card_summary(&source)
            .await
            .map_err(|err| ChatError::BackendError {
                details: format!("Model card fetch failed for '{repo_id}': {err}"),
            })
    })
    .await
}

pub use crate::names::{
    FAST_COMPACT_MAX_DISK_BYTES, FAST_COMPACT_MAX_PARAMS, MAX_SAFETENSORS_SHARD_BYTES,
};

/// Descriptor for a single repository shard or metadata file in the Model Info Sheet (`L165.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HubModelShardFileDto {
    /// Relative path inside the repository (e.g. `"model-00001-of-00002.safetensors"`, `"config.json"`).
    pub path: String,
    /// Size in bytes (`0` when metadata-only).
    pub size_bytes: u64,
    /// File category (`"weights"`, `"config"`, `"tokenizer"`, `"vision_projector"`, `"other"`).
    pub kind: String,
}

/// Detailed Rust-computed model metadata for the interactive Model Info Sheet (`L165.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HubModelInfoSheetDto {
    /// Canonical Hugging Face repository identifier (`"owner/name"`).
    pub repo_id: String,
    /// Short model display name.
    pub model_name: String,
    /// Repository owner or organization.
    pub author: String,
    /// Resolved architecture family (`"qwen3"`, `"qwen3_moe"`, `"gemma4"`, `"llama4"`, `"deepseek"`, etc.).
    pub architecture_family: String,
    /// Resolved parameter count, if known.
    pub parameter_count: Option<u64>,
    /// Compact formatted parameter count (`"4.0B"`, `"8.0B"`, `"35.0B"`).
    pub formatted_params: String,
    /// Resolved quantization scheme label (`"4-bit Affine"`, `"8-bit Affine"`, `"BF16 / FP16"`).
    pub quantization_scheme: String,
    /// Planned or native context window length in tokens.
    pub context_length_tokens: usize,
    /// Estimated or verified total disk size in bytes.
    pub estimated_disk_bytes: u64,
    /// Estimated total resident RAM footprint in bytes (`weights + KV cache + staging`).
    pub estimated_ram_bytes: u64,
    /// Human-readable device fit badge (`"Fits comfortably"`, `"Tight fit"`, `"Class S MoE • 1.4 GB SlotPool"`).
    pub device_fit_badge: String,
    /// Compatibility badge (`"Supported (qwen3, 4-bit)"`).
    pub compatibility_badge: String,
    /// Total Hub download count.
    pub downloads: u64,
    /// Total Hub community likes.
    pub likes: u64,
    /// Trending activity score.
    pub trending_score: f64,
    /// Whether the repository is a curated official preset.
    pub is_pinned_official: bool,
    /// Canonical capability badge slugs (`"vision"`, `"thinking"`, `"tools"`, `"code"`, `"moe"`, `"fast"`, `"audio"`).
    pub capability_badges: Vec<String>,
    /// Shard and repository file breakdown.
    pub shard_files: Vec<HubModelShardFileDto>,
    /// Hardware fitness verdict and memory breakdown.
    pub fitness: crate::api::catalogue::ModelFitnessDto,
}

/// Derives canonical capability symbols/badges (`"vision"`, `"thinking"`, `"tools"`, `"code"`, `"moe"`, `"fast"`, `"audio"`) for a Hugging Face Hub model (`L165.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn derive_hub_capability_badges(summary: &flm_get::HubModelSummary) -> Vec<String> {
    let lower = format!(
        "{} {} {} {}",
        summary.repo_id,
        summary.model_name,
        summary.pipeline_tag.as_deref().unwrap_or(""),
        summary.tags.join(" ")
    )
    .to_ascii_lowercase();
    let has_any = |pat: &str| pat.split('|').any(|tok| lower.contains(tok));
    let mut badges = Vec::new();

    if summary.modalities.supports_vision
        || summary.modalities.supports_video
        || has_any("vision|vl|vlm|image-text-to-text|any-to-any|multimodal")
    {
        badges.push("vision".to_owned());
    }
    if summary.modalities.supports_thinking || has_any("thinking|reasoning") {
        badges.push("thinking".to_owned());
    }
    if summary.modalities.supports_tools
        || has_any("tool|function-calling|agent|instruct|conversational")
    {
        badges.push("tools".to_owned());
    }
    if has_any("code|coder") {
        badges.push("code".to_owned());
    }
    if summary.formatted_active_params().is_some()
        || matches!(
            &summary.compatibility,
            flm_get::FlmCompatibilityVerdict::Supported { arch }
            | flm_get::FlmCompatibilityVerdict::SupportedQuantized { arch, .. }
            if arch.contains("moe")
        )
        || has_any("moe|mixture-of-experts")
    {
        badges.push("moe".to_owned());
    }

    let resolved_params = summary
        .parameter_count
        .or_else(|| extract_params_from_name_or_tags(&summary.repo_id, &summary.tags));
    if resolved_params.is_some_and(|p| p > 0 && p <= FAST_COMPACT_MAX_PARAMS)
        || summary
            .estimated_disk_bytes
            .is_some_and(|b| b > 0 && b <= FAST_COMPACT_MAX_DISK_BYTES)
        || has_any("flash|nano|mini|smol|fast|compact")
    {
        badges.push("fast".to_owned());
    }
    if summary.modalities.supports_audio
        || has_any("audio|speech|whisper|omni|any-to-any|automatic-speech-recognition")
    {
        badges.push("audio".to_owned());
    }
    badges
}

const FILE_KIND_WEIGHTS: &str = "weights";
const FILE_KIND_VISION_PROJECTOR: &str = "vision_projector";
const FILE_KIND_TOKENIZER: &str = "tokenizer";
const FILE_KIND_CONFIG: &str = "config";
const FILE_KIND_OTHER: &str = "other";

const EXT_SAFETENSORS: &str = "safetensors";
const EXT_GGUF: &str = "gguf";
const EXT_TIKTOKEN: &str = "tiktoken";
const EXT_JSON: &str = "json";
const EXT_BIN_SUFFIX: &str = ".bin";
const STRATA_FILE_EXPERTS_BIN: &str = "experts.bin";
const STRATA_FILE_EXPERTS_STRX: &str = "experts.strx";
const STRATA_FILE_DENSE_BIN: &str = "dense.bin";
const STRATA_PREFIX_LATENT_DENSE: &str = "latent_dense_";

fn is_strata_weight_blob_name(file_name: &str) -> bool {
    file_name == STRATA_FILE_EXPERTS_BIN
        || file_name == STRATA_FILE_EXPERTS_STRX
        || file_name == STRATA_FILE_DENSE_BIN
        || (file_name.starts_with(STRATA_PREFIX_LATENT_DENSE)
            && file_name.ends_with(EXT_BIN_SUFFIX))
}

fn classify_repo_file_kind(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    let path_obj = std::path::Path::new(&lower);
    let ext = path_obj.extension();
    let file_name = path_obj
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(lower.as_str());
    if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_SAFETENSORS)) {
        if lower.contains("vision") || lower.contains("mmproj") || lower.contains("visual") {
            FILE_KIND_VISION_PROJECTOR
        } else {
            FILE_KIND_WEIGHTS
        }
    } else if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF)) {
        if flm_get::hub::is_mmproj_file(file_name) || lower.contains("mmproj") {
            FILE_KIND_VISION_PROJECTOR
        } else {
            FILE_KIND_WEIGHTS
        }
    } else if is_strata_weight_blob_name(file_name) {
        FILE_KIND_WEIGHTS
    } else if lower.contains("tokenizer")
        || ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_TIKTOKEN))
        || lower.ends_with("vocab.json")
    {
        FILE_KIND_TOKENIZER
    } else if lower.ends_with("config.json")
        || ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_JSON))
    {
        FILE_KIND_CONFIG
    } else {
        FILE_KIND_OTHER
    }
}

fn synthesize_shard_files(repo_files: &[flm_get::RepoTreeEntry]) -> Vec<HubModelShardFileDto> {
    repo_files
        .iter()
        .map(|entry| HubModelShardFileDto {
            path: entry.path.clone(),
            size_bytes: entry.effective_size(),
            kind: classify_repo_file_kind(&entry.path).to_owned(),
        })
        .collect()
}

fn resolve_architecture_family(
    repo_id: &str,
    model_type: Option<&str>,
    tags: &[String],
) -> &'static str {
    if let Some(mt) = model_type
        && let Some(arch) = flm_get::normalize_arch_token(&mt.to_ascii_lowercase())
    {
        return arch;
    }
    for tag in tags {
        if let Some(arch) = flm_get::normalize_arch_token(&tag.to_ascii_lowercase()) {
            return arch;
        }
    }
    flm_get::normalize_arch_token(&repo_id.to_ascii_lowercase()).unwrap_or(DEFAULT_ARCH_TRANSFORMER)
}

/// Computes the rich [`HubModelInfoSheetDto`] from a [`flm_get::HubModelSummary`] and optional repository tree entries (`L165.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn compute_hub_model_info_from_summary(
    summary: &flm_get::HubModelSummary,
    repo_files: &[flm_get::RepoTreeEntry],
    device_budget_mb: u64,
) -> HubModelInfoSheetDto {
    let resolved_params = summary
        .parameter_count
        .or_else(|| extract_params_from_name_or_tags(&summary.repo_id, &summary.tags));
    let formatted_params = if summary.formatted_params.trim().is_empty()
        || summary
            .formatted_params
            .eq_ignore_ascii_case(UNKNOWN_PARAMS_LABEL)
    {
        format_parameter_count(resolved_params)
    } else {
        summary.formatted_params.clone()
    };

    let architecture_family = match &summary.compatibility {
        flm_get::FlmCompatibilityVerdict::Supported { arch }
        | flm_get::FlmCompatibilityVerdict::SupportedQuantized { arch, .. } => arch.clone(),
        flm_get::FlmCompatibilityVerdict::InspectRequired
        | flm_get::FlmCompatibilityVerdict::Unsupported { .. } => resolve_architecture_family(
            &summary.repo_id,
            summary.model_type().as_deref(),
            &summary.tags,
        )
        .to_owned(),
    };

    let quantization_scheme = match &summary.compatibility {
        flm_get::FlmCompatibilityVerdict::SupportedQuantized { bits, .. } => {
            format!("{bits}-bit Affine (group_size=64)")
        }
        flm_get::FlmCompatibilityVerdict::Supported { .. } => summary
            .quantization_hint
            .clone()
            .unwrap_or_else(|| "BF16 / FP16 SafeTensors".to_owned()),
        flm_get::FlmCompatibilityVerdict::InspectRequired
        | flm_get::FlmCompatibilityVerdict::Unsupported { .. } => summary
            .quantization_hint
            .clone()
            .unwrap_or_else(|| "4-bit / SafeTensors".to_owned()),
    };

    let shard_files = synthesize_shard_files(repo_files);
    let dto = HubModelSummaryDto::from_summary(summary.clone(), device_budget_mb);
    let weight_bytes_from_shards: u64 = shard_files
        .iter()
        .filter(|f| f.kind == "weights" || f.kind == "vision_projector")
        .map(|f| f.size_bytes)
        .sum();
    let estimated_disk_bytes = summary.estimated_disk_bytes.filter(|&b| b > 0).unwrap_or(
        if weight_bytes_from_shards > 0 {
            weight_bytes_from_shards
        } else {
            dto.fitness.resident_weight_bytes
        },
    );

    let capability_badges = derive_hub_capability_badges(summary);
    let context_length_tokens = dto.fitness.planned_context_len.max(4_096);
    let estimated_ram_bytes = dto
        .fitness
        .total_planned_bytes
        .max(dto.fitness.resident_weight_bytes);

    HubModelInfoSheetDto {
        repo_id: summary.repo_id.clone(),
        model_name: summary.model_name.clone(),
        author: summary.author.clone(),
        architecture_family,
        parameter_count: resolved_params,
        formatted_params,
        quantization_scheme,
        context_length_tokens,
        estimated_disk_bytes,
        estimated_ram_bytes,
        device_fit_badge: dto.device_fit_badge,
        compatibility_badge: dto.compatibility_badge,
        downloads: summary.downloads,
        likes: summary.likes,
        trending_score: summary.trending_score,
        is_pinned_official: summary.is_pinned_official,
        capability_badges,
        shard_files,
        fitness: dto.fitness,
    }
}

fn parse_compatibility_from_badge(
    badge: &str,
    repo_id: &str,
    model_type: Option<&str>,
    tags: &[String],
) -> flm_get::FlmCompatibilityVerdict {
    let trimmed = badge.trim();
    if let Some(inner) = trimmed
        .strip_prefix("Supported (")
        .and_then(|s| s.strip_suffix(')'))
    {
        if let Some((arch, quant_part)) = inner.split_once(',') {
            let bits = if quant_part.contains('8') { 8 } else { 4 };
            return flm_get::FlmCompatibilityVerdict::SupportedQuantized {
                arch: arch.trim().to_owned(),
                bits,
            };
        }
        return flm_get::FlmCompatibilityVerdict::Supported {
            arch: inner.trim().to_owned(),
        };
    }
    if trimmed.starts_with("Unsupported") {
        return flm_get::FlmCompatibilityVerdict::Unsupported {
            reason: trimmed.to_owned(),
        };
    }
    let lower = repo_id.to_ascii_lowercase();
    let arch = resolve_architecture_family(repo_id, model_type, tags);
    if lower.contains("4bit") || lower.contains("4-bit") || trimmed.contains("4-bit") {
        flm_get::FlmCompatibilityVerdict::SupportedQuantized {
            arch: arch.to_owned(),
            bits: 4,
        }
    } else if lower.contains("8bit") || lower.contains("8-bit") || trimmed.contains("8-bit") {
        flm_get::FlmCompatibilityVerdict::SupportedQuantized {
            arch: arch.to_owned(),
            bits: 8,
        }
    } else {
        flm_get::FlmCompatibilityVerdict::Supported {
            arch: arch.to_owned(),
        }
    }
}

/// Computes the rich [`HubModelInfoSheetDto`] from a [`HubModelSummaryDto`] and `device_budget_mb` (`L165.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn get_hub_model_info_sheet(
    summary: HubModelSummaryDto,
    device_budget_mb: u64,
) -> HubModelInfoSheetDto {
    let cached = flm_get::PinnedModelCatalog::find_cached_model(&summary.repo_id).or_else(|| {
        flm_get::PinnedModelCatalog::official_models()
            .into_iter()
            .find(|m| m.repo_id.eq_ignore_ascii_case(&summary.repo_id))
    });
    let cached_model_type = cached
        .as_ref()
        .and_then(flm_get::HubModelSummary::model_type);
    let cached_tags = cached.as_ref().map_or(&[][..], |m| m.tags.as_slice());
    let parameter_count = parse_param_token_in_str(&summary.formatted_params)
        .or_else(|| cached.as_ref().and_then(|m| m.parameter_count))
        .or_else(|| extract_params_from_name_or_tags(&summary.repo_id, cached_tags));
    let compatibility = if !summary.compatibility_badge.trim().is_empty() {
        parse_compatibility_from_badge(
            &summary.compatibility_badge,
            &summary.repo_id,
            cached_model_type.as_deref(),
            cached_tags,
        )
    } else if let Some(ref entry) = cached {
        entry.compatibility.clone()
    } else {
        parse_compatibility_from_badge("", &summary.repo_id, None, &[])
    };
    let cached_repo_access = cached
        .as_ref()
        .map_or_else(flm_get::HubRepoAccessMetadata::default, |m| m.repo_access);
    let hub_summary = flm_get::HubModelSummary {
        repo_id: summary.repo_id.clone(),
        author: summary.author.clone(),
        model_name: summary.model_name.clone(),
        downloads: summary.downloads,
        likes: summary.likes,
        trending_score: summary.trending_score,
        parameter_count,
        formatted_params: summary.formatted_params.clone(),
        estimated_disk_bytes: summary.estimated_disk_bytes,
        quantization_hint: cached.as_ref().and_then(|m| m.quantization_hint.clone()),
        pipeline_tag: cached.as_ref().and_then(|m| m.pipeline_tag.clone()),
        tags: cached.map_or_else(Vec::new, |m| m.tags),
        last_modified: None,
        created_at: summary.created_at.clone(),
        modalities: flm_get::ModelModalityCapabilities {
            supports_vision: summary.supports_vision,
            supports_audio: summary.supports_audio,
            supports_video: summary.supports_video,
            supports_audio_out: false,
            supports_image_out: false,
            supports_thinking: summary.supports_thinking,
            supports_tools: summary.supports_tools,
        },
        device_fit: None,
        is_pinned_official: summary.is_pinned_official,
        compatibility,
        optimal_rank: None,
        repo_access: cached_repo_access,
    };
    let mut sheet = compute_hub_model_info_from_summary(&hub_summary, &[], device_budget_mb);
    if !summary.device_fit_badge.trim().is_empty() {
        sheet.device_fit_badge = summary.device_fit_badge;
    }
    if !summary.compatibility_badge.trim().is_empty() {
        sheet.compatibility_badge = summary.compatibility_badge;
    }
    if summary.fitness.total_planned_bytes > 0 {
        sheet.context_length_tokens = summary.fitness.planned_context_len.max(4_096);
        sheet.estimated_ram_bytes = summary
            .fitness
            .total_planned_bytes
            .max(summary.fitness.resident_weight_bytes);
        sheet.fitness = summary.fitness;
    }
    sheet
}

/// Live-fetches the model summary, `config.json` metadata, and repository file list from Hugging Face Hub,
/// returning a rich [`HubModelInfoSheetDto`].
///
/// # Errors
/// Returns [`FfiError`] if `repo_id` is invalid, offline mode lacks a cached summary, or the Hub HTTP query fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn fetch_hub_model_info_sheet(
    repo_id: String,
    token_env: Option<String>,
    mirror: Option<String>,
    offline: bool,
) -> Result<HubModelInfoSheetDto, FfiError> {
    run_boundary_async(|| async move {
        let source =
            flm_get::HubSource::parse(repo_id.trim()).map_err(|err| ChatError::BackendError {
                details: format!("Invalid Hugging Face repository '{repo_id}': {err}"),
            })?;
        let explicit_mirror = mirror.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let base_url = resolve_hub_base_url(explicit_mirror);
        let client = hub_query_client_with_options(&base_url, token_env.as_deref(), offline)?;
        let summary =
            client
                .fetch_model_summary(&source)
                .await
                .map_err(|err| ChatError::BackendError {
                    details: format!("Model summary fetch failed for '{repo_id}': {err}"),
                })?;
        let repo_files = match client.list_repo_files(&source).await {
            Ok(files) => files,
            Err(err) => {
                tracing::debug!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    repo = %source.repo_id,
                    "Best-effort list_repo_files skipped during fetch_hub_model_info_sheet"
                );
                Vec::new()
            }
        };
        Ok(compute_hub_model_info_from_summary(
            &summary,
            &repo_files,
            flm_get::DeviceFitSummary::probed_device_budget_mb(),
        ))
    })
    .await
}

pub(crate) fn map_hub_summary_to_dto(mut summary: flm_get::HubModelSummary) -> HubModelSummaryDto {
    if summary.parameter_count.is_none() {
        summary.parameter_count = extract_params_from_name_or_tags(&summary.repo_id, &summary.tags);
    }
    if summary.formatted_params.trim().is_empty()
        || summary.formatted_params.eq_ignore_ascii_case("unknown")
    {
        summary.formatted_params = format_parameter_count(summary.parameter_count);
    }
    let probed_budget_mb = flm_get::DeviceFitSummary::probed_device_budget_mb();
    let info = compute_hub_model_info_from_summary(&summary, &[], probed_budget_mb);
    for badge in info.capability_badges {
        if !summary.tags.iter().any(|t| t.eq_ignore_ascii_case(&badge)) {
            summary.tags.push(badge);
        }
    }
    if let Some(active_lbl) = summary.formatted_active_params() {
        let active_tag = format!("active_params:{active_lbl}");
        if !summary.tags.contains(&active_tag) {
            summary.tags.push(active_tag);
        }
    }
    if let Some(dtypes_lbl) = summary.formatted_tensor_dtypes() {
        let dtype_tag = format!("safetensors_dtypes:{dtypes_lbl}");
        if !summary.tags.contains(&dtype_tag) {
            summary.tags.push(dtype_tag);
        }
    }
    if let Some(updated_lbl) = summary.relative_updated_label() {
        let updated_tag = format!("updated:{updated_lbl}");
        if !summary.tags.contains(&updated_tag) {
            summary.tags.push(updated_tag);
        }
    }
    let mut dto = HubModelSummaryDto::from_summary(summary, probed_budget_mb);
    dto.formatted_params = info.formatted_params;
    dto.estimated_disk_bytes = Some(info.estimated_disk_bytes);
    dto
}

fn resolve_hub_token(token_env: Option<&str>) -> Option<flm_get::HubToken> {
    let env_name = token_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(ENV_HF_TOKEN);
    let raw = match std::env::var(env_name) {
        Ok(val) if !val.trim().is_empty() => val,
        Ok(_) => return None,
        Err(err) => {
            tracing::trace!(target: TARGET_FLM_FFI, env = env_name, error = %err, "Hub token env var not set");
            return None;
        }
    };
    Some(flm_get::HubToken::new(raw))
}

/// Extracts parameter count from a model name or tags such as `"Qwen3-4B"`, `"gemma-4-E4B"`, `"Llama-3.2-3B"`, `"0.5B"`, `"8B"`.
#[must_use]
pub fn extract_params_from_name_or_tags(repo_id: &str, tags: &[String]) -> Option<u64> {
    for candidate in std::iter::once(repo_id).chain(tags.iter().map(String::as_str)) {
        if let Some(params) = parse_param_token_in_str(candidate) {
            return Some(params);
        }
    }
    None
}

fn parse_param_token_in_str(text: &str) -> Option<u64> {
    flm_get::parse_param_token_from_text(text)
}

/// Formats an optional parameter count into a compact human-readable label (e.g. `"4.2B"`, `"0.5B"`).
#[must_use]
pub fn format_parameter_count(parameter_count: Option<u64>) -> String {
    let Some(params) = parameter_count else {
        return UNKNOWN_PARAMS_LABEL.to_owned();
    };
    flm_get::format_parameter_count(Some(params))
}

#[cfg(test)]
mod hub_unit_tests {
    use super::*;

    #[tokio::test]
    async fn fetch_and_get_hub_model_info_sheet_consult_cached_discovered_models() {
        let single_json = br#"{
            "id": "custom-lab/MiniCPM-V-4B-4bit",
            "author": "custom-lab",
            "downloads": 1234,
            "likes": 56,
            "trendingScore": 19.5,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "4-bit", "model_type:minicpm"]
        }"#;
        let summary =
            flm_get::parse_hub_model_single_json(single_json).expect("parse discovered summary");
        let dto = map_hub_summary_to_dto(summary);
        let sheet = get_hub_model_info_sheet(dto, 8192);
        assert_eq!(sheet.architecture_family, "minicpm");
        assert_eq!(sheet.formatted_params, "4.0B");

        let offline_sheet =
            fetch_hub_model_info_sheet("custom-lab/MiniCPM-V-4B-4bit".to_owned(), None, None, true)
                .await
                .expect(
                    "offline fetch_hub_model_info_sheet must resolve from PinnedModelCatalog cache",
                );
        assert_eq!(offline_sheet.repo_id, "custom-lab/MiniCPM-V-4B-4bit");
        assert_eq!(offline_sheet.architecture_family, "minicpm");
    }

    #[test]
    fn classify_repo_file_kind_supports_safetensors_gguf_mmproj_and_strata_blobs() {
        assert_eq!(
            classify_repo_file_kind("model-00001-of-00002.safetensors"),
            "weights"
        );
        assert_eq!(
            classify_repo_file_kind("vision_encoder.safetensors"),
            "vision_projector"
        );
        assert_eq!(classify_repo_file_kind("model-Q4_K_M.gguf"), "weights");
        assert_eq!(
            classify_repo_file_kind("nested/mmproj-model-f16.gguf"),
            "vision_projector"
        );
        assert_eq!(
            classify_repo_file_kind("mmproj-BF16.GGUF"),
            "vision_projector"
        );
        assert_eq!(classify_repo_file_kind("model-skeleton.gguf"), "weights");
        assert_eq!(classify_repo_file_kind("ple-fp8.gguf"), "weights");
        assert_eq!(classify_repo_file_kind("experts.bin"), "weights");
        assert_eq!(classify_repo_file_kind("pack/experts.strx"), "weights");
        assert_eq!(classify_repo_file_kind("dense.bin"), "weights");
        assert_eq!(classify_repo_file_kind("latent_dense_q4.bin"), "weights");
        assert_eq!(classify_repo_file_kind("latent_dense_q8.bin"), "weights");
        assert_eq!(
            classify_repo_file_kind("tokenizer/tokenizer.json"),
            "tokenizer"
        );
        assert_eq!(classify_repo_file_kind("config.json"), "config");
        assert_eq!(classify_repo_file_kind("README.md"), "other");
    }
}
