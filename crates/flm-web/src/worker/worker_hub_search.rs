//! Live Hugging Face Hub model discovery and metadata enrichment for [`super::WorkerHost`].

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    error::{Result, WebError},
    hf_hub::FetchHubTransport,
};

/// Maximum discovery items enriched concurrently with `config.json` and `README.md` on Web.
const WEB_HUB_SUMMARY_ENRICH_LIMIT: usize = 8;

/// Maximum results allowed per browser Hub discovery request.
const MAX_WEB_HUB_SEARCH_LIMIT: usize = 60;

const REDACTED_TOKEN_NON_EMPTY: &str = "HubToken(***)";
const REDACTED_TOKEN_EMPTY: &str = "HubToken(empty)";

/// Request parameters for [`crate::chat_store::WebControlRequest::SearchHubModels`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebHubSearchParams {
    /// Optional free-text search term or `owner/repo` string.
    #[serde(default)]
    pub query: Option<String>,
    /// Optional author/organization filter.
    #[serde(default)]
    pub author: Option<String>,
    /// Parameter size filter string accepted by [`flm_get::ModelSizeBucket::from_cli_str`].
    #[serde(default = "default_all_filter")]
    pub size_bucket: String,
    /// Modality filter string accepted by [`flm_get::HubModalityFilter::from_cli_str`].
    #[serde(default = "default_all_filter")]
    pub modality_filter: String,
    /// Sort criterion string accepted by [`flm_get::HubSortOrder::from_cli_str`].
    #[serde(default = "default_trending_sort")]
    pub sort: String,
    /// Maximum number of models to return.
    #[serde(default = "default_search_limit")]
    pub limit: u32,
    /// Whether to exclude incompatible model repositories.
    #[serde(default)]
    pub compatible_only: bool,
    /// Whether to include pinned baseline models when browsing without a search query.
    #[serde(default = "default_true")]
    pub include_pinned: bool,
    /// Optional Hugging Face bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_token: Option<String>,
    /// Optional custom Hugging Face Hub mirror or endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
}

impl fmt::Debug for WebHubSearchParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_token = match self.hf_token.as_deref() {
            Some(tok) if !tok.is_empty() => REDACTED_TOKEN_NON_EMPTY,
            Some(_) | None => REDACTED_TOKEN_EMPTY,
        };
        f.debug_struct("WebHubSearchParams")
            .field("query", &self.query)
            .field("author", &self.author)
            .field("size_bucket", &self.size_bucket)
            .field("modality_filter", &self.modality_filter)
            .field("sort", &self.sort)
            .field("limit", &self.limit)
            .field("compatible_only", &self.compatible_only)
            .field("include_pinned", &self.include_pinned)
            .field("hf_token", &redacted_token)
            .field("base_url", &self.base_url)
            .finish()
    }
}

fn default_all_filter() -> String {
    "all".to_owned()
}

fn default_trending_sort() -> String {
    "trending".to_owned()
}

const fn default_search_limit() -> u32 {
    20
}

const fn default_true() -> bool {
    true
}

/// Visual, audio, and video modality flags serialized flat on [`WebHubModelCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WebHubMediaCapabilities {
    /// Supports vision/image inputs.
    pub supports_vision: bool,
    /// Supports audio/speech inputs.
    pub supports_audio: bool,
    /// Supports multi-frame video inputs.
    pub supports_video: bool,
}

/// Reasoning and structured tool-calling flags serialized flat on [`WebHubModelCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WebHubReasoningCapabilities {
    /// Supports reasoning/thinking blocks.
    pub supports_thinking: bool,
    /// Supports structured tool calling.
    pub supports_tools: bool,
}

/// Enriched, UI-ready Hugging Face model card returned by [`crate::WebControlResponse::HubModelsList`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebHubModelCard {
    /// Canonical repository identifier (`owner/name`).
    pub repo_id: String,
    /// Short model name without organization prefix.
    pub model_name: String,
    /// Repository owner or organization.
    pub author: String,
    /// Total parameter count, if known.
    pub parameter_count: Option<u64>,
    /// Formatted parameter count (e.g. `"4.0B"`).
    pub formatted_params: String,
    /// Formatted parameter count with MoE active parameter hint (e.g. `"35.0B (3.0B active)"`).
    pub formatted_params_with_active: String,
    /// Estimated total weight footprint in bytes, if known.
    pub estimated_disk_bytes: Option<u64>,
    /// Human-readable disk footprint (e.g. `"2.6 GB"`), if known.
    pub formatted_disk_size: Option<String>,
    /// Short quantization badge (e.g. `"4-bit"`, `"FP8"`, `"BF16"`), if known.
    pub quantization: Option<String>,
    /// Maximum context window in tokens, if known.
    pub context_length: Option<u64>,
    /// Formatted context length badge (e.g. `"128K ctx"`), if known.
    pub formatted_context_length: Option<String>,
    /// Primary `.safetensors` shard count, if known.
    pub shard_count: Option<u32>,
    /// Normalized architecture label (e.g. `"qwen3_5"`, `"gemma4"`), if known.
    pub architecture: Option<String>,
    /// SPDX license identifier (e.g. `"apache-2.0"`), if tagged.
    pub license: Option<String>,
    /// Concise one-line description from `cardData` or `README.md`, if available.
    pub card_summary: Option<String>,
    /// Upstream base model repository ID, if tagged.
    pub base_model: Option<String>,
    /// Supported language tags, if declared.
    pub languages: Vec<String>,
    /// Total download count on Hugging Face Hub.
    pub downloads: u64,
    /// Community like count on Hugging Face Hub.
    pub likes: u64,
    /// Live Hugging Face trending score.
    pub trending_score: f64,
    /// Composite pure-Rust `Optimal` score (`0.0..=100.0`), if computed (`L198.F`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal_score: Option<f64>,
    /// Compact relative age label (e.g. `"2d ago"`, `"today"`), if known.
    pub age_label: Option<String>,
    /// Last-modified ISO-8601 timestamp, if reported.
    pub last_modified: Option<String>,
    /// Hugging Face pipeline tag, if reported.
    pub pipeline_tag: Option<String>,
    /// Visual, audio, and video input modality flags.
    #[serde(flatten)]
    pub media_capabilities: WebHubMediaCapabilities,
    /// Reasoning and tool-calling capability flags.
    #[serde(flatten)]
    pub reasoning_capabilities: WebHubReasoningCapabilities,
    /// Compatible with local WebGPU / native execution.
    pub is_compatible: bool,
    /// Human-readable compatibility label.
    pub compatibility_label: String,
    /// Whether this entry belongs to the pinned catalog.
    pub is_pinned: bool,
    /// Raw and structured metadata tags.
    pub tags: Vec<String>,
}

impl From<flm_get::HubModelSummary> for WebHubModelCard {
    fn from(s: flm_get::HubModelSummary) -> Self {
        let formatted_params_with_active = s.formatted_params_with_active();
        let formatted_disk_size = s.formatted_disk_size();
        let quantization = s.formatted_quantization();
        let context_length = s.context_length();
        let formatted_context_length = s.formatted_context_length();
        let shard_count = s.shard_count();
        let architecture = s.architecture_label();
        let license = s.license();
        let card_summary = s.card_summary().map(str::to_owned);
        let base_model = s.base_model();
        let languages = s.languages();
        let age_label = s.compact_age_label();
        let is_compatible = s.compatibility.is_compatible();
        let compatibility_label = s.compatibility.badge();
        let author = if s.author.trim().is_empty() {
            match s.repo_id.split_once('/') {
                Some((org, _)) => org.to_owned(),
                None => String::new(),
            }
        } else {
            s.author
        };
        Self {
            repo_id: s.repo_id,
            model_name: s.model_name,
            author,
            parameter_count: s.parameter_count,
            formatted_params: s.formatted_params,
            formatted_params_with_active,
            estimated_disk_bytes: s.estimated_disk_bytes,
            formatted_disk_size,
            quantization,
            context_length,
            formatted_context_length,
            shard_count,
            architecture,
            license,
            card_summary,
            base_model,
            languages,
            downloads: s.downloads,
            likes: s.likes,
            trending_score: s.trending_score,
            optimal_score: s.optimal_rank.map(|r| r.total_score),
            age_label,
            last_modified: s.last_modified,
            pipeline_tag: s.pipeline_tag,
            media_capabilities: WebHubMediaCapabilities {
                supports_vision: s.modalities.supports_vision,
                supports_audio: s.modalities.supports_audio,
                supports_video: s.modalities.supports_video,
            },
            reasoning_capabilities: WebHubReasoningCapabilities {
                supports_thinking: s.modalities.supports_thinking,
                supports_tools: s.modalities.supports_tools,
            },
            is_compatible,
            compatibility_label,
            is_pinned: s.is_pinned_official,
            tags: s.tags,
        }
    }
}

/// Executes a live Hugging Face Hub search using [`flm_get::HubClient`] over [`FetchHubTransport`].
///
/// # Errors
/// Returns [`WebError`] if filter arguments are invalid or the upstream Hub request fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "FetchHubTransport uses JsFuture on single-threaded wasm32"
    )
)]
pub(crate) async fn execute_web_hub_search(
    params: WebHubSearchParams,
) -> Result<Vec<WebHubModelCard>> {
    let size_bucket = flm_get::ModelSizeBucket::from_cli_str(params.size_bucket.trim())
        .map_err(|err| WebError::Worker(format!("invalid Hub size filter: {err}")))?;
    let modality_filter =
        flm_get::HubModalityFilter::from_cli_str(params.modality_filter.trim())
            .map_err(|err| WebError::Worker(format!("invalid Hub modality filter: {err}")))?;
    let sort = flm_get::HubSortOrder::from_cli_str(params.sort.trim())
        .map_err(|err| WebError::Worker(format!("invalid Hub sort order: {err}")))?;
    let limit = (params.limit.max(1) as usize).min(MAX_WEB_HUB_SEARCH_LIMIT);

    let endpoint = params
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut cfg = match endpoint {
        Some(url) => flm_get::HubClientConfig::default()
            .with_endpoint(url)
            .map_err(|err| WebError::Worker(format!("invalid Hub endpoint '{url}': {err}")))?,
        None => flm_get::HubClientConfig::default(),
    };
    let token = params
        .hf_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| flm_get::HubToken::new(s.to_owned()));
    cfg = cfg.with_hub_token(token);

    let client = flm_get::HubClient::with_transport(cfg, Arc::new(FetchHubTransport::new()));
    let query = flm_get::HubSearchQuery {
        search: params
            .query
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
        limit,
        pipeline_tag: None,
        filter_tags: Vec::new(),
        compatible_only: params.compatible_only,
        include_pinned: params.include_pinned,
    };

    let rank_ctx = flm_get::OptimalRankContext::from_probed_device();
    let mut summaries = client
        .search_models_with_rank_context(&query, &rank_ctx)
        .await
        .map_err(|err| WebError::Download(format!("Hugging Face Hub search failed: {err}")))?;
    client
        .enrich_summaries(&mut summaries, WEB_HUB_SUMMARY_ENRICH_LIMIT)
        .await;
    flm_get::sort_summaries_with_rank_context(&mut summaries, query.sort, &rank_ctx);
    Ok(summaries.into_iter().map(WebHubModelCard::from).collect())
}

#[cfg(test)]
mod tests {
    use super::{REDACTED_TOKEN_EMPTY, REDACTED_TOKEN_NON_EMPTY, WebHubSearchParams};
    use crate::rpc::parse_worker_rpc_request;

    fn sample_params(hf_token: Option<&str>) -> WebHubSearchParams {
        WebHubSearchParams {
            query: Some("qwen".to_owned()),
            author: None,
            size_bucket: "all".to_owned(),
            modality_filter: "all".to_owned(),
            sort: "trending".to_owned(),
            limit: 20,
            compatible_only: true,
            include_pinned: true,
            hf_token: hf_token.map(str::to_owned),
            base_url: None,
        }
    }

    #[test]
    fn test_web_hub_search_params_debug_redacts_hf_token() {
        let secret = "hf_super_secret_search_token_9988";
        let with_secret = format!("{:?}", sample_params(Some(secret)));
        assert!(
            with_secret.contains(REDACTED_TOKEN_NON_EMPTY),
            "Debug output must emit redacted non-empty marker: {with_secret}"
        );
        assert!(
            !with_secret.contains(secret),
            "Debug output must never leak raw hf_token: {with_secret}"
        );

        let with_empty = format!("{:?}", sample_params(Some("")));
        assert!(
            with_empty.contains(REDACTED_TOKEN_EMPTY),
            "Empty token must format as HubToken(empty): {with_empty}"
        );

        let with_none = format!("{:?}", sample_params(None));
        assert!(
            with_none.contains(REDACTED_TOKEN_EMPTY),
            "Missing token must format as HubToken(empty): {with_none}"
        );

        let rpc_payload = format!(
            r#"{{"type":"search_hub_models","request_id":42,"query":"qwen","hf_token":"{secret}"}}"#
        );
        let parsed = parse_worker_rpc_request(&rpc_payload).expect("valid search_hub_models RPC");
        let rpc_debug = format!("{parsed:?}");
        assert!(
            rpc_debug.contains(REDACTED_TOKEN_NON_EMPTY),
            "WorkerRpcRequest::SearchHubModels Debug must emit redacted marker: {rpc_debug}"
        );
        assert!(
            !rpc_debug.contains(secret),
            "WorkerRpcRequest::SearchHubModels Debug must never leak raw hf_token: {rpc_debug}"
        );
    }
}
