#![forbid(unsafe_code)]
//! Hugging Face Hub search and model proposal tools (`hub_search_models`, `propose_model_download`).
//!
//! Exposes `flm-get` Hub discovery and model catalog querying directly to autonomous agents,
//! allowing them to discover trending and newly released models, evaluate pipeline compatibility,
//! and propose download operations to the user or downstream workflows.

use std::{fmt, sync::Arc};

use flm_get::{
    HubClient,
    modality::HubModalityFilter,
    search::{HubModelSummary, HubSearchQuery, HubSortOrder, ModelSizeBucket},
};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    prompts::{
        render_tool_hub_search_models_description, render_tool_propose_model_download_description,
    },
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Canonical tool name for querying Hugging Face Hub models via `flm-get`.
pub const TOOL_NAME_HUB_SEARCH_MODELS: &str = "hub_search_models";

/// Canonical tool name for proposing a model download.
pub const TOOL_NAME_PROPOSE_MODEL_DOWNLOAD: &str = "propose_model_download";

/// Default result limit for Hub model search.
pub const DEFAULT_HUB_SEARCH_LIMIT: usize = 10;

/// Upper bound on result limit for Hub model search.
pub const MAX_HUB_SEARCH_LIMIT: usize = 30;

/// Lower bound on result limit for Hub model search.
pub const MIN_HUB_SEARCH_LIMIT: usize = 1;

/// Proposed status marker string.
pub const PROPOSAL_STATUS_PROPOSED: &str = "proposed";

/// CLI prefix for model download command.
pub const FLM_GET_COMMAND_PREFIX: &str = "flm get ";

/// Standard text generation pipeline tag.
pub const PIPELINE_TEXT_GENERATION: &str = "text-generation";

/// Standard multimodal image-text pipeline tag.
pub const PIPELINE_IMAGE_TEXT_TO_TEXT: &str = "image-text-to-text";

/// Strongly typed arguments for [`HubSearchModelsTool`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HubSearchModelsArgs {
    /// Optional search keywords (e.g. "Qwen", "Llama", "Gemma", "`SmolLM`").
    #[serde(default)]
    pub query: Option<String>,
    /// Optional parameter size bucket: "<1b", "1b-3b", "4b", "8b", "10b-20b", "20b+", or "all" (default).
    #[serde(default)]
    pub size_bucket: Option<String>,
    /// Optional sort order: "trending" (default), "novelty" / "newest" / "`created_at`", "velocity", "downloads", "likes", or "recent".
    #[serde(default)]
    pub sort: Option<String>,
    /// Optional modality filter: "all" (default), "text-only", "vision", "reasoning", or "multimodal".
    #[serde(default)]
    pub modality: Option<String>,
    /// Optional limit of returned models (default: 10, max: 30).
    #[serde(default)]
    pub limit: Option<usize>,
    /// When `true` (default), only returns models verified compatible with `flm`.
    #[serde(default)]
    pub compatible_only: Option<bool>,
}

/// A single model search result item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HubModelSearchResultItem {
    /// Canonical Hugging Face repository ID (e.g. "Qwen/Qwen2.5-0.5B-Instruct").
    pub repo_id: String,
    /// Repository short model name.
    pub model_name: String,
    /// Repository author or organization.
    pub author: String,
    /// Total download count reported by the Hub.
    pub downloads: u64,
    /// Community likes / stars count.
    pub likes: u64,
    /// Trending activity score reported by the Hub.
    pub trending_score: f64,
    /// ISO-8601 release / creation timestamp (`createdAt`), if available.
    pub created_at: Option<String>,
    /// ISO-8601 last modification timestamp, if available.
    pub last_modified: Option<String>,
    /// Formatted parameter count (e.g. "0.5B", "4.0B", "8.0B", "35.0B").
    pub formatted_params: String,
    /// Estimated download footprint in bytes, if available.
    pub estimated_disk_bytes: Option<u64>,
    /// Pipeline tag (e.g. "text-generation", "image-text-to-text").
    pub pipeline_tag: Option<String>,
    /// Compatibility verdict badge for ferrisLM execution.
    pub compatibility: String,
    /// Whether this is a curated pinned official model.
    pub is_pinned_official: bool,
    /// Recommendation summary highlighting recency, trending score, and pipeline suitability.
    pub recommendation_note: String,
}

/// Output payload returned by [`HubSearchModelsTool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HubSearchModelsResult {
    /// Active query filter.
    pub query: Option<String>,
    /// Active size bucket filter.
    pub size_bucket: String,
    /// Active sort order.
    pub sort: String,
    /// Number of matching models returned.
    pub count: usize,
    /// Matching models ranked according to requested sort criteria.
    pub models: Vec<HubModelSearchResultItem>,
}

/// Tool for querying Hugging Face Hub models via `flm-get`.
#[derive(Clone)]
pub struct HubSearchModelsTool {
    spec: ToolSpec,
    client: Arc<HubClient>,
}

impl fmt::Debug for HubSearchModelsTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HubSearchModelsTool")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl Default for HubSearchModelsTool {
    fn default() -> Self {
        Self::new()
    }
}

impl HubSearchModelsTool {
    /// Creates a new [`HubSearchModelsTool`] with default `HubClient`.
    #[must_use]
    pub fn new() -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_hub_search_models_description());
        Self {
            spec,
            client: Arc::new(HubClient::new()),
        }
    }

    /// Creates a new [`HubSearchModelsTool`] with a custom [`HubClient`].
    #[must_use]
    pub fn with_client(client: HubClient) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_hub_search_models_description());
        Self {
            spec,
            client: Arc::new(client),
        }
    }

    /// Returns the underlying [`HubClient`].
    #[must_use]
    pub const fn client(&self) -> &Arc<HubClient> {
        &self.client
    }

    /// Builds an informational recommendation note for a model candidate.
    #[must_use]
    pub fn build_recommendation_note(summary: &HubModelSummary) -> String {
        let mut parts = Vec::new();

        if let Some(created) = &summary.created_at {
            let date_part = created.split('T').next().unwrap_or(created);
            parts.push(format!("Released: {date_part}"));
        }

        if summary.trending_score > 0.0 {
            parts.push(format!("Trending score: {:.1}", summary.trending_score));
        }

        if let Some(pipe) = &summary.pipeline_tag {
            if pipe == PIPELINE_TEXT_GENERATION || pipe == PIPELINE_IMAGE_TEXT_TO_TEXT {
                parts.push(format!("Generative pipeline: {pipe}"));
            } else {
                parts.push(format!(
                    "Non-generative pipeline ({pipe}): inspect before chat"
                ));
            }
        }

        if summary.is_pinned_official {
            parts.push("Official ferrisLM recommended catalog entry".to_owned());
        }

        if parts.is_empty() {
            "Candidate model from Hugging Face Hub".to_owned()
        } else {
            parts.join(" • ")
        }
    }

    /// Transforms a [`HubModelSummary`] into a [`HubModelSearchResultItem`].
    #[must_use]
    pub fn format_search_result_item(summary: HubModelSummary) -> HubModelSearchResultItem {
        let note = Self::build_recommendation_note(&summary);
        HubModelSearchResultItem {
            repo_id: summary.repo_id,
            model_name: summary.model_name,
            author: summary.author,
            downloads: summary.downloads,
            likes: summary.likes,
            trending_score: summary.trending_score,
            created_at: summary.created_at,
            last_modified: summary.last_modified,
            formatted_params: summary.formatted_params,
            estimated_disk_bytes: summary.estimated_disk_bytes,
            pipeline_tag: summary.pipeline_tag,
            compatibility: summary.compatibility.badge(),
            is_pinned_official: summary.is_pinned_official,
            recommendation_note: note,
        }
    }
}

crate::impl_rust_tool_for!(
    HubSearchModelsTool,
    HubSearchModelsArgs,
    TOOL_NAME_HUB_SEARCH_MODELS,
    "Search Hugging Face Hub for downloadable LLM/VLM models via flm-get.",
    render_tool_hub_search_models_description
);

impl Tool for HubSearchModelsTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Box::pin(async move {
                self.spec.validate_args(args)?;
                let parsed_args = HubSearchModelsArgs::deserialize(args).map_err(|err| {
                    ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!("invalid hub search arguments: {err}"),
                    }
                })?;

                let size_bucket = match parsed_args.size_bucket.as_deref() {
                    Some(s) => {
                        ModelSizeBucket::from_cli_str(s).map_err(|err| ToolError::InvalidArgs {
                            name: self.name().clone(),
                            reason: format!("invalid size_bucket: {err}"),
                        })?
                    }
                    None => ModelSizeBucket::All,
                };

                let sort = match parsed_args.sort.as_deref() {
                    Some(s) => {
                        HubSortOrder::from_cli_str(s).map_err(|err| ToolError::InvalidArgs {
                            name: self.name().clone(),
                            reason: format!("invalid sort order: {err}"),
                        })?
                    }
                    None => HubSortOrder::Trending,
                };

                let modality_filter = match parsed_args.modality.as_deref() {
                    Some(m) => HubModalityFilter::from_cli_str(m).map_err(|err| {
                        ToolError::InvalidArgs {
                            name: self.name().clone(),
                            reason: format!("invalid modality filter: {err}"),
                        }
                    })?,
                    None => HubModalityFilter::All,
                };

                let limit = parsed_args
                    .limit
                    .unwrap_or(DEFAULT_HUB_SEARCH_LIMIT)
                    .clamp(MIN_HUB_SEARCH_LIMIT, MAX_HUB_SEARCH_LIMIT);

                let compatible_only = parsed_args.compatible_only != Some(false);

                let query = HubSearchQuery {
                    search: parsed_args.query.clone(),
                    author: None,
                    size_bucket,
                    modality_filter,
                    sort,
                    limit,
                    pipeline_tag: None,
                    filter_tags: Vec::new(),
                    compatible_only,
                    include_pinned: true,
                };

                let summaries = self.client.search_models(&query).await.map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("Hub search query failed: {err}"),
                    }
                })?;

                let models: Vec<HubModelSearchResultItem> = summaries
                    .into_iter()
                    .map(Self::format_search_result_item)
                    .collect();

                let count = models.len();
                let result = HubSearchModelsResult {
                    query: parsed_args.query,
                    size_bucket: size_bucket.short_label().to_owned(),
                    sort: sort.as_api_param().to_owned(),
                    count,
                    models,
                };

                serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing HubSearchModelsResult: {err}"),
                })
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let name = self.name().clone();
            let _client = self.client();
            Box::pin(async move {
                self.spec.validate_args(args)?;
                let parsed_args = HubSearchModelsArgs::deserialize(args).map_err(|err| {
                    ToolError::InvalidArgs {
                        name: name.clone(),
                        reason: format!("invalid hub search arguments: {err}"),
                    }
                })?;

                let size_bucket = match parsed_args.size_bucket.as_deref() {
                    Some(s) => {
                        ModelSizeBucket::from_cli_str(s).map_err(|err| ToolError::InvalidArgs {
                            name: name.clone(),
                            reason: format!("invalid size_bucket: {err}"),
                        })?
                    }
                    None => ModelSizeBucket::All,
                };

                let sort = match parsed_args.sort.as_deref() {
                    Some(s) => {
                        HubSortOrder::from_cli_str(s).map_err(|err| ToolError::InvalidArgs {
                            name: name.clone(),
                            reason: format!("invalid sort order: {err}"),
                        })?
                    }
                    None => HubSortOrder::Trending,
                };

                let modality_filter = match parsed_args.modality.as_deref() {
                    Some(m) => HubModalityFilter::from_cli_str(m).map_err(|err| {
                        ToolError::InvalidArgs {
                            name: name.clone(),
                            reason: format!("invalid modality filter: {err}"),
                        }
                    })?,
                    None => HubModalityFilter::All,
                };

                let limit = parsed_args
                    .limit
                    .unwrap_or(DEFAULT_HUB_SEARCH_LIMIT)
                    .clamp(MIN_HUB_SEARCH_LIMIT, MAX_HUB_SEARCH_LIMIT);

                let compatible_only = parsed_args.compatible_only != Some(false);

                let _query = HubSearchQuery {
                    search: parsed_args.query,
                    author: None,
                    size_bucket,
                    modality_filter,
                    sort,
                    limit,
                    pipeline_tag: None,
                    filter_tags: Vec::new(),
                    compatible_only,
                    include_pinned: true,
                };

                Err(ToolError::Unavailable {
                    name,
                    detail: "HuggingFace Hub search from agent on wasm32 requires host browser transport bridge".to_owned(),
                })
            })
        }
    }
}

/// Strongly typed arguments for [`ProposeModelDownloadTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProposeModelDownloadArgs {
    /// Canonical Hugging Face repository ID (e.g. "Qwen/Qwen2.5-0.5B-Instruct") or short alias ("edge0-8b").
    pub repo_id: String,
    /// Rationale for proposing this model (highlighting release date recency, trending score, parameter size, or fit).
    pub rationale: String,
    /// Optional target size class ("nano", "compact", "standard", "large", "flagship").
    #[serde(default)]
    pub size_class: Option<String>,
}

/// Output payload returned by [`ProposeModelDownloadTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProposeModelDownloadResult {
    /// Proposed repository ID or alias.
    pub repo_id: String,
    /// Exact terminal command to download this model via the `flm` CLI.
    pub suggested_command: String,
    /// Stated rationale for proposing the model.
    pub rationale: String,
    /// Target size class, if supplied.
    pub size_class: Option<String>,
    /// Proposal status ("proposed").
    pub status: String,
    /// User-facing instructional message.
    pub message: String,
}

/// Tool for proposing a model download to the user or downstream scheduler.
#[derive(Debug, Clone)]
pub struct ProposeModelDownloadTool {
    spec: ToolSpec,
}

impl Default for ProposeModelDownloadTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ProposeModelDownloadTool {
    /// Creates a new [`ProposeModelDownloadTool`].
    #[must_use]
    pub fn new() -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(render_tool_propose_model_download_description());
        Self { spec }
    }
}

crate::impl_rust_tool_for!(
    ProposeModelDownloadTool,
    ProposeModelDownloadArgs,
    TOOL_NAME_PROPOSE_MODEL_DOWNLOAD,
    "Propose a Hugging Face Hub model download to the user with installation command.",
    render_tool_propose_model_download_description
);

impl Tool for ProposeModelDownloadTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args = ProposeModelDownloadArgs::deserialize(args).map_err(|err| {
                ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid propose_model_download arguments: {err}"),
                }
            })?;

            let trimmed_repo = parsed_args.repo_id.trim();
            if trimmed_repo.is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "repo_id cannot be empty".to_owned(),
                });
            }

            let suggested_command = format!("{FLM_GET_COMMAND_PREFIX}{trimmed_repo}");
            let message = format!(
                "Proposed model '{trimmed_repo}' for download: {}\nRun `{suggested_command}` or download via the Models tab in the ferrisLM UI.",
                parsed_args.rationale
            );

            let result = ProposeModelDownloadResult {
                repo_id: trimmed_repo.to_owned(),
                suggested_command,
                rationale: parsed_args.rationale,
                size_class: parsed_args.size_class,
                status: PROPOSAL_STATUS_PROPOSED.to_owned(),
                message,
            };

            serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing ProposeModelDownloadResult: {err}"),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_propose_model_download_valid() {
        let tool = ProposeModelDownloadTool::new();
        let args = serde_json::json!({
            "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "rationale": "High trending score and fast 0.5B parameter size suitable for low RAM",
            "size_class": "nano"
        });
        let fut = tool.execute(&args);
        let val = futures::executor::block_on(fut).expect("execution should succeed");
        let result: ProposeModelDownloadResult =
            serde_json::from_value(val).expect("result deserializes");
        assert_eq!(result.repo_id, "Qwen/Qwen2.5-0.5B-Instruct");
        assert_eq!(
            result.suggested_command,
            "flm get Qwen/Qwen2.5-0.5B-Instruct"
        );
        assert_eq!(result.status, PROPOSAL_STATUS_PROPOSED);
        assert_eq!(result.size_class.as_deref(), Some("nano"));
    }

    #[test]
    fn test_propose_model_download_empty_fails() {
        let tool = ProposeModelDownloadTool::new();
        let args = serde_json::json!({
            "repo_id": "   ",
            "rationale": "Test"
        });
        let fut = tool.execute(&args);
        let err = futures::executor::block_on(fut).unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }

    #[test]
    fn test_hub_search_args_parsing() {
        let json = serde_json::json!({
            "query": "Qwen",
            "size_bucket": "<1b",
            "sort": "novelty",
            "limit": 5,
            "compatible_only": true
        });
        let parsed: HubSearchModelsArgs = serde_json::from_value(json).expect("valid args");
        assert_eq!(parsed.query.as_deref(), Some("Qwen"));
        assert_eq!(parsed.size_bucket.as_deref(), Some("<1b"));
        assert_eq!(parsed.sort.as_deref(), Some("novelty"));
        assert_eq!(parsed.limit, Some(5));
        assert_eq!(parsed.compatible_only, Some(true));
    }
}
