//! Resumable HTTP Range downloader and Hugging Face Hub API client (`L67.4.1`–`L67.4.7`).
//!
//! The filesystem download path is split by responsibility: `repo_download` schedules the
//! bounded-parallel file transfers of one repository, `file_download` performs a single
//! resumable transfer and `progress` aggregates monotonic progress across files (`L84.D.1`).

#[cfg(not(target_arch = "wasm32"))]
mod file_download;
#[cfg(not(target_arch = "wasm32"))]
mod progress;
#[cfg(not(target_arch = "wasm32"))]
mod repo_download;
mod storage_download;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[cfg(target_arch = "wasm32")]
use crate::constants::WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED;
#[cfg(not(target_arch = "wasm32"))]
use crate::constants::{DISK_BUDGET_MARGIN_BYTES, FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::transport::ReqwestHubTransport;
#[cfg(target_arch = "wasm32")]
pub use crate::transport::UnboundHubTransport;
use crate::{
    bridge::HubTransport,
    cancel::DownloadCancel,
    error::{HubError, Result},
    types::{
        HubDownloadProgress, HubSource, RepoTreeEntry, parse_repo_tree_or_revision_json,
        validate_relative_path,
    },
};
pub use crate::{config::HubClientConfig, verify::TransferTimer};

/// Reason attached to [`HubError::Offline`] when airplane mode blocks a request.
const OFFLINE_REASON: &str = "offline airplane mode is active";
const MODEL_TYPE_TAG_PREFIX: &str = "model_type:";
const CONFIG_JSON_FILENAME: &str = "config.json";

#[cfg(not(target_arch = "wasm32"))]
fn active_repo_downloads() -> &'static std::sync::Mutex<std::collections::HashSet<PathBuf>> {
    static ACTIVE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
        std::sync::OnceLock::new();
    ACTIVE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

#[cfg(not(target_arch = "wasm32"))]
struct ActiveRepoDownloadGuard {
    key: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ActiveRepoDownloadGuard {
    fn drop(&mut self) {
        active_repo_downloads()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn acquire_active_repo_download_guard(
    target_dir: &Path,
    repo: &str,
) -> Result<ActiveRepoDownloadGuard> {
    let key = match std::fs::canonicalize(target_dir) {
        Ok(p) => p,
        Err(err) => {
            tracing::trace!(?err, path = %target_dir.display(), "using non-canonical path for download guard");
            target_dir.to_path_buf()
        }
    };
    let mut active = active_repo_downloads()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !active.insert(key.clone()) {
        return Err(HubError::DownloadInProgress {
            repo: repo.to_owned(),
            path: target_dir.to_path_buf(),
        });
    }
    drop(active);
    Ok(ActiveRepoDownloadGuard { key })
}

/// Client for querying model repositories and executing resumable, digest-verified downloads (`L67.4.1`).
#[derive(Debug, Clone)]
pub struct HubClient {
    config: HubClientConfig,
    transport: Arc<dyn HubTransport>,
    #[cfg(not(target_arch = "wasm32"))]
    http: reqwest::Client,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) blocking_range_writes: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) stream_transposed_files: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) transfer_coordinator: Arc<crate::transport::AggregateTransferCoordinator>,
}

impl Default for HubClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HubClient {
    /// Creates a new `HubClient` with default configuration and platform [`HubTransport`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(HubClientConfig::default())
    }

    /// Creates a new `HubClient` with custom configuration.
    #[must_use]
    pub fn with_config(config: HubClientConfig) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(default_transport) = crate::transport::get_default_transport() {
                let reqwest_transport = ReqwestHubTransport::from_config(&config);
                let http = reqwest_transport.client().clone();
                let transfer_coordinator = Arc::clone(reqwest_transport.coordinator());
                Self {
                    config,
                    transport: default_transport,
                    http,
                    blocking_range_writes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    stream_transposed_files: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    transfer_coordinator,
                }
            } else {
                let reqwest_transport = ReqwestHubTransport::from_config(&config);
                let http = reqwest_transport.client().clone();
                let transfer_coordinator = Arc::clone(reqwest_transport.coordinator());
                let transport: Arc<dyn HubTransport> = Arc::new(reqwest_transport);
                Self {
                    config,
                    transport,
                    http,
                    blocking_range_writes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    stream_transposed_files: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    transfer_coordinator,
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let transport = crate::transport::get_default_transport()
                .unwrap_or_else(|| Arc::new(UnboundHubTransport));
            Self { config, transport }
        }
    }

    /// Creates a new `HubClient` with an injected [`HubTransport`] (`ReqwestHubTransport` or `FetchHubTransport`) (`L67.4.1`).
    #[must_use]
    pub fn with_transport(config: HubClientConfig, transport: Arc<dyn HubTransport>) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let reqwest_transport = ReqwestHubTransport::from_config(&config);
            let http = reqwest_transport.client().clone();
            let transfer_coordinator = Arc::clone(reqwest_transport.coordinator());
            Self {
                config,
                transport,
                http,
                blocking_range_writes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                stream_transposed_files: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                transfer_coordinator,
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self { config, transport }
        }
    }

    /// Returns a reference to the client configuration.
    #[must_use]
    pub const fn config(&self) -> &HubClientConfig {
        &self.config
    }

    /// Borrow the active [`HubTransport`].
    #[must_use]
    pub fn transport(&self) -> &Arc<dyn HubTransport> {
        &self.transport
    }

    /// Number of multipart range `pwrite` chunk writes executed on the blocking I/O pool (`L180.F`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn blocking_range_writes(&self) -> u64 {
        self.blocking_range_writes
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Number of `.safetensors` files stream-transposed via [`crate::StreamingBundleIngestor`] (`L180.F`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn stream_transposed_files(&self) -> u64 {
        self.stream_transposed_files
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Fetches the repository file manifest tree (`list_repo_files` alias).
    ///
    /// # Errors
    /// Returns [`HubError::Offline`] if offline mode is active, or [`HubError`] if network/HTTP fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn fetch_manifest(&self, source: &HubSource) -> Result<Vec<RepoTreeEntry>> {
        self.list_repo_files(source).await
    }

    /// Resolves and fetches the raw bytes of a single repository file across any target via [`HubTransport`] (`L67.4.1`).
    ///
    /// # Errors
    /// Returns [`HubError::Offline`], [`HubError::AuthRequired`] on HTTP 401, or [`HubError`] on network/HTTP failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn resolve(&self, source: &HubSource, file_path: &str) -> Result<Vec<u8>> {
        validate_relative_path(file_path)?;
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let url = effective_source.provider.resolve_file_url(
            &effective_source.repo_id,
            &effective_source.revision,
            file_path,
        );

        if self.config.offline {
            return Err(HubError::Offline {
                url,
                reason: OFFLINE_REASON.to_owned(),
            });
        }

        let token = self.config.hub_token_for_url(&url);
        self.transport
            .get_json(&url, token.as_ref())
            .await
            .map_err(|err| map_http_401(err, &effective_source.repo_id.to_string()))
    }

    /// Queries the repository tree API (`/api/models/{owner}/{name}/tree/{rev}?recursive=true`) via [`HubTransport`]
    /// and returns all downloadable file entries with verified digests (`Sha256` or `GitBlobSha1`) (`L67.4.1`, `L67.4.2`).
    ///
    /// # Errors
    /// Returns [`HubError::AuthRequired`] on HTTP 401, [`HubError::UndigestedArtefact`] if an entry lacks both digests,
    /// or [`HubError`] if the HTTP request fails or JSON is invalid.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn list_repo_files(&self, source: &HubSource) -> Result<Vec<RepoTreeEntry>> {
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let url = effective_source
            .provider
            .api_tree_url(&effective_source.repo_id, &effective_source.revision);

        if self.config.offline {
            return Err(HubError::Offline {
                url,
                reason: OFFLINE_REASON.to_owned(),
            });
        }

        let token = self.config.hub_token_for_url(&url);
        let bytes = self
            .transport
            .get_json(&url, token.as_ref())
            .await
            .map_err(|err| map_http_401(err, &effective_source.repo_id.to_string()))?;

        let files = parse_repo_tree_or_revision_json(&bytes, &url)?;
        if files.is_empty() {
            return Err(HubError::EmptyRepository {
                repo: effective_source.repo_id.to_string(),
                revision: effective_source.revision.to_string(),
            });
        }
        Ok(files)
    }

    /// Queries the Hugging Face Hub `/api/models` discovery endpoint with full `safetensors` and
    /// `trendingScore` expansion, filters by [`crate::search::ModelSizeBucket`] (including `B3To5` for
    /// trending `4B` models), merges official entries from [`crate::search::PinnedModelCatalog`] when
    /// `query.include_pinned` is `true`, and sorts results by `query.sort` (`L98.A.1`).
    ///
    /// # Errors
    /// Returns [`HubError::Offline`] if airplane mode is active, [`HubError::AuthRequired`] on HTTP 401,
    /// or [`HubError`] if the HTTP request or JSON decoding fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn search_models(
        &self,
        query: &crate::search::HubSearchQuery,
    ) -> Result<Vec<crate::search::HubModelSummary>> {
        let rank_ctx = crate::ranking::OptimalRankContext::from_probed_device();
        self.search_models_with_rank_context(query, &rank_ctx).await
    }

    /// Queries Hugging Face Hub `/api/models` and scores/ranks candidates against an explicit
    /// single-device or cluster [`crate::ranking::OptimalRankContext`] (`L198.F`).
    ///
    /// # Errors
    /// Returns [`HubError::Offline`] if airplane mode is active, [`HubError::AuthRequired`] on HTTP 401,
    /// or [`HubError`] if the HTTP request or JSON decoding fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport returns a !Send JsFuture on single-threaded wasm32"
        )
    )]
    pub async fn search_models_with_rank_context(
        &self,
        query: &crate::search::HubSearchQuery,
        rank_ctx: &crate::ranking::OptimalRankContext,
    ) -> Result<Vec<crate::search::HubModelSummary>> {
        let rank_ctx_copy = *rank_ctx;
        let provider = crate::types::HubProvider::from_endpoint_override(
            self.config.endpoint_override.as_deref(),
        );
        let base_search_url = provider.api_models_search_url(query);
        let token = self.config.hub_token_for_url(&base_search_url);

        if query.modality_filter == crate::modality::HubModalityFilter::MultimodalAny
            && query.pipeline_tag.is_none()
        {
            if self.config.offline {
                let first_pipe = crate::modality::HubModalityFilter::MULTIMODAL_PIPELINE_TAGS
                    .first()
                    .copied()
                    .unwrap_or("image-text-to-text");
                let mut sub_query = query.clone();
                sub_query.pipeline_tag = Some(first_pipe.to_owned());
                let url = provider.api_models_search_url(&sub_query);
                return Err(HubError::Offline {
                    url,
                    reason: OFFLINE_REASON.to_owned(),
                });
            }

            let per_pipe_limit = query.limit.clamp(10, 25);
            let futs = crate::modality::HubModalityFilter::MULTIMODAL_PIPELINE_TAGS
                .iter()
                .map(|&pipe| {
                    let mut sub_query = query.clone();
                    sub_query.pipeline_tag = Some(pipe.to_owned());
                    sub_query.limit = per_pipe_limit;
                    let url = provider.api_models_search_url(&sub_query);
                    let transport = Arc::clone(&self.transport);
                    let token_ref = token.clone();
                    async move {
                        let bytes = transport
                            .get_json(&url, token_ref.as_ref())
                            .await
                            .map_err(|err| map_http_401(err, "/api/models"))?;
                        crate::search::parse_hub_models_search_json_with_rank_context(
                            &bytes,
                            &sub_query,
                            &rank_ctx_copy,
                        )
                    }
                });

            let outcomes = futures::future::join_all(futs).await;
            let mut batches = Vec::with_capacity(outcomes.len());
            let mut first_error: Option<HubError> = None;
            for outcome in outcomes {
                match outcome {
                    Ok(parsed) => batches.push(parsed),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Multimodal sub-pipeline discovery query failed; continuing with remaining pipelines"
                        );
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                }
            }
            if batches.is_empty()
                && let Some(err) = first_error
            {
                return Err(err);
            }
            return Ok(
                crate::search::merge_and_dedup_multimodal_summaries_with_rank_context(
                    batches,
                    query,
                    &rank_ctx_copy,
                ),
            );
        }

        let url = provider.api_models_search_url(query);

        if self.config.offline {
            return Err(HubError::Offline {
                url,
                reason: OFFLINE_REASON.to_owned(),
            });
        }

        if provider == crate::types::HubProvider::HuggingFace
            && query.include_pinned
            && query.search.is_none()
            && query.author.is_none()
        {
            let hints = query.size_bucket.search_hints();
            let mut sub_queries = Vec::with_capacity(4 + hints.len());
            sub_queries.push(query.clone());

            let mut official_query = query.clone();
            official_query.author = Some(crate::constants::DEFAULT_HF_OWNER.to_owned());
            sub_queries.push(official_query);

            let mut mlx_query = query.clone();
            mlx_query.author = Some("mlx-community".to_owned());
            sub_queries.push(mlx_query);

            let mut quant4_query = query.clone();
            quant4_query.search = Some("4bit".to_owned());
            sub_queries.push(quant4_query);

            for &hint in hints {
                let mut mlx_band_query = query.clone();
                mlx_band_query.author = Some("mlx-community".to_owned());
                mlx_band_query.search = Some(hint.to_owned());
                sub_queries.push(mlx_band_query);
            }

            let futs = sub_queries.into_iter().map(|sub_query| {
                let sub_url = provider.api_models_search_url(&sub_query);
                let transport = Arc::clone(&self.transport);
                let token_ref = token.clone();
                async move {
                    let bytes = transport
                        .get_json(&sub_url, token_ref.as_ref())
                        .await
                        .map_err(|err| map_http_401(err, "/api/models"))?;
                    crate::search::parse_hub_models_search_json_with_rank_context(
                        &bytes,
                        &sub_query,
                        &rank_ctx_copy,
                    )
                }
            });

            let outcomes = futures::future::join_all(futs).await;
            let mut batches = Vec::with_capacity(outcomes.len() + 1);
            let mut first_error: Option<HubError> = None;
            for outcome in outcomes {
                match outcome {
                    Ok(parsed) => batches.push(parsed),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Supplemental Hub discovery sub-query failed; continuing with remaining sources"
                        );
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                }
            }
            if batches.is_empty()
                && let Some(err) = first_error
            {
                return Err(err);
            }
            batches.push(crate::search::PinnedModelCatalog::official_models());
            return Ok(
                crate::search::merge_and_dedup_multimodal_summaries_with_rank_context(
                    batches,
                    query,
                    &rank_ctx_copy,
                ),
            );
        }

        let bytes = self
            .transport
            .get_json(&url, token.as_ref())
            .await
            .map_err(|err| map_http_401(err, "/api/models"))?;

        crate::search::parse_hub_models_search_json_with_rank_context(&bytes, query, &rank_ctx_copy)
    }

    /// Queries the single-model Hugging Face metadata endpoint (`/api/models/{owner}/{name}?blobs=true`)
    /// and returns a fully populated [`crate::search::HubModelSummary`].
    ///
    /// # Errors
    /// Returns [`HubError::Offline`] if offline and not in the runtime cache, or [`HubError`] on HTTP/JSON failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn fetch_model_summary(
        &self,
        source: &HubSource,
    ) -> Result<crate::search::HubModelSummary> {
        let effective_source = source
            .clone()
            .with_endpoint_override(self.config.endpoint_override.as_deref());
        let repo_str = effective_source.repo_id.to_string();
        if self.config.offline
            && let Some(cached) = crate::search::PinnedModelCatalog::find_cached_model(&repo_str)
        {
            return Ok(cached);
        }
        let url = effective_source
            .provider
            .api_model_info_url(&effective_source.repo_id);
        if self.config.offline {
            return Err(HubError::Offline {
                url,
                reason: OFFLINE_REASON.to_owned(),
            });
        }
        let token = self.config.hub_token_for_url(&url);
        let bytes = self
            .transport
            .get_json(&url, token.as_ref())
            .await
            .map_err(|err| map_http_401(err, &repo_str))?;
        let mut summary = crate::search::parse_hub_model_single_json(&bytes)?;
        let needs_config_probe = matches!(
            summary.compatibility,
            crate::search::FlmCompatibilityVerdict::InspectRequired
        ) || !summary
            .tags
            .iter()
            .any(|t| t.starts_with(MODEL_TYPE_TAG_PREFIX));
        if needs_config_probe {
            match self.resolve(&effective_source, CONFIG_JSON_FILENAME).await {
                Ok(cfg_bytes) => {
                    crate::search_wire::enrich_summary_from_config_json(&mut summary, &cfg_bytes);
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        repo = %repo_str,
                        "Unable to fetch config.json during Hub model summary inspection"
                    );
                }
            }
        }
        crate::search::PinnedModelCatalog::record_discovered_models(std::slice::from_ref(&summary));
        Ok(summary)
    }

    /// Convenience wrapper downloading all files in a repository with a no-op progress listener.
    ///
    /// # Errors
    /// Returns [`HubError`] if offline mode is active, network fails, or digest verification fails.
    pub async fn download(&self, source: &HubSource, models_dir: &Path) -> Result<PathBuf> {
        self.download_repo(source, models_dir, None, |progress| {
            tracing::trace!(?progress, "download progress");
        })
        .await
    }

    /// Checks whether the filesystem holding `target_dir` can fit `required_bytes` plus
    /// [`DISK_BUDGET_MARGIN_BYTES`].
    ///
    /// # Errors
    /// Returns [`HubError::InsufficientDiskSpace`] if available space is below the requirement,
    /// or [`HubError::DiskSpaceQueryFailed`] if the filesystem could not be queried at all.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn check_disk_budget(&self, target_dir: &Path, required_bytes: u64) -> Result<()> {
        let required = required_bytes.saturating_add(DISK_BUDGET_MARGIN_BYTES);
        let probe = nearest_existing_ancestor(target_dir);
        let available =
            fs4::available_space(probe).map_err(|source| HubError::DiskSpaceQueryFailed {
                path: probe.display().to_string(),
                source,
            })?;
        if available < required {
            return Err(HubError::InsufficientDiskSpace {
                required_bytes: required,
                available_bytes: available,
            });
        }
        Ok(())
    }

    /// Downloads all files in a model repository into `models_dir/<folder>`, verifying LFS SHA-256 and git blob SHA-1 digests.
    ///
    /// Thin wrapper around [`Self::download_repo_with_cancel`] with a token that never fires.
    ///
    /// # Errors
    /// Returns [`HubError`] if network transfer, disk I/O, or digest verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn download_repo(
        &self,
        source: &HubSource,
        models_dir: &Path,
        folder_override: Option<&str>,
        on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<PathBuf> {
        self.download_repo_with_cancel(
            source,
            models_dir,
            folder_override,
            DownloadCancel::never(),
            on_progress,
        )
        .await
    }

    /// Downloads all files in a model repository into `models_dir/<folder>`, transferring up to
    /// [`HubClientConfig::max_parallel_files`] files concurrently and observing `cancel` between
    /// files, while waiting for response headers, between streamed chunks and during retry
    /// back-off (`L84.D.1`).
    ///
    /// On cancellation the partial file being written is removed, the `.downloading` marker is
    /// replaced by a `.failed` marker (like any other failure) and a
    /// [`HubDownloadProgress::Failed`] event is emitted before [`HubError::Cancelled`] is
    /// returned. Files that were already verified stay on disk for a later resume.
    ///
    /// # Errors
    /// Returns [`HubError::Cancelled`] if `cancel` fired, [`HubError::InvalidParallelism`] if the
    /// configured parallelism is `0`, or [`HubError`] if network transfer, disk I/O, or digest
    /// verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn download_repo_with_cancel(
        &self,
        source: &HubSource,
        models_dir: &Path,
        folder_override: Option<&str>,
        cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<PathBuf> {
        let folder_name = folder_override.unwrap_or_else(|| source.repo_id.folder_name());
        validate_relative_path(folder_name)?;
        let target_dir = models_dir.join(folder_name);

        tokio::fs::create_dir_all(&target_dir)
            .await
            .map_err(|source_err| HubError::Io {
                path: target_dir.clone(),
                source: source_err,
            })?;

        let single_flight_guard =
            acquire_active_repo_download_guard(&target_dir, &source.repo_id.to_string())?;

        let downloading_marker = target_dir.join(FILE_DOWNLOADING_MARKER);
        let failed_marker = target_dir.join(FILE_FAILED_MARKER);

        if matches!(tokio::fs::try_exists(&failed_marker).await, Ok(true))
            && let Err(err) = tokio::fs::remove_file(&failed_marker).await
            && err.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                path = %failed_marker.display(),
                error = %err,
                "Failed removing stale .failed marker"
            );
        }

        tokio::fs::write(&downloading_marker, source.repo_id.to_string())
            .await
            .map_err(|source_err| HubError::Io {
                path: downloading_marker.clone(),
                source: source_err,
            })?;

        let outcome = match self
            .execute_repo_download(source, &target_dir, &cancel, &mut on_progress)
            .await
        {
            Ok(bytes_on_disk) => {
                tracing::info!(
                    repo = %source.repo_id,
                    path = %target_dir.display(),
                    bytes_on_disk = bytes_on_disk,
                    "Model repository download and verification complete"
                );
                if let Err(err) = tokio::fs::remove_file(&downloading_marker).await
                    && err.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        path = %downloading_marker.display(),
                        error = %err,
                        "Failed removing .downloading marker after completion"
                    );
                }
                Ok(target_dir)
            }
            Err(err) => {
                if let Err(write_err) = tokio::fs::write(&failed_marker, err.to_string()).await {
                    tracing::warn!(
                        path = %failed_marker.display(),
                        error = %write_err,
                        "Failed writing .failed marker"
                    );
                }
                if let Err(rem_err) = tokio::fs::remove_file(&downloading_marker).await
                    && rem_err.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        path = %downloading_marker.display(),
                        error = %rem_err,
                        "Failed removing .downloading marker after error"
                    );
                }
                on_progress(HubDownloadProgress::Failed {
                    error: err.to_string(),
                });
                Err(err)
            }
        };
        drop(single_flight_guard);
        outcome
    }

    /// Filesystem repository downloads are unavailable on `wasm32`; browsers must use the OPFS
    /// path of `flm-web` (`L84.D.3`). Thin wrapper around [`Self::download_repo_with_cancel`].
    ///
    /// # Errors
    /// Always returns [`HubError::UnsupportedPlatform`].
    #[cfg(target_arch = "wasm32")]
    pub fn download_repo(
        &self,
        source: &HubSource,
        models_dir: &Path,
        folder_override: Option<&str>,
        on_progress: impl FnMut(HubDownloadProgress),
    ) -> std::future::Ready<Result<PathBuf>> {
        self.download_repo_with_cancel(
            source,
            models_dir,
            folder_override,
            DownloadCancel::never(),
            on_progress,
        )
    }

    /// Filesystem repository downloads are unavailable on `wasm32`; browsers must use the OPFS
    /// path of `flm-web` (`L84.D.3`). Reports the failure through `on_progress` like the native
    /// path and never fabricates a `Ready` event.
    ///
    /// # Errors
    /// Returns [`HubError::Cancelled`] if `cancel` already fired, otherwise
    /// [`HubError::UnsupportedPlatform`].
    #[cfg(target_arch = "wasm32")]
    pub fn download_repo_with_cancel(
        &self,
        source: &HubSource,
        _models_dir: &Path,
        _folder_override: Option<&str>,
        mut cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> std::future::Ready<Result<PathBuf>> {
        let is_cancelled = match &mut cancel {
            DownloadCancel::Bool(rx) => *rx.borrow_and_update(),
            DownloadCancel::Signal(rx) => matches!(
                *rx.borrow_and_update(),
                crate::cancel::DownloadSignal::Paused | crate::cancel::DownloadSignal::Cancelled
            ),
        };
        let err = if is_cancelled {
            HubError::Cancelled {
                repo: source.repo_id.to_string(),
            }
        } else {
            HubError::UnsupportedPlatform(WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED.to_owned())
        };
        on_progress(HubDownloadProgress::Failed {
            error: err.to_string(),
        });
        std::future::ready(Err(err))
    }

    /// Pulls an Ollama model repository to local destination directory (`L144.B.2`).
    ///
    /// # Errors
    /// Returns [`HubError`] if fetching, verification, or file operations fail.
    pub async fn pull_ollama_model(
        &self,
        uri: &crate::uri::ModelSourceUri,
        dest_dir: &Path,
    ) -> Result<crate::ollama::PulledOllamaModel> {
        crate::ollama::pull_ollama_model(self, uri, dest_dir).await
    }

    /// Streams an upstream `.safetensors` shard directly into a 16 KiB-aligned
    /// `EXPERT_BUNDLE_PACKED` destination file via [`crate::bundle_ingest::StreamingBundleIngestor`] (`L180.F`).
    ///
    /// # Errors
    /// Returns [`HubError`] if transport, resume cursor validation, or SHA-256 verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn download_and_transpose_bundle(
        &self,
        url: &str,
        dest_path: &Path,
        expected_total_bytes: u64,
        expected_sha256: &str,
    ) -> Result<crate::bundle_ingest::BundleIngestReceipt> {
        let mut ingestor = crate::bundle_ingest::StreamingBundleIngestor::new(
            dest_path,
            expected_total_bytes,
            expected_sha256,
        );
        ingestor.download_and_transpose_url(self, url).await
    }
}

pub(super) fn map_http_401(err: HubError, repo: &str) -> HubError {
    match err {
        HubError::Http { status: 401, .. } => HubError::AuthRequired {
            repo: repo.to_owned(),
        },
        other => other,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn nearest_existing_ancestor(path: &Path) -> &Path {
    path.ancestors()
        .find(|candidate| candidate.exists())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod summary_config_tests {
    use std::{collections::BTreeMap, sync::Arc};

    use super::{HubClient, HubClientConfig};
    use crate::{
        bridge::{BoxFuture, ChunkSink, HubTransport, RangeRequestHeaders, RangeResponseMeta},
        error::{HubError, Result},
        search::{FlmCompatibilityVerdict, PinnedModelCatalog},
        types::{HubSource, HubToken},
    };

    #[derive(Debug)]
    struct MockJsonTransport {
        routes: BTreeMap<String, Vec<u8>>,
    }

    impl HubTransport for MockJsonTransport {
        fn get_json<'a>(
            &'a self,
            url: &'a str,
            _auth: Option<&'a HubToken>,
        ) -> BoxFuture<'a, Result<Vec<u8>>> {
            Box::pin(async move {
                self.routes.get(url).cloned().ok_or_else(|| HubError::Http {
                    url: url.to_owned(),
                    status: 404,
                    message: "not found".to_owned(),
                })
            })
        }

        fn get_range_streaming<'a>(
            &'a self,
            url: &'a str,
            _req: &'a RangeRequestHeaders,
            _auth: Option<&'a HubToken>,
            _sink: ChunkSink<'a>,
        ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
            Box::pin(async move {
                Err(HubError::Http {
                    url: url.to_owned(),
                    status: 404,
                    message: "unused".to_owned(),
                })
            })
        }
    }

    #[tokio::test]
    async fn test_fetch_model_summary_inspects_config_json_and_caches_summary() {
        let mut routes = BTreeMap::new();
        routes.insert(
            "https://huggingface.co/api/models/acme-lab/novel-omni-4b?blobs=true".to_owned(),
            br#"{"id":"acme-lab/novel-omni-4b","downloads":99,"likes":12,"pipeline_tag":"text-generation","tags":["safetensors"]}"#.to_vec(),
        );
        routes.insert(
            "https://huggingface.co/acme-lab/novel-omni-4b/resolve/main/config.json".to_owned(),
            br#"{"model_type":"qwen2_5_omni","architectures":["Qwen2_5OmniForConditionalGeneration"],"vision_config":{},"audio_config":{"num_mel_bins":128},"quantization_config":{"bits":4}}"#.to_vec(),
        );
        let client = HubClient::with_transport(
            HubClientConfig::default(),
            Arc::new(MockJsonTransport { routes }),
        );
        let source = HubSource::parse("acme-lab/novel-omni-4b").expect("valid HubSource");
        let summary = client
            .fetch_model_summary(&source)
            .await
            .expect("fetch_model_summary must succeed");
        assert_eq!(
            summary.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "qwen2".to_owned(),
                bits: 4,
            }
        );
        assert!(summary.modalities.supports_vision);
        assert!(summary.modalities.supports_audio);
        assert!(summary.tags.contains(&"model_type:qwen2_5_omni".to_owned()));

        let cached = PinnedModelCatalog::find_cached_model("acme-lab/novel-omni-4b")
            .expect("summary must be cached in PinnedModelCatalog");
        assert_eq!(cached.compatibility, summary.compatibility);
        assert!(cached.modalities.supports_audio);
    }

    #[derive(Debug)]
    struct RecordingSearchTransport {
        requested_urls: std::sync::Mutex<Vec<String>>,
    }

    impl RecordingSearchTransport {
        const fn new() -> Self {
            Self {
                requested_urls: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn urls(&self) -> Vec<String> {
            self.requested_urls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }
    }

    impl HubTransport for RecordingSearchTransport {
        fn get_json<'a>(
            &'a self,
            url: &'a str,
            _auth: Option<&'a HubToken>,
        ) -> BoxFuture<'a, Result<Vec<u8>>> {
            self.requested_urls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(url.to_owned());
            Box::pin(async move { Ok(b"[]".to_vec()) })
        }

        fn get_range_streaming<'a>(
            &'a self,
            url: &'a str,
            _req: &'a RangeRequestHeaders,
            _auth: Option<&'a HubToken>,
            _sink: ChunkSink<'a>,
        ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
            Box::pin(async move {
                Err(HubError::Http {
                    url: url.to_owned(),
                    status: 404,
                    message: "unused".to_owned(),
                })
            })
        }
    }

    #[tokio::test]
    async fn test_search_models_official_hf_endpoint_override_runs_supplemental_fanout() {
        let query = crate::search::HubSearchQuery {
            include_pinned: true,
            ..crate::search::HubSearchQuery::default()
        };

        for official_ep in [
            "https://huggingface.co",
            "https://huggingface.co/",
            "https://www.huggingface.co",
            "https://www.huggingface.co/",
        ] {
            let transport = Arc::new(RecordingSearchTransport::new());
            let cfg = HubClientConfig::default()
                .with_endpoint(official_ep)
                .expect("valid official HF endpoint");
            let transport_dyn: Arc<dyn HubTransport> =
                Arc::<RecordingSearchTransport>::clone(&transport);
            let client = HubClient::with_transport(cfg, transport_dyn);
            let results = client
                .search_models(&query)
                .await
                .expect("official HF search must succeed");
            assert!(
                results.len() <= query.limit.max(1),
                "results must respect query limit"
            );
            let urls = transport.urls();
            assert!(
                urls.iter().any(|u| u.contains("&author=Edge0")),
                "endpoint '{official_ep}' must fan out Edge0 query, got: {urls:?}"
            );
            assert!(
                urls.iter().any(|u| u.contains("&author=mlx-community")),
                "endpoint '{official_ep}' must fan out mlx-community query, got: {urls:?}"
            );
            assert!(
                urls.iter().any(|u| u.contains("&search=4bit")),
                "endpoint '{official_ep}' must fan out 4bit query, got: {urls:?}"
            );
        }

        // Custom mirror endpoint must stay single-query without HF supplemental fan-out.
        let mirror_transport = Arc::new(RecordingSearchTransport::new());
        let mirror_cfg = HubClientConfig::default()
            .with_endpoint("https://hf-mirror.corp.internal/")
            .expect("valid mirror endpoint");
        let mirror_transport_dyn: Arc<dyn HubTransport> =
            Arc::<RecordingSearchTransport>::clone(&mirror_transport);
        let mirror_client = HubClient::with_transport(mirror_cfg, mirror_transport_dyn);
        let mirror_results = mirror_client
            .search_models(&query)
            .await
            .expect("mirror search must succeed");
        assert!(
            mirror_results.len() <= query.limit.max(1),
            "mirror results must respect query limit"
        );
        let mirror_urls = mirror_transport.urls();
        assert_eq!(
            mirror_urls.len(),
            1,
            "custom mirror must not fan out HF supplemental queries: {mirror_urls:?}"
        );
        assert!(
            mirror_urls[0].starts_with("https://hf-mirror.corp.internal/api/models?"),
            "unexpected mirror URL: {}",
            mirror_urls[0]
        );
    }
}
