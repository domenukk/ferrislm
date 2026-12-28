//! Direct `HuggingFace` Hub browser resolver & resumable zero-Wasm-heap OPFS downloader (`L66.2`).

use std::{
    collections::HashMap,
    sync::{Arc, RwLock, atomic::Ordering},
};

pub use flm_common::hf_manifest::is_required_model_file;
use flm_get::ROLLING_SHA256_CHUNK_BYTES;

#[cfg(target_arch = "wasm32")]
use super::registry::fetch_with_request;
#[cfg(not(target_arch = "wasm32"))]
use super::transport::{NativeRangeRequestSpec, fetch_http_bytes_native_with_config};
#[cfg(target_arch = "wasm32")]
use super::transport::{
    await_js_promise_with_stall_timeout, parse_retry_after_ms, stream_step_wasm,
};
#[cfg(target_arch = "wasm32")]
use super::types::{
    BEARER_PREFIX, HEADER_ACCEPT, HEADER_AUTHORIZATION, HTTP_METHOD_GET, HTTP_STATUS_OK,
    MIME_APPLICATION_JSON,
};
use super::{
    registry::{
        check_or_wait_download_controls, cleanup_part_progress_meta_in_opfs,
        migrate_unverified_opfs_file_to_part, persist_part_meta_checkpoint_with_etag,
        read_part_progress_meta_from_opfs, resolve_initial_part_offset, seed_verifier_from_handle,
    },
    transport::{compute_retry_backoff_ms, sleep_interruptible_ms},
    types::{
        ApiFetcherFn, ByteFetcherFn, DownloadControlFlags, FileStreamContext, HF_HUB_QUANT_SCHEME,
        HfModelApiInfo, HfRepoSpec, HfSiblingEntry, is_valid_artefact_digest_hex,
        is_valid_sha256_hex,
    },
};
use crate::{
    download::{
        DownloadConfig, DownloadManager, DownloadProgress, DownloadTimer, RollingSha256Verifier,
    },
    error::{Result, WebError},
    manifest::{ModelArtefact, ModelManifest, VerifiedManifest, VerifiedManifestExt},
    opfs_handle::{query_opfs_file_size, rename_opfs_file},
    storage::{
        OpfsHandleMultiplexer, OpfsIoPriority, StreamingBundleIngestor,
        shared_worker_opfs_multiplexer,
    },
};

struct PartChunkWriteState<'a> {
    current_offset: &'a mut u64,
    active_etag: Option<&'a str>,
    timer: &'a DownloadTimer,
    rolling_verifier: &'a mut RollingSha256Verifier,
}

/// Direct `HuggingFace` Hub client resolving metadata and streaming weights into browser OPFS (`L66.2`).
#[derive(Clone)]
pub struct HfHubBrowserClient {
    download_config: DownloadConfig,
    opfs_multiplexer: Arc<OpfsHandleMultiplexer>,
    api_fetcher: Option<Arc<ApiFetcherFn>>,
    byte_fetcher: Option<Arc<ByteFetcherFn>>,
    mock_api_json: Arc<RwLock<HashMap<String, String>>>,
    mock_files: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    active_controls: Arc<RwLock<HashMap<String, DownloadControlFlags>>>,
}

impl core::fmt::Debug for HfHubBrowserClient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HfHubBrowserClient")
            .field("download_config", &self.download_config)
            .field("has_api_fetcher", &self.api_fetcher.is_some())
            .field("has_byte_fetcher", &self.byte_fetcher.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for HfHubBrowserClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HfHubBrowserClient {
    /// Create a new [`HfHubBrowserClient`] with default download configuration and shared worker multiplexer.
    #[must_use]
    pub fn new() -> Self {
        Self::with_multiplexer(shared_worker_opfs_multiplexer())
    }

    /// Create a new [`HfHubBrowserClient`] sharing an existing worker [`OpfsHandleMultiplexer`].
    #[must_use]
    pub fn with_multiplexer(opfs_multiplexer: Arc<OpfsHandleMultiplexer>) -> Self {
        let mut download_config = DownloadConfig {
            allow_unpersisted: true,
            ..DownloadConfig::default()
        };
        if !matches!(
            crate::memory_budget::active_browser_memory_policy(),
            crate::memory_budget::BrowserMemoryPolicy::Desktop
        ) {
            download_config = download_config.with_mobile_stream_window();
        }
        Self {
            download_config,
            opfs_multiplexer,
            api_fetcher: None,
            byte_fetcher: None,
            mock_api_json: Arc::new(RwLock::new(HashMap::new())),
            mock_files: Arc::new(RwLock::new(HashMap::new())),
            active_controls: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Attach an explicit [`OpfsHandleMultiplexer`] governing staging `.part`, manifest, and registry handles (`L181.C`).
    #[must_use]
    pub fn with_opfs_multiplexer(mut self, multiplexer: Arc<OpfsHandleMultiplexer>) -> Self {
        self.opfs_multiplexer = multiplexer;
        self
    }

    /// Return the shared worker [`OpfsHandleMultiplexer`] managing OPFS handles and `256 KiB` write quanta (`L181.C`).
    #[must_use]
    pub const fn opfs_multiplexer(&self) -> &Arc<OpfsHandleMultiplexer> {
        &self.opfs_multiplexer
    }

    /// Return a reference to the client's [`DownloadConfig`].
    #[must_use]
    pub const fn download_config(&self) -> &DownloadConfig {
        &self.download_config
    }

    /// Return or initialize [`DownloadControlFlags`] for `repo_id`.
    #[must_use]
    pub fn control_flags_for_repo(&self, repo_id: &str) -> DownloadControlFlags {
        let mut guard = match self.active_controls.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.entry(repo_id.to_owned()).or_default().clone()
    }

    /// Pause an in-flight repository download while preserving all flushed `.part` bytes in OPFS.
    pub fn pause_download(&self, repo_id: &str) {
        let flags = self.control_flags_for_repo(repo_id);
        flags.return_on_pause.store(true, Ordering::SeqCst);
        flags.pause_flag.store(true, Ordering::SeqCst);
    }

    /// Resume a paused repository download.
    pub fn resume_download(&self, repo_id: &str) {
        let flags = self.control_flags_for_repo(repo_id);
        flags.pause_flag.store(false, Ordering::SeqCst);
        flags.return_on_pause.store(false, Ordering::SeqCst);
        flags.abort_flag.store(false, Ordering::SeqCst);
    }

    /// Cancel/abort an in-flight repository download while preserving already-flushed `.part` bytes in OPFS.
    pub fn cancel_download(&self, repo_id: &str) {
        let flags = self.control_flags_for_repo(repo_id);
        flags.abort_flag.store(true, Ordering::SeqCst);
        flags.pause_flag.store(false, Ordering::SeqCst);
    }

    /// Returns `true` if `repo_id` is currently marked paused.
    #[must_use]
    pub fn is_download_paused(&self, repo_id: &str) -> bool {
        let guard = match self.active_controls.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(repo_id)
            .is_some_and(|f| f.pause_flag.load(Ordering::Acquire))
    }

    /// Override the [`DownloadConfig`] used when streaming chunks to OPFS.
    #[must_use]
    pub fn with_download_config(mut self, config: DownloadConfig) -> Self {
        self.download_config = config;
        self
    }

    /// Inject a custom API metadata fetcher for deterministic native unit testing.
    #[must_use]
    pub fn with_api_fetcher(
        mut self,
        fetcher: impl Fn(&HfRepoSpec) -> Result<String> + Send + Sync + 'static,
    ) -> Self {
        self.api_fetcher = Some(Arc::new(fetcher));
        self
    }

    /// Inject a custom ranged byte fetcher `(url, start_offset, hf_token)` for deterministic native unit testing.
    #[must_use]
    pub fn with_byte_fetcher(
        mut self,
        fetcher: impl Fn(&str, u64, Option<&str>) -> Result<Vec<u8>> + Send + Sync + 'static,
    ) -> Self {
        self.byte_fetcher = Some(Arc::new(fetcher));
        self
    }

    /// Register a mock `HuggingFace` API JSON response for `repo_id_or_url`.
    ///
    /// # Errors
    /// Returns [`WebError::Download`] if the internal lock is poisoned.
    pub fn register_mock_api_json(
        &self,
        repo_id_or_url: impl Into<String>,
        json_body: impl Into<String>,
    ) -> Result<()> {
        self.mock_api_json
            .write()
            .map_err(|err| WebError::Download(format!("mock_api_json write lock poisoned: {err}")))?
            .insert(repo_id_or_url.into(), json_body.into());
        Ok(())
    }

    /// Register a mock file byte payload for `url_or_filename`.
    ///
    /// # Errors
    /// Returns [`WebError::Download`] if the internal lock is poisoned.
    pub fn register_mock_file_bytes(
        &self,
        url_or_filename: impl Into<String>,
        bytes: Vec<u8>,
    ) -> Result<()> {
        self.mock_files
            .write()
            .map_err(|err| WebError::Download(format!("mock_files write lock poisoned: {err}")))?
            .insert(url_or_filename.into(), bytes);
        Ok(())
    }

    /// Build and validate a [`ModelManifest`] from `HuggingFace` API metadata (`L66.2`, `L191.B`).
    ///
    /// Classifies `info.siblings` structurally via [`super::selection::filter_browser_repo_siblings`]
    /// (`SafeTensors`, `Gguf`, or `StrataPack` `MobileLowRam`), extracting 64-bit `size`
    /// and 64-character hex SHA-256 digests from `s.lfs` (`oid`, `size`) or `fallback_digests`.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if no required files exist or any required file lacks a valid size/SHA-256 digest.
    pub fn build_manifest_from_api_info(
        spec: &HfRepoSpec,
        info: &HfModelApiInfo,
        fallback_digests: &HashMap<String, (u64, String)>,
    ) -> Result<ModelManifest> {
        let (_format, selected_siblings) =
            super::selection::filter_browser_repo_siblings(spec, &info.siblings)?;
        let mut artefacts = Vec::with_capacity(selected_siblings.len());
        for sibling in selected_siblings {
            let resolved_digest = match &sibling.lfs {
                Some(lfs) if is_valid_sha256_hex(&lfs.oid) && lfs.size > 0 => {
                    Some((lfs.size, lfs.oid.clone()))
                }
                _ => None,
            };

            let (size_bytes, sha256) = match resolved_digest {
                Some(pair) => pair,
                None => match fallback_digests.get(&sibling.rfilename) {
                    Some((sz, sha)) if *sz > 0 && is_valid_sha256_hex(sha) => (*sz, sha.clone()),
                    _ => match (sibling.size, &sibling.blob_id) {
                        (Some(sz), Some(blob)) if sz > 0 && is_valid_artefact_digest_hex(blob) => {
                            (sz, blob.clone())
                        }
                        _ => {
                            return Err(WebError::Manifest(format!(
                                "Missing LFS or fallback SHA-256 digest for required file '{}'",
                                sibling.rfilename
                            )));
                        }
                    },
                },
            };

            artefacts.push(ModelArtefact::new(
                sibling.rfilename.clone(),
                size_bytes,
                sha256,
            ));
        }

        let model_id = if spec.repo_id.trim().is_empty() {
            info.id.clone()
        } else {
            spec.repo_id.clone()
        };
        let manifest = ModelManifest::new(model_id, HF_HUB_QUANT_SCHEME, artefacts);
        manifest.validate()?;
        Ok(manifest)
    }

    /// Fetch `HuggingFace` repository metadata from `{base_url}/api/models/{repo_id}/revision/{revision}` (`L66.2`).
    ///
    /// # Errors
    /// Returns [`WebError::Download`] or [`WebError::Manifest`] if network fetch or JSON deserialization fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn fetch_model_api_info(&self, spec: &HfRepoSpec) -> Result<HfModelApiInfo> {
        let controls = self.control_flags_for_repo(&spec.repo_id);
        let mut attempt = 0usize;
        loop {
            check_or_wait_download_controls(&controls, &spec.repo_id, 0).await?;
            match self.fetch_model_api_info_once(spec).await {
                Ok(info) => return Ok(info),
                Err(err)
                    if err.is_retryable_download_error()
                        && attempt < self.download_config.max_retries =>
                {
                    attempt += 1;
                    let delay_ms = compute_retry_backoff_ms(
                        attempt,
                        self.download_config.retry_backoff_ms,
                        self.download_config.max_retry_duration_ms,
                        err.retry_after_ms(),
                        attempt as u64,
                    );
                    tracing::warn!(
                        repo = %spec.repo_id,
                        attempt,
                        delay_ms,
                        error = %err,
                        "Retrying HuggingFace API metadata fetch after transient error"
                    );
                    sleep_interruptible_ms(
                        delay_ms,
                        &spec.repo_id,
                        0,
                        Some(&controls.abort_flag),
                        Some(&controls.pause_flag),
                        controls.return_on_pause.load(Ordering::Acquire),
                    )
                    .await?;
                }
                Err(err) => return Err(err),
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn fetch_model_api_info_once(&self, spec: &HfRepoSpec) -> Result<HfModelApiInfo> {
        if let Some(fetcher) = &self.api_fetcher {
            let json_text = fetcher(spec)?;
            return serde_json::from_str::<HfModelApiInfo>(&json_text).map_err(|err| {
                WebError::Manifest(format!("Failed to parse HuggingFace API JSON: {err}"))
            });
        }

        let api_url = spec.api_info_url();
        let maybe_mock = {
            let guard = self.mock_api_json.read().map_err(|err| {
                WebError::Download(format!("mock_api_json read lock poisoned: {err}"))
            })?;
            guard
                .get(&api_url)
                .or_else(|| guard.get(&spec.repo_id))
                .cloned()
        };

        if let Some(json_text) = maybe_mock {
            if json_text == "AUTH_REQUIRED" || json_text == "UNAUTHORIZED" {
                return Err(WebError::AuthRequired {
                    repo: spec.repo_id.clone(),
                });
            }
            return serde_json::from_str::<HfModelApiInfo>(&json_text).map_err(|err| {
                WebError::Manifest(format!("Failed to parse mock HuggingFace API JSON: {err}"))
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            self.fetch_model_api_info_wasm(spec, &api_url).await
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            core::future::ready(()).await;
            let outcome = fetch_http_bytes_native_with_config(
                &self.download_config,
                &NativeRangeRequestSpec {
                    url: &api_url,
                    start_offset: 0,
                    cached_etag: None,
                    range_slice_bytes: None,
                    expected_total: None,
                    hf_token: spec.hf_token.as_deref(),
                    repo_id: &spec.repo_id,
                },
            )?;
            serde_json::from_slice::<HfModelApiInfo>(&outcome.bytes).map_err(|err| {
                WebError::Manifest(format!("Failed to parse HuggingFace API JSON: {err}"))
            })
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn fetch_model_api_info_wasm(
        &self,
        spec: &HfRepoSpec,
        api_url: &str,
    ) -> Result<HfModelApiInfo> {
        use wasm_bindgen::JsCast;

        let init = web_sys::RequestInit::new();
        init.set_method(HTTP_METHOD_GET);
        let headers = web_sys::Headers::new()
            .map_err(|err| WebError::Download(format!("Failed to create Headers: {err:?}")))?;
        headers
            .set(HEADER_ACCEPT, MIME_APPLICATION_JSON)
            .map_err(|err| WebError::Download(format!("Failed to set Accept header: {err:?}")))?;
        if let Some(token) = &spec.hf_token
            && !token.trim().is_empty()
        {
            let auth_val = format!("{BEARER_PREFIX}{}", token.trim());
            headers
                .set(HEADER_AUTHORIZATION, &auth_val)
                .map_err(|err| {
                    WebError::Download(format!("Failed to set Authorization header: {err:?}"))
                })?;
        }
        init.set_headers(&headers);

        let request = web_sys::Request::new_with_str_and_init(api_url, &init).map_err(|err| {
            WebError::Download(format!("Failed to build Request for {api_url}: {err:?}"))
        })?;
        let promise = fetch_with_request(&request)?;
        let resp_val = await_js_promise_with_stall_timeout(
            promise,
            self.download_config.chunk_idle_timeout_ms,
            "Fetch HF API metadata",
        )
        .await?;

        let response: web_sys::Response = resp_val
            .dyn_into()
            .map_err(|err| WebError::Download(format!("Expected Response object: {err:?}")))?;
        let status = response.status();
        if status == 401 || status == 403 {
            return Err(WebError::AuthRequired {
                repo: spec.repo_id.clone(),
            });
        }
        if status != HTTP_STATUS_OK {
            let retry_after_ms = response
                .headers()
                .get("Retry-After")
                .unwrap_or(None)
                .and_then(|v| parse_retry_after_ms(&v, self.download_config.max_retry_duration_ms));
            return Err(WebError::HttpStatus {
                url: api_url.to_owned(),
                status,
                retry_after_ms,
                message: format!(
                    "HuggingFace API request {api_url} failed with HTTP status {status}"
                ),
            });
        }

        let text_promise = response
            .text()
            .map_err(|err| WebError::Download(format!("Failed to read response text: {err:?}")))?;
        let text_val = await_js_promise_with_stall_timeout(
            text_promise,
            self.download_config.chunk_idle_timeout_ms,
            "Read HF API metadata text",
        )
        .await?;
        let json_text = text_val.as_string().ok_or_else(|| {
            WebError::Download("HuggingFace API response body was not a string".to_owned())
        })?;

        serde_json::from_str::<HfModelApiInfo>(&json_text).map_err(|err| {
            WebError::Manifest(format!("Failed to parse HuggingFace API JSON: {err}"))
        })
    }

    /// Resolve a `HuggingFace` repository and stream all unverified required files into OPFS (`L66.2`).
    ///
    /// Checks `.flm_verified.json` in OPFS, downloads every unverified required file from
    /// `{base_url}/{repo_id}/resolve/{revision}/{rfilename}` into OPFS (`{sanitized_dir}__{rfilename}.part`)
    /// using [`DownloadManager`] + [`RollingSha256Verifier`] with HTTP `Range` resumption, per-chunk OPFS
    /// flushing, and zero full-file Wasm heap buffering, commits `<key>.part` to `<key>`, updates
    /// `.flm_verified.json`, and emits [`DownloadProgress`] at every chunk.
    ///
    /// # Errors
    /// Returns [`WebError`] if metadata resolution, streaming download, or SHA-256 verification fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_repo_to_opfs(
        &self,
        spec: &HfRepoSpec,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<VerifiedManifest> {
        let controls = self.control_flags_for_repo(&spec.repo_id);
        controls.abort_flag.store(false, Ordering::SeqCst);
        self.download_repo_to_opfs_with_controls(spec, &controls, on_progress)
            .await
    }

    /// Resolve and download a `HuggingFace` repository to OPFS with explicit [`DownloadControlFlags`].
    ///
    /// # Errors
    /// Returns [`WebError`] if metadata resolution, streaming download, cancellation/pause, or verification fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn download_repo_to_opfs_with_controls(
        &self,
        spec: &HfRepoSpec,
        controls: &DownloadControlFlags,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<VerifiedManifest> {
        self.download_repo_to_opfs_with_controls_and_total(
            spec,
            controls,
            |total_bytes| tracing::trace!(total_bytes, repo = %spec.repo_id, "resolved repo total"),
            on_progress,
        )
        .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(clippy::future_not_send, reason = "JsFuture is !Send on wasm32")
    )]
    pub(crate) async fn download_repo_to_opfs_with_controls_and_total(
        &self,
        spec: &HfRepoSpec,
        controls: &DownloadControlFlags,
        on_repo_total: impl FnOnce(u64),
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<VerifiedManifest> {
        {
            let mut guard = match self.active_controls.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(spec.repo_id.clone(), controls.clone());
        }
        let info = self.fetch_model_api_info(spec).await?;
        let (_format, required_siblings) =
            super::selection::filter_browser_repo_siblings(spec, &info.siblings)?;

        let mut verified_manifest = self.load_verified_manifest(spec).await?;
        let expected_repo_total = required_siblings.iter().fold(0u64, |acc, s| {
            let key = spec.opfs_file_key(&s.rfilename);
            let sz = Self::resolve_sibling_known_lfs(&verified_manifest, s, &key)
                .map(|(bytes, _)| bytes)
                .or(s.size);
            sz.map_or(acc, |bytes| acc.saturating_add(bytes))
        });
        on_repo_total(expected_repo_total);
        let mut fallback_digests: HashMap<String, (u64, String)> = HashMap::new();
        let mut repo_opfs_keys = Vec::with_capacity(required_siblings.len());
        let download_manager = DownloadManager::with_config(self.download_config.clone())
            .with_opfs_multiplexer(Arc::clone(&self.opfs_multiplexer));

        for sibling in required_siblings {
            let opfs_key = spec.opfs_file_key(&sibling.rfilename);
            let part_opfs_key = flm_get::part_file_path(&opfs_key);
            repo_opfs_keys.push(opfs_key.clone());
            let file_url = format!(
                "{}/{}",
                spec.resolve_base_url(),
                sibling.rfilename.trim_start_matches('/')
            );
            let known_lfs = Self::resolve_sibling_known_lfs(&verified_manifest, sibling, &opfs_key);
            let expected_size = known_lfs.as_ref().map(|(sz, _)| *sz).or(sibling.size);

            if let Some((expected_sz, expected_sha)) = Self::verify_cached_sibling_in_opfs(
                &mut verified_manifest,
                &sibling.rfilename,
                &opfs_key,
                known_lfs.as_ref(),
            )
            .await?
            {
                fallback_digests.insert(sibling.rfilename.clone(), (expected_sz, expected_sha));
                on_progress(DownloadProgress::Ready {
                    path: opfs_key,
                    bytes_on_disk: expected_sz,
                });
                continue;
            }

            self.opfs_multiplexer.close_file(&opfs_key)?;
            self.opfs_multiplexer.close_file(&part_opfs_key)?;
            migrate_unverified_opfs_file_to_part(&opfs_key, &part_opfs_key, expected_size).await?;

            let handle = self
                .opfs_multiplexer
                .open_shared_handle(&part_opfs_key, true)
                .await?;
            let part_pin = self.opfs_multiplexer.pin_file_scoped(&part_opfs_key);
            let ingestor = StreamingBundleIngestor::new(
                part_opfs_key.as_str(),
                Arc::clone(&self.opfs_multiplexer),
            );
            let stream_ctx = FileStreamContext {
                spec,
                rfilename: &sibling.rfilename,
                opfs_key: &opfs_key,
                part_opfs_key: &part_opfs_key,
                file_url: &file_url,
                known_lfs,
                expected_size,
                handle: &handle,
                ingestor: &ingestor,
                multiplexer: &self.opfs_multiplexer,
                download_manager: &download_manager,
                controls,
            };
            let stream_res = self
                .stream_and_verify_file(&stream_ctx, &mut on_progress)
                .await;
            let flush_res = self
                .opfs_multiplexer
                .acquire_handle(&part_opfs_key, OpfsIoPriority::BackgroundDownloadWrite)
                .and_then(|flush_guard| flush_guard.flush());
            drop(handle);
            drop(part_pin);
            let close_part_res = self.opfs_multiplexer.close_file(&part_opfs_key);
            let (final_size, final_sha) = match stream_res {
                Ok(pair) => pair,
                Err(err) => {
                    if let Err(flush_err) = flush_res {
                        tracing::debug!(%flush_err, "Failed flushing .part handle on error");
                    }
                    if let Err(close_err) = close_part_res {
                        tracing::debug!(%close_err, file = %part_opfs_key, "Failed closing multiplexed .part handle on error");
                    }
                    return Err(err);
                }
            };
            if let Err(flush_err) = flush_res {
                if let Err(close_err) = close_part_res {
                    tracing::warn!(%close_err, file = %part_opfs_key, "Failed closing multiplexed .part handle after flush error");
                }
                return Err(flush_err);
            }
            close_part_res?;
            self.opfs_multiplexer.close_file(&opfs_key)?;

            rename_opfs_file(&part_opfs_key, &opfs_key).await?;
            cleanup_part_progress_meta_in_opfs(&self.opfs_multiplexer, &part_opfs_key).await;
            on_progress(DownloadProgress::Ready {
                path: opfs_key.clone(),
                bytes_on_disk: final_size,
            });

            fallback_digests.insert(sibling.rfilename.clone(), (final_size, final_sha.clone()));
            verified_manifest.add_verified(ModelArtefact::new(opfs_key, final_size, final_sha));
            self.save_verified_manifest(spec, &verified_manifest)
                .await?;
        }

        let manifest = Self::build_manifest_from_api_info(spec, &info, &fallback_digests)?;
        self.record_cached_model(&spec.repo_id, repo_opfs_keys, manifest.total_bytes)
            .await?;

        Ok(verified_manifest)
    }

    fn resolve_sibling_known_lfs(
        verified_manifest: &VerifiedManifest,
        sibling: &HfSiblingEntry,
        opfs_key: &str,
    ) -> Option<(u64, String)> {
        match &sibling.lfs {
            Some(lfs) if is_valid_sha256_hex(&lfs.oid) && lfs.size > 0 => {
                Some((lfs.size, lfs.oid.clone()))
            }
            _ => match (sibling.size, &sibling.blob_id) {
                (Some(sz), Some(blob)) if sz > 0 && is_valid_artefact_digest_hex(blob) => {
                    Some((sz, blob.clone()))
                }
                _ => Self::find_verified_digest(verified_manifest, &sibling.rfilename, opfs_key),
            },
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn verify_cached_sibling_in_opfs(
        verified_manifest: &mut VerifiedManifest,
        rfilename: &str,
        opfs_key: &str,
        known_lfs: Option<&(u64, String)>,
    ) -> Result<Option<(u64, String)>> {
        let Some((expected_size, expected_sha)) = known_lfs else {
            return Ok(None);
        };
        let candidate_opfs =
            ModelArtefact::new(opfs_key.to_owned(), *expected_size, expected_sha.clone());
        let candidate_rel =
            ModelArtefact::new(rfilename.to_owned(), *expected_size, expected_sha.clone());
        let already_marked = verified_manifest.is_artefact_verified(&candidate_opfs)
            || verified_manifest.is_artefact_verified(&candidate_rel);
        if !already_marked {
            return Ok(None);
        }
        let existing_size = match query_opfs_file_size(opfs_key).await? {
            Some(sz) => Some(sz),
            None => query_opfs_file_size(rfilename).await?,
        };
        if existing_size == Some(*expected_size) {
            verified_manifest.add_verified(candidate_opfs);
            return Ok(Some((*expected_size, expected_sha.clone())));
        }
        Ok(None)
    }

    fn find_verified_digest(
        verified: &VerifiedManifest,
        rfilename: &str,
        opfs_key: &str,
    ) -> Option<(u64, String)> {
        for (rel_path, rec) in &verified.files {
            if (rel_path == rfilename || rel_path == opfs_key) && rec.size > 0 {
                let digest_hex = rec
                    .digest
                    .as_ref()
                    .map(|d| d.as_hex().to_owned())
                    .or_else(|| rec.sha256.clone());
                if let Some(sha) = digest_hex
                    && is_valid_artefact_digest_hex(&sha)
                {
                    return Some((rec.size, sha));
                }
            }
        }
        None
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn stream_and_verify_file(
        &self,
        ctx: &FileStreamContext<'_>,
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<(u64, String)> {
        if let Some(already_verified) = resolve_initial_part_offset(ctx, on_progress).await? {
            return Ok(already_verified);
        }
        let start_offset = ctx.handle.get_size()?;
        let mut active_etag = if start_offset > 0 {
            read_part_progress_meta_from_opfs(ctx.multiplexer, ctx.part_opfs_key)
                .await?
                .and_then(|m| m.etag)
        } else {
            None
        };
        let expected_total = if let Some(sz) = ctx.expected_size {
            sz
        } else {
            tracing::trace!("expected_size not known ahead of stream");
            0
        };
        let mut rolling_verifier = RollingSha256Verifier::new(ROLLING_SHA256_CHUNK_BYTES);
        if start_offset > 0 {
            on_progress(DownloadProgress::Downloading {
                done_bytes: start_offset,
                total_bytes: expected_total.max(start_offset),
                bytes_per_s: 0.0,
                eta_secs: None,
            });
            seed_verifier_from_handle(ctx.handle, start_offset, &mut rolling_verifier)?;
            persist_part_meta_checkpoint_with_etag(ctx, start_offset, active_etag.as_deref()).await;
        }

        let mut current_offset = start_offset;
        let mut attempt = 0usize;
        let timer = DownloadTimer::new(start_offset);

        loop {
            check_or_wait_download_controls(ctx.controls, &ctx.spec.repo_id, current_offset)
                .await?;
            let offset_before_step = current_offset;
            let step_res = self
                .execute_file_transfer_step(
                    ctx,
                    &mut current_offset,
                    &mut active_etag,
                    &timer,
                    &mut rolling_verifier,
                    on_progress,
                )
                .await;

            match step_res {
                Ok(()) => {
                    if expected_total > 0 && current_offset < expected_total {
                        if self.download_config.range_slice_bytes.is_some()
                            && current_offset > offset_before_step
                        {
                            attempt = 0;
                            continue;
                        }
                        let incomplete_err = WebError::Download(format!(
                            "Incomplete stream for '{}': expected {expected_total} bytes, got {current_offset}",
                            ctx.opfs_key
                        ));
                        self.wait_or_fail_retry(
                            ctx,
                            &mut attempt,
                            current_offset,
                            offset_before_step,
                            active_etag.as_deref(),
                            incomplete_err,
                        )
                        .await?;
                        continue;
                    }
                    break;
                }
                Err(err) => {
                    self.wait_or_fail_retry(
                        ctx,
                        &mut attempt,
                        current_offset,
                        offset_before_step,
                        active_etag.as_deref(),
                        err,
                    )
                    .await?;
                }
            }
        }

        Self::finalize_and_verify_stream(ctx, current_offset, &rolling_verifier, on_progress)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn wait_or_fail_retry(
        &self,
        ctx: &FileStreamContext<'_>,
        attempt: &mut usize,
        current_offset: u64,
        offset_before_step: u64,
        active_etag: Option<&str>,
        err: WebError,
    ) -> Result<()> {
        if let Err(flush_err) = ctx.handle.flush() {
            tracing::debug!(%flush_err, "Failed flushing .part handle before retry");
        }
        persist_part_meta_checkpoint_with_etag(ctx, current_offset, active_etag).await;
        if current_offset > offset_before_step {
            // Forward byte progress was durably made before the stream dropped; reset hard-error counter.
            *attempt = 0;
        }
        if !err.is_retryable_download_error() || *attempt >= self.download_config.max_retries {
            return Err(err);
        }
        *attempt += 1;
        let delay_ms = compute_retry_backoff_ms(
            *attempt,
            self.download_config.retry_backoff_ms,
            self.download_config.max_retry_duration_ms,
            err.retry_after_ms(),
            current_offset.wrapping_add(*attempt as u64),
        );
        tracing::warn!(
            file = %ctx.opfs_key,
            attempt = *attempt,
            persisted_offset = current_offset,
            delay_ms,
            error = %err,
            "Transient download error; resuming from persisted OPFS .part offset"
        );
        sleep_interruptible_ms(
            delay_ms,
            &ctx.spec.repo_id,
            current_offset,
            Some(&ctx.controls.abort_flag),
            Some(&ctx.controls.pause_flag),
            ctx.controls.return_on_pause.load(Ordering::Acquire),
        )
        .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn execute_file_transfer_step(
        &self,
        ctx: &FileStreamContext<'_>,
        current_offset: &mut u64,
        active_etag: &mut Option<String>,
        timer: &DownloadTimer,
        rolling_verifier: &mut RollingSha256Verifier,
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<()> {
        let maybe_mock_bytes =
            self.lookup_test_bytes(ctx.spec, ctx.rfilename, ctx.file_url, *current_offset)?;
        #[cfg(not(target_arch = "wasm32"))]
        let maybe_mock_bytes = if let Some(bytes) = maybe_mock_bytes {
            Some(bytes)
        } else {
            let outcome = fetch_http_bytes_native_with_config(
                &self.download_config,
                &NativeRangeRequestSpec {
                    url: ctx.file_url,
                    start_offset: *current_offset,
                    cached_etag: active_etag.as_deref(),
                    range_slice_bytes: self.download_config.range_slice_bytes,
                    expected_total: ctx.expected_size,
                    hf_token: ctx.spec.hf_token.as_deref(),
                    repo_id: &ctx.spec.repo_id,
                },
            )?;
            if outcome.reset_to_zero {
                ctx.handle.truncate(0)?;
                *current_offset = 0;
                *rolling_verifier = RollingSha256Verifier::new(ROLLING_SHA256_CHUNK_BYTES);
            }
            if outcome.etag.is_some() {
                *active_etag = outcome.etag;
            }
            Some(outcome.bytes)
        };
        if let Some(step_bytes) = maybe_mock_bytes {
            return self
                .write_buffered_chunks_to_part(
                    ctx,
                    &step_bytes,
                    PartChunkWriteState {
                        current_offset,
                        active_etag: active_etag.as_deref(),
                        timer,
                        rolling_verifier,
                    },
                    on_progress,
                )
                .await;
        }

        #[cfg(target_arch = "wasm32")]
        {
            stream_step_wasm(
                &self.download_config,
                ctx,
                current_offset,
                active_etag,
                timer,
                rolling_verifier,
                on_progress,
            )
            .await
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            core::future::ready(()).await;
            Err(WebError::Download(format!(
                "Unreachable native download branch for '{}'",
                ctx.file_url
            )))
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn write_buffered_chunks_to_part(
        &self,
        ctx: &FileStreamContext<'_>,
        step_bytes: &[u8],
        state: PartChunkWriteState<'_>,
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<()> {
        let PartChunkWriteState {
            current_offset,
            active_etag,
            timer,
            rolling_verifier,
        } = state;
        let step_len_u64 = u64::try_from(step_bytes.len())
            .map_err(|err| WebError::Download(format!("Payload length overflow: {err}")))?;
        let total_expected = ctx
            .expected_size
            .unwrap_or_else(|| current_offset.saturating_add(step_len_u64));
        let chunk_size = self.download_config.chunk_size_bytes.max(1);

        let mut last_checkpoint_offset = *current_offset;
        for chunk in step_bytes.chunks(chunk_size) {
            if ctx.controls.abort_flag.load(Ordering::Acquire)
                || ctx.controls.pause_flag.load(Ordering::Acquire)
            {
                ctx.handle.flush()?;
                persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag).await;
                last_checkpoint_offset = *current_offset;
            }
            check_or_wait_download_controls(ctx.controls, &ctx.spec.repo_id, *current_offset)
                .await?;
            let written = ctx.ingestor.flush_strip(*current_offset, chunk)?;
            if written != chunk.len() {
                return Err(WebError::Opfs(format!(
                    "Short multiplexed OPFS download write on '{}': wrote {written} of {} bytes",
                    ctx.part_opfs_key,
                    chunk.len()
                )));
            }
            rolling_verifier.update(chunk);
            let chunk_u64 = u64::try_from(chunk.len()).map_err(|err| {
                WebError::Download(format!("Chunk length conversion error: {err}"))
            })?;
            *current_offset = current_offset
                .checked_add(chunk_u64)
                .ok_or_else(|| WebError::Download("Offset overflow".to_owned()))?;
            if current_offset.saturating_sub(last_checkpoint_offset)
                >= super::transport::OPFS_PART_CHECKPOINT_INTERVAL_BYTES
                || *current_offset >= total_expected
            {
                ctx.handle.flush()?;
                persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag).await;
                last_checkpoint_offset = *current_offset;
            }
            let (bytes_per_s, eta_secs) =
                timer.compute_metrics(*current_offset, total_expected.max(*current_offset));
            on_progress(DownloadProgress::Downloading {
                done_bytes: *current_offset,
                total_bytes: total_expected.max(*current_offset),
                bytes_per_s,
                eta_secs,
            });
        }
        ctx.handle.flush()?;
        persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag).await;
        Ok(())
    }

    fn finalize_and_verify_stream(
        ctx: &FileStreamContext<'_>,
        offset: u64,
        rolling_verifier: &RollingSha256Verifier,
        on_progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<(u64, String)> {
        let (actual_sha256, _) = rolling_verifier.clone().finalize();
        let expected_sha = match &ctx.known_lfs {
            Some((_, sha)) => sha.clone(),
            None => actual_sha256.clone(),
        };
        let actual_sha = if expected_sha.len() == 40 {
            let mut full_buf = vec![
                0u8;
                match usize::try_from(offset).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }
            ];
            ctx.handle.read_at(0, &mut full_buf)?;
            flm_get::verify::compute_git_blob_sha1_hex(&full_buf)
        } else {
            actual_sha256
        };
        if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
            let reclaimed = ctx
                .multiplexer
                .truncate_file_to_boundary(ctx.part_opfs_key, 0)?;
            tracing::debug!(reclaimed, file = %ctx.part_opfs_key, "Truncated corrupt .part file");
            return Err(WebError::DigestMismatch {
                expected: expected_sha,
                actual: actual_sha,
            });
        }

        let actual_len = ctx.handle.get_size()?;
        if actual_len == offset {
            on_progress(DownloadProgress::Verifying {
                bytes_done: offset,
                bytes_total: offset,
            });
        } else {
            ctx.download_manager.verify_handle_integrity(
                ctx.handle,
                &expected_sha,
                offset,
                &mut *on_progress,
            )?;
        }
        Ok((offset, expected_sha))
    }

    fn lookup_test_bytes(
        &self,
        spec: &HfRepoSpec,
        rfilename: &str,
        file_url: &str,
        start_offset: u64,
    ) -> Result<Option<Vec<u8>>> {
        if let Some(byte_fetcher) = &self.byte_fetcher {
            let bytes = byte_fetcher(file_url, start_offset, spec.hf_token.as_deref())?;
            return Ok(Some(bytes));
        }

        let maybe_full = {
            let guard = self.mock_files.read().map_err(|err| {
                WebError::Download(format!("mock_files read lock poisoned: {err}"))
            })?;
            guard
                .get(file_url)
                .or_else(|| guard.get(rfilename))
                .cloned()
        };

        match maybe_full {
            Some(full) => {
                let start_usize = usize::try_from(start_offset).map_err(|err| {
                    WebError::Download(format!("Start offset conversion error: {err}"))
                })?;
                let tail = full.get(start_usize..).ok_or_else(|| {
                    WebError::Download(format!(
                        "Start offset {start_offset} exceeds mock file length {}",
                        full.len()
                    ))
                })?;
                let bounded = match self.download_config.range_slice_bytes {
                    Some(slice_bytes) if slice_bytes > 0 => {
                        let cap = usize::try_from(slice_bytes).unwrap_or(tail.len());
                        tail.get(..cap.min(tail.len())).unwrap_or(tail)
                    }
                    _ => tail,
                };
                Ok(Some(bounded.to_vec()))
            }
            None => Ok(None),
        }
    }
}
