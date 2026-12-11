//! `HubClient` GGUF resolution, quantized download, and selective layer-shard pull methods (`L144.B.1`, `L190.A`).
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

#[cfg(target_arch = "wasm32")]
use crate::constants::WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED;
#[cfg(not(target_arch = "wasm32"))]
use crate::hub::{
    RepoDownloadTarget, collect_gguf_entries_filtered, collect_gguf_repo_download_entries,
    is_gguf_only_repo_tree, select_gguf_candidates_or_default,
};
use crate::{
    cancel::DownloadCancel,
    client::HubClient,
    error::{HubError, Result},
    hub::{SelectedGguf, resolve_hf_quant, resolve_model_source_uri, resolve_model_uri_str},
    types::{HubDownloadProgress, HubSource, PullOptions, RepoId, RepoTreeEntry},
    uri::ModelSourceUri,
};

impl HubClient {
    /// Resolves GGUF files and sibling mmproj for a repository on Hugging Face Hub (`L144.B.1`).
    ///
    /// # Errors
    /// Returns [`HubError`] if the repository or quantization cannot be resolved.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn resolve_hf_quant(
        &self,
        repo_id: &RepoId,
        quant: Option<&str>,
        revision: Option<&str>,
    ) -> Result<SelectedGguf> {
        resolve_hf_quant(self, repo_id, quant, revision).await
    }

    /// Resolves GGUF files from a universal model source URI (`L144.B.1`).
    ///
    /// # Errors
    /// Returns [`HubError`] if the URI cannot be resolved.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn resolve_model_source_uri(&self, uri: &ModelSourceUri) -> Result<SelectedGguf> {
        resolve_model_source_uri(self, uri).await
    }

    /// Resolves GGUF files from a raw URI string (`hf://...`, `ollama://...`, or local path) (`L144.B.1`).
    ///
    /// # Errors
    /// Returns [`HubError`] if URI parsing or resolution fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn resolve_model_uri_str(&self, uri_str: &str) -> Result<SelectedGguf> {
        resolve_model_uri_str(self, uri_str).await
    }

    /// Downloads only the explicitly selected `entries` from a repository into `models_dir/<folder>`,
    /// reusing the resumable HTTP `Range` transfer pipeline, exclusive `.downloading` guard,
    /// chunked progress callbacks, transient retries, cryptographic digest verification, and
    /// cooperative cancellation (`L190.A`).
    ///
    /// # Errors
    /// Returns [`HubError`] if offline mode is active, disk space is insufficient, cancellation
    /// fires, network transfer fails, or digest verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn download_selected_entries_with_cancel(
        &self,
        source: &HubSource,
        entries: &[RepoTreeEntry],
        models_dir: &Path,
        folder_override: Option<&str>,
        cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<PathBuf> {
        let target = RepoDownloadTarget {
            models_dir,
            folder_override,
        };
        self.download_entries_guarded(source, entries, &target, cancel, &mut on_progress)
            .await
    }

    /// Filesystem downloads are unavailable on `wasm32`; browsers must use the OPFS path (`L84.D.3`).
    ///
    /// # Errors
    /// Returns [`HubError::Cancelled`] if `cancel` fired, otherwise [`HubError::UnsupportedPlatform`].
    #[cfg(target_arch = "wasm32")]
    pub fn download_selected_entries_with_cancel(
        &self,
        source: &HubSource,
        _entries: &[RepoTreeEntry],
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

    /// Downloads a model repository with a single manifest fetch under the exclusive directory
    /// guard, automatically scoping GGUF-only or explicitly quantized (`:Q4_K_M`, `:UD-Q4_K_XL`,
    /// etc.) repositories to ONLY the selected quant shard(s), paired `mmproj`, and tiny companion
    /// metadata files while executing all transfers through the resumable HTTP `Range` pipeline (`L190.A`).
    ///
    /// # Errors
    /// Returns [`HubError`] if manifest resolution, quant selection, disk budget check, transfer,
    /// cancellation, or digest verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn download_model_with_quant_cancel(
        &self,
        source: &HubSource,
        requested_quant: Option<&str>,
        models_dir: &Path,
        folder_override: Option<&str>,
        cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<(PathBuf, Option<SelectedGguf>)> {
        let target = RepoDownloadTarget {
            models_dir,
            folder_override,
        };
        let strata_profile = self.config().strata_profile;
        self.download_filtered_repo_guarded(
            source,
            &target,
            cancel,
            &mut on_progress,
            |effective_source, entries| {
                let wants_gguf_subset = requested_quant.is_some_and(|q| !q.trim().is_empty())
                    || is_gguf_only_repo_tree(&entries);
                if wants_gguf_subset {
                    let selected = select_gguf_candidates_or_default(
                        &entries,
                        &effective_source.repo_id,
                        requested_quant,
                    )?;
                    let download_entries = collect_gguf_repo_download_entries(&entries, &selected);
                    Ok((download_entries, Some(selected)))
                } else {
                    let filtered =
                        crate::strata_pack::filter_strata_repo_files(entries, strata_profile);
                    Ok((filtered, None))
                }
            },
        )
        .await
    }

    /// Filesystem downloads are unavailable on `wasm32`; browsers must use the OPFS path (`L84.D.3`).
    ///
    /// # Errors
    /// Returns [`HubError::Cancelled`] if `cancel` fired, otherwise [`HubError::UnsupportedPlatform`].
    #[cfg(target_arch = "wasm32")]
    pub fn download_model_with_quant_cancel(
        &self,
        source: &HubSource,
        _requested_quant: Option<&str>,
        _models_dir: &Path,
        _folder_override: Option<&str>,
        mut cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> std::future::Ready<Result<(PathBuf, Option<SelectedGguf>)>> {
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

    /// Pull a model repository using [`PullOptions`], downloading `model.safetensors.index.json`
    /// first and filtering weight shards through [`crate::shard_filter::filter_repo_files_for_shard`]
    /// whenever `options.shard_filter` is `Some` and the repository contains a sharded index.
    ///
    /// # Errors
    /// Returns [`HubError`] if manifest resolution, index parsing, shard filtering, disk budget
    /// validation, transfer, cancellation, or cryptographic digest verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn pull(
        &self,
        source: &HubSource,
        options: &PullOptions,
        models_dir: &Path,
        on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<(PathBuf, Option<SelectedGguf>)> {
        self.pull_with_cancel(
            source,
            options,
            models_dir,
            DownloadCancel::never(),
            on_progress,
        )
        .await
    }

    /// Cancellable variant of [`Self::pull`] honoring `options.shard_filter` for sharded
    /// safetensors repositories while delegating full pulls to [`Self::download_model_with_quant_cancel`].
    ///
    /// # Errors
    /// Returns [`HubError`] if offline mode is active, cancellation fires, manifest/index parsing
    /// fails, shard filtering fails, or any selected file transfer/verification fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn pull_with_cancel(
        &self,
        source: &HubSource,
        options: &PullOptions,
        models_dir: &Path,
        cancel: DownloadCancel,
        mut on_progress: impl FnMut(HubDownloadProgress),
    ) -> Result<(PathBuf, Option<SelectedGguf>)> {
        let Some(shard_filter) = options.shard_filter else {
            return self
                .download_model_with_quant_cancel(
                    source,
                    options.requested_quant.as_deref(),
                    models_dir,
                    options.folder_override.as_deref(),
                    cancel,
                    on_progress,
                )
                .await;
        };
        self.pull_with_shard_filter(
            source,
            options,
            shard_filter,
            models_dir,
            cancel,
            &mut on_progress,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn pull_with_shard_filter(
        &self,
        source: &HubSource,
        options: &PullOptions,
        shard_filter: crate::shard_filter::ShardLayerFilter,
        models_dir: &Path,
        cancel: DownloadCancel,
        on_progress: &mut impl FnMut(HubDownloadProgress),
    ) -> Result<(PathBuf, Option<SelectedGguf>)> {
        shard_filter.validate()?;
        if cancel.is_cancelled() {
            let err = if cancel.is_paused() {
                HubError::Paused {
                    repo: source.repo_id.to_string(),
                }
            } else {
                HubError::Cancelled {
                    repo: source.repo_id.to_string(),
                }
            };
            on_progress(HubDownloadProgress::Failed {
                error: err.to_string(),
            });
            return Err(err);
        }

        let effective_source = source
            .clone()
            .with_endpoint_override(self.config().endpoint_override.as_deref());
        on_progress(HubDownloadProgress::FetchingManifest {
            repo: effective_source.repo_id.to_string(),
        });
        let entries = self.list_repo_files(&effective_source).await?;
        let wants_gguf = options
            .requested_quant
            .as_deref()
            .is_some_and(|q| !q.trim().is_empty())
            || is_gguf_only_repo_tree(&entries);
        let (download_entries, selected_gguf) = self
            .select_pull_entries(
                &effective_source,
                entries,
                options,
                shard_filter,
                wants_gguf,
                &cancel,
            )
            .await?;
        let dir = self
            .download_selected_entries_with_cancel(
                source,
                &download_entries,
                models_dir,
                options.folder_override.as_deref(),
                cancel,
                on_progress,
            )
            .await?;
        Ok((dir, selected_gguf))
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn select_pull_entries(
        &self,
        effective_source: &HubSource,
        entries: Vec<RepoTreeEntry>,
        options: &PullOptions,
        shard_filter: crate::shard_filter::ShardLayerFilter,
        wants_gguf: bool,
        cancel: &DownloadCancel,
    ) -> Result<(Vec<RepoTreeEntry>, Option<SelectedGguf>)> {
        let has_st_index = entries
            .iter()
            .any(|entry| entry.path == flm_safetensors::FILE_SAFETENSORS_INDEX);
        if wants_gguf {
            let mut selected = select_gguf_candidates_or_default(
                &entries,
                &effective_source.repo_id,
                options.requested_quant.as_deref(),
            )?;
            if !shard_filter.includes_embed() {
                selected.mmproj_file = None;
            }
            if crate::shard_filter::is_split_gguf_entry_set(&selected.model_files) {
                selected.model_files = crate::shard_filter::filter_split_gguf_entries_via_range(
                    self,
                    effective_source,
                    &selected.model_files,
                    shard_filter,
                    cancel,
                )
                .await?;
            }
            let download_entries =
                collect_gguf_entries_filtered(&entries, &selected, shard_filter.includes_embed());
            return Ok((download_entries, Some(selected)));
        }
        if has_st_index {
            let index_bytes = self
                .resolve(effective_source, flm_safetensors::FILE_SAFETENSORS_INDEX)
                .await?;
            let index_json =
                std::str::from_utf8(&index_bytes).map_err(|err| HubError::InvalidManifest {
                    reason: format!(
                        "{} is not valid UTF-8: {err}",
                        flm_safetensors::FILE_SAFETENSORS_INDEX
                    ),
                })?;
            let filtered = crate::shard_filter::filter_repo_entries_for_shard(
                &entries,
                index_json,
                shard_filter,
            )?;
            tracing::info!(
                repo = %effective_source.repo_id,
                role = %shard_filter.role,
                layer_start = shard_filter.start,
                layer_end = shard_filter.end,
                selected_files = filtered.len(),
                total_repo_files = entries.len(),
                "pulling selective layer-range safetensors shard subset"
            );
            return Ok((filtered, None));
        }
        let filtered =
            crate::strata_pack::filter_strata_repo_files(entries, self.config().strata_profile);
        Ok((filtered, None))
    }

    /// Filesystem pulls are unavailable on `wasm32`; browsers must use the OPFS path (`L84.D.3`).
    ///
    /// # Errors
    /// Returns [`HubError::Cancelled`] if `cancel` fired, otherwise [`HubError::UnsupportedPlatform`].
    #[cfg(target_arch = "wasm32")]
    pub fn pull_with_cancel(
        &self,
        source: &HubSource,
        options: &PullOptions,
        models_dir: &Path,
        cancel: DownloadCancel,
        on_progress: impl FnMut(HubDownloadProgress),
    ) -> std::future::Ready<Result<(PathBuf, Option<SelectedGguf>)>> {
        self.download_model_with_quant_cancel(
            source,
            options.requested_quant.as_deref(),
            models_dir,
            options.folder_override.as_deref(),
            cancel,
            on_progress,
        )
    }
}
