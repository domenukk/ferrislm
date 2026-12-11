//! OPFS model download, cache enumeration/deletion, and hot-reload config operations for [`super::WorkerHost`].

use std::sync::{Arc, Mutex, atomic::AtomicBool};

/// Marker requiring `Send` on multi-threaded native hosts while allowing `!Send` JS closures on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait WorkerCallbackSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> WorkerCallbackSend for T {}

/// Marker requiring `Send` on multi-threaded native hosts while allowing `!Send` JS closures on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub trait WorkerCallbackSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> WorkerCallbackSend for T {}

use super::{FINISH_REASON_ABORT, FINISH_REASON_DOWNLOAD_COMPLETE, WorkerHost};
use crate::{
    DownloadProgress,
    error::{Result, WebError},
    protocol::WorkerResponse,
};

/// Minimum interval between `WorkerResponse::DownloadProgress::Downloading` frames (`~10 Hz`),
/// preventing `350+ msg/sec` per-chunk `postMessage` floods on the browser UI thread.
const DOWNLOAD_PROGRESS_MIN_EMIT_INTERVAL_MS: f64 = 100.0;

/// Only emit intermediate `Verifying` events for artefacts at least `1 MiB` (or after throttle),
/// avoiding flicker on tiny metadata files like `config.json` / `chat_template.jinja`.
const LARGE_VERIFY_EMIT_THRESHOLD_BYTES: u64 = 1024 * 1024;

/// Canonical OPFS repository URI prefix expected by Dart `WebGpuWorkerProtocol.opfsModelPath`.
const OPFS_REPO_URI_PREFIX: &str = "opfs://models/";

fn monotonic_now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::{sync::OnceLock, time::Instant};
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
}

/// Aggregates per-file `HfHubBrowserClient` events into monotonic, time-throttled repository-level
/// [`DownloadProgress`] frames and suppresses premature per-sibling [`DownloadProgress::Ready`].
struct RepoDownloadProgressAggregator {
    completed_bytes: u64,
    peak_total_bytes: u64,
    last_emit_ms: f64,
    has_emitted_downloading: bool,
    last_bytes_per_s: f64,
}

impl RepoDownloadProgressAggregator {
    const fn new() -> Self {
        Self {
            completed_bytes: 0,
            peak_total_bytes: 0,
            last_emit_ms: 0.0,
            has_emitted_downloading: false,
            last_bytes_per_s: 0.0,
        }
    }

    const fn seed_repo_total(&mut self, total_bytes: u64) {
        if total_bytes > self.peak_total_bytes {
            self.peak_total_bytes = total_bytes;
        }
    }

    const fn completed_bytes(&self) -> u64 {
        self.completed_bytes
    }

    fn estimate_eta_secs(done: u64, total: u64, bytes_per_s: f64) -> Option<u64> {
        if total <= done || !bytes_per_s.is_finite() || bytes_per_s <= 0.0 {
            return None;
        }
        let remaining = total - done;
        let [b0, b1, b2, b3, b4, b5, b6, b7] = remaining.to_le_bytes();
        let lo = u32::from_le_bytes([b0, b1, b2, b3]);
        let hi = u32::from_le_bytes([b4, b5, b6, b7]);
        let remaining_f64 = f64::from(hi) * 4_294_967_296.0 + f64::from(lo);
        let remaining_secs = remaining_f64 / bytes_per_s;
        match std::time::Duration::try_from_secs_f64(remaining_secs) {
            Ok(dur) => Some(
                dur.as_secs()
                    .saturating_add(u64::from(dur.subsec_nanos() > 0)),
            ),
            Err(err) => {
                tracing::trace!(%err, remaining_secs, "ETA duration overflow");
                None
            }
        }
    }

    fn ingest(&mut self, event: DownloadProgress, now_ms: f64) -> Option<DownloadProgress> {
        let elapsed_ok = !self.has_emitted_downloading
            || (now_ms - self.last_emit_ms) >= DOWNLOAD_PROGRESS_MIN_EMIT_INTERVAL_MS;
        match event {
            DownloadProgress::Downloading {
                done_bytes,
                total_bytes,
                bytes_per_s,
                eta_secs,
            } => {
                let agg_done = self.completed_bytes.saturating_add(done_bytes);
                let prev_peak = self.peak_total_bytes;
                let agg_total = self
                    .completed_bytes
                    .saturating_add(total_bytes)
                    .max(agg_done)
                    .max(prev_peak);
                self.peak_total_bytes = agg_total;
                if bytes_per_s.is_finite() && bytes_per_s > 0.0 {
                    self.last_bytes_per_s = bytes_per_s;
                }
                let effective_speed = if bytes_per_s > 0.0 {
                    bytes_per_s
                } else {
                    self.last_bytes_per_s
                };
                let total_grew = agg_total > prev_peak;
                let file_finished = total_bytes > 0 && done_bytes >= total_bytes;
                if !elapsed_ok && !total_grew && !file_finished {
                    return None;
                }
                self.has_emitted_downloading = true;
                self.last_emit_ms = now_ms;
                let repo_eta =
                    Self::estimate_eta_secs(agg_done, agg_total, effective_speed).or(eta_secs);
                Some(DownloadProgress::Downloading {
                    done_bytes: agg_done,
                    total_bytes: agg_total,
                    bytes_per_s: effective_speed,
                    eta_secs: repo_eta,
                })
            }
            DownloadProgress::Verifying {
                bytes_done,
                bytes_total,
            } => {
                let agg_done = self.completed_bytes.saturating_add(bytes_done);
                let agg_total = self
                    .completed_bytes
                    .saturating_add(bytes_total)
                    .max(agg_done)
                    .max(self.peak_total_bytes);
                self.peak_total_bytes = agg_total;
                if bytes_total < LARGE_VERIFY_EMIT_THRESHOLD_BYTES && !elapsed_ok {
                    return None;
                }
                self.has_emitted_downloading = true;
                self.last_emit_ms = now_ms;
                Some(DownloadProgress::Verifying {
                    bytes_done: agg_done,
                    bytes_total: agg_total,
                })
            }
            DownloadProgress::Ready { bytes_on_disk, .. } => {
                // Intermediate sibling file verified (e.g. `chat_template.jinja` or `config.json`).
                // Never emit repo-level `Ready` until `download_repo_to_opfs` completes all siblings.
                self.completed_bytes = self.completed_bytes.saturating_add(bytes_on_disk);
                self.peak_total_bytes = self.peak_total_bytes.max(self.completed_bytes);
                if !elapsed_ok {
                    return None;
                }
                self.has_emitted_downloading = true;
                self.last_emit_ms = now_ms;
                Some(DownloadProgress::Downloading {
                    done_bytes: self.completed_bytes,
                    total_bytes: self.peak_total_bytes,
                    bytes_per_s: self.last_bytes_per_s,
                    eta_secs: Self::estimate_eta_secs(
                        self.completed_bytes,
                        self.peak_total_bytes,
                        self.last_bytes_per_s,
                    ),
                })
            }
            DownloadProgress::Failed { error } => Some(DownloadProgress::Failed { error }),
        }
    }
}

impl WorkerHost {
    pub(super) fn parse_config_key_value_patches<V: Into<serde_json::Value>>(
        request_id: u64,
        entries: impl IntoIterator<Item = (String, V)>,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<Vec<flm_config::ConfigPatch>> {
        let iter = entries.into_iter();
        let (lower, _) = iter.size_hint();
        let mut patches = Vec::with_capacity(lower);
        for (key, value) in iter {
            match crate::OpfsConfigStore::parse_worker_config_entry(&key, value.into()) {
                Ok(patch) => patches.push(patch),
                Err(err) => {
                    return Err(Self::report_request_failure(
                        on_response,
                        request_id,
                        WebError::Worker(format!("invalid config patch for {key}: {err}")),
                    ));
                }
            }
        }
        Ok(patches)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn handle_config_snapshot(
        &mut self,
        request_id: u64,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        let engine = match self.ensure_config_engine().await {
            Ok(eng) => eng,
            Err(err) => {
                return Err(Self::report_request_failure(on_response, request_id, err));
            }
        };
        let snap = engine.current_snapshot();
        let mut config = snap.config;
        config.tools.enabled_tools = config.tools.effective_tool_entries();
        on_response(WorkerResponse::ConfigSnapshotReady {
            request_id,
            toml_text: snap.toml_text,
            mcp_json_text: snap.mcp_json_text,
            persisted_path: snap.persisted_path,
            config,
        });
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn apply_config_patches(
        &mut self,
        request_id: u64,
        patches: &[flm_config::ConfigPatch],
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        let engine = match self.ensure_config_engine().await {
            Ok(eng) => eng,
            Err(err) => {
                return Err(Self::report_request_failure(on_response, request_id, err));
            }
        };
        let snap = match engine.apply_patches(patches) {
            Ok(s) => s,
            Err(err) => {
                return Err(Self::report_request_failure(
                    on_response,
                    request_id,
                    WebError::Worker(format!("failed applying OPFS config patches: {err}")),
                ));
            }
        };
        let mut config = snap.config;
        config.tools.enabled_tools = config.tools.effective_tool_entries();
        on_response(WorkerResponse::ConfigSnapshotReady {
            request_id,
            toml_text: snap.toml_text,
            mcp_json_text: snap.mcp_json_text,
            persisted_path: snap.persisted_path,
            config,
        });
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn ensure_config_engine(&mut self) -> Result<Arc<flm_config::HotReloadConfigEngine>> {
        if let Some(existing) = &self.config_engine {
            return Ok(Arc::clone(existing));
        }
        let store = crate::OpfsConfigStore::open()
            .await
            .map_err(|err| WebError::Worker(format!("failed opening OpfsConfigStore: {err}")))?;
        let loader = flm_config::ConfigLoader::with_store(Arc::new(store));
        let engine = flm_config::HotReloadConfigEngine::new(loader).map_err(|err| {
            WebError::Worker(format!("failed initializing HotReloadConfigEngine: {err}"))
        })?;
        let arc_engine = Arc::new(engine);
        self.config_engine = Some(Arc::clone(&arc_engine));
        Ok(arc_engine)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn handle_download(
        &self,
        request_id: u64,
        repo_id: &str,
        revision: Option<&str>,
        hf_token: Option<&str>,
        base_url: Option<&str>,
        on_response: &mut (impl FnMut(WorkerResponse) + WorkerCallbackSend),
    ) -> Result<()> {
        let client =
            crate::hf_hub::HfHubBrowserClient::with_multiplexer(Arc::clone(&self.opfs_multiplexer));
        self.execute_download_with_client(
            &client,
            request_id,
            repo_id,
            (revision, hf_token, base_url),
            on_response,
        )
        .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn execute_download_with_client(
        &self,
        client: &crate::hf_hub::HfHubBrowserClient,
        request_id: u64,
        repo_id: &str,
        (revision, hf_token, base_url): (Option<&str>, Option<&str>, Option<&str>),
        on_response: &mut (impl FnMut(WorkerResponse) + WorkerCallbackSend),
    ) -> Result<()> {
        let mut spec = crate::hf_hub::HfRepoSpec::new(repo_id.to_owned());
        if let Some(rev) = revision
            && !rev.trim().is_empty()
        {
            spec = spec.with_revision(rev);
        }
        if let Some(tok) = hf_token
            && !tok.trim().is_empty()
        {
            spec = spec.with_token(tok);
        }
        if let Some(base) = base_url
            && !base.trim().is_empty()
        {
            spec = spec.with_base_url(base);
        }

        let (abort_flag, pause_flag, was_pre_aborted) = self.register_request_controls(request_id);
        self.register_turn_request(repo_id.to_owned(), request_id);
        if was_pre_aborted {
            self.unregister_request_controls(request_id);
            on_response(WorkerResponse::Finish {
                request_id,
                reason: FINISH_REASON_ABORT.to_owned(),
            });
            return Ok(());
        }
        self.close_model_opfs_handles(repo_id);

        let controls = crate::hf_hub::DownloadControlFlags {
            abort_flag,
            pause_flag,
            return_on_pause: Arc::new(AtomicBool::new(false)),
        };
        let repo_for_cb = repo_id.to_owned();
        let aggregator = Mutex::new(RepoDownloadProgressAggregator::new());
        let res = client
            .download_repo_to_opfs_with_controls_and_total(
                &spec,
                &controls,
                |expected_repo_total| {
                    let mut guard = match aggregator.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    guard.seed_repo_total(expected_repo_total);
                },
                |progress| {
                    let maybe_progress = {
                        let mut guard = match aggregator.lock() {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        guard.ingest(progress, monotonic_now_ms())
                    };
                    if let Some(repo_progress) = maybe_progress {
                        on_response(WorkerResponse::DownloadProgress {
                            request_id,
                            repo_id: repo_for_cb.clone(),
                            progress: repo_progress,
                        });
                    }
                },
            )
            .await;
        self.unregister_request_controls(request_id);

        match res {
            Ok(verified) => {
                let completed_bytes = match aggregator.lock() {
                    Ok(g) => g.completed_bytes(),
                    Err(p) => p.into_inner().completed_bytes(),
                };
                let total_verified_bytes = verified
                    .files
                    .values()
                    .fold(0u64, |acc, rec| acc.saturating_add(rec.size))
                    .max(completed_bytes);
                tracing::debug!(
                    files = verified.files.len(),
                    total_verified_bytes,
                    repo = %repo_id,
                    "OPFS model download verified"
                );
                on_response(WorkerResponse::DownloadProgress {
                    request_id,
                    repo_id: repo_id.to_owned(),
                    progress: DownloadProgress::Ready {
                        path: format!("{OPFS_REPO_URI_PREFIX}{repo_id}"),
                        bytes_on_disk: total_verified_bytes,
                    },
                });
                on_response(WorkerResponse::Finish {
                    request_id,
                    reason: FINISH_REASON_DOWNLOAD_COMPLETE.to_owned(),
                });
                Ok(())
            }
            Err(WebError::DownloadCancelled { .. }) => {
                on_response(WorkerResponse::Finish {
                    request_id,
                    reason: FINISH_REASON_ABORT.to_owned(),
                });
                Ok(())
            }
            Err(err) => {
                on_response(WorkerResponse::Error {
                    request_id,
                    error: err.to_string(),
                });
                Err(err)
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn handle_list_cached(
        &self,
        request_id: u64,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        let client =
            crate::hf_hub::HfHubBrowserClient::with_multiplexer(Arc::clone(&self.opfs_multiplexer));
        match client.list_cached_models().await {
            Ok(models) => {
                on_response(WorkerResponse::CachedModelsList { request_id, models });
                Ok(())
            }
            Err(err) => {
                on_response(WorkerResponse::Error {
                    request_id,
                    error: err.to_string(),
                });
                Err(err)
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn handle_delete_cached(
        &self,
        request_id: u64,
        repo_id: &str,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        self.close_model_opfs_handles(repo_id);
        let client =
            crate::hf_hub::HfHubBrowserClient::with_multiplexer(Arc::clone(&self.opfs_multiplexer));
        match client.delete_cached_model(repo_id).await {
            Ok(()) => {
                on_response(WorkerResponse::ModelDeleted {
                    request_id,
                    repo_id: repo_id.to_owned(),
                });
                Ok(())
            }
            Err(err) => {
                on_response(WorkerResponse::Error {
                    request_id,
                    error: err.to_string(),
                });
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod repo_download_progress_tests {
    use super::*;

    #[test]
    fn suppresses_per_sibling_ready_aggregates_bytes_and_throttles_chunks() {
        let mut agg = RepoDownloadProgressAggregator::new();
        let repo_total = 7_756 + 3_366 + 3_034_300_695u64;
        agg.seed_repo_total(repo_total);

        let first = agg
            .ingest(
                DownloadProgress::Downloading {
                    done_bytes: 7_756,
                    total_bytes: 7_756,
                    bytes_per_s: 32_000.0,
                    eta_secs: Some(0),
                },
                100.0,
            )
            .expect("first Downloading frame must emit immediately");
        assert!(matches!(
            first,
            DownloadProgress::Downloading {
                done_bytes: 7_756,
                total_bytes,
                ..
            } if total_bytes == repo_total
        ));

        // Tiny sibling Verifying & Ready within 100ms must NOT emit Ready prematurely.
        assert!(
            agg.ingest(
                DownloadProgress::Verifying {
                    bytes_done: 7_756,
                    bytes_total: 7_756,
                },
                102.0,
            )
            .is_none()
        );
        let sibling_ready = agg.ingest(
            DownloadProgress::Ready {
                path: "mlx-community__Qwen3.5-4B-MLX-4bit__chat_template.jinja".to_owned(),
                bytes_on_disk: 7_756,
            },
            250.0,
        );
        assert!(matches!(
            sibling_ready,
            Some(DownloadProgress::Downloading {
                done_bytes: 7_756,
                total_bytes,
                ..
            }) if total_bytes == repo_total
        ));

        // Second sibling finishes within throttle window -> completed_bytes accumulates monotonically.
        assert!(
            agg.ingest(
                DownloadProgress::Ready {
                    path: "mlx-community__Qwen3.5-4B-MLX-4bit__config.json".to_owned(),
                    bytes_on_disk: 3_366,
                },
                260.0,
            )
            .is_none()
        );
        assert_eq!(agg.completed_bytes(), 7_756 + 3_366);

        // Rapid 64 KiB chunks within 100ms throttle window are coalesced.
        let shard_chunk_1 = agg.ingest(
            DownloadProgress::Downloading {
                done_bytes: 65_536,
                total_bytes: 3_034_300_695,
                bytes_per_s: 50_000_000.0,
                eta_secs: Some(60),
            },
            360.0,
        );
        assert!(matches!(
            shard_chunk_1,
            Some(DownloadProgress::Downloading {
                done_bytes,
                total_bytes,
                ..
            }) if done_bytes == 7_756 + 3_366 + 65_536 && total_bytes == repo_total
        ));
        assert!(
            agg.ingest(
                DownloadProgress::Downloading {
                    done_bytes: 131_072,
                    total_bytes: 3_034_300_695,
                    bytes_per_s: 50_000_000.0,
                    eta_secs: Some(60),
                },
                375.0,
            )
            .is_none(),
            "chunk arriving 15ms after previous emit must be throttled"
        );
        assert!(
            agg.ingest(
                DownloadProgress::Failed {
                    error: "network reset".to_owned(),
                },
                380.0,
            )
            .is_some(),
            "Failed must never be throttled"
        );
    }
}
