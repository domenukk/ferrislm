//! Abstract and concrete transport implementations for `flm-get`.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

#[cfg(not(target_arch = "wasm32"))]
use futures::StreamExt;

#[cfg(not(target_arch = "wasm32"))]
use crate::cancel::DownloadCancel;
#[cfg(not(target_arch = "wasm32"))]
use crate::constants::DEFAULT_USER_AGENT;
#[cfg(not(target_arch = "wasm32"))]
use crate::{bridge::RangeStatus, config::HubClientConfig, constants::HTTP_STATUS_UNAUTHORIZED};
use crate::{
    bridge::{BoxFuture, HubTransport, RangeRequestHeaders, RangeResponseMeta},
    error::{HubError, Result},
    types::HubToken,
};

/// Default HTTP connection pool idle timeout in seconds (`25s`).
pub const DEFAULT_POOL_IDLE_TIMEOUT_SECS: u64 = 25;

/// Default TCP keepalive probe interval in seconds (`15s`).
pub const DEFAULT_TCP_KEEPALIVE_SECS: u64 = 15;

/// Upper bound on concurrent HTTP `Range` streams shared across all parallel files in a client (`16`).
pub const MAX_CONCURRENT_RANGE_STREAMS: usize = 16;

/// Aggregate throughput threshold (`512 KiB/s`) below which range concurrency steps down to prevent TCP contention.
pub const LOW_BANDWIDTH_STEPDOWN_BYTES_PER_SEC: u64 = 512 * 1024;

/// Reduced cross-file range concurrency target (`2` streams) when link throughput is below [`LOW_BANDWIDTH_STEPDOWN_BYTES_PER_SEC`].
pub const LOW_BANDWIDTH_CONCURRENCY_CAP: usize = 2;

/// Shared cross-file HTTP range concurrency governor and aggregate low-speed progress tracker.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct AggregateTransferCoordinator {
    max_permits: usize,
    effective_limit: AtomicUsize,
    in_flight_streams: AtomicUsize,
    slot_notify: tokio::sync::Notify,
    low_speed_limit_bytes_per_sec: u64,
    low_speed_window_ms: u64,
    base_instant: std::time::Instant,
    window_start_ms: AtomicU64,
    window_bytes: AtomicU64,
}

/// RAII permit held while a single HTTP range stream is actively open.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct RangeStreamSlotGuard {
    coordinator: Arc<AggregateTransferCoordinator>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for RangeStreamSlotGuard {
    fn drop(&mut self) {
        self.coordinator
            .in_flight_streams
            .fetch_sub(1, Ordering::AcqRel);
        self.coordinator.slot_notify.notify_waiters();
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// Error returned when [`AggregateTransferCoordinator::acquire_range_slot`] is cancelled while waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeSlotCancelled;

#[cfg(not(target_arch = "wasm32"))]
impl AggregateTransferCoordinator {
    /// Construct a new coordinator from [`HubClientConfig`].
    #[must_use]
    pub fn from_config(config: &HubClientConfig) -> Arc<Self> {
        let desired = config
            .max_parallel_files
            .max(1)
            .saturating_mul(config.max_multipart_parts.max(1))
            .clamp(1, MAX_CONCURRENT_RANGE_STREAMS);
        Arc::new(Self {
            max_permits: desired,
            effective_limit: AtomicUsize::new(desired),
            in_flight_streams: AtomicUsize::new(0),
            slot_notify: tokio::sync::Notify::new(),
            low_speed_limit_bytes_per_sec: config.low_speed_limit_bytes_per_sec,
            low_speed_window_ms: config.low_speed_time_ms,
            base_instant: std::time::Instant::now(),
            window_start_ms: AtomicU64::new(0),
            window_bytes: AtomicU64::new(0),
        })
    }

    fn elapsed_ms_now(&self) -> u64 {
        match u64::try_from(self.base_instant.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::trace!(error = %err, "coordinator elapsed_ms overflowed u64");
                u64::MAX
            }
        }
    }

    /// Acquire a cross-file range stream permit, respecting adaptive low-bandwidth step-down and `cancel`.
    ///
    /// # Errors
    /// Returns [`RangeSlotCancelled`] if `cancel` fires while waiting for a slot.
    pub async fn acquire_range_slot(
        self: &Arc<Self>,
        cancel: &mut DownloadCancel,
    ) -> std::result::Result<RangeStreamSlotGuard, RangeSlotCancelled> {
        loop {
            let notified = self.slot_notify.notified();
            let limit = self.effective_limit.load(Ordering::Acquire).max(1);
            let cur = self.in_flight_streams.load(Ordering::Acquire);
            if cur < limit
                && self
                    .in_flight_streams
                    .compare_exchange(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                if cur == 0 {
                    self.window_start_ms
                        .store(self.elapsed_ms_now(), Ordering::Release);
                    self.window_bytes.store(0, Ordering::Release);
                }
                return Ok(RangeStreamSlotGuard {
                    coordinator: Arc::clone(self),
                });
            }
            tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(RangeSlotCancelled),
                () = notified => {}
            }
        }
    }

    /// Step down active range stream concurrency after an observed stall or timeout.
    pub fn note_stall_stepdown(&self) {
        let reduced = LOW_BANDWIDTH_CONCURRENCY_CAP.min(self.max_permits).max(1);
        self.effective_limit.store(reduced, Ordering::Release);
    }

    /// Record `bytes_len` across the shared aggregate transfer window and enforce `low_speed_limit_bytes_per_sec`
    /// against total aggregate download progress rather than dividing bandwidth by `N` streams.
    ///
    /// # Errors
    /// Returns [`HubError::Network`] if aggregate throughput across all active streams falls below `low_speed_limit_bytes_per_sec`.
    pub fn record_chunk(&self, bytes_len: usize, url: &str) -> Result<()> {
        const MS_PER_SEC: u64 = 1000;
        self.window_bytes
            .fetch_add(bytes_len as u64, Ordering::Relaxed);
        if self.low_speed_window_ms == 0 {
            return Ok(());
        }
        let now_ms = self.elapsed_ms_now();
        let start_ms = self.window_start_ms.load(Ordering::Acquire);
        let elapsed_ms = now_ms.saturating_sub(start_ms);
        if elapsed_ms < self.low_speed_window_ms {
            return Ok(());
        }
        if self
            .window_start_ms
            .compare_exchange(start_ms, now_ms, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        let total_window_bytes = self.window_bytes.swap(0, Ordering::AcqRel);
        let measured_bps = total_window_bytes
            .saturating_mul(MS_PER_SEC)
            .div_euclid(elapsed_ms.max(1));
        if measured_bps < LOW_BANDWIDTH_STEPDOWN_BYTES_PER_SEC {
            let reduced = LOW_BANDWIDTH_CONCURRENCY_CAP.min(self.max_permits).max(1);
            self.effective_limit.store(reduced, Ordering::Release);
        } else if measured_bps >= LOW_BANDWIDTH_STEPDOWN_BYTES_PER_SEC.saturating_mul(2) {
            self.effective_limit
                .store(self.max_permits, Ordering::Release);
            self.slot_notify.notify_waiters();
        }
        if self.low_speed_limit_bytes_per_sec > 0 {
            let min_expected_bytes = self
                .low_speed_limit_bytes_per_sec
                .saturating_mul(elapsed_ms)
                .div_euclid(MS_PER_SEC);
            if total_window_bytes < min_expected_bytes {
                return Err(HubError::Network {
                    url: url.to_owned(),
                    details: format!(
                        "low-speed watchdog triggered: {total_window_bytes} B received in {elapsed_ms} ms (< {} B/s aggregate floor)",
                        self.low_speed_limit_bytes_per_sec
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Sliding-window stall and low-speed watchdog for streaming transfers (`L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct SlidingStallWatchdog {
    chunk_idle_timeout: Duration,
    low_speed_limit_bytes_per_sec: u64,
    low_speed_window: Duration,
    window_start: std::time::Instant,
    window_bytes: u64,
    coordinator: Option<Arc<AggregateTransferCoordinator>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SlidingStallWatchdog {
    /// Construct a new watchdog from [`HubClientConfig`].
    #[must_use]
    pub fn from_config(config: &HubClientConfig) -> Self {
        let idle_ms = config
            .request_timeout_ms
            .unwrap_or(config.chunk_idle_timeout_ms)
            .max(1);
        Self {
            chunk_idle_timeout: Duration::from_millis(idle_ms),
            low_speed_limit_bytes_per_sec: config.low_speed_limit_bytes_per_sec,
            low_speed_window: Duration::from_millis(config.low_speed_time_ms),
            window_start: std::time::Instant::now(),
            window_bytes: 0,
            coordinator: None,
        }
    }

    /// Construct a watchdog delegating low-speed evaluation to a shared [`AggregateTransferCoordinator`].
    #[must_use]
    pub fn with_coordinator(
        config: &HubClientConfig,
        coordinator: Arc<AggregateTransferCoordinator>,
    ) -> Self {
        let mut wd = Self::from_config(config);
        wd.coordinator = Some(coordinator);
        wd
    }

    /// Return the per-chunk idle timeout duration.
    #[must_use]
    pub const fn chunk_idle_timeout(&self) -> Duration {
        self.chunk_idle_timeout
    }

    /// Record an arriving chunk of `bytes_len` and check the sliding-window low-speed floor (`L104.E.1`).
    ///
    /// # Errors
    /// Returns [`HubError::Network`] if the transfer speed over `low_speed_window` falls below `low_speed_limit_bytes_per_sec`.
    pub fn record_chunk(&mut self, bytes_len: usize, url: &str) -> Result<()> {
        if let Some(ref coord) = self.coordinator {
            return coord.record_chunk(bytes_len, url);
        }
        self.window_bytes = self.window_bytes.saturating_add(bytes_len as u64);
        if self.low_speed_limit_bytes_per_sec == 0 || self.low_speed_window.is_zero() {
            return Ok(());
        }
        let elapsed = self.window_start.elapsed();
        if elapsed >= self.low_speed_window {
            const MS_PER_SEC: u64 = 1000;
            let elapsed_ms =
                u64::try_from(elapsed.as_millis()).map_err(|err| HubError::Network {
                    url: url.to_owned(),
                    details: format!("elapsed window duration overflowed u64 ms: {err}"),
                })?;
            let min_expected_bytes = self
                .low_speed_limit_bytes_per_sec
                .saturating_mul(elapsed_ms)
                .checked_div(MS_PER_SEC)
                .ok_or_else(|| HubError::Network {
                    url: url.to_owned(),
                    details: "MS_PER_SEC divisor is zero".to_owned(),
                })?;
            if self.window_bytes < min_expected_bytes {
                return Err(HubError::Network {
                    url: url.to_owned(),
                    details: format!(
                        "low-speed watchdog triggered: {} B received in {} ms (< {} B/s floor)",
                        self.window_bytes, elapsed_ms, self.low_speed_limit_bytes_per_sec
                    ),
                });
            }
            self.window_start = std::time::Instant::now();
            self.window_bytes = 0;
        }
        Ok(())
    }
}

/// Native `reqwest` implementation of [`HubTransport`] (`L67.4.1`, `L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct ReqwestHubTransport {
    http: reqwest::Client,
    chunk_idle_timeout_ms: u64,
    low_speed_limit_bytes_per_sec: u64,
    low_speed_time_ms: u64,
    coordinator: Arc<AggregateTransferCoordinator>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ReqwestHubTransport {
    /// Construct a new `ReqwestHubTransport` from [`HubClientConfig`], replacing any whole-request
    /// timeout with a per-chunk sliding-window stall watchdog (`chunk_idle_timeout_ms`, `L104.E.1`).
    #[must_use]
    pub fn from_config(config: &HubClientConfig) -> Self {
        let idle_ms = config
            .request_timeout_ms
            .unwrap_or(config.chunk_idle_timeout_ms)
            .max(1);
        let connect_dur = config.request_timeout_ms.map_or_else(
            || Duration::from_secs(config.connect_timeout_secs),
            Duration::from_millis,
        );
        if ::rustls::crypto::CryptoProvider::get_default().is_none()
            && let Err(already_installed) =
                ::rustls::crypto::aws_lc_rs::default_provider().install_default()
        {
            tracing::trace!(
                ?already_installed,
                "rustls default CryptoProvider was already installed concurrently"
            );
        }
        let mut root_store = ::rustls::RootCertStore::empty();
        root_store.extend(::webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_cfg = ::rustls::ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 10 {
                return attempt.error("exceeded maximum HTTP redirect hops (10)");
            }
            let target_url = attempt.url();
            if !target_url.scheme().eq_ignore_ascii_case("https")
                && !target_url.scheme().eq_ignore_ascii_case("http")
            {
                return attempt.error("redirect to unsupported non-HTTP(S) scheme is forbidden");
            }
            if let Some(prev) = attempt.previous().last()
                && prev.scheme().eq_ignore_ascii_case("https")
                && target_url.scheme().eq_ignore_ascii_case("http")
            {
                return attempt.error("HTTPS to plaintext HTTP redirect downgrade is forbidden");
            }
            let Some(host_str) = target_url.host_str() else {
                return attempt.error("redirect URL missing host authority is forbidden");
            };
            let clean_host = host_str
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(host_str);
            if flm_config::ssrf::is_ssrf_blocked_hostname(clean_host) {
                return attempt.error("redirect to SSRF-blocked hostname is forbidden");
            }
            if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(clean_host)
                && flm_config::ssrf::is_non_global_ip(&ip)
            {
                return attempt.error("redirect to non-global IP literal is forbidden");
            }
            attempt.follow()
        });
        // Do NOT set `.timeout(...)` on the whole `reqwest::Client` so long streaming downloads
        // on slow links never abort while chunks continue arriving within `chunk_idle_timeout_ms`.
        let builder = reqwest::Client::builder()
            .use_preconfigured_tls(tls_cfg)
            .redirect(redirect_policy)
            .connect_timeout(connect_dur)
            .pool_idle_timeout(Duration::from_secs(DEFAULT_POOL_IDLE_TIMEOUT_SECS))
            .tcp_keepalive(Duration::from_secs(DEFAULT_TCP_KEEPALIVE_SECS))
            .user_agent(DEFAULT_USER_AGENT);
        let http = builder.build().unwrap_or_else(|err| {
            tracing::warn!(
                error = %err,
                "Failed building reqwest client with connect_timeout; falling back to default client"
            );
            reqwest::Client::new()
        });
        Self {
            http,
            chunk_idle_timeout_ms: idle_ms,
            low_speed_limit_bytes_per_sec: config.low_speed_limit_bytes_per_sec,
            low_speed_time_ms: config.low_speed_time_ms,
            coordinator: AggregateTransferCoordinator::from_config(config),
        }
    }

    /// Build a TLS-configured `reqwest::Client` with `redirect::Policy::none()` so `Authorization`
    /// headers never follow cross-origin or scheme-downgrade redirects (`P0-3`).
    #[must_use]
    pub fn build_no_redirect_tls_client(connect_timeout: Duration) -> reqwest::Client {
        if ::rustls::crypto::CryptoProvider::get_default().is_none()
            && let Err(already_installed) =
                ::rustls::crypto::aws_lc_rs::default_provider().install_default()
        {
            tracing::trace!(
                ?already_installed,
                "rustls default CryptoProvider was already installed concurrently"
            );
        }
        let mut root_store = ::rustls::RootCertStore::empty();
        root_store.extend(::webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_cfg = ::rustls::ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        reqwest::Client::builder()
            .use_preconfigured_tls(tls_cfg)
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(connect_timeout)
            .pool_idle_timeout(Duration::from_secs(DEFAULT_POOL_IDLE_TIMEOUT_SECS))
            .tcp_keepalive(Duration::from_secs(DEFAULT_TCP_KEEPALIVE_SECS))
            .user_agent(DEFAULT_USER_AGENT)
            .build()
            .unwrap_or_else(|err| {
                tracing::warn!(
                    error = %err,
                    "Failed building no-redirect TLS client; falling back to default client"
                );
                reqwest::Client::new()
            })
    }

    /// Access the shared [`AggregateTransferCoordinator`].
    #[must_use]
    pub const fn coordinator(&self) -> &Arc<AggregateTransferCoordinator> {
        &self.coordinator
    }

    /// Borrow the underlying `reqwest::Client`.
    #[must_use]
    pub const fn client(&self) -> &reqwest::Client {
        &self.http
    }

    /// Configured per-chunk sliding-window stall timeout in milliseconds (`L104.E.1`).
    #[must_use]
    pub const fn chunk_idle_timeout_ms(&self) -> u64 {
        self.chunk_idle_timeout_ms
    }

    async fn open_range_response(
        &self,
        url: &str,
        req_headers: &RangeRequestHeaders,
        auth: Option<&HubToken>,
    ) -> Result<(reqwest::Response, RangeResponseMeta)> {
        let idle_dur = Duration::from_millis(self.chunk_idle_timeout_ms.max(1));
        let mut req = self.http.get(url);
        if let Some(token) = auth {
            req = req.bearer_auth(token.as_str());
        }
        if let Some(range_val) = &req_headers.range {
            req = req.header(http::header::RANGE, range_val);
        }
        if let Some(if_range_val) = &req_headers.if_range {
            req = req.header(http::header::IF_RANGE, if_range_val);
        }
        let send_res = tokio::time::timeout(idle_dur, req.send()).await;
        let resp = match send_res {
            Ok(Ok(r)) => r,
            Ok(Err(err)) => {
                return Err(HubError::Network {
                    url: url.to_owned(),
                    details: err.to_string(),
                });
            }
            Err(elapsed) => {
                tracing::debug!(url, error = %elapsed, "range header stall timeout in transport");
                return Err(HubError::Network {
                    url: url.to_owned(),
                    details: format!(
                        "range header stall timeout after {} ms",
                        self.chunk_idle_timeout_ms
                    ),
                });
            }
        };
        let status_code = resp.status().as_u16();
        if status_code == HTTP_STATUS_UNAUTHORIZED {
            return Err(HubError::Http {
                status: HTTP_STATUS_UNAUTHORIZED,
                url: url.to_owned(),
                message: read_error_body(resp).await,
            });
        }
        let Some(range_status) = RangeStatus::from_http_status(status_code) else {
            let body = read_error_body(resp).await;
            return Err(HubError::Http {
                status: status_code,
                url: url.to_owned(),
                message: body,
            });
        };
        let etag = if let Some(hdr) = resp.headers().get(http::header::ETAG)
            && let Ok(s) = hdr.to_str()
        {
            Some(s.to_owned())
        } else {
            None
        };
        let content_range_total =
            if let Some(hdr) = resp.headers().get(http::header::CONTENT_RANGE)
                && let Ok(s) = hdr.to_str()
            {
                parse_content_range_total(s)
            } else {
                None
            }
            .or_else(|| resp.content_length());
        Ok((
            resp,
            RangeResponseMeta {
                status: range_status,
                etag,
                content_range_total,
            },
        ))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl HubTransport for ReqwestHubTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, Result<Vec<u8>>> {
        const MAX_GET_JSON_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
        Box::pin(async move {
            let idle_dur = Duration::from_millis(self.chunk_idle_timeout_ms.max(1));
            let mut req = self.http.get(url);
            if let Some(token) = auth {
                req = req.bearer_auth(token.as_str());
            }
            let send_res = tokio::time::timeout(idle_dur, req.send()).await;
            let resp = match send_res {
                Ok(Ok(r)) => r,
                Ok(Err(err)) => {
                    return Err(HubError::Network {
                        url: url.to_owned(),
                        details: err.to_string(),
                    });
                }
                Err(elapsed) => {
                    tracing::debug!(url, error = %elapsed, "header stall timeout in transport");
                    return Err(HubError::Network {
                        url: url.to_owned(),
                        details: format!(
                            "header stall timeout after {} ms",
                            self.chunk_idle_timeout_ms
                        ),
                    });
                }
            };
            let status = resp.status();
            if status.as_u16() == HTTP_STATUS_UNAUTHORIZED {
                return Err(HubError::Http {
                    status: HTTP_STATUS_UNAUTHORIZED,
                    url: url.to_owned(),
                    message: read_error_body(resp).await,
                });
            }
            if !status.is_success() {
                let body = read_error_body(resp).await;
                return Err(HubError::Http {
                    status: status.as_u16(),
                    url: url.to_owned(),
                    message: body,
                });
            }

            let mut watchdog = SlidingStallWatchdog {
                chunk_idle_timeout: idle_dur,
                low_speed_limit_bytes_per_sec: self.low_speed_limit_bytes_per_sec,
                low_speed_window: Duration::from_millis(self.low_speed_time_ms),
                window_start: std::time::Instant::now(),
                window_bytes: 0,
                coordinator: Some(Arc::clone(&self.coordinator)),
            };
            let cap = if let Some(len) = resp.content_length() {
                match usize::try_from(len) {
                    Ok(v) if v <= MAX_GET_JSON_RESPONSE_BYTES => v,
                    Ok(v) => {
                        return Err(HubError::Network {
                            url: url.to_owned(),
                            details: format!(
                                "JSON/metadata response Content-Length ({v} bytes) exceeds {MAX_GET_JSON_RESPONSE_BYTES} byte cap"
                            ),
                        });
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "content_length overflowed usize");
                        return Err(HubError::Network {
                            url: url.to_owned(),
                            details: "JSON/metadata response Content-Length overflowed usize"
                                .to_owned(),
                        });
                    }
                }
            } else {
                0
            };
            let mut out = Vec::with_capacity(cap.min(16 * 1024 * 1024));
            let mut stream = resp.bytes_stream();
            loop {
                let next_res =
                    tokio::time::timeout(watchdog.chunk_idle_timeout(), stream.next()).await;
                let Some(chunk_res) = (match next_res {
                    Ok(opt) => opt,
                    Err(elapsed) => {
                        tracing::debug!(url, error = %elapsed, "body chunk stall timeout in transport");
                        return Err(HubError::Network {
                            url: url.to_owned(),
                            details: format!(
                                "body stall timeout after {} ms",
                                self.chunk_idle_timeout_ms
                            ),
                        });
                    }
                }) else {
                    break;
                };
                let chunk = chunk_res.map_err(|err| HubError::Network {
                    url: url.to_owned(),
                    details: err.to_string(),
                })?;
                if out.len().saturating_add(chunk.len()) > MAX_GET_JSON_RESPONSE_BYTES {
                    return Err(HubError::Network {
                        url: url.to_owned(),
                        details: format!(
                            "JSON/metadata response exceeded {MAX_GET_JSON_RESPONSE_BYTES} byte cap"
                        ),
                    });
                }
                watchdog.record_chunk(chunk.len(), url)?;
                out.extend_from_slice(&chunk);
            }
            Ok(out)
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        req_headers: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        sink: crate::bridge::ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            let mut noop = |_meta: &RangeResponseMeta| Ok(());
            self.get_range_streaming_with_meta(url, req_headers, auth, &mut noop, sink)
                .await
        })
    }

    fn get_range_streaming_with_meta<'a>(
        &'a self,
        url: &'a str,
        req_headers: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        on_response: crate::bridge::ResponseMetaSink<'a>,
        sink: crate::bridge::ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            use futures::StreamExt;

            let (resp, meta) = self.open_range_response(url, req_headers, auth).await?;
            on_response(&meta)?;
            let idle_dur = Duration::from_millis(self.chunk_idle_timeout_ms.max(1));
            let mut watchdog = SlidingStallWatchdog {
                chunk_idle_timeout: idle_dur,
                low_speed_limit_bytes_per_sec: self.low_speed_limit_bytes_per_sec,
                low_speed_window: Duration::from_millis(self.low_speed_time_ms),
                window_start: std::time::Instant::now(),
                window_bytes: 0,
                coordinator: Some(Arc::clone(&self.coordinator)),
            };
            let mut stream = resp.bytes_stream();
            loop {
                let next_res =
                    tokio::time::timeout(watchdog.chunk_idle_timeout(), stream.next()).await;
                let Some(chunk_res) = (match next_res {
                    Ok(opt) => opt,
                    Err(elapsed) => {
                        tracing::debug!(url, error = %elapsed, "chunk idle stall watchdog fired in transport");
                        return Err(HubError::Network {
                            url: url.to_owned(),
                            details: format!(
                                "chunk idle stall watchdog fired after {} ms",
                                self.chunk_idle_timeout_ms
                            ),
                        });
                    }
                }) else {
                    break;
                };
                let chunk = chunk_res.map_err(|err| HubError::Network {
                    url: url.to_owned(),
                    details: err.to_string(),
                })?;
                watchdog.record_chunk(chunk.len(), url)?;
                sink(&chunk)?;
            }
            Ok(meta)
        })
    }
}

static DEFAULT_TRANSPORT_HOOK: std::sync::OnceLock<Arc<dyn HubTransport>> =
    std::sync::OnceLock::new();

/// Register a global fallback [`HubTransport`] (e.g. `FetchHubTransport` or a custom test transport).
///
/// # Errors
/// Returns `Err(transport)` if a default transport has already been set.
pub fn set_default_transport(
    transport: Arc<dyn HubTransport>,
) -> std::result::Result<(), Arc<dyn HubTransport>> {
    DEFAULT_TRANSPORT_HOOK.set(transport)
}

/// Retrieve the registered global fallback [`HubTransport`] if one was set.
#[must_use]
pub fn get_default_transport() -> Option<Arc<dyn HubTransport>> {
    DEFAULT_TRANSPORT_HOOK.get().cloned()
}

/// Fallback transport used when no explicit [`HubTransport`] was injected on non-reqwest targets.
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Default)]
pub struct UnboundHubTransport;

#[cfg(target_arch = "wasm32")]
impl HubTransport for UnboundHubTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        _auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            Err(HubError::Network {
                url: url.to_owned(),
                details: "Inject FetchHubTransport via HubClient::with_transport on wasm32"
                    .to_owned(),
            })
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _req: &'a RangeRequestHeaders,
        _auth: Option<&'a HubToken>,
        _sink: crate::bridge::ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            Err(HubError::Network {
                url: url.to_owned(),
                details: "Inject FetchHubTransport via HubClient::with_transport on wasm32"
                    .to_owned(),
            })
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_error_body(resp: reqwest::Response) -> String {
    match resp.text().await {
        Ok(text) => text,
        Err(err) => {
            tracing::warn!(error = %err, "Failed reading error response body");
            String::new()
        }
    }
}

/// Parses the total file byte size from an HTTP `Content-Range` header value (`bytes start-end/total`).
#[must_use]
pub fn parse_content_range_total(header_value: &str) -> Option<u64> {
    let (_prefix, total_str) = header_value.trim().rsplit_once('/')?;
    let trimmed = total_str.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return None;
    }
    match trimmed.parse::<u64>() {
        Ok(total) => Some(total),
        Err(err) => {
            tracing::debug!(raw = trimmed, error = %err, "Failed to parse Content-Range total bytes");
            None
        }
    }
}
