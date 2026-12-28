//! Browser `fetch` + `ReadableStreamDefaultReader` implementation of [`flm_get::HubTransport`] (`L67.4.1`).
//!
//! Includes slow-internet resilience primitives (stall timeouts, `Retry-After`, exponential backoff with jitter).

mod range_io;

use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_arch = "wasm32")]
use flm_get::RangeStatus;
use flm_get::{
    BoxFuture, HubError, HubToken, HubTransport, RangeRequestHeaders, RangeResponseMeta,
};
pub use flm_get::{compute_retry_after_delay_ms, parse_rfc9110_http_date_epoch_ms};
pub(crate) use range_io::OPFS_PART_CHECKPOINT_INTERVAL_BYTES;
#[cfg(test)]
pub(crate) use range_io::is_strong_etag;
#[cfg(target_arch = "wasm32")]
pub(crate) use range_io::stream_step_wasm;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use range_io::{NativeRangeRequestSpec, fetch_http_bytes_native_with_config};

use crate::{
    download_config::{
        DEFAULT_CHUNK_IDLE_TIMEOUT_MS, DEFAULT_MAX_RETRIES, DEFAULT_MAX_RETRY_DURATION_MS,
        DEFAULT_RETRY_BACKOFF_MS,
    },
    error::{Result, WebError},
};

/// HTTP `Retry-After` response header name (case-insensitive).
pub const HEADER_RETRY_AFTER: &str = "retry-after";

/// HTTP `408 Request Timeout`.
pub const HTTP_STATUS_REQUEST_TIMEOUT: u16 = 408;

/// HTTP `429 Too Many Requests`.
pub const HTTP_STATUS_TOO_MANY_REQUESTS: u16 = 429;

/// HTTP `500 Internal Server Error`.
pub const HTTP_STATUS_INTERNAL_SERVER_ERROR: u16 = 500;

/// HTTP `502 Bad Gateway`.
pub const HTTP_STATUS_BAD_GATEWAY: u16 = 502;

/// HTTP `503 Service Unavailable`.
pub const HTTP_STATUS_SERVICE_UNAVAILABLE: u16 = 503;

/// HTTP `504 Gateway Timeout`.
pub const HTTP_STATUS_GATEWAY_TIMEOUT: u16 = 504;

/// HTTP `529 Site is Overloaded`.
pub const HTTP_STATUS_OVERLOADED: u16 = 529;

/// Polling slice in milliseconds when sleeping or waiting on pause/abort flags.
pub const CONTROL_POLL_SLICE_MS: u64 = 10;

/// Suffix for OPFS `.part.meta` JSON progress sidecars.
pub const PART_PROGRESS_META_SUFFIX: &str = ".meta";

/// Returns `true` if `status` is a transient upstream HTTP status eligible for automatic retry (`408`, `429`, `500`, `502`, `503`, `504`, `529`).
#[must_use]
pub const fn is_retryable_http_status(status: u16) -> bool {
    matches!(
        status,
        HTTP_STATUS_REQUEST_TIMEOUT
            | HTTP_STATUS_TOO_MANY_REQUESTS
            | HTTP_STATUS_INTERNAL_SERVER_ERROR
            | HTTP_STATUS_BAD_GATEWAY
            | HTTP_STATUS_SERVICE_UNAVAILABLE
            | HTTP_STATUS_GATEWAY_TIMEOUT
            | HTTP_STATUS_OVERLOADED
    )
}

/// Map a browser `fetch` or `ReadableStreamDefaultReader.read()` failure/stall into a retryable
/// [`HubError::Network`] so `HubClient::download_repo_to_storage` retries and Range-resumes (`P0-4`).
#[must_use]
pub fn map_fetch_failure_to_hub_error(
    url: &str,
    stage: &str,
    details: impl core::fmt::Display,
) -> HubError {
    HubError::Network {
        url: url.to_owned(),
        details: format!("{stage}: {details}"),
    }
}

fn current_wall_epoch_ms() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => d
                .as_secs()
                .saturating_mul(1000)
                .saturating_add(u64::from(d.subsec_millis())),
            Err(err) => {
                tracing::trace!(error = %err, "clock before UNIX_EPOCH");
                0
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let now_f64 = js_sys::Date::now();
        if now_f64.is_finite() && now_f64 > 0.0 {
            match std::time::Duration::try_from_secs_f64(now_f64 / 1000.0) {
                Ok(d) => d
                    .as_secs()
                    .saturating_mul(1000)
                    .saturating_add(u64::from(d.subsec_millis())),
                Err(err) => {
                    tracing::trace!(error = %err, "wasm clock duration conversion failed");
                    0
                }
            }
        } else {
            0
        }
    }
}

/// Parse an HTTP `Retry-After` header value (delta-seconds or RFC 9110 HTTP-date) into milliseconds, clamped to `max_retry_duration_ms`.
#[must_use]
pub fn parse_retry_after_ms(raw_header: &str, max_retry_duration_ms: u64) -> Option<u64> {
    compute_retry_after_delay_ms(
        raw_header,
        current_wall_epoch_ms(),
        Some(max_retry_duration_ms),
    )
}

/// Extract and parse a `Retry-After` header from raw HTTP response headers.
#[must_use]
pub fn extract_retry_after_from_http_headers(
    header_str: &str,
    max_retry_duration_ms: u64,
) -> Option<u64> {
    for line in header_str.lines() {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case(HEADER_RETRY_AFTER)
        {
            return parse_retry_after_ms(val, max_retry_duration_ms);
        }
    }
    None
}

/// Compute exponential backoff with bounded deterministic jitter (or honour `retry_after_ms` with `+0..15%` jitter when present).
#[must_use]
pub const fn compute_retry_backoff_ms(
    attempt: usize,
    base_backoff_ms: u64,
    max_retry_duration_ms: u64,
    retry_after_ms: Option<u64>,
    jitter_seed: u64,
) -> u64 {
    let mixed = jitter_seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add((attempt as u64).wrapping_mul(1_442_695_040_888_963_407));
    if let Some(ra_ms) = retry_after_ms {
        let permille = mixed % 151;
        let with_jitter = ra_ms.saturating_add(ra_ms.saturating_mul(permille).div_euclid(1000));
        return if with_jitter > max_retry_duration_ms {
            max_retry_duration_ms
        } else {
            with_jitter
        };
    }
    if base_backoff_ms == 0 {
        return 0;
    }
    let exp_shift = if attempt > 1 {
        let s = attempt - 1;
        if s > 10 { 10 } else { s }
    } else {
        0
    };
    let exp_ms = base_backoff_ms.saturating_mul(1u64 << exp_shift);
    let quarter = base_backoff_ms >> 2;
    let jitter_cap = if quarter > 1 { quarter } else { 1 };
    let jitter_ms = mixed % jitter_cap;
    let total = exp_ms.saturating_add(jitter_ms);
    if total > max_retry_duration_ms {
        max_retry_duration_ms
    } else {
        total
    }
}

/// Format an HTTP `Range` request header for `start_offset` with optional bounded `range_slice_bytes`.
#[must_use]
pub fn format_range_header(
    start_offset: u64,
    range_slice_bytes: Option<u64>,
    expected_total: Option<u64>,
) -> Option<String> {
    if let Some(slice_bytes) = range_slice_bytes
        && slice_bytes > 0
    {
        let raw_end = start_offset.saturating_add(slice_bytes.saturating_sub(1));
        let end_inclusive = match expected_total {
            Some(total) if total > 0 => raw_end.min(total.saturating_sub(1)),
            _ => raw_end,
        };
        return Some(format!("bytes={start_offset}-{end_inclusive}"));
    }
    if start_offset > 0 {
        Some(format!("bytes={start_offset}-"))
    } else {
        None
    }
}

/// Sleep for `duration_ms` in small slices while checking `abort_flag` and `pause_flag` for instant cancellation.
///
/// # Errors
/// Returns [`WebError::DownloadCancelled`] or [`WebError::DownloadPaused`] if signaled during the wait.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn sleep_interruptible_ms(
    duration_ms: u64,
    repo_id: &str,
    persisted_bytes: u64,
    abort_flag: Option<&AtomicBool>,
    pause_flag: Option<&AtomicBool>,
    return_on_pause: bool,
) -> Result<()> {
    let mut remaining = duration_ms;
    while remaining > 0 {
        if abort_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(WebError::DownloadCancelled {
                repo_id: repo_id.to_owned(),
                persisted_bytes,
            });
        }
        if pause_flag.is_some_and(|f| f.load(Ordering::Acquire)) && return_on_pause {
            return Err(WebError::DownloadPaused {
                repo_id: repo_id.to_owned(),
                persisted_bytes,
            });
        }
        let step = remaining.min(CONTROL_POLL_SLICE_MS);
        sleep_raw_ms(step).await;
        remaining = remaining.saturating_sub(step);
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn sleep_raw_ms(ms: u64) {
    let ms_i32 = match i32::try_from(ms) {
        Ok(val) => val,
        Err(overflow) => {
            tracing::trace!(%overflow, ms, "clamping sleep_raw_ms to i32::MAX");
            i32::MAX
        }
    };
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let global = js_sys::global();
        match js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("setTimeout")) {
            Ok(set_timeout) => {
                match wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(set_timeout) {
                    Ok(func) => {
                        if let Err(err) = func.call2(
                            &global,
                            &resolve,
                            &wasm_bindgen::JsValue::from_f64(f64::from(ms_i32)),
                        ) {
                            tracing::debug!(error = ?err, "setTimeout call failed");
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = ?err, "setTimeout is not a Function");
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = ?err, "Reflect::get setTimeout failed");
            }
        }
    });
    if let Err(err) = wasm_bindgen_futures::JsFuture::from(promise).await {
        tracing::debug!(error = ?err, "sleep_raw_ms promise rejected");
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn sleep_raw_ms(ms: u64) {
    core::future::ready(()).await;
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms));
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
pub(crate) async fn await_js_promise_with_stall_timeout(
    promise: js_sys::Promise,
    timeout_ms: u64,
    context_label: &str,
) -> Result<wasm_bindgen::JsValue> {
    if timeout_ms == 0 {
        return wasm_bindgen_futures::JsFuture::from(promise)
            .await
            .map_err(|err| WebError::Download(format!("{context_label} failed: {err:?}")));
    }
    let timeout_i32 = match i32::try_from(timeout_ms) {
        Ok(val) => val,
        Err(overflow) => {
            tracing::trace!(%overflow, timeout_ms, "clamping timeout_ms to i32::MAX");
            i32::MAX
        }
    };
    let msg = format!("{context_label} stalled for more than {timeout_ms}ms");
    let timeout_promise = js_sys::Promise::new(&mut |_resolve, reject| {
        let global = js_sys::global();
        match js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("setTimeout")) {
            Ok(set_timeout) => {
                match wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(set_timeout) {
                    Ok(func) => {
                        let err_val = wasm_bindgen::JsValue::from_str(&msg);
                        let bound = reject.bind1(&wasm_bindgen::JsValue::NULL, &err_val);
                        if let Err(err) = func.call2(
                            &global,
                            &bound,
                            &wasm_bindgen::JsValue::from_f64(f64::from(timeout_i32)),
                        ) {
                            tracing::debug!(error = ?err, "setTimeout stall watchdog call failed");
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = ?err, "setTimeout is not a Function");
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = ?err, "Reflect::get setTimeout failed");
            }
        }
    });
    let array = js_sys::Array::of2(&promise, &timeout_promise);
    let raced = js_sys::Promise::race(&array);
    wasm_bindgen_futures::JsFuture::from(raced)
        .await
        .map_err(|err| WebError::Download(format!("{context_label}: {err:?}")))
}

/// Browser `fetch`-based [`HubTransport`] streaming chunks without buffering the full shard on the WASM heap (`L67.4.1`).
#[derive(Debug, Clone)]
pub struct FetchHubTransport {
    /// Per-chunk stall timeout in milliseconds.
    pub chunk_idle_timeout_ms: u64,
    /// Maximum retry attempts on transient HTTP / network failure.
    pub max_retries: usize,
    /// Base retry backoff in milliseconds.
    pub retry_backoff_ms: u64,
    /// Maximum `Retry-After` / backoff duration in milliseconds.
    pub max_retry_duration_ms: u64,
}

impl Default for FetchHubTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl FetchHubTransport {
    /// Construct a new [`FetchHubTransport`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chunk_idle_timeout_ms: DEFAULT_CHUNK_IDLE_TIMEOUT_MS,
            max_retries: DEFAULT_MAX_RETRIES,
            retry_backoff_ms: DEFAULT_RETRY_BACKOFF_MS,
            max_retry_duration_ms: DEFAULT_MAX_RETRY_DURATION_MS,
        }
    }
}

impl HubTransport for FetchHubTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        token: Option<&'a HubToken>,
    ) -> BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        Box::pin(async move {
            #[cfg(target_arch = "wasm32")]
            {
                use wasm_bindgen::JsCast;

                let init = web_sys::RequestInit::new();
                init.set_method("GET");
                let headers = web_sys::Headers::new().map_err(|err| {
                    map_fetch_failure_to_hub_error(url, "create Headers", format!("{err:?}"))
                })?;
                headers.set("Accept", "application/json").map_err(|err| {
                    map_fetch_failure_to_hub_error(url, "set Accept header", format!("{err:?}"))
                })?;
                if let Some(tok) = token
                    && !tok.as_str().trim().is_empty()
                {
                    headers
                        .set("Authorization", &format!("Bearer {}", tok.as_str().trim()))
                        .map_err(|err| {
                            map_fetch_failure_to_hub_error(
                                url,
                                "set Authorization header",
                                format!("{err:?}"),
                            )
                        })?;
                }
                init.set_headers(&headers);

                let promise = crate::download::global_fetch(url, &init)
                    .map_err(|err| map_fetch_failure_to_hub_error(url, "fetch JSON", err))?;
                let resp_val = await_js_promise_with_stall_timeout(
                    promise,
                    self.chunk_idle_timeout_ms,
                    "fetch JSON",
                )
                .await
                .map_err(|err| map_fetch_failure_to_hub_error(url, "fetch JSON", err))?;
                let response: web_sys::Response = resp_val.dyn_into().map_err(|err| {
                    map_fetch_failure_to_hub_error(url, "Expected Response", format!("{err:?}"))
                })?;
                let status = response.status();
                if status == 401 || status == 403 {
                    return Err(HubError::AuthRequired {
                        repo: url.to_owned(),
                    });
                }
                if status != 200 {
                    return Err(HubError::Http {
                        url: url.to_owned(),
                        status,
                        message: format!("HTTP {status} fetching JSON"),
                    });
                }
                let ab_promise = response.array_buffer().map_err(|err| {
                    map_fetch_failure_to_hub_error(url, "array_buffer()", format!("{err:?}"))
                })?;
                let ab_val = await_js_promise_with_stall_timeout(
                    ab_promise,
                    self.chunk_idle_timeout_ms,
                    "JSON array_buffer",
                )
                .await
                .map_err(|err| map_fetch_failure_to_hub_error(url, "JSON array_buffer", err))?;
                let u8_arr = js_sys::Uint8Array::new(&ab_val);
                Ok(u8_arr.to_vec())
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                const MSG_FETCH_HUB_REQUIRES_WASM32: &str =
                    "FetchHubTransport requires wasm32 browser runtime";
                let has_token = token.is_some();
                tracing::trace!(
                    has_token,
                    "FetchHubTransport::get_json invoked on non-wasm32"
                );
                core::future::ready(()).await;
                Err(HubError::InvalidUrl {
                    url: url.to_owned(),
                    reason: MSG_FETCH_HUB_REQUIRES_WASM32,
                })
            }
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        headers: &'a RangeRequestHeaders,
        token: Option<&'a HubToken>,
        on_chunk: flm_get::bridge::ChunkSink<'a>,
    ) -> BoxFuture<'a, flm_get::Result<RangeResponseMeta>> {
        Box::pin(async move {
            let mut noop = |_meta: &RangeResponseMeta| Ok(());
            self.get_range_streaming_with_meta(url, headers, token, &mut noop, on_chunk)
                .await
        })
    }

    fn get_range_streaming_with_meta<'a>(
        &'a self,
        url: &'a str,
        headers: &'a RangeRequestHeaders,
        token: Option<&'a HubToken>,
        on_response: flm_get::bridge::ResponseMetaSink<'a>,
        on_chunk: flm_get::bridge::ChunkSink<'a>,
    ) -> BoxFuture<'a, flm_get::Result<RangeResponseMeta>> {
        Box::pin(async move {
            #[cfg(target_arch = "wasm32")]
            {
                use wasm_bindgen::JsCast;

                let init = range_io::build_range_request_init(url, headers, token)?;
                let promise = crate::download::global_fetch(url, &init)
                    .map_err(|err| map_fetch_failure_to_hub_error(url, "fetch range", err))?;
                let resp_val = await_js_promise_with_stall_timeout(
                    promise,
                    self.chunk_idle_timeout_ms,
                    "fetch range",
                )
                .await
                .map_err(|err| map_fetch_failure_to_hub_error(url, "fetch range", err))?;
                let response: web_sys::Response = resp_val.dyn_into().map_err(|err| {
                    map_fetch_failure_to_hub_error(url, "Expected Response", format!("{err:?}"))
                })?;
                let status = response.status();
                if status == 401 || status == 403 {
                    return Err(HubError::AuthRequired {
                        repo: url.to_owned(),
                    });
                }
                if status == 416 {
                    let meta = RangeResponseMeta {
                        status: RangeStatus::RangeNotSatisfiable416,
                        etag: None,
                        content_range_total: None,
                    };
                    on_response(&meta)?;
                    return Ok(meta);
                }
                let range_status = match status {
                    200 => RangeStatus::Ok200,
                    206 => RangeStatus::PartialContent206,
                    other => {
                        return Err(HubError::Http {
                            url: url.to_owned(),
                            status: other,
                            message: format!("Unexpected HTTP status {other}"),
                        });
                    }
                };
                let (etag, total_len) = range_io::extract_range_response_headers(&response);
                let meta = RangeResponseMeta {
                    status: range_status,
                    etag,
                    content_range_total: total_len,
                };
                on_response(&meta)?;
                range_io::drain_range_stream(url, &response, self.chunk_idle_timeout_ms, on_chunk)
                    .await?;

                Ok(meta)
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                const MSG_FETCH_HUB_REQUIRES_WASM32: &str =
                    "FetchHubTransport requires wasm32 browser runtime";
                let has_range = headers.range.is_some();
                let has_token = token.is_some();
                let resp_cb_addr = std::ptr::from_mut(on_response).addr();
                let chunk_cb_addr = std::ptr::from_mut(on_chunk).addr();
                tracing::trace!(
                    has_range,
                    has_token,
                    resp_cb_addr,
                    chunk_cb_addr,
                    "FetchHubTransport invoked on non-wasm32"
                );
                core::future::ready(()).await;
                Err(HubError::InvalidUrl {
                    url: url.to_owned(),
                    reason: MSG_FETCH_HUB_REQUIRES_WASM32,
                })
            }
        })
    }

    fn sleep_ms(&self, ms: u64) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            sleep_raw_ms(ms).await;
        })
    }
}
