//! Ranged HTTP and `ReadableStream` helpers for `FetchHubTransport` and `HfHubBrowserClient`.

#[cfg(target_arch = "wasm32")]
use std::sync::atomic::Ordering;

#[cfg(target_arch = "wasm32")]
use flm_get::{HubToken, RangeRequestHeaders};

#[cfg(target_arch = "wasm32")]
use super::{
    await_js_promise_with_stall_timeout, format_range_header, is_retryable_http_status,
    map_fetch_failure_to_hub_error, parse_retry_after_ms,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{extract_retry_after_from_http_headers, format_range_header};
use crate::error::{Result, WebError};

/// Weak `ETag` prefix disallowed by RFC 9110 §13.1.5 in `If-Range` validators.
const WEAK_ETAG_PREFIX: &str = "W/";

/// Returns `true` when `raw` is a non-empty strong `ETag` suitable for HTTP `If-Range`.
pub(crate) fn is_strong_etag(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty()
        && !trimmed
            .get(..WEAK_ETAG_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(WEAK_ETAG_PREFIX))
}
/// Interval in bytes (`4 MiB`) between durable OPFS `.part` flushes and `.part.meta` sidecar updates during streaming.
pub(crate) const OPFS_PART_CHECKPOINT_INTERVAL_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
pub(super) fn build_range_request_init(
    url: &str,
    headers: &RangeRequestHeaders,
    token: Option<&HubToken>,
) -> flm_get::Result<web_sys::RequestInit> {
    let init = web_sys::RequestInit::new();
    init.set_method("GET");
    let req_headers = web_sys::Headers::new()
        .map_err(|err| map_fetch_failure_to_hub_error(url, "create Headers", format!("{err:?}")))?;
    if let Some(range_val) = &headers.range {
        req_headers.set("Range", range_val).map_err(|err| {
            map_fetch_failure_to_hub_error(url, "set Range header", format!("{err:?}"))
        })?;
    }
    if let Some(if_range_val) = &headers.if_range {
        req_headers.set("If-Range", if_range_val).map_err(|err| {
            map_fetch_failure_to_hub_error(url, "set If-Range header", format!("{err:?}"))
        })?;
    }
    if let Some(tok) = token
        && !tok.as_str().trim().is_empty()
    {
        req_headers
            .set("Authorization", &format!("Bearer {}", tok.as_str().trim()))
            .map_err(|err| {
                map_fetch_failure_to_hub_error(url, "set Authorization header", format!("{err:?}"))
            })?;
    }
    init.set_headers(&req_headers);
    Ok(init)
}

#[cfg(target_arch = "wasm32")]
pub(super) fn extract_range_response_headers(
    response: &web_sys::Response,
) -> (Option<String>, Option<u64>) {
    let etag = match response.headers().get("ETag") {
        Ok(opt) => opt,
        Err(err) => {
            tracing::debug!(error = ?err, "Failed to read ETag response header");
            None
        }
    };
    let total_len = match response.headers().get("Content-Length") {
        Ok(Some(cl)) => match cl.parse::<u64>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::debug!(error = ?err, content_length = %cl, "Failed to parse Content-Length header as u64");
                None
            }
        },
        Ok(None) => None,
        Err(err) => {
            tracing::debug!(error = ?err, "Failed to read Content-Length response header");
            None
        }
    };
    (etag, total_len)
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(super) async fn drain_range_stream(
    url: &str,
    response: &web_sys::Response,
    chunk_idle_timeout_ms: u64,
    on_chunk: flm_get::bridge::ChunkSink<'_>,
) -> flm_get::Result<()> {
    use wasm_bindgen::JsCast;

    let body = response
        .body()
        .ok_or_else(|| map_fetch_failure_to_hub_error(url, "response body", "empty stream body"))?;
    let reader: web_sys::ReadableStreamDefaultReader =
        body.get_reader().dyn_into().map_err(|err| {
            map_fetch_failure_to_hub_error(url, "ReadableStreamDefaultReader", format!("{err:?}"))
        })?;

    let mut chunk_buf = vec![0u8; crate::download::DEFAULT_CHUNK_SIZE_BYTES];
    loop {
        let read_val = await_js_promise_with_stall_timeout(
            reader.read(),
            chunk_idle_timeout_ms,
            "ReadableStream chunk read",
        )
        .await
        .map_err(|err| map_fetch_failure_to_hub_error(url, "ReadableStream chunk read", err))?;
        let done = js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("done"))
            .map_err(|err| map_fetch_failure_to_hub_error(url, "Reflect done", format!("{err:?}")))?
            .as_bool()
            == Some(true);
        if done {
            break;
        }
        let val = js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("value"))
            .map_err(|err| {
                map_fetch_failure_to_hub_error(url, "Reflect value", format!("{err:?}"))
            })?;
        if val.is_undefined() || val.is_null() {
            continue;
        }
        let u8_arr = js_sys::Uint8Array::new(&val);
        let len = match usize::try_from(u8_arr.byte_length()).as_ref() {
            Ok(&v) => v,
            Err(_overflow) => 0,
        };
        if len == 0 {
            continue;
        }
        if chunk_buf.len() < len {
            chunk_buf.resize(len, 0);
        }
        if let Some(slice) = chunk_buf.get_mut(..len) {
            u8_arr.copy_to(slice);
            on_chunk(slice)?;
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct NativeRangedHttpOutcome {
    pub(crate) bytes: Vec<u8>,
    pub(crate) etag: Option<String>,
    pub(crate) reset_to_zero: bool,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct NativeRangeRequestSpec<'a> {
    pub(crate) url: &'a str,
    pub(crate) start_offset: u64,
    pub(crate) cached_etag: Option<&'a str>,
    pub(crate) range_slice_bytes: Option<u64>,
    pub(crate) expected_total: Option<u64>,
    pub(crate) hf_token: Option<&'a str>,
    pub(crate) repo_id: &'a str,
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_etag_from_http_headers(header_str: &str) -> Option<String> {
    for line in header_str.lines() {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("etag")
        {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn fetch_http_bytes_native_with_config(
    config: &crate::download::DownloadConfig,
    req_spec: &NativeRangeRequestSpec<'_>,
) -> Result<NativeRangedHttpOutcome> {
    use std::{
        io::{Read, Write},
        net::{TcpStream, ToSocketAddrs},
        time::Duration,
    };
    let url = req_spec.url;
    let start_offset = req_spec.start_offset;
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        WebError::Download(format!(
            "Native HTTP fallback requires http:// URL for '{url}'"
        ))
    })?;
    let (host_port, path) = rest
        .find('/')
        .map_or((rest, "/"), |idx| (&rest[..idx], &rest[idx..]));
    let addr_str = if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    let addr = addr_str
        .to_socket_addrs()
        .map_err(|err| WebError::Download(format!("Failed to resolve '{addr_str}': {err}")))?
        .next()
        .ok_or_else(|| WebError::Download(format!("No socket address for '{addr_str}'")))?;
    let idle_ms = config.chunk_idle_timeout_ms.max(100);
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(idle_ms))
        .map_err(|err| WebError::Download(format!("HTTP connect to '{url}' failed: {err}")))?;
    if let Err(err) = stream.set_read_timeout(Some(Duration::from_millis(idle_ms))) {
        tracing::debug!(error = %err, "Failed setting TCP read timeout");
    }
    let mut req =
        format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nAccept: */*\r\n");
    if let Some(range_val) = format_range_header(
        start_offset,
        req_spec.range_slice_bytes,
        req_spec.expected_total,
    ) {
        req.push_str("Range: ");
        req.push_str(&range_val);
        req.push_str("\r\n");
    }
    let sent_if_range = if start_offset > 0
        && let Some(etag) = req_spec
            .cached_etag
            .map(str::trim)
            .filter(|e| is_strong_etag(e))
    {
        req.push_str("If-Range: ");
        req.push_str(etag);
        req.push_str("\r\n");
        true
    } else {
        false
    };
    if let Some(tok) = req_spec.hf_token.map(str::trim).filter(|t| !t.is_empty()) {
        req.push_str("Authorization: Bearer ");
        req.push_str(tok);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|err| WebError::Download(format!("HTTP write failed: {err}")))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|err| WebError::Download(format!("HTTP read failed: {err}")))?;
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| WebError::Download(format!("Malformed HTTP response from '{url}'")))?;
    let header_bytes = raw
        .get(..header_end)
        .ok_or_else(|| WebError::Download("Header slice error".to_owned()))?;
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|err| WebError::Download(format!("Invalid UTF-8 HTTP headers: {err}")))?;
    let status_code = header_str
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| match code.parse::<u16>() {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::debug!(%err, "Bad HTTP status");
                None
            }
        })
        .ok_or_else(|| WebError::Download(format!("Missing HTTP status code from '{url}'")))?;
    if status_code == 401 || status_code == 403 {
        return Err(WebError::AuthRequired {
            repo: req_spec.repo_id.to_owned(),
        });
    }
    let response_etag = extract_etag_from_http_headers(header_str);
    let mut reset_to_zero = false;
    if start_offset > 0 && status_code == 200 {
        if sent_if_range {
            reset_to_zero = true;
        } else {
            return Err(WebError::RangeNotSupported(format!(
                "Server returned 200 OK for ranged request at offset {start_offset} ({url})"
            )));
        }
    }
    if status_code != 200 && status_code != 206 {
        let retry_after_ms =
            extract_retry_after_from_http_headers(header_str, config.max_retry_duration_ms);
        return Err(WebError::HttpStatus {
            url: url.to_owned(),
            status: status_code,
            retry_after_ms,
            message: format!("HTTP {status_code} fetching '{url}'"),
        });
    }
    Ok(NativeRangedHttpOutcome {
        bytes: raw
            .get(header_end + 4..)
            .map_or_else(Vec::new, <[u8]>::to_vec),
        etag: response_etag,
        reset_to_zero,
    })
}

#[cfg(target_arch = "wasm32")]
pub(crate) struct WasmRangeReaderOutcome {
    pub(crate) reader: web_sys::ReadableStreamDefaultReader,
    pub(crate) etag: Option<String>,
    pub(crate) reset_to_zero: bool,
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn open_wasm_range_reader(
    config: &crate::download::DownloadConfig,
    spec: &super::super::types::HfRepoSpec,
    file_url: &str,
    start_offset: u64,
    cached_etag: Option<&str>,
    expected_total: Option<u64>,
) -> Result<WasmRangeReaderOutcome> {
    use wasm_bindgen::JsCast;

    use super::super::{
        registry::fetch_with_request,
        types::{
            BEARER_PREFIX, HEADER_AUTHORIZATION, HEADER_IF_RANGE, HEADER_RANGE, HTTP_METHOD_GET,
            HTTP_STATUS_OK, HTTP_STATUS_PARTIAL_CONTENT,
        },
    };

    let init = web_sys::RequestInit::new();
    init.set_method(HTTP_METHOD_GET);
    let headers = web_sys::Headers::new()
        .map_err(|err| WebError::Download(format!("Failed to create Headers: {err:?}")))?;
    if let Some(range_val) =
        format_range_header(start_offset, config.range_slice_bytes, expected_total)
    {
        headers
            .set(HEADER_RANGE, &range_val)
            .map_err(|err| WebError::Download(format!("Failed to set Range header: {err:?}")))?;
    }
    let sent_if_range = if start_offset > 0
        && let Some(etag_val) = cached_etag.map(str::trim).filter(|s| is_strong_etag(s))
    {
        headers
            .set(HEADER_IF_RANGE, etag_val)
            .map_err(|err| WebError::Download(format!("Failed to set If-Range header: {err:?}")))?;
        true
    } else {
        false
    };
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

    let request = web_sys::Request::new_with_str_and_init(file_url, &init).map_err(|err| {
        WebError::Download(format!("Failed to create Request for {file_url}: {err:?}"))
    })?;
    let promise = fetch_with_request(&request)?;
    let resp_val = await_js_promise_with_stall_timeout(
        promise,
        config.chunk_idle_timeout_ms,
        "Fetch range stream",
    )
    .await?;
    let response: web_sys::Response = resp_val
        .dyn_into()
        .map_err(|err| WebError::Download(format!("Expected Response: {err:?}")))?;

    let status = response.status();
    if status == 401 || status == 403 {
        return Err(WebError::AuthRequired {
            repo: spec.repo_id.clone(),
        });
    }
    let response_etag = match response.headers().get("ETag") {
        Ok(opt) => opt.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()),
        Err(err) => {
            tracing::debug!(?err, "failed reading ETag response header in range_io");
            None
        }
    };
    let retry_after_ms = match response.headers().get("Retry-After") {
        Ok(opt) => opt.and_then(|v| parse_retry_after_ms(&v, config.max_retry_duration_ms)),
        Err(err) => {
            tracing::debug!(
                ?err,
                "failed reading Retry-After response header in range_io"
            );
            None
        }
    };
    if is_retryable_http_status(status) {
        return Err(WebError::HttpStatus {
            url: file_url.to_owned(),
            status,
            retry_after_ms,
            message: format!("HTTP {status} for {file_url}"),
        });
    }
    let mut reset_to_zero = false;
    if start_offset > 0 {
        if status == HTTP_STATUS_OK {
            if sent_if_range {
                reset_to_zero = true;
            } else {
                return Err(WebError::RangeNotSupported(format!(
                    "Server returned 200 OK for ranged request at offset {start_offset} ({file_url})"
                )));
            }
        } else if status != HTTP_STATUS_PARTIAL_CONTENT {
            return Err(WebError::HttpStatus {
                url: file_url.to_owned(),
                status,
                retry_after_ms,
                message: format!("Ranged HTTP request for {file_url} failed with status {status}"),
            });
        }
    } else if status != HTTP_STATUS_OK && status != HTTP_STATUS_PARTIAL_CONTENT {
        return Err(WebError::HttpStatus {
            url: file_url.to_owned(),
            status,
            retry_after_ms,
            message: format!("HTTP request for {file_url} failed with status {status}"),
        });
    }

    let body = response
        .body()
        .ok_or_else(|| WebError::Download("Empty response body".to_owned()))?;
    let reader = body.get_reader().dyn_into().map_err(|err| {
        WebError::Download(format!(
            "Failed to obtain ReadableStreamDefaultReader: {err:?}"
        ))
    })?;
    Ok(WasmRangeReaderOutcome {
        reader,
        etag: response_etag,
        reset_to_zero,
    })
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn stream_step_wasm(
    config: &crate::download::DownloadConfig,
    ctx: &super::super::types::FileStreamContext<'_>,
    current_offset: &mut u64,
    active_etag: &mut Option<String>,
    timer: &crate::download::DownloadTimer,
    rolling_verifier: &mut crate::download::RollingSha256Verifier,
    on_progress: &mut impl FnMut(crate::download::DownloadProgress),
) -> Result<()> {
    use super::super::registry::{
        check_or_wait_download_controls, persist_part_meta_checkpoint_with_etag,
    };

    let outcome = open_wasm_range_reader(
        config,
        ctx.spec,
        ctx.file_url,
        *current_offset,
        active_etag.as_deref(),
        ctx.expected_size,
    )
    .await?;
    if outcome.reset_to_zero {
        ctx.handle.truncate(0)?;
        *current_offset = 0;
        *rolling_verifier = crate::download::RollingSha256Verifier::new(
            flm_get::bridge::ROLLING_SHA256_CHUNK_BYTES,
        );
    }
    if outcome.etag.is_some() {
        *active_etag = outcome.etag;
    }
    let reader = outcome.reader;
    let expected_total = if let Some(sz) = ctx.expected_size {
        sz
    } else {
        tracing::trace!("expected_size not known ahead of wasm stream");
        0
    };
    let mut chunk_buf = vec![0u8; crate::download::DEFAULT_CHUNK_SIZE_BYTES];
    let mut last_checkpoint_offset = *current_offset;

    loop {
        if ctx.controls.abort_flag.load(Ordering::Acquire)
            || ctx.controls.pause_flag.load(Ordering::Acquire)
        {
            ctx.handle.flush()?;
            persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag.as_deref())
                .await;
            last_checkpoint_offset = *current_offset;
        }
        check_or_wait_download_controls(ctx.controls, &ctx.spec.repo_id, *current_offset).await?;
        let read_val = await_js_promise_with_stall_timeout(
            reader.read(),
            config.chunk_idle_timeout_ms,
            "ReadableStream read",
        )
        .await?;
        let done = js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("done"))
            .map_err(|err| WebError::Download(format!("Failed to read done field: {err:?}")))?
            .as_bool()
            == Some(true);
        if done {
            ctx.handle.flush()?;
            persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag.as_deref())
                .await;
            break;
        }

        let value = js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("value"))
            .map_err(|err| WebError::Download(format!("Failed to read value field: {err:?}")))?;
        if value.is_undefined() || value.is_null() {
            continue;
        }

        let u8_arr = js_sys::Uint8Array::new(&value);
        let len = usize::try_from(u8_arr.byte_length())
            .map_err(|err| WebError::Download(format!("Chunk length overflow: {err}")))?;
        if len == 0 {
            continue;
        }
        if chunk_buf.len() < len {
            chunk_buf.resize(len, 0);
        }
        let slice = chunk_buf
            .get_mut(..len)
            .ok_or_else(|| WebError::Download("Chunk slice bounds error".to_owned()))?;
        u8_arr.copy_to(slice);

        let written =
            ctx.multiplexer
                .write_download_quanta(ctx.part_opfs_key, *current_offset, slice)?;
        if written != slice.len() {
            return Err(WebError::Opfs(format!(
                "Short OPFS download write for '{}': wrote {written} of {} bytes",
                ctx.part_opfs_key,
                slice.len()
            )));
        }
        rolling_verifier.update(slice);
        let len_u64 = u64::try_from(len)
            .map_err(|err| WebError::Download(format!("Length u64 error: {err}")))?;
        *current_offset = current_offset
            .checked_add(len_u64)
            .ok_or_else(|| WebError::Download("Offset overflow".to_owned()))?;
        if current_offset.saturating_sub(last_checkpoint_offset)
            >= OPFS_PART_CHECKPOINT_INTERVAL_BYTES
            || (expected_total > 0 && *current_offset >= expected_total)
        {
            ctx.handle.flush()?;
            persist_part_meta_checkpoint_with_etag(ctx, *current_offset, active_etag.as_deref())
                .await;
            last_checkpoint_offset = *current_offset;
        }

        let total_for_metrics = expected_total.max(*current_offset);
        let (bytes_per_s, eta_secs) = timer.compute_metrics(*current_offset, total_for_metrics);
        on_progress(crate::download::DownloadProgress::Downloading {
            done_bytes: *current_offset,
            total_bytes: total_for_metrics,
            bytes_per_s,
            eta_secs,
        });
    }
    Ok(())
}
