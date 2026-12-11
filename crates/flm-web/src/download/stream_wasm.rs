//! In-browser WebAssembly `fetch` and `ReadableStream` helpers for OPFS Range downloads.

#[cfg(target_arch = "wasm32")]
use crate::{
    download::{
        DEFAULT_CHUNK_SIZE_BYTES, DownloadManager, DownloadProgress, DownloadTimer,
        RangeRequestHeaders,
    },
    error::{Result, WebError},
    opfs_handle::OpfsSyncHandle,
    storage::{OpfsHandleMultiplexer, OpfsIoPriority},
};

#[cfg(target_arch = "wasm32")]
pub(crate) fn global_fetch(url: &str, init: &web_sys::RequestInit) -> Result<js_sys::Promise> {
    use wasm_bindgen::JsCast;

    if let Some(window) = web_sys::window() {
        return Ok(window.fetch_with_str_and_init(url, init));
    }
    let global = js_sys::global();
    match global.dyn_into::<web_sys::WorkerGlobalScope>() {
        Ok(worker) => Ok(worker.fetch_with_str_and_init(url, init)),
        Err(err) => {
            tracing::error!("Global context is neither Window nor WorkerGlobalScope: {err:?}");
            Err(WebError::Capability(
                "Neither Window nor WorkerGlobalScope available for fetch".to_owned(),
            ))
        }
    }
}

/// Returns the OPFS marker file path used to store the cached `ETag` for `url` (`L67.4.3`, `L67.4.6`).
#[must_use]
pub fn etag_marker_path(url: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(url.as_bytes());
    let digest_hex = hex::encode(hasher.finalize());
    format!("etag_{digest_hex}.part.etag")
}

/// Maximum accepted byte length for a cached HTTP `ETag` marker file.
#[cfg(target_arch = "wasm32")]
const MAX_ETAG_BYTES: usize = 4096;

#[cfg(target_arch = "wasm32")]
pub(super) fn parse_cached_etag_bytes(raw: &[u8]) -> Option<String> {
    if raw.is_empty() || raw.len() > MAX_ETAG_BYTES {
        return None;
    }
    let trimmed = String::from_utf8_lossy(raw).trim().to_owned();
    (!trimmed.is_empty()).then_some(trimmed)
}

#[cfg(target_arch = "wasm32")]
fn build_fetch_init(
    start_offset: u64,
    if_range_etag: Option<&str>,
    auth_token: Option<&flm_get::HubToken>,
) -> Result<web_sys::RequestInit> {
    let init = web_sys::RequestInit::new();
    init.set_method("GET");

    let headers = web_sys::Headers::new()
        .map_err(|e| WebError::Download(format!("Failed to create Headers: {e:?}")))?;

    let range_headers = RangeRequestHeaders::for_resume(start_offset, if_range_etag);
    if let Some(range_val) = &range_headers.range {
        headers
            .set("Range", range_val)
            .map_err(|e| WebError::Download(format!("Failed to set Range header: {e:?}")))?;
    }
    if let Some(if_range_val) = &range_headers.if_range {
        headers
            .set("If-Range", if_range_val)
            .map_err(|e| WebError::Download(format!("Failed to set If-Range header: {e:?}")))?;
    }
    if let Some(token) = auth_token
        && !token.as_str().trim().is_empty()
    {
        headers
            .set("Authorization", &token.bearer_header_value())
            .map_err(|e| {
                WebError::Download(format!("Failed to set Authorization header: {e:?}"))
            })?;
    }
    init.set_headers(&headers);
    Ok(init)
}

#[cfg(target_arch = "wasm32")]
fn validate_fetch_response(
    response: &web_sys::Response,
    url: &str,
    start_offset: u64,
) -> Result<()> {
    let status = response.status();
    if status == 401 || status == 403 {
        return Err(WebError::AuthRequired {
            repo: url.to_owned(),
        });
    }
    if start_offset > 0 {
        if status == 200 {
            return Err(WebError::RangeNotSupported(format!(
                "Server at {url} returned 200 OK for ranged request (offset {start_offset}); Accept-Ranges unsupported"
            )));
        }
        if status != 206 {
            return Err(WebError::Download(format!(
                "HTTP request for range offset {start_offset} failed with status {status}"
            )));
        }
    } else if status != 200 && status != 206 {
        return Err(WebError::Download(format!(
            "HTTP request for {url} failed with status {status}"
        )));
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
pub(super) struct StreamToHandleOptions<'a> {
    pub(super) url: &'a str,
    pub(super) target_opfs_key: &'a str,
    pub(super) start_offset: u64,
    pub(super) cached_etag: Option<&'a str>,
    pub(super) expected_total: u64,
    pub(super) expected_sha256: &'a str,
    pub(super) manager: &'a DownloadManager,
    pub(super) timer: &'a DownloadTimer,
    pub(super) handle: &'a OpfsSyncHandle,
    pub(super) auth_token: Option<&'a flm_get::HubToken>,
}

#[cfg(target_arch = "wasm32")]
fn persist_response_etag<'a>(
    multiplexer: &'a OpfsHandleMultiplexer,
    target_opfs_key: &'a str,
    response: &'a web_sys::Response,
    url: &'a str,
) -> core::pin::Pin<Box<dyn Future<Output = ()> + 'a>> {
    Box::pin(async move {
        match response.headers().get("ETag") {
            Ok(Some(new_etag)) if !new_etag.trim().is_empty() => {
                let etag_key = etag_marker_path(url);
                let _part_pin = multiplexer
                    .has_cached_handle(target_opfs_key)
                    .then(|| multiplexer.pin_file_scoped(target_opfs_key));
                if let Err(err) = multiplexer
                    .write_all_bytes_ephemeral(&etag_key, new_etag.trim().as_bytes())
                    .await
                {
                    tracing::debug!(%err, "failed to persist .part.etag marker via multiplexer");
                }
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(?err, "failed to read ETag header from response");
            }
        }
    })
}

#[cfg(target_arch = "wasm32")]
pub(super) fn fetch_and_stream_to_handle<'a>(
    opts: &'a StreamToHandleOptions<'a>,
    on_progress: &'a mut impl FnMut(DownloadProgress),
) -> core::pin::Pin<Box<dyn Future<Output = Result<u64>> + 'a>> {
    Box::pin(async move {
        use wasm_bindgen::JsCast;

        let init = build_fetch_init(opts.start_offset, opts.cached_etag, opts.auth_token)?;
        let promise = global_fetch(opts.url, &init)?;
        let chunk_idle_timeout_ms = opts.manager.config.chunk_idle_timeout_ms;
        let resp_val = crate::hf_hub::transport::await_js_promise_with_stall_timeout(
            promise,
            chunk_idle_timeout_ms,
            "fetch stream",
        )
        .await
        .map_err(|e| WebError::Download(format!("Fetch request failed for {}: {e}", opts.url)))?;

        let response: web_sys::Response = resp_val
            .dyn_into()
            .map_err(|e| WebError::Download(format!("Expected Response object: {e:?}")))?;

        let status = response.status();
        if status == 401 || status == 403 {
            return Err(WebError::AuthRequired {
                repo: opts.url.to_owned(),
            });
        }
        let multiplexer = opts.manager.opfs_multiplexer();
        persist_response_etag(multiplexer, opts.target_opfs_key, &response, opts.url).await;

        if opts.start_offset > 0 && status == flm_get::constants::HTTP_STATUS_RANGE_NOT_SATISFIABLE
        {
            if opts.handle.get_size()? == opts.expected_total
                && matches!(
                    opts.manager.verify_handle_integrity(
                        opts.handle,
                        opts.expected_sha256,
                        opts.expected_total,
                        |p| {
                            on_progress(p);
                        }
                    ),
                    Ok(())
                )
            {
                return Ok(opts.expected_total);
            }
            opts.handle.truncate(0)?;
            return Err(WebError::Download(format!(
                "HTTP 416 at offset {} with invalid existing file; truncated for retry from byte 0",
                opts.start_offset
            )));
        }

        let effective_start_offset = if opts.start_offset > 0 && status == 200 {
            if opts.cached_etag.is_some() {
                opts.handle.truncate(0)?;
                0
            } else {
                validate_fetch_response(&response, opts.url, opts.start_offset)?;
                opts.start_offset
            }
        } else {
            validate_fetch_response(&response, opts.url, opts.start_offset)?;
            opts.start_offset
        };

        let body = response
            .body()
            .ok_or_else(|| WebError::Download("Response body is empty".to_owned()))?;

        let reader: web_sys::ReadableStreamDefaultReader =
            body.get_reader().dyn_into().map_err(|e| {
                WebError::Download(format!(
                    "Failed to obtain ReadableStreamDefaultReader: {e:?}"
                ))
            })?;

        read_stream_to_multiplexer(
            reader,
            MultiplexedStreamReadParams {
                multiplexer,
                target_opfs_key: opts.target_opfs_key,
                initial_offset: effective_start_offset,
                expected_total: opts.expected_total,
                chunk_idle_timeout_ms,
                timer: opts.timer,
            },
            on_progress,
        )
        .await
    })
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct MultiplexedStreamReadParams<'a> {
    multiplexer: &'a OpfsHandleMultiplexer,
    target_opfs_key: &'a str,
    initial_offset: u64,
    expected_total: u64,
    chunk_idle_timeout_ms: u64,
    timer: &'a DownloadTimer,
}

#[cfg(target_arch = "wasm32")]
fn write_stream_chunk_quanta(
    multiplexer: &OpfsHandleMultiplexer,
    target_opfs_key: &str,
    offset: u64,
    slice: &[u8],
) -> Result<u64> {
    if slice.is_empty() {
        return Ok(offset);
    }
    let written = multiplexer.write_download_quanta(target_opfs_key, offset, slice)?;
    if written != slice.len() {
        return Err(WebError::Download(format!(
            "Short multiplexed OPFS write on '{target_opfs_key}': wrote {written} of {} bytes",
            slice.len()
        )));
    }
    let written_u64 = u64::try_from(written)
        .map_err(|err| WebError::Download(format!("Written bytes conversion error: {err}")))?;
    let next_offset = offset
        .checked_add(written_u64)
        .ok_or_else(|| WebError::Download("Offset calculation overflow".to_owned()))?;
    let flush_guard =
        multiplexer.acquire_handle(target_opfs_key, OpfsIoPriority::BackgroundDownloadWrite)?;
    flush_guard.flush()?;
    Ok(next_offset)
}

#[cfg(target_arch = "wasm32")]
fn read_stream_to_multiplexer<'a>(
    reader: web_sys::ReadableStreamDefaultReader,
    params: MultiplexedStreamReadParams<'a>,
    on_progress: &'a mut impl FnMut(DownloadProgress),
) -> core::pin::Pin<Box<dyn Future<Output = Result<u64>> + 'a>> {
    Box::pin(async move {
        let mut offset = params.initial_offset;
        let mut chunk_buf = vec![0u8; DEFAULT_CHUNK_SIZE_BYTES];

        loop {
            let read_promise = reader.read();
            let read_val = crate::hf_hub::transport::await_js_promise_with_stall_timeout(
                read_promise,
                params.chunk_idle_timeout_ms,
                "ReadableStream read",
            )
            .await?;

            let done_val =
                js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("done")).map_err(
                    |e| WebError::Download(format!("Failed to read 'done' property: {e:?}")),
                )?;
            if done_val.as_bool() == Some(true) {
                break;
            }

            let chunk_val =
                js_sys::Reflect::get(&read_val, &wasm_bindgen::JsValue::from_str("value"))
                    .map_err(|e| {
                        WebError::Download(format!("Failed to read 'value' property: {e:?}"))
                    })?;

            if chunk_val.is_undefined() || chunk_val.is_null() {
                continue;
            }

            let uint8_array = js_sys::Uint8Array::new(&chunk_val);
            let chunk_len = usize::try_from(uint8_array.byte_length())
                .map_err(|e| WebError::Download(format!("Chunk length overflow: {e}")))?;
            if chunk_len == 0 {
                continue;
            }

            if chunk_buf.len() < chunk_len {
                chunk_buf.resize(chunk_len, 0);
            }

            let dest_slice = chunk_buf
                .get_mut(..chunk_len)
                .ok_or_else(|| WebError::Download("Chunk buffer slice error".to_owned()))?;
            uint8_array.copy_to(dest_slice);

            offset = write_stream_chunk_quanta(
                params.multiplexer,
                params.target_opfs_key,
                offset,
                dest_slice,
            )?;

            let (bytes_per_s, eta_secs) =
                params.timer.compute_metrics(offset, params.expected_total);
            on_progress(DownloadProgress::Downloading {
                done_bytes: offset,
                total_bytes: params.expected_total,
                bytes_per_s,
                eta_secs,
            });
        }

        Ok(offset)
    })
}
