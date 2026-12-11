//! Pure-Rust HTTP `gzip` request decompression and streaming `Sync`-flushed response compression (`flate2`).
//!
//! Supports:
//! - Inbound `Content-Encoding: gzip` / `x-gzip` request body decompression with strict `max_body_bytes`
//!   zip-bomb protection (`413 Payload Too Large` when decompressed payload exceeds `max_body_bytes`).
//! - Outbound `Content-Encoding: gzip` response compression when `Accept-Encoding` advertises `gzip`
//!   (`q > 0`), using `flate2::write::GzEncoder` with per-chunk `Write::flush()` (`FlushCompress::Sync`)
//!   for `text/event-stream` SSE and NDJSON streams so chunks arrive immediately without buffering delay.

#![forbid(unsafe_code)]

use std::{
    io::{Read as _, Write as _},
    sync::Arc,
};

use axum::{
    body::{Body, Bytes, HttpBody},
    extract::State,
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use futures::StreamExt as _;

use crate::{error::ApiError, state::AppState};

const ENCODING_GZIP: &str = "gzip";
const ENCODING_X_GZIP: &str = "x-gzip";
const ENCODING_IDENTITY: &str = "identity";
const ENCODING_ZSTD: &str = "zstd";
const ENCODING_WILDCARD: &str = "*";
const HEADER_VALUE_ACCEPT_ENCODING: &str = "Accept-Encoding";
const QUALITY_PREFIX: &str = "q=";
const PATH_V1_RESPONSES: &str = "/v1/responses";
const PATH_RESPONSES: &str = "/responses";
const PATH_V1_RESPONSES_COMPACT: &str = "/v1/responses/compact";
const PATH_RESPONSES_COMPACT: &str = "/responses/compact";
const CONTENT_TYPE_TEXT_PREFIX: &str = "text/";
const CONTENT_TYPE_JSON: &str = "application/json";
const CONTENT_TYPE_JSON_SUFFIX: &str = "+json";
const CONTENT_TYPE_NDJSON: &str = "application/x-ndjson";
const CONTENT_TYPE_JSONL: &str = "application/jsonl";
const CONTENT_TYPE_XML: &str = "application/xml";
const CONTENT_TYPE_XML_SUFFIX: &str = "+xml";
const CONTENT_TYPE_JAVASCRIPT: &str = "application/javascript";

#[derive(Debug, Clone, PartialEq, Eq)]
enum InboundContentEncoding {
    Identity,
    Gzip,
    PassthroughZstd,
    Unsupported(String),
}

fn is_responses_zstd_route(path: &str) -> bool {
    matches!(
        path,
        PATH_V1_RESPONSES | PATH_RESPONSES | PATH_V1_RESPONSES_COMPACT | PATH_RESPONSES_COMPACT
    )
}

fn classify_inbound_content_encoding(headers: &HeaderMap, path: &str) -> InboundContentEncoding {
    let mut codings: Vec<&str> = Vec::new();
    for raw_val in headers.get_all(header::CONTENT_ENCODING) {
        let Ok(raw_str) = raw_val.to_str() else {
            return InboundContentEncoding::Unsupported(
                "non-UTF-8 Content-Encoding header".to_owned(),
            );
        };
        let trimmed = raw_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        for part in trimmed.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return InboundContentEncoding::Unsupported(trimmed.to_owned());
            }
            codings.push(token);
        }
    }
    match codings.as_slice() {
        [] => InboundContentEncoding::Identity,
        [single] if single.eq_ignore_ascii_case(ENCODING_IDENTITY) => {
            InboundContentEncoding::Identity
        }
        [single]
            if single.eq_ignore_ascii_case(ENCODING_GZIP)
                || single.eq_ignore_ascii_case(ENCODING_X_GZIP) =>
        {
            InboundContentEncoding::Gzip
        }
        [single] if single.eq_ignore_ascii_case(ENCODING_ZSTD) && is_responses_zstd_route(path) => {
            InboundContentEncoding::PassthroughZstd
        }
        other => InboundContentEncoding::Unsupported(other.join(", ")),
    }
}

fn parse_accept_encoding_qvalue<'a, I: Iterator<Item = &'a str>>(params: I) -> bool {
    for param in params {
        let lower = param.trim().to_ascii_lowercase();
        if let Some(q_str) = lower.strip_prefix(QUALITY_PREFIX) {
            match q_str.trim().parse::<f32>() {
                Ok(q) => {
                    if !(q > 0.0 && q.is_finite()) {
                        return false;
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, q = %q_str, "invalid Accept-Encoding qvalue");
                    return false;
                }
            }
        }
    }
    true
}

/// Return `true` if `headers` advertises `Accept-Encoding: gzip` (`x-gzip`) or RFC 9110 `*`
/// with `q > 0` without an explicit `gzip;q=0` exclusion (`P2-1`).
#[must_use]
pub fn client_accepts_gzip(headers: &HeaderMap) -> bool {
    let mut explicit_gzip: Option<bool> = None;
    let mut wildcard: Option<bool> = None;
    for header_val in headers.get_all(header::ACCEPT_ENCODING) {
        let raw = match header_val.to_str() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "ignoring non-UTF8 Accept-Encoding header");
                continue;
            }
        };
        for item in raw.split(',') {
            let mut parts = item.split(';');
            let Some(coding_raw) = parts.next() else {
                continue;
            };
            let coding = coding_raw.trim();
            if coding.eq_ignore_ascii_case(ENCODING_GZIP)
                || coding.eq_ignore_ascii_case(ENCODING_X_GZIP)
            {
                let q_pos = parse_accept_encoding_qvalue(parts);
                if !q_pos {
                    return false;
                }
                explicit_gzip = Some(true);
            } else if coding == ENCODING_WILDCARD {
                let q_pos = parse_accept_encoding_qvalue(parts);
                wildcard = Some(wildcard.unwrap_or(true) && q_pos);
            }
        }
    }
    explicit_gzip.unwrap_or_else(|| wildcard.unwrap_or(false))
}

fn is_compressible_response(method: &Method, status: StatusCode, headers: &HeaderMap) -> bool {
    if *method == Method::HEAD
        || status.is_informational()
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
        || status == StatusCode::SWITCHING_PROTOCOLS
        || headers.contains_key(header::CONTENT_ENCODING)
    {
        return false;
    }
    let Some(ct_val) = headers.get(header::CONTENT_TYPE) else {
        return false;
    };
    let ct_raw = match ct_val.to_str() {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "non-UTF8 response Content-Type header");
            return false;
        }
    };
    let media_type = ct_raw
        .split(';')
        .next()
        .map_or("", str::trim)
        .to_ascii_lowercase();
    media_type.starts_with(CONTENT_TYPE_TEXT_PREFIX)
        || media_type == CONTENT_TYPE_JSON
        || media_type.ends_with(CONTENT_TYPE_JSON_SUFFIX)
        || media_type == CONTENT_TYPE_NDJSON
        || media_type == CONTENT_TYPE_JSONL
        || media_type == CONTENT_TYPE_XML
        || media_type.ends_with(CONTENT_TYPE_XML_SUFFIX)
        || media_type == CONTENT_TYPE_JAVASCRIPT
}

fn append_vary_accept_encoding(headers: &mut HeaderMap) {
    let already_present = headers
        .get_all(header::VARY)
        .iter()
        .any(|val| match val.to_str() {
            Ok(s) => s.split(',').any(|token| {
                token
                    .trim()
                    .eq_ignore_ascii_case(HEADER_VALUE_ACCEPT_ENCODING)
            }),
            Err(err) => {
                tracing::debug!(error = %err, "non-UTF8 Vary header");
                false
            }
        });
    if !already_present {
        headers.append(
            header::VARY,
            HeaderValue::from_static(HEADER_VALUE_ACCEPT_ENCODING),
        );
    }
}

fn decompress_gzip_bounded(compressed: &[u8], max_body_bytes: usize) -> Result<Vec<u8>, ApiError> {
    let cap_plus_one = max_body_bytes.saturating_add(1);
    let read_limit = u64::try_from(cap_plus_one).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "max_body_bytes u64 conversion overflow");
        u64::MAX
    });
    let decoder = MultiGzDecoder::new(compressed);
    let mut bounded = decoder.take(read_limit);
    let initial_cap = compressed.len().saturating_mul(2).min(max_body_bytes);
    let mut out = Vec::with_capacity(initial_cap);
    bounded
        .read_to_end(&mut out)
        .map_err(|err| ApiError::bad_request(format!("Invalid gzip request body: {err}")))?;
    if out.len() > max_body_bytes {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Decompressed gzip request body exceeds maximum allowed size ({max_body_bytes} bytes)"
            ),
        });
    }
    Ok(out)
}

fn compress_fixed_gzip(plain: &[u8]) -> Result<Bytes, std::io::Error> {
    let mut encoder = GzEncoder::new(
        Vec::with_capacity(plain.len().div_euclid(2)),
        Compression::fast(),
    );
    encoder.write_all(plain)?;
    let finished = encoder.finish()?;
    Ok(Bytes::from(finished))
}

fn wrap_streaming_gzip_body(body: Body) -> Body {
    let data_stream = body.into_data_stream();
    let initial_encoder = Some(GzEncoder::new(Vec::new(), Compression::fast()));
    let gz_stream = futures::stream::unfold(
        (data_stream, initial_encoder),
        |(mut inner, mut encoder_opt)| async move {
            loop {
                let encoder_present = encoder_opt.is_some();
                if !encoder_present {
                    return None;
                }
                match inner.next().await {
                    Some(Ok(chunk)) => {
                        if chunk.is_empty() {
                            continue;
                        }
                        let encoder = encoder_opt.as_mut()?;
                        if let Err(err) = encoder.write_all(&chunk) {
                            tracing::warn!(error = %err, "gzip stream write_all failed");
                            return Some((Err(err), (inner, None)));
                        }
                        if let Err(err) = encoder.flush() {
                            tracing::warn!(error = %err, "gzip stream Sync flush failed");
                            return Some((Err(err), (inner, None)));
                        }
                        let flushed = std::mem::take(encoder.get_mut());
                        if flushed.is_empty() {
                            continue;
                        }
                        return Some((
                            Ok::<Bytes, std::io::Error>(Bytes::from(flushed)),
                            (inner, encoder_opt),
                        ));
                    }
                    Some(Err(err)) => {
                        let io_err = std::io::Error::other(err.to_string());
                        return Some((Err(io_err), (inner, None)));
                    }
                    None => {
                        let encoder = encoder_opt.take()?;
                        return match encoder.finish() {
                            Ok(trailer) if !trailer.is_empty() => {
                                Some((Ok(Bytes::from(trailer)), (inner, None)))
                            }
                            Ok(_) => None,
                            Err(err) => {
                                tracing::warn!(error = %err, "gzip stream trailer finish failed");
                                Some((Err(err), (inner, None)))
                            }
                        };
                    }
                }
            }
        },
    );
    Body::from_stream(gz_stream)
}

/// Axum middleware performing bounded inbound `Content-Encoding: gzip` decompression and
/// outbound `Accept-Encoding: gzip` compression (including `Sync`-flushed SSE streams).
pub async fn http_gzip_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let req_method = req.method().clone();
    let wants_gzip_response = client_accepts_gzip(req.headers());
    let max_body_bytes = state.config.max_body_bytes;

    let req = match classify_inbound_content_encoding(req.headers(), req.uri().path()) {
        InboundContentEncoding::Identity | InboundContentEncoding::PassthroughZstd => req,
        InboundContentEncoding::Unsupported(coding) => {
            return ApiError::unsupported_media_type(format!(
                "Unsupported or stacked Content-Encoding '{coding}'; use Content-Encoding: gzip or identity"
            ))
            .into_response();
        }
        InboundContentEncoding::Gzip => {
            let (mut parts, body) = req.into_parts();
            let compressed = match axum::body::to_bytes(body, max_body_bytes.saturating_add(1))
                .await
            {
                Ok(bytes) => bytes,
                Err(err) => {
                    tracing::debug!(error = %err, "compressed gzip request body exceeded limit");
                    return ApiError::PayloadTooLarge {
                        message: format!(
                            "Compressed gzip request body exceeds maximum allowed size ({max_body_bytes} bytes)"
                        ),
                    }
                    .into_response();
                }
            };
            if compressed.len() > max_body_bytes {
                return ApiError::PayloadTooLarge {
                    message: format!(
                        "Compressed gzip request body exceeds maximum allowed size ({max_body_bytes} bytes)"
                    ),
                }
                .into_response();
            }
            let decompressed = match decompress_gzip_bounded(&compressed, max_body_bytes) {
                Ok(buf) => buf,
                Err(api_err) => return api_err.into_response(),
            };
            parts.headers.remove(header::CONTENT_ENCODING);
            parts.headers.remove(header::CONTENT_LENGTH);
            Request::from_parts(parts, Body::from(decompressed))
        }
    };

    let resp = next.run(req).await;
    if !is_compressible_response(&req_method, resp.status(), resp.headers()) {
        return resp;
    }

    let (mut parts, body) = resp.into_parts();
    append_vary_accept_encoding(&mut parts.headers);
    if !wants_gzip_response {
        return Response::from_parts(parts, body);
    }

    match HttpBody::size_hint(&body).exact() {
        Some(0) => Response::from_parts(parts, body),
        Some(exact_len) => {
            let collect_cap = match usize::try_from(exact_len.saturating_add(1)) {
                Ok(cap) => cap,
                Err(err) => {
                    tracing::warn!(error = %err, exact_len, "response size_hint overflowed usize; streaming gzip instead");
                    parts.headers.remove(header::CONTENT_LENGTH);
                    parts.headers.insert(
                        header::CONTENT_ENCODING,
                        HeaderValue::from_static(ENCODING_GZIP),
                    );
                    return Response::from_parts(parts, wrap_streaming_gzip_body(body));
                }
            };
            let plain = match axum::body::to_bytes(body, collect_cap).await {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(error = %err, "failed collecting response body for gzip compression");
                    return ApiError::internal(
                        format!("Response serialization error: {err}"),
                        crate::names::ERROR_TYPE_SERVER,
                    )
                    .into_response();
                }
            };
            match compress_fixed_gzip(&plain) {
                Ok(compressed) => {
                    parts.headers.remove(header::CONTENT_LENGTH);
                    parts.headers.insert(
                        header::CONTENT_ENCODING,
                        HeaderValue::from_static(ENCODING_GZIP),
                    );
                    Response::from_parts(parts, Body::from(compressed))
                }
                Err(err) => {
                    tracing::warn!(error = %err, "gzip fixed-body compression failed; sending uncompressed");
                    Response::from_parts(parts, Body::from(plain))
                }
            }
        }
        None => {
            parts.headers.remove(header::CONTENT_LENGTH);
            parts.headers.insert(
                header::CONTENT_ENCODING,
                HeaderValue::from_static(ENCODING_GZIP),
            );
            Response::from_parts(parts, wrap_streaming_gzip_body(body))
        }
    }
}
