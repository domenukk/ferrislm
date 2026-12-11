//! Request body, header, and timeout limit middlewares.
//!
//! Enforces `docs/design/serve.md` §16.7 and TODO L14.17: body byte caps, header count/size caps,
//! and request wall-clock timeouts before tokenisation.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::{Body, HttpBody},
    extract::{DefaultBodyLimit, State},
    http::{Request, StatusCode},
    middleware::Next,
    response::Response,
};
use tower_http::timeout::TimeoutLayer;

use crate::{config::ServeConfig, error::ApiError, names, state::AppState};

/// Create a [`DefaultBodyLimit`] layer enforcing `max_body_bytes`.
pub const fn body_limit_layer(config: &ServeConfig) -> DefaultBodyLimit {
    DefaultBodyLimit::max(config.max_body_bytes)
}

/// Create a [`TimeoutLayer`] enforcing `request_timeout` with 408 Request Timeout.
#[must_use]
pub fn timeout_layer(config: &ServeConfig) -> TimeoutLayer {
    TimeoutLayer::with_status_code(StatusCode::REQUEST_TIMEOUT, config.request_timeout)
}

/// Wrap outgoing response body frame emission with `state.config.write_timeout` so stalled slow-loris
/// response readers abort cleanly once a chunk cannot be produced/drained within `write_timeout`.
pub async fn write_timeout_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    use futures::StreamExt as _;
    let write_timeout = state.config.write_timeout;
    let resp = next.run(req).await;
    if write_timeout.is_zero() {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    if HttpBody::size_hint(&body).exact().is_some() {
        return Response::from_parts(parts, body);
    }
    let timed_stream = futures::stream::unfold(body.into_data_stream(), move |mut s| async move {
        match tokio::time::timeout(write_timeout, s.next()).await {
            Ok(Some(Ok(chunk))) => Some((Ok::<_, std::io::Error>(chunk), s)),
            Ok(Some(Err(err))) => Some((Err(std::io::Error::other(err.to_string())), s)),
            Ok(None) => None,
            Err(elapsed) => {
                tracing::warn!(
                    timeout = ?write_timeout,
                    error = %elapsed,
                    "Response body stream exceeded write_timeout; aborting stream"
                );
                Some((
                    Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("response write_timeout ({write_timeout:?}) exceeded"),
                    )),
                    s,
                ))
            }
        }
    });
    Response::from_parts(parts, Body::from_stream(timed_stream))
}

/// Middleware enforcing maximum header count and maximum total header size before processing.
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if the header count or total byte size exceeds configured limits.
pub async fn header_limits_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Result<Response, ApiError> {
    let headers = req.headers();

    if headers.len() > state.config.max_header_count {
        return Err(ApiError::bad_request(names::MSG_MAX_HEADER_COUNT_EXCEEDED));
    }

    let mut total_bytes: usize = 0;
    for (name, val) in headers {
        total_bytes = total_bytes
            .saturating_add(name.as_str().len())
            .saturating_add(val.as_bytes().len());
    }

    if total_bytes > state.config.max_header_bytes {
        return Err(ApiError::bad_request(names::MSG_MAX_HEADER_SIZE_EXCEEDED));
    }

    Ok(next.run(req).await)
}
