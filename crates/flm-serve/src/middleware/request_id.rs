//! Request ID generation, header propagation, and tracing span middleware.
//!
//! Enforces `docs/design/serve.md` §16.7: request IDs, not content, correlate logs.

#![forbid(unsafe_code)]

use std::{sync::atomic::Ordering, time::Duration};

use axum::http::{HeaderName, HeaderValue, Request, Response};
use tower_http::{
    classify::ServerErrorsFailureClass,
    request_id::{MakeRequestId, PropagateRequestIdLayer, RequestId, SetRequestIdLayer},
    trace::{
        DefaultOnBodyChunk, DefaultOnEos, DefaultOnRequest, MakeSpan, OnFailure, OnResponse,
        TraceLayer,
    },
};

use crate::{names, state::REQUEST_COUNTER};

/// Request ID generator utilizing the atomic global request counter.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlmRequestIdMaker;

impl MakeRequestId for FlmRequestIdMaker {
    fn make_request_id<B>(&mut self, request: &Request<B>) -> Option<RequestId> {
        let count = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let id_str = format!("{}{count:08x}", names::PREFIX_REQUEST_ID);
        match HeaderValue::try_from(id_str) {
            Ok(val) => Some(RequestId::new(val)),
            Err(e) => {
                tracing::warn!(
                    uri = %request.uri().path(),
                    "Failed to create request ID header value: {e}"
                );
                None
            }
        }
    }
}

/// Custom span maker populating request ID, HTTP method, and path into tracing spans.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlmMakeSpan;

impl<B> MakeSpan<B> for FlmMakeSpan {
    fn make_span(&mut self, request: &Request<B>) -> tracing::Span {
        let header_name = HeaderName::from_static(names::HEADER_X_REQUEST_ID);
        let req_id = match request.headers().get(&header_name) {
            Some(val) => match val.to_str() {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!("Request ID header is not valid ASCII: {err}");
                    names::VALUE_UNKNOWN
                }
            },
            None => names::VALUE_UNKNOWN,
        };

        tracing::info_span!(
            "http_request",
            request_id = %req_id,
            method = %request.method(),
            uri = %request.uri().path(),
        )
    }
}

/// Custom response logger recording status code and latency.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlmOnResponse;

impl<B> OnResponse<B> for FlmOnResponse {
    fn on_response(self, response: &Response<B>, latency: Duration, span: &tracing::Span) {
        tracing::debug!(
            parent: span,
            status = response.status().as_u16(),
            latency_ms = latency.as_millis(),
            "Completed HTTP request"
        );
    }
}

/// Custom failure logger recording error classifications and latency.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlmOnFailure;

impl OnFailure<ServerErrorsFailureClass> for FlmOnFailure {
    fn on_failure(
        &mut self,
        class: ServerErrorsFailureClass,
        latency: Duration,
        span: &tracing::Span,
    ) {
        tracing::warn!(
            parent: span,
            classification = %class,
            latency_ms = latency.as_millis(),
            "HTTP request failed"
        );
    }
}

/// Create a [`SetRequestIdLayer`] configured for `x-request-id`.
#[must_use]
pub const fn set_request_id_layer() -> SetRequestIdLayer<FlmRequestIdMaker> {
    let header_name = HeaderName::from_static(names::HEADER_X_REQUEST_ID);
    SetRequestIdLayer::new(header_name, FlmRequestIdMaker)
}

/// Create a [`PropagateRequestIdLayer`] configured for `x-request-id`.
#[must_use]
pub const fn propagate_request_id_layer() -> PropagateRequestIdLayer {
    let header_name = HeaderName::from_static(names::HEADER_X_REQUEST_ID);
    PropagateRequestIdLayer::new(header_name)
}

/// Type alias for the fully typed Flm tracing layer.
pub type FlmTraceLayer = TraceLayer<
    tower_http::classify::SharedClassifier<tower_http::classify::ServerErrorsAsFailures>,
    FlmMakeSpan,
    DefaultOnRequest,
    FlmOnResponse,
    DefaultOnBodyChunk,
    DefaultOnEos,
    FlmOnFailure,
>;

/// Create a [`TraceLayer`] producing structured HTTP request spans.
#[must_use]
pub fn trace_layer() -> FlmTraceLayer {
    TraceLayer::new_for_http()
        .make_span_with(FlmMakeSpan)
        .on_response(FlmOnResponse)
        .on_failure(FlmOnFailure)
}
