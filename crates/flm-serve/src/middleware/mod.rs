//! HTTP middleware layers for Flm serving.
//!
//! Enforces `docs/design/serve.md` §16.6 and §16.7: cohesive middleware modules for request ID
//! tracing, CORS, rate and body limits, timeouts, log hygiene, TLS, and authentication.

#![forbid(unsafe_code)]

pub mod auth;
pub mod compression;
pub mod cors;
pub mod limits;
pub mod logging;
pub mod ratelimit;
pub mod request_id;
pub mod tls;

pub use auth::{auth_middleware, constant_time_eq};
pub use compression::{client_accepts_gzip, http_gzip_middleware};
pub use cors::cors_layer;
pub use limits::{
    body_limit_layer, header_limits_middleware, timeout_layer, write_timeout_middleware,
};
pub use logging::{log_trace_completion, log_trace_prompt};
pub use ratelimit::{RateLimiter, ratelimit_and_admission_middleware};
pub use request_id::{propagate_request_id_layer, set_request_id_layer, trace_layer};
pub use tls::{extract_host_from_url, validate_transport_url};
