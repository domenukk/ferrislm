//! Client runtime and [`RemoteBackend`] implementation for Flm.
//!
//! Enforces `docs/design/application_surface.md` §15.2, `docs/design/serve.md` §16.6:
//! - Reuses the server's own DTOs for zero protocol divergence
//! - Works seamlessly across desktop and `wasm32-unknown-unknown` web targets
//! - Implements [`crate::InferenceBackend`]

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
mod agent;
pub mod backend;
pub mod config;
pub mod error;
mod gzip_stream;
mod inference;
#[cfg(not(target_arch = "wasm32"))]
mod resilient_sse;
pub mod stream;
#[cfg(not(target_arch = "wasm32"))]
mod sync_bridge;

#[cfg(not(target_arch = "wasm32"))]
pub use agent::{RemoteAgentHandle, parse_remote_tool_calls};
pub use backend::RemoteBackend;
pub use config::{RemoteConfig, RemoteConfigBuilder, RemoteQuotaSnapshot, RetryPolicy};
pub use error::RemoteClientError;
pub use stream::{RemoteStream, RemoteTokenEvent, TokenEvent, parse_sse_line};
