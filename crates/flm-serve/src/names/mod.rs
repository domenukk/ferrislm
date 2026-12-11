//! String and numeric constants for Flm serving routes, headers, roles, tags, and protocols.
//!
//! Enforces AGENTS.md §4: no bare string or numeric literals in library code.

#![forbid(unsafe_code)]

mod errors;
mod headers;
mod llamacpp;
mod messages;
mod metrics;
mod model_metadata;
mod objects;
mod ollama;
mod routes;
mod sse;

pub use errors::*;
pub use headers::*;
pub use llamacpp::*;
pub use messages::*;
pub use metrics::*;
pub use model_metadata::*;
pub use objects::*;
pub use ollama::*;
pub use routes::*;
pub use sse::*;
