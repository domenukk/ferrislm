//! Composer `@mcp:<server>:<uri>` resource attachment and active IDE selection injection (`L131.C.1`).
//!
//! Re-exports [`flm_agent::mcp::composer`] as the single source of truth across [`flm_agent`],
//! [`flm_chat`], and `flm-cli`.

pub use flm_agent::mcp::composer::*;
