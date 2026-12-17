//! Core chat application orchestrator, state management, and lifecycle façade.

#[cfg(not(target_arch = "wasm32"))]
pub mod activity_controls;
#[cfg(not(target_arch = "wasm32"))]
pub mod agent_subsystems;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_device;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_mount;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_overview;
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub mod app_quantize;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_queue;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_recovery;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_run;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_snapshot;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_supervise;
#[cfg(not(target_arch = "wasm32"))]
pub mod app_vcs;
pub mod attention;
#[cfg(not(target_arch = "wasm32"))]
pub mod background_service_budget;
#[cfg(not(target_arch = "wasm32"))]
mod chat_app;
#[cfg(not(target_arch = "wasm32"))]
pub mod cold_start;
pub mod config_service;
#[cfg(not(target_arch = "wasm32"))]
pub mod ephemeral;
pub use flm_common::deeplink;
#[cfg(not(target_arch = "wasm32"))]
pub mod live_visibility;
#[cfg(not(target_arch = "wasm32"))]
pub mod mcp_http_transport;
pub mod model_card;
/// Model management, downloading, and lifecycle operations.
#[cfg(not(target_arch = "wasm32"))]
pub mod models;
pub mod notifications;
pub mod overview;
pub mod overview_details;
pub mod ownership;
pub mod presets;
pub mod project;
pub mod studio_features;
#[cfg(not(target_arch = "wasm32"))]
pub mod terminal;
pub mod vfs;
#[cfg(not(target_arch = "wasm32"))]
pub mod workspace;

#[cfg(not(target_arch = "wasm32"))]
pub use chat_app::*;
