#![forbid(unsafe_code)]
//! High-level Flutter Rust Bridge API surface.
//!
//! Provides boundary entrypoints without business logic, mapping types and delegating
//! directly to [`flm_chat::ChatApp`].

pub mod activity_controls;
pub mod app;
pub mod benchmark;
pub mod caps;
pub mod catalogue;
pub mod chat;
pub mod chat_stream;
pub mod chat_turn_control;
pub mod config;
pub mod conversation;
pub mod deeplink;
pub mod device_bridge;
pub mod dto;
pub mod embedded_server;
pub mod export;
pub mod hardware_probe;
pub mod keybindings;
pub mod log;
pub mod markdown;
pub mod mirror;
pub mod model;
pub mod personal_assistant;
pub mod scripts;
pub mod scripts_wakeups;
pub mod session;
pub mod state_bundle;
pub mod stats;
pub mod storage;
pub mod terminal;
pub mod training;
pub mod vault;
pub mod workspace;
pub mod workspace_inspect;

pub use activity_controls::*;
pub use app::*;
pub use benchmark::{
    ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkPhaseProgress, ModelBenchmarkPreset,
    ModelBenchmarkReport, PhaseBreakdownEntry, ResidencyAndMemoryReceipt, cancel_model_benchmark,
    handle_benchmark_cancel_rpc_json, handle_benchmark_run_rpc_json, run_model_benchmark_stream,
};
pub use caps::*;
pub use catalogue::{
    HubSearchQueryDto, RemoteModelRegistrationDto, add_remote_catalogue_model,
    parse_turn_routing_directive, probe_remote_model_endpoint, remove_remote_catalogue_model,
    schedule_turn_with_pre_agent, search_huggingface_hub, set_active_tier_model,
    set_os_system_model_enabled,
};
pub use chat::*;
pub use chat_turn_control::{
    ResumedTurnSnapshotDto, get_resumed_turn_snapshot, handle_turn_control_rpc_json,
    is_turn_or_conv_paused, resume_turn_execution,
};
pub use config::*;
pub use conversation::*;
pub use deeplink::*;
pub use device_bridge::*;
pub use dto::*;
pub use embedded_server::*;
pub use export::*;
pub use hardware_probe::*;
pub use keybindings::*;
pub use log::*;
pub use markdown::*;
pub use mirror::*;
pub use model::*;
pub use personal_assistant::*;
pub use scripts::*;
pub use scripts_wakeups::*;
pub use session::*;
pub use state_bundle::*;
pub use stats::*;
pub use storage::*;
pub use terminal::*;
pub use training::*;
pub use vault::*;
pub use workspace::*;
pub use workspace_inspect::*;
