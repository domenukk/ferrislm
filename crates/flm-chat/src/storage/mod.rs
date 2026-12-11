//! Trajectory storage, redb tables, attachments, checkpoints, and space analyzer (`L113.B.2`).

pub mod attachments;
/// Checkpointing module.
pub mod checkpoint;
pub mod encryption;
pub mod export;
pub mod host_callback_store;
#[cfg(not(target_arch = "wasm32"))]
pub mod ledger_store;
#[cfg(not(target_arch = "wasm32"))]
pub mod permission_store;
#[cfg(not(target_arch = "wasm32"))]
pub mod redb_decisions;
#[cfg(not(target_arch = "wasm32"))]
pub mod redb_store;
pub mod search;
#[cfg(not(target_arch = "wasm32"))]
pub mod state_bundle;
#[cfg(not(target_arch = "wasm32"))]
pub mod storage_analyzer;
pub mod store;
#[cfg(not(target_arch = "wasm32"))]
pub mod store_actor;

#[cfg(not(target_arch = "wasm32"))]
pub use crate::db_recovery;
pub use crate::maintenance;
