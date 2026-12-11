#![forbid(unsafe_code)]
//! Durable task execution records, write-ahead checkpoints, and crash recovery.
//!
//! Provides atomic filesystem-backed checkpoint persistence (`tasks/<task_id>.json`),
//! typed task states and checkpoints, and a resume-on-start mechanism that recovers
//! in-flight tasks without duplicating non-idempotent side effects.

pub mod error;
pub mod recovery;
/// Store module
pub mod store;
pub mod types;

pub use error::TaskError;
pub use recovery::TaskRecovery;
#[cfg(not(target_arch = "wasm32"))]
pub use store::FileTaskStore;
pub use store::{MemTaskStore, TaskStore, TaskStoreFuture};
pub use types::{
    ModelId, TaskCheckpoint, TaskId, TaskKind, TaskRecord, TaskStatus, current_timestamp_secs,
};

pub use crate::ownership::{AsyncTaskKind, OwnedTask, TaskOwnershipTree, spawn_background_owned};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::ownership::{spawn_detached, spawn_managed};
