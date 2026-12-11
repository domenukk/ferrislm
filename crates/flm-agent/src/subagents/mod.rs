//! Subagent lifecycle, supervision, context fork, and terminal delivery guards (`L113.B.1`).

/// Activity snapshot and telemetry summaries.
pub mod activity_snapshot;
pub mod async_lifecycle_fuzzer;
pub mod delivery_guard;
pub mod execution_control;
/// OS process group management and group termination.
pub mod process_group;
pub mod subagent;
pub mod subagent_fork;
pub mod supervision;
#[cfg(windows)]
pub(crate) mod win32_process;

pub use delivery_guard::*;
pub use subagent::*;
pub use subagent_fork::*;
pub use supervision::*;
