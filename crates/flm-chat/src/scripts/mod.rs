//! Workspace script execution and durable script scheduling.
//!
//! Runs a workspace file through one of three typed runners and streams typed
//! [`crate::scripts::ScriptRunEvent`]s to the caller:
//!
//! - [`crate::scripts::ScriptRunner::EmbeddedPython`] executes through the sandboxed `monty` interpreter
//!   registered as the `python` agent tool (available on every platform).
//! - [`crate::scripts::ScriptRunner::SystemPython`] spawns the `python3` binary found on `PATH` (desktop only).
//! - [`crate::scripts::ScriptRunner::SystemShell`] spawns `sh` (desktop only, subject to the shell policy).
//!
//! Scheduling persists [`crate::scripts::ScheduledScriptRecord`]s in a JSON ledger next to the conversation
//! store and mirrors every armed timer into [`flm_agent::durable::DurableOrchestrator`], so a
//! restart re-arms the same timer identifiers and completed runs land in [`flm_agent::AgentInbox`].

mod runner;
mod scheduler;

use std::time::Duration;

pub use runner::{
    ActiveScriptRunGuard, DEFAULT_DAEMON_SOCKET_FILENAME, LOOPBACK_IPV4_HOST,
    SCRIPT_API_KEY_PREFIX, SCRIPT_CANCELLED_OUTCOME_REASON, SCRIPT_CANCELLED_STDERR_LINE,
    ScriptRunnerCaps, build_script_host_environment, cancel_active_script_runs,
    collect_run_summary, is_active_script_api_key, resolve_workspace_root, run_script_into,
    script_runner_capabilities, spawn_script_run,
};
pub use scheduler::{ScriptScheduler, parse_stage0_wakeup_output};
use serde::{Deserialize, Serialize};

/// Legacy file name of the pre-L73.C.1 scheduled-script JSON ledger imported once into `TABLE_SCHEDULED_TIMERS`.
pub const LEGACY_SCHEDULED_SCRIPTS_FILENAME: &str = concat!("scheduled_scripts", ".json");

/// Primary file name of the durable `redb` ledger (`trajectories.redb`) backing `TABLE_SCHEDULED_TIMERS` (`L73.C.1`).
pub const SCHEDULED_SCRIPTS_LEDGER_FILE: &str = flm_agent::DEFAULT_TRAJECTORY_DB_FILENAME;

/// Owner run identifier that receives inbox messages for scheduled script runs.
pub const SCHEDULED_SCRIPTS_OWNER_RUN_ID: &str = "scheduled_scripts";

/// Tool name reported in inbox messages and sandbox errors for script runs.
pub const TOOL_NAME_RUN_SCRIPT: &str = "run_script";

/// Exit code reported when a script completes without an uncaught exception.
pub const EXIT_CODE_SUCCESS: i32 = 0;

/// Exit code reported when the embedded interpreter aborts on an uncaught exception.
///
/// Mirrors `CPython`, which terminates with status `1` on an unhandled exception.
pub const EXIT_CODE_UNCAUGHT_EXCEPTION: i32 = 1;

/// Exit code reported when a spawned process is terminated by a signal and has no status code.
pub const EXIT_CODE_TERMINATED_BY_SIGNAL: i32 = -1;

/// Bounded channel capacity for streamed [`ScriptRunEvent`]s.
pub const SCRIPT_EVENT_CHANNEL_CAPACITY: usize = 256;

/// Key under which script arguments are exposed as `inputs["argv"]` to embedded Python.
pub const PYTHON_ARGV_INPUT_KEY: &str = "argv";

/// Interpreter binary looked up on `PATH` for [`ScriptRunner::SystemPython`].
pub const SYSTEM_PYTHON_BINARY: &str = "python3";

/// Shell binary used for [`ScriptRunner::SystemShell`] on POSIX hosts.
pub const SYSTEM_SHELL_BINARY: &str = "sh";

/// Maximum bytes kept for each of the `stdout`/`stderr` tails in [`ScriptRunSummary`].
pub const RUN_SUMMARY_TAIL_MAX_BYTES: usize = 4096;

/// Polling interval of the background scheduler ticker.
pub const SCHEDULER_TICK_INTERVAL: Duration = Duration::from_secs(1);

/// Prefix of generated scheduled-script task identifiers.
pub const SCHEDULED_TASK_ID_PREFIX: &str = "sst_";

/// Runner used to execute a workspace script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptRunner {
    /// Sandboxed `monty` interpreter exposed as the `python` agent tool.
    EmbeddedPython,
    /// `python3` binary discovered on `PATH` (desktop only).
    SystemPython,
    /// POSIX `sh` (desktop only, governed by the shell policy).
    SystemShell,
}

impl ScriptRunner {
    /// Returns the stable wire name of this runner.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmbeddedPython => "embedded_python",
            Self::SystemPython => "system_python",
            Self::SystemShell => "system_shell",
        }
    }
}

/// Request to execute a workspace script.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunScriptRequest {
    /// Workspace root identifier as listed by [`crate::workspace::WorkspaceService::roots`].
    pub root_id: String,
    /// Script path relative to the workspace root.
    pub rel_path: String,
    /// Runner to execute the script with.
    pub runner: ScriptRunner,
    /// Positional arguments passed to the script.
    pub args: Vec<String>,
}

/// Typed streaming event emitted while a script runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScriptRunEvent {
    /// The runner accepted the request and started execution.
    Started {
        /// Human-readable command line that was executed.
        command_line: String,
        /// Runner that executes the script.
        runner: ScriptRunner,
        /// Wall-clock start timestamp in milliseconds since the Unix epoch.
        started_at_ms: u64,
    },
    /// One line of standard output.
    Stdout {
        /// Line content without the trailing newline.
        line: String,
    },
    /// One line of standard error.
    Stderr {
        /// Line content without the trailing newline.
        line: String,
    },
    /// Final return value of an embedded Python script (only when not `None`).
    ReturnValue {
        /// JSON serialization of the return value.
        value_json: String,
    },
    /// Execution finished.
    Exited {
        /// Process exit code or interpreter status ([`EXIT_CODE_SUCCESS`] / [`EXIT_CODE_UNCAUGHT_EXCEPTION`]).
        code: i32,
        /// Wall-clock duration in milliseconds.
        duration_ms: u64,
    },
    /// The security policy or sandbox refused the run.
    Denied {
        /// Reason reported by the policy or sandbox.
        reason: String,
    },
    /// The requested runner is not available on this host.
    Unavailable {
        /// Runner that was requested.
        runner: ScriptRunner,
        /// Why the runner is unavailable.
        reason: String,
    },
}

/// When a scheduled script fires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduleSpec {
    /// One-shot run after a fixed delay.
    DelaySeconds {
        /// Delay in seconds from scheduling time.
        seconds: u64,
    },
    /// Recurring run driven by a 5-field POSIX cron expression.
    Cron {
        /// Cron expression (`minute hour day-of-month month day-of-week`).
        expr: String,
    },
}

/// Request to persistently schedule a workspace script.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleScriptRequest {
    /// Script to run when the timer fires.
    pub script: RunScriptRequest,
    /// Firing specification.
    pub spec: ScheduleSpec,
    /// Human-readable label shown in the task list.
    pub label: String,
}

/// Lifecycle state of a scheduled script task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduledTaskState {
    /// Waiting for `fire_at_unix_ms`.
    Armed,
    /// One-shot timer fired and will not fire again.
    Fired {
        /// Timestamp of the firing in milliseconds since the Unix epoch.
        fired_at_ms: u64,
    },
    /// Timer was cancelled before firing.
    Disarmed {
        /// Reason recorded at cancellation time.
        reason: String,
    },
}

/// Terminal outcome of one script run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScriptRunOutcome {
    /// The script ran to completion.
    Exited {
        /// Exit code.
        code: i32,
    },
    /// The policy or sandbox refused the run.
    Denied {
        /// Reason.
        reason: String,
    },
    /// The runner is unavailable on this host.
    Unavailable {
        /// Reason.
        reason: String,
    },
    /// The run could not be started or ended without an exit status.
    Failed {
        /// Reason.
        reason: String,
    },
}

/// Compact record of a finished script run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRunSummary {
    /// Start timestamp in milliseconds since the Unix epoch.
    pub started_at_ms: u64,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Terminal outcome.
    pub outcome: ScriptRunOutcome,
    /// Last [`RUN_SUMMARY_TAIL_MAX_BYTES`] bytes of standard output.
    pub stdout_tail: String,
    /// Last [`RUN_SUMMARY_TAIL_MAX_BYTES`] bytes of standard error.
    pub stderr_tail: String,
}

/// Snapshot of one scheduled script task as shown in the task list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledScriptTask {
    /// Stable task identifier (also the durable timer identifier).
    pub task_id: String,
    /// Human-readable label.
    pub label: String,
    /// Script executed when the task fires.
    pub script: RunScriptRequest,
    /// Firing specification.
    pub spec: ScheduleSpec,
    /// Next (or last) scheduled firing timestamp in milliseconds since the Unix epoch.
    pub fire_at_unix_ms: u64,
    /// Current lifecycle state.
    pub state: ScheduledTaskState,
    /// Creation timestamp in milliseconds since the Unix epoch.
    pub created_at_ms: u64,
    /// Number of times the task has fired.
    pub fired_count: u32,
    /// Summary of the most recent run, if any.
    pub last_run: Option<ScriptRunSummary>,
}

/// Persisted ledger entry backing a [`ScheduledScriptTask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledScriptRecord {
    /// Task metadata and script target.
    pub task: ScheduledScriptTask,
    /// Durable timer mirrored into [`flm_agent::durable::DurableOrchestrator`].
    pub timer: flm_agent::durable::DurableTimerRecord,
}

/// Returns the current wall-clock time in milliseconds since the Unix epoch as `u64`.
#[must_use]
pub fn now_unix_ms() -> u64 {
    match u64::try_from(crate::types::current_timestamp_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::error!(error = %err, "system clock exceeds u64 milliseconds; clamping");
            u64::MAX
        }
    }
}
