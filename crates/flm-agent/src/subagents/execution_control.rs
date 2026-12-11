#![forbid(unsafe_code)]
//! Universal execution control handle (`pause`, `resume`, `stop`, `abort_script`).
//!
//! Enforces hard RAM ceiling watchdog (`max_tool_memory_bytes`) across `monty` Python scripts,
//! `ShellTool` subprocesses, and sandboxed filesystem / search / find tools.

use std::sync::{
    Arc,
    atomic::{AtomicI32, AtomicU8, AtomicU64, AtomicUsize, Ordering},
};

pub use flm_common::{
    DEFAULT_RESOURCE_SLACK_BYTES, DEFAULT_RESOURCE_SLACK_FRACTION, JobResourceLimits, ResourcePlan,
};
use tokio::sync::{Notify, futures::Notified};

use crate::{tool::ToolError, types::ToolName};

/// Resource dimension whose cap was exceeded during a training or quantization job (`L74.0.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum JobResourceKind {
    /// Host RAM working set / process RSS delta.
    Host,
    /// Device VRAM / unified buffer working set.
    Device,
    /// Scratch disk / output staging footprint.
    ScratchDisk,
}

/// Cap violation detected by [`ExecutionControlHandle::watchdog_check_job_resources`] (`L74.0.2`, `docs/design/training_and_quant.md` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct JobResourceCapViolation {
    /// Which resource cap was crossed.
    pub kind: JobResourceKind,
    /// Observed byte footprint that triggered the watchdog.
    pub observed: u64,
    /// Configured hard cap in bytes from [`JobResourceLimits`].
    pub cap: u64,
}

const STATE_RUNNING: u8 = 0;
const STATE_PAUSED: u8 = 1;
const STATE_STOPPED: u8 = 2;
const STATE_KILLED_OOM: u8 = 3;

/// Poll interval for the *synchronous* pause loops.
///
/// Used by [`ExecutionControlHandle::wait_while_paused_blocking`] and
/// [`ExecutionControlHandle::check_interrupt_and_memory`], which run on plain OS threads
/// (`monty` scripts, sandboxed `fs`/`find` tools) and therefore cannot await the [`Notify`].
pub const SYNC_PAUSE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

/// Addressable memory ceiling of this platform, i.e. the largest `usize` byte counter.
///
/// [`JobResourceLimits`] use `u64::MAX` as the "unlimited" sentinel; on 32-bit targets that
/// sentinel (and any cap above the address space) cannot be exceeded by a single process, so
/// narrowing it to this ceiling preserves the "no effective limit" semantics.
const PLATFORM_ADDRESSABLE_BYTES: usize = usize::MAX;

/// Narrows a `u64` byte count into this platform's `usize`.
///
/// Values beyond the address space are clamped to [`PLATFORM_ADDRESSABLE_BYTES`]; this is only
/// reachable on 32-bit targets. The `u64::MAX` "unlimited" sentinel maps silently by design,
/// every other clamp is logged because it means a real byte count was narrowed.
fn narrow_bytes_to_platform(bytes: u64, what: &'static str) -> usize {
    match usize::try_from(bytes) {
        Ok(v) => v,
        Err(err) => {
            if bytes != u64::MAX {
                tracing::warn!(
                    error = %err,
                    bytes,
                    what,
                    "byte count exceeds this platform's address space; clamping to the platform ceiling"
                );
            }
            PLATFORM_ADDRESSABLE_BYTES
        }
    }
}

/// Live lifecycle state of an executing tool or `monty` Python script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    /// Actively executing.
    Running,
    /// Paused by user request (`SIGSTOP` for subprocesses, cooperative park for scripts/find).
    Paused,
    /// Explicitly cancelled/stopped by user (`Stop` button or `AbortScript` popup choice).
    Stopped,
    /// Terminated because memory consumption exceeded `max_tool_memory_bytes`.
    KilledOom,
}

impl ExecutionState {
    const fn from_u8(val: u8) -> Self {
        match val {
            STATE_PAUSED => Self::Paused,
            STATE_STOPPED => Self::Stopped,
            STATE_KILLED_OOM => Self::KilledOom,
            _ => Self::Running,
        }
    }
}

#[derive(Debug)]
struct ExecutionControlInner {
    state: AtomicU8,
    max_memory_bytes: AtomicUsize,
    max_device_bytes: AtomicU64,
    max_scratch_bytes: AtomicU64,
    baseline_rss_bytes: AtomicUsize,
    peak_used_bytes: AtomicUsize,
    active_child_pid: AtomicI32,
    paused_since: std::sync::Mutex<Option<flm_common::Instant>>,
    paused_accumulated: std::sync::Mutex<std::time::Duration>,
    pause_gate: std::sync::Mutex<()>,
    pause_cvar: std::sync::Condvar,
    notify: Notify,
}

/// Thread-safe handle allowing the UI, CLI, or `PermissionBroker` popup to pause, resume, or stop execution.
///
/// Enforces hard RAM caps on running scripts (`monty`), shell commands (`sh -c`),
/// long directory/file searches (`list_dir` / `search_files` on Android, iOS, WASM, Desktop),
/// and Track L74 training / quantization jobs (`JobResourceLimits` watchdog, `docs/design/training_and_quant.md` §2.2).
#[derive(Debug, Clone)]
pub struct ExecutionControlHandle {
    inner: Arc<ExecutionControlInner>,
}

impl Default for ExecutionControlHandle {
    fn default() -> Self {
        let default_mb =
            usize::try_from(flm_config::DEFAULT_MAX_TOOL_MEMORY_MB).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "DEFAULT_MAX_TOOL_MEMORY_MB usize conversion failed");
                512
            });
        Self::new(default_mb.saturating_mul(1024 * 1024))
    }
}

impl ExecutionControlHandle {
    /// Creates a new [`ExecutionControlHandle`] armed with `max_memory_bytes` and current process RSS baseline.
    #[must_use]
    pub fn new(max_memory_bytes: usize) -> Self {
        let baseline = probe_process_rss_bytes();
        Self {
            inner: Arc::new(ExecutionControlInner {
                state: AtomicU8::new(STATE_RUNNING),
                max_memory_bytes: AtomicUsize::new(max_memory_bytes),
                max_device_bytes: AtomicU64::new(u64::MAX),
                max_scratch_bytes: AtomicU64::new(u64::MAX),
                baseline_rss_bytes: AtomicUsize::new(baseline),
                peak_used_bytes: AtomicUsize::new(0),
                active_child_pid: AtomicI32::new(0),
                paused_since: std::sync::Mutex::new(None),
                paused_accumulated: std::sync::Mutex::new(std::time::Duration::ZERO),
                pause_gate: std::sync::Mutex::new(()),
                pause_cvar: std::sync::Condvar::new(),
                notify: Notify::new(),
            }),
        }
    }

    /// Creates an [`ExecutionControlHandle`] armed with explicit [`JobResourceLimits`] (`L74.0.2`).
    #[must_use]
    pub fn from_job_limits(limits: JobResourceLimits) -> Self {
        let handle = Self::new(narrow_bytes_to_platform(
            limits.max_host_bytes,
            "JobResourceLimits.max_host_bytes",
        ));
        handle.set_job_limits(limits);
        handle
    }

    /// Creates an [`ExecutionControlHandle`] whose [`JobResourceLimits`] are derived from `plan` plus [`DEFAULT_RESOURCE_SLACK_FRACTION`] / [`DEFAULT_RESOURCE_SLACK_BYTES`] (`L74.0.2`).
    #[must_use]
    pub fn from_resource_plan(plan: &ResourcePlan) -> Self {
        Self::from_job_limits(JobResourceLimits::from_plan(plan))
    }

    /// Returns the currently configured [`JobResourceLimits`] (`L74.0.2`).
    #[must_use]
    pub fn job_limits(&self) -> JobResourceLimits {
        JobResourceLimits {
            max_host_bytes: self.inner.max_memory_bytes.load(Ordering::SeqCst) as u64,
            max_device_bytes: self.inner.max_device_bytes.load(Ordering::SeqCst),
            max_scratch_bytes: self.inner.max_scratch_bytes.load(Ordering::SeqCst),
        }
    }

    /// Updates the [`JobResourceLimits`] enforced by this handle (`L74.0.2`).
    pub fn set_job_limits(&self, limits: JobResourceLimits) {
        self.inner.max_memory_bytes.store(
            narrow_bytes_to_platform(limits.max_host_bytes, "JobResourceLimits.max_host_bytes"),
            Ordering::SeqCst,
        );
        self.inner
            .max_device_bytes
            .store(limits.max_device_bytes, Ordering::SeqCst);
        self.inner
            .max_scratch_bytes
            .store(limits.max_scratch_bytes, Ordering::SeqCst);
    }

    /// Evaluates observed host, device, and scratch disk usage against [`Self::job_limits`] (`L74.0.2`, `docs/design/training_and_quant.md` §2.2).
    ///
    /// If any cap is crossed, the watchdog strictly orders:
    /// 1. `self.pause` (`ExecutionState::Paused`),
    /// 2. `on_pause_write_checkpoint(violation)` (persisting the step checkpoint to disk while headroom below `lmkd` / `jetsam` / the tab limit remains),
    /// 3. `self.kill_oom(...)` (`ExecutionState::KilledOom`),
    /// 4. Returns `Err(E)` (`JobError::ResourceCapExceeded { observed, cap }`).
    ///
    /// # Errors
    /// Returns the error produced by `on_pause_write_checkpoint` when a cap is exceeded or if writing the checkpoint fails.
    pub fn watchdog_check_job_resources<F, E>(
        &self,
        observed_host_bytes: u64,
        observed_device_bytes: u64,
        observed_scratch_bytes: u64,
        on_pause_write_checkpoint: F,
    ) -> Result<(), E>
    where
        F: FnOnce(JobResourceCapViolation) -> Result<E, E>,
    {
        let current_rss = probe_process_rss_bytes();
        let baseline = self.inner.baseline_rss_bytes.load(Ordering::Relaxed);
        let rss_delta = current_rss.saturating_sub(baseline) as u64;
        let effective_host = observed_host_bytes.max(rss_delta);

        self.inner.peak_used_bytes.fetch_max(
            narrow_bytes_to_platform(effective_host, "observed host bytes"),
            Ordering::Relaxed,
        );

        let limits = self.job_limits();
        let violation = if effective_host > limits.max_host_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::Host,
                observed: effective_host,
                cap: limits.max_host_bytes,
            })
        } else if observed_device_bytes > limits.max_device_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::Device,
                observed: observed_device_bytes,
                cap: limits.max_device_bytes,
            })
        } else if observed_scratch_bytes > limits.max_scratch_bytes {
            Some(JobResourceCapViolation {
                kind: JobResourceKind::ScratchDisk,
                observed: observed_scratch_bytes,
                cap: limits.max_scratch_bytes,
            })
        } else {
            None
        };

        if let Some(v) = violation {
            self.pause();
            let terminal_err = match on_pause_write_checkpoint(v) {
                Ok(err) => err,
                Err(err) => {
                    tracing::warn!(
                        "on_pause_write_checkpoint failed during resource cap violation"
                    );
                    err
                }
            };
            self.kill_oom(narrow_bytes_to_platform(
                v.observed,
                "resource cap violation observed bytes",
            ));
            return Err(terminal_err);
        }

        Ok(())
    }

    /// Creates a new [`ExecutionControlHandle`] with explicit memory limit in bytes.
    #[must_use]
    pub fn with_memory_limit(max_memory_bytes: usize) -> Self {
        Self::new(max_memory_bytes)
    }

    /// Resets the handle to `Running` and re-baselines RSS before starting a new tool or script.
    pub fn reset_for_new_execution(&self, max_memory_bytes: usize) {
        let baseline = probe_process_rss_bytes();
        self.inner
            .baseline_rss_bytes
            .store(baseline, Ordering::SeqCst);
        self.inner
            .max_memory_bytes
            .store(max_memory_bytes, Ordering::SeqCst);
        self.inner.peak_used_bytes.store(0, Ordering::SeqCst);
        self.inner.active_child_pid.store(0, Ordering::SeqCst);
        {
            let mut since = match self.inner.paused_since.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *since = None;
        }
        {
            let mut acc = match self.inner.paused_accumulated.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *acc = std::time::Duration::ZERO;
        }
        self.inner.state.store(STATE_RUNNING, Ordering::SeqCst);
        monty_types::BASELINE_MEMORY.store(0, Ordering::Relaxed);
        monty_types::LIVE_MEMORY.store(0, Ordering::Relaxed);
        self.inner.notify.notify_waiters();
    }

    /// Returns the current [`ExecutionState`].
    #[must_use]
    pub fn state(&self) -> ExecutionState {
        ExecutionState::from_u8(self.inner.state.load(Ordering::SeqCst))
    }

    /// Returns the configured hard RAM ceiling in bytes.
    #[must_use]
    pub fn max_memory_bytes(&self) -> usize {
        self.inner.max_memory_bytes.load(Ordering::SeqCst)
    }

    /// Updates the configured hard RAM ceiling in bytes.
    pub fn set_max_memory_bytes(&self, max_memory_bytes: usize) {
        self.inner
            .max_memory_bytes
            .store(max_memory_bytes, Ordering::SeqCst);
    }

    /// Returns peak observed tool memory delta in bytes.
    #[must_use]
    pub fn peak_used_bytes(&self) -> usize {
        self.inner.peak_used_bytes.load(Ordering::SeqCst)
    }

    /// Registers an active child PID (`ShellTool`) so `pause`/`resume`/`stop` can signal it.
    pub fn set_active_child_pid(&self, pid: i32) {
        self.inner.active_child_pid.store(pid, Ordering::SeqCst);
        if pid > 0
            && self.state() == ExecutionState::Paused
            && !crate::process_group::signal_process_group_stop(pid)
        {
            tracing::trace!(pid, "active child process group stop skipped");
        }
    }

    /// Returns the currently registered active child PID (`0` if none).
    #[must_use]
    pub fn active_child_pid(&self) -> i32 {
        self.inner.active_child_pid.load(Ordering::SeqCst)
    }

    /// Returns the total duration this handle has spent in [`ExecutionState::Paused`].
    #[must_use]
    pub fn paused_duration(&self) -> std::time::Duration {
        let base = match self.inner.paused_accumulated.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        };
        let current = match self.inner.paused_since.lock() {
            Ok(g) => g.map_or(std::time::Duration::ZERO, |t| t.elapsed()),
            Err(p) => p
                .into_inner()
                .map_or(std::time::Duration::ZERO, |t| t.elapsed()),
        };
        base.saturating_add(current)
    }

    /// Pauses execution (`ExecutionState::Paused`).
    ///
    /// For `monty` Python scripts and sandboxed `fs`/`find` tools, execution parks at the next
    /// checkpoint. For `ShellTool`, the child process receives `SIGSTOP` on Unix.
    pub fn pause(&self) {
        let prev = self.inner.state.compare_exchange(
            STATE_RUNNING,
            STATE_PAUSED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        if prev.is_ok() {
            {
                let mut since = match self.inner.paused_since.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                *since = Some(flm_common::Instant::now());
            }
            let pid = self.inner.active_child_pid.load(Ordering::SeqCst);
            if pid > 0 && !crate::process_group::signal_process_group_stop(pid) {
                tracing::trace!(pid, "pause process group stop skipped");
            }
            let _gate = self
                .inner
                .pause_gate
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.pause_cvar.notify_all();
            self.inner.notify.notify_waiters();
        }
    }

    /// Resumes a paused execution (`ExecutionState::Running`).
    pub fn resume(&self) {
        let prev = self.inner.state.compare_exchange(
            STATE_PAUSED,
            STATE_RUNNING,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        if prev.is_ok() {
            let elapsed_pause = {
                let mut since = match self.inner.paused_since.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                since
                    .take()
                    .map_or(std::time::Duration::ZERO, |t| t.elapsed())
            };
            {
                let mut acc = match self.inner.paused_accumulated.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                *acc = acc.saturating_add(elapsed_pause);
            }
            let pid = self.inner.active_child_pid.load(Ordering::SeqCst);
            if pid > 0 && !crate::process_group::signal_process_group_cont(pid) {
                tracing::trace!(pid, "resume process group cont skipped");
            }
            let _gate = self
                .inner
                .pause_gate
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.pause_cvar.notify_all();
            self.inner.notify.notify_waiters();
        }
    }

    /// Immediately stops/cancels execution (`ExecutionState::Stopped`).
    pub fn stop(&self) {
        self.inner.state.store(STATE_STOPPED, Ordering::SeqCst);
        let pid = self.inner.active_child_pid.load(Ordering::SeqCst);
        if pid > 0 && !crate::process_group::signal_process_group_cont(pid) {
            tracing::trace!(pid, "stop process group cont skipped");
        }
        let _gate = self
            .inner
            .pause_gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.inner.pause_cvar.notify_all();
        self.inner.notify.notify_waiters();
    }

    /// Alias for [`Self::stop`] requesting cooperative cancellation (`ExecutionState::Stopped`).
    pub fn request_stop(&self) {
        self.stop();
    }

    /// Synchronously parks the calling thread on an OS condition variable while paused until resumed or stopped.
    /// Returns `true` if running (resumed), or `false` if stopped/aborted/killed.
    #[must_use]
    pub fn wait_while_paused_blocking(&self) -> bool {
        match self.state() {
            ExecutionState::Running => return true,
            ExecutionState::Stopped | ExecutionState::KilledOom => return false,
            ExecutionState::Paused => {}
        }
        let mut guard = self
            .inner
            .pause_gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match self.state() {
                ExecutionState::Running => return true,
                ExecutionState::Paused => {
                    let (next_guard, _timeout) = self
                        .inner
                        .pause_cvar
                        .wait_timeout(guard, SYNC_PAUSE_POLL_INTERVAL)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = next_guard;
                }
                ExecutionState::Stopped | ExecutionState::KilledOom => return false,
            }
        }
    }

    /// Asynchronously yields while paused until resumed or stopped.
    /// Returns `true` if running (resumed), or `false` if stopped/aborted/killed.
    ///
    /// Event-driven: the waiter is registered on the internal [`Notify`] *before* the state is
    /// read, so a `resume`/`stop` racing with the check wakes the task instead of being lost.
    pub async fn wait_while_paused(&self) -> bool {
        loop {
            let notified = self.notified();
            tokio::pin!(notified);
            if notified.as_mut().enable() {
                // A stored permit was consumed: a transition already happened, re-read the state.
                continue;
            }
            let state = self.state();
            match state {
                ExecutionState::Running => return true,
                ExecutionState::Paused => {
                    notified.await;
                }
                ExecutionState::Stopped | ExecutionState::KilledOom => return false,
            }
        }
    }

    /// Returns `true` if the execution was cancelled, stopped, or killed by OOM.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        matches!(
            self.state(),
            ExecutionState::Stopped | ExecutionState::KilledOom
        )
    }

    /// Alias for [`Self::stop`] used when the user selects `AbortScript` ("Stop Python Script")
    /// inside a `PermissionBroker` popup.
    pub fn abort_script(&self) {
        self.stop();
    }

    /// Marks the execution as terminated due to exceeding `max_memory_bytes`.
    pub fn kill_oom(&self, used_bytes: usize) {
        self.inner
            .peak_used_bytes
            .fetch_max(used_bytes, Ordering::SeqCst);
        self.inner.state.store(STATE_KILLED_OOM, Ordering::SeqCst);
        let _gate = self
            .inner
            .pause_gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.inner.pause_cvar.notify_all();
        self.inner.notify.notify_waiters();
    }

    /// Samples current memory consumption (`max(local_allocated_bytes, process_rss_delta)`),
    /// and returns `Err(ToolError::TooLarge)` or `Err(ToolError::ExecutionFailed)` if limits were
    /// breached or execution was stopped.
    ///
    /// If `ExecutionState::Paused`, blocks cooperatively until resumed or stopped.
    ///
    /// # Errors
    /// Returns [`ToolError::TooLarge`] on RAM cap violation or [`ToolError::ExecutionFailed`] on stop.
    pub fn check_interrupt_and_memory(
        &self,
        tool_name: &ToolName,
        local_allocated_bytes: usize,
    ) -> Result<(), ToolError> {
        loop {
            let state = self.state();
            let limit = self.max_memory_bytes();
            let monty_live = monty_types::LIVE_MEMORY.load(Ordering::Relaxed);
            let used = local_allocated_bytes.saturating_add(monty_live);

            self.inner
                .peak_used_bytes
                .fetch_max(used, Ordering::Relaxed);

            if state == ExecutionState::KilledOom || (limit > 0 && used > limit) {
                self.kill_oom(used);
                return Err(Self::build_oom_error(tool_name, used, limit));
            }

            if state == ExecutionState::Stopped {
                return Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: "execution cancelled by user".to_owned(),
                });
            }

            if state == ExecutionState::Paused {
                std::thread::sleep(SYNC_PAUSE_POLL_INTERVAL);
                continue;
            }

            return Ok(());
        }
    }

    /// Asynchronous counterpart to [`Self::check_interrupt_and_memory`] for async tools,
    /// `monty` suspension boundaries, and `ShellTool` process monitoring.
    ///
    /// # Errors
    /// Returns [`ToolError::TooLarge`] on RAM cap violation or [`ToolError::ExecutionFailed`] on stop.
    pub async fn wait_if_paused_or_stopped(
        &self,
        tool_name: &ToolName,
        local_allocated_bytes: usize,
    ) -> Result<(), ToolError> {
        loop {
            let notified = self.notified();
            tokio::pin!(notified);
            if notified.as_mut().enable() {
                // A stored permit was consumed: a transition already happened, re-read the state.
                continue;
            }
            let state = self.state();
            let limit = self.max_memory_bytes();
            let monty_live = monty_types::LIVE_MEMORY.load(Ordering::Relaxed);
            let used = local_allocated_bytes.saturating_add(monty_live);

            self.inner
                .peak_used_bytes
                .fetch_max(used, Ordering::Relaxed);

            if state == ExecutionState::KilledOom || (limit > 0 && used > limit) {
                self.kill_oom(used);
                return Err(Self::build_oom_error(tool_name, used, limit));
            }

            if state == ExecutionState::Stopped {
                return Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: "execution cancelled by user".to_owned(),
                });
            }

            if state == ExecutionState::Paused {
                notified.await;
                continue;
            }

            return Ok(());
        }
    }

    /// Future resolving on the next state transition (`pause`, `resume`, `stop`, `kill_oom`).
    ///
    /// Returns the concrete [`Notified`] so callers can pin it and call
    /// [`Notified::enable`] *before* reading [`Self::state`], which makes the
    /// check-then-wait sequence free of lost wakeups.
    pub fn notified(&self) -> Notified<'_> {
        self.inner.notify.notified()
    }

    pub(crate) fn build_oom_error(tool_name: &ToolName, used: usize, limit: usize) -> ToolError {
        let used_mb = used.div_euclid(1024 * 1024);
        let limit_mb = limit.div_euclid(1024 * 1024);
        ToolError::TooLarge {
            name: tool_name.clone(),
            detail: format!(
                "tool execution killed: memory consumption ({used_mb} MiB / {used} bytes) exceeded hard RAM cap ({limit_mb} MiB / {limit} bytes)"
            ),
        }
    }
}

/// Reads current host process Resident Set Size (`VmRSS`) in bytes on Linux/Android,
/// or returns `0` on platforms without `/proc/self/statm`.
#[must_use]
pub fn probe_process_rss_bytes() -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        match std::fs::read_to_string("/proc/self/statm") {
            Ok(statm) => {
                if let Some(rss_pages_str) = statm.split_whitespace().nth(1) {
                    match rss_pages_str.parse::<usize>() {
                        Ok(rss_pages) => return rss_pages.saturating_mul(4096),
                        Err(e) => {
                            tracing::debug!(error = %e, "Failed to parse /proc/self/statm page count");
                        }
                    }
                }
            }
            Err(e) => {
                tracing::debug!(error = %e, "Failed to read /proc/self/statm");
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        tracing::trace!("Process RSS probing via /proc/self/statm is unsupported on this platform");
    }
    0
}

/// Samples the Resident Set Size in bytes of a specific process PID (and its children) if measurable.
#[must_use]
pub fn sample_process_rss_bytes(pid: u32) -> Option<usize> {
    let bytes = probe_pid_tree_rss_bytes(pid);
    if bytes > 0 { Some(bytes) } else { None }
}

/// Reads the Resident Set Size (`VmRSS`) in bytes of a specific process PID (and its direct children)
/// on Linux/Android so `ShellTool` can monitor and kill runaway subprocesses before they OOM the host.
#[must_use]
pub fn probe_pid_tree_rss_bytes(pid: u32) -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut total_bytes = read_single_pid_rss(pid);
        let children_path = format!("/proc/{pid}/task/{pid}/children");
        match std::fs::read_to_string(&children_path) {
            Ok(children_str) => {
                for child_tok in children_str.split_whitespace() {
                    match child_tok.parse::<u32>() {
                        Ok(child_pid) => {
                            total_bytes =
                                total_bytes.saturating_add(read_single_pid_rss(child_pid));
                        }
                        Err(e) => {
                            tracing::debug!(error = %e, child_tok, "Failed to parse child PID from /proc");
                        }
                    }
                }
            }
            Err(e) => {
                tracing::debug!(error = %e, path = %children_path, "Failed to read /proc children");
            }
        }
        total_bytes
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        tracing::debug!(
            pid,
            "Process RSS tree probing is unsupported on this platform"
        );
        0
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_single_pid_rss(pid: u32) -> usize {
    let statm_path = format!("/proc/{pid}/statm");
    match std::fs::read_to_string(&statm_path) {
        Ok(statm) => {
            if let Some(rss_pages_str) = statm.split_whitespace().nth(1) {
                match rss_pages_str.parse::<usize>() {
                    Ok(rss_pages) => return rss_pages.saturating_mul(4096),
                    Err(e) => {
                        tracing::debug!(error = %e, pid, "Failed to parse /proc/pid/statm page count");
                    }
                }
            }
        }
        Err(e) => {
            tracing::debug!(error = %e, path = %statm_path, "Failed to read /proc/pid/statm");
        }
    }
    0
}
