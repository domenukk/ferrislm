#![forbid(unsafe_code)]
//! Cross-platform background task process-group lifecycle and child-tree termination (`L72.C.4`).
//!
//! Ensures that cancelling an asynchronous shell/subprocess task or reaping an expired task lease
//! terminates the **entire process group** (`killpg(pgid, SIGKILL)` after `process_group(0)` on Unix,
//! Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` on Windows, and `AbortController` on Web)
//! so no orphaned grandchild processes (`sleep`, build workers, compilers) survive cancellation.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

/// Cross-platform process-tree termination strategy (`L72.C.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlatformProcessTerminationStrategy {
    /// Unix process group leader (`setpgid(0, 0)` / `setsid`) terminated via `killpg(-pgid, SIGKILL)`.
    UnixProcessGroup {
        /// Process group ID (`pgid == leader_pid`).
        pgid: i32,
    },
    /// Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    WindowsJobObject {
        /// Associated job object identifier.
        job_handle_id: u64,
        /// Whether `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` is active.
        kill_on_job_close: bool,
    },
    /// Web `AbortController` signal bound to an in-flight worker or fetch task.
    WebAbortController {
        /// Associated abort controller identifier.
        controller_id: String,
    },
}

/// Handle to an active subprocess tree (`pgid` / Job Object / `AbortController`) owned by an async task (`L72.C.4`).
#[derive(Debug, Clone)]
pub struct ProcessGroupHandle {
    child_pid: Option<u32>,
    strategy: PlatformProcessTerminationStrategy,
    terminated: Arc<AtomicBool>,
}

/// Sentinel `pgid` meaning "no process group can be signalled".
///
/// [`ProcessGroupHandle::terminate_group`] only signals `pgid > 0`; `killpg(0)` would target the
/// caller's own process group, so a child pid that does not fit `pid_t` degrades to a no-op.
#[cfg(unix)]
const NO_PROCESS_GROUP: i32 = 0;

/// `Win32` process creation flag suppressing visible console windows when spawning helper tools (`0x0800_0000`).
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
const REAP_POLL_INTERVAL: Duration = Duration::from_millis(50);
#[cfg(not(windows))]
const REAP_POLL_INTERVAL: Duration = Duration::from_millis(5);

impl ProcessGroupHandle {
    /// Constructs a [`ProcessGroupHandle`] for a newly spawned child process whose `pgid == child_pid`.
    #[must_use]
    pub fn from_child_pid(child_pid: u32) -> Self {
        #[cfg(unix)]
        let strategy = PlatformProcessTerminationStrategy::UnixProcessGroup {
            pgid: match i32::try_from(child_pid) {
                Ok(pgid) => pgid,
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        child_pid,
                        "child pid does not fit pid_t; its process group cannot be signalled"
                    );
                    NO_PROCESS_GROUP
                }
            },
        };
        #[cfg(target_os = "windows")]
        let strategy = {
            super::win32_process::attach_job_object(child_pid);
            PlatformProcessTerminationStrategy::WindowsJobObject {
                job_handle_id: u64::from(child_pid),
                kill_on_job_close: true,
            }
        };
        #[cfg(all(not(unix), not(target_os = "windows")))]
        let strategy = PlatformProcessTerminationStrategy::WebAbortController {
            controller_id: format!("abort_{child_pid}"),
        };

        Self {
            child_pid: Some(child_pid),
            strategy,
            terminated: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns the direct child PID associated with this process group.
    #[must_use]
    pub const fn child_pid(&self) -> Option<u32> {
        self.child_pid
    }

    /// Returns the platform process-tree termination strategy.
    #[must_use]
    pub const fn strategy(&self) -> &PlatformProcessTerminationStrategy {
        &self.strategy
    }

    /// Returns `true` if [`Self::terminate_group`] has already been invoked.
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::SeqCst)
    }

    /// Terminates the entire process group (`killpg(pgid, SIGKILL)` on Unix) idempotently.
    ///
    /// Returns `true` if the termination signal was dispatched on this call or a prior call.
    #[must_use]
    pub fn terminate_group(&self) -> bool {
        let already = self.terminated.swap(true, Ordering::SeqCst);
        #[cfg(all(unix, not(target_os = "ios")))]
        if let PlatformProcessTerminationStrategy::UnixProcessGroup { pgid } = self.strategy
            && pgid > 0
        {
            let pid = nix::unistd::Pid::from_raw(pgid);
            if let Err(err) = nix::sys::signal::killpg(pid, nix::sys::signal::Signal::SIGKILL) {
                tracing::debug!(
                    error = %err,
                    pgid,
                    "killpg failed (leader may precede setpgid); signalling leader pid directly"
                );
                if let Err(kill_err) =
                    nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGKILL)
                {
                    tracing::debug!(error = %kill_err, pgid, "process leader already terminated");
                }
            }
            return true;
        }
        #[cfg(windows)]
        if let Some(pid) = self.child_pid
            && pid > 0
        {
            let killed = super::win32_process::terminate_process_tree(pid);
            tracing::trace!(pid, killed, "Win32 terminate_process_tree completed");
            return true;
        }
        !already
    }

    /// Checks whether a given OS `pid` is still alive and non-zombie (`L72.C.4`, `L177.A.2`).
    ///
    /// Uses zero-spawn kernel probes (`waitpid(WNOHANG)` + `kill(pid, 0)` on `macOS`/Unix plus
    /// `/proc/<pid>/stat` on Linux; returns `false` without spawning subprocesses on `iOS`).
    #[must_use]
    pub fn is_process_alive(pid: u32) -> bool {
        #[cfg(target_os = "ios")]
        {
            tracing::trace!(
                pid,
                "iOS XNU Seatbelt prohibits subprocess probes; returning false"
            );
            false
        }
        #[cfg(all(unix, not(target_os = "ios")))]
        {
            let Ok(raw_pid) = i32::try_from(pid) else {
                return false;
            };
            if raw_pid <= 0 {
                return false;
            }
            let nix_pid = nix::unistd::Pid::from_raw(raw_pid);
            match nix::sys::wait::waitpid(Some(nix_pid), Some(nix::sys::wait::WaitPidFlag::WNOHANG))
            {
                Ok(
                    nix::sys::wait::WaitStatus::Exited(..)
                    | nix::sys::wait::WaitStatus::Signaled(..),
                ) => return false,
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, pid, "waitpid WNOHANG non-child probe");
                }
            }

            match nix::sys::signal::kill(nix_pid, None) {
                Ok(()) | Err(nix::errno::Errno::EPERM) => {}
                Err(kill_err) => {
                    tracing::trace!(error = %kill_err, pid, "process signal check indicates inactive pid");
                    return false;
                }
            }
            #[cfg(target_os = "linux")]
            {
                let stat_path = format!("/proc/{pid}/stat");
                let stat_str = match std::fs::read_to_string(stat_path) {
                    Ok(s) => s,
                    Err(read_err) => {
                        tracing::trace!(error = %read_err, pid, "could not read /proc stat");
                        return false;
                    }
                };
                if let Some(rparen_idx) = stat_str.rfind(')')
                    && let Some(after_paren) = stat_str.get(rparen_idx + 1..)
                    && let Some(state_ch) = after_paren.trim_start().chars().next()
                    && matches!(state_ch, 'Z' | 'X' | 'x')
                {
                    return false;
                }
            }
            true
        }
        #[cfg(windows)]
        {
            super::win32_process::is_process_alive(pid)
        }
        #[cfg(not(any(unix, windows)))]
        {
            tracing::trace!(
                pid,
                "Process liveness probe via kill(0) is unsupported on this platform"
            );
            false
        }
    }

    /// Waits up to `timeout` for `pid` to exit and be reaped, returning `true` as soon as
    /// [`Self::is_process_alive`] returns `false`.
    #[must_use]
    pub fn wait_until_reaped(pid: u32, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if !Self::is_process_alive(pid) {
                return true;
            }
            std::thread::sleep(REAP_POLL_INTERVAL);
        }
        !Self::is_process_alive(pid)
    }

    /// Checks whether any non-zombie process belonging to Unix process group `pgid` is still alive (`L90.C.1`, `L177.A.2`).
    #[must_use]
    pub fn is_process_group_alive(pgid: i32) -> bool {
        #[cfg(target_os = "ios")]
        {
            tracing::trace!(
                pgid,
                "iOS XNU Seatbelt prohibits process-group probes; returning false"
            );
            false
        }
        #[cfg(all(unix, not(target_os = "ios")))]
        {
            if pgid <= 0 {
                return false;
            }
            let nix_pgid = nix::unistd::Pid::from_raw(pgid);
            #[cfg(not(target_os = "linux"))]
            if let Err(err) =
                nix::sys::wait::waitpid(Some(nix_pgid), Some(nix::sys::wait::WaitPidFlag::WNOHANG))
            {
                tracing::trace!(error = %err, pgid, "waitpid WNOHANG group leader probe");
            }
            match nix::sys::signal::killpg(nix_pgid, None) {
                Ok(()) | Err(nix::errno::Errno::EPERM) => {}
                Err(err) => {
                    tracing::trace!(error = %err, pgid, "killpg(0) indicates inactive process group");
                    return false;
                }
            }
            #[cfg(target_os = "linux")]
            {
                is_linux_proc_group_alive(pgid)
            }
            #[cfg(not(target_os = "linux"))]
            {
                true
            }
        }
        #[cfg(windows)]
        {
            if pgid <= 0 {
                return false;
            }
            u32::try_from(pgid).is_ok_and(super::win32_process::is_process_tree_alive)
        }
        #[cfg(not(any(unix, windows)))]
        {
            tracing::trace!(
                pgid,
                "Process group liveness probe via killpg(0) is unsupported on this platform"
            );
            false
        }
    }
}

#[cfg(target_os = "linux")]
fn is_linux_proc_group_alive(pgid: i32) -> bool {
    let entries = match std::fs::read_dir("/proc") {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to read /proc for process group liveness");
            return true;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read /proc directory entry");
                continue;
            }
        };
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(stat_str) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some(rparen_idx) = stat_str.rfind(')') else {
            continue;
        };
        let Some(after) = stat_str.get(rparen_idx + 1..) else {
            continue;
        };
        let mut parts = after.split_whitespace();
        let Some(proc_state) = parts.next() else {
            continue;
        };
        let _ppid = parts.next();
        let Some(pgrp_str) = parts.next() else {
            continue;
        };
        match pgrp_str.parse::<i32>() {
            Ok(proc_pgrp) => {
                if proc_pgrp == pgid && !matches!(proc_state.chars().next(), Some('Z' | 'X' | 'x'))
                {
                    return true;
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, pgrp_str, "Failed to parse pgrp from /proc/[pid]/stat");
            }
        }
    }
    false
}

/// Default graceful termination window (`200ms`) between `killpg(pgid, SIGTERM)` and `killpg(pgid, SIGKILL)` (`L90.C.1`).
pub const DEFAULT_PROCESS_GROUP_GRACE: Duration = Duration::from_millis(200);

/// Sends `SIGSTOP` to a POSIX process group (`pgid > 0`), pausing all processes in the group.
pub fn signal_process_group_stop(pgid: i32) -> bool {
    #[cfg(all(unix, not(target_os = "ios")))]
    {
        if pgid <= 0 {
            return false;
        }
        let target_group = nix::unistd::Pid::from_raw(pgid);
        match nix::sys::signal::killpg(target_group, nix::sys::signal::Signal::SIGSTOP) {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!(error = %err, pgid, "SIGSTOP to process group failed");
                false
            }
        }
    }
    #[cfg(any(not(unix), target_os = "ios"))]
    {
        tracing::trace!(pgid, "SIGSTOP unsupported on this platform");
        false
    }
}

/// Sends `SIGCONT` to a POSIX process group (`pgid > 0`), resuming all stopped processes in the group.
pub fn signal_process_group_cont(pgid: i32) -> bool {
    #[cfg(all(unix, not(target_os = "ios")))]
    {
        if pgid <= 0 {
            return false;
        }
        let target_group = nix::unistd::Pid::from_raw(pgid);
        match nix::sys::signal::killpg(target_group, nix::sys::signal::Signal::SIGCONT) {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!(error = %err, pgid, "SIGCONT to process group failed");
                false
            }
        }
    }
    #[cfg(any(not(unix), target_os = "ios"))]
    {
        tracing::trace!(pgid, "SIGCONT unsupported on this platform");
        false
    }
}

/// RAII guard for a POSIX process group (`setpgid(0, 0)`) (`L90.C.1`).
///
/// Enforces a two-phase `killpg(pgid, SIGTERM)` -> 200ms graceful wait -> `killpg(pgid, SIGKILL)`
/// sequence on drop, timeout, or parent task cancellation.
#[derive(Debug)]
pub struct ProcessGroupGuard {
    pgid: Option<i32>,
    grace: Duration,
}

impl ProcessGroupGuard {
    /// Creates a new [`ProcessGroupGuard`] for `child_pid` (`pgid == child_pid`) with [`DEFAULT_PROCESS_GROUP_GRACE`] (`200ms`).
    #[must_use]
    pub fn new(child_pid: Option<u32>) -> Self {
        #[cfg(windows)]
        if let Some(pid) = child_pid {
            super::win32_process::attach_job_object(pid);
        }
        let pgid = child_pid.and_then(|pid| match i32::try_from(pid) {
            Ok(raw_pid) if raw_pid > 0 => Some(raw_pid),
            Ok(_) => None,
            Err(err) => {
                tracing::warn!(error = %err, pid, "child PID out of i32 range for ProcessGroupGuard");
                None
            }
        });
        Self {
            pgid,
            grace: DEFAULT_PROCESS_GROUP_GRACE,
        }
    }

    /// Overrides the graceful termination window between `SIGTERM` and `SIGKILL`.
    #[must_use]
    pub const fn with_grace(mut self, grace: Duration) -> Self {
        self.grace = grace;
        self
    }

    /// Returns the managed Unix process group ID (`pgid`), if active.
    #[must_use]
    pub const fn pgid(&self) -> Option<i32> {
        self.pgid
    }

    /// Pauses the managed Unix process group via `SIGSTOP`.
    pub fn pause_group(&self) -> bool {
        self.pgid.is_some_and(signal_process_group_stop)
    }

    /// Resumes the managed Unix process group via `SIGCONT`.
    pub fn resume_group(&self) -> bool {
        self.pgid.is_some_and(signal_process_group_cont)
    }

    /// Executes the two-phase `killpg(pgid, SIGTERM)` -> `grace` wait -> `killpg(pgid, SIGKILL)` sequence idempotently.
    pub fn kill_group(&mut self) {
        if let Some(pgid) = self.pgid.take() {
            signal_process_group_cont(pgid);
            crate::ownership::reap_process_group_graceful(pgid, self.grace);
        }
    }

    /// Disarms the guard only if no backgrounded grandchildren remain alive in the process group;
    /// if any descendant process is still alive in `pgid`, reaps the process group immediately (`L90.C.1`).
    pub fn disarm(&mut self) {
        if let Some(pgid) = self.pgid.take()
            && ProcessGroupHandle::is_process_group_alive(pgid)
        {
            crate::ownership::reap_process_group_graceful(pgid, self.grace);
        }
    }

    /// Detaches the managed process group as a persistent daemon (`AsyncTaskKind::Daemon`, `parent: None`)
    /// in [`crate::ownership::TaskOwnershipTree::global()`], preventing RAII termination when the parent
    /// agent turn or shell invocation exits while preserving lifecycle visibility and explicit cancellation.
    pub fn detach_daemon(&mut self) -> Option<(crate::TaskId, ProcessGroupHandle)> {
        let pgid = self.pgid.take()?;
        let child_pid = match u32::try_from(pgid) {
            Ok(raw_pgid) => raw_pgid,
            Err(err) => {
                tracing::warn!(
                    pgid,
                    error = %err,
                    "Process group ID out of u32 range; cannot detach daemon"
                );
                return None;
            }
        };
        let tree = crate::ownership::TaskOwnershipTree::global();
        let daemon_task_id = crate::ownership::TaskOwnershipTree::next_task_id(
            crate::ownership::AsyncTaskKind::Daemon,
        );
        let token = tree.register_node(
            daemon_task_id.clone(),
            None,
            crate::ownership::AsyncTaskKind::Daemon,
        );
        tracing::debug!(
            task_id = %daemon_task_id,
            cancelled = token.is_cancelled(),
            child_pid,
            "detached persistent daemon process group"
        );
        let handle = tree.register_subprocess(&daemon_task_id, child_pid);
        Some((daemon_task_id, handle))
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_group();
    }
}

#[cfg(test)]
mod tests {
    use super::{CREATE_NO_WINDOW, ProcessGroupHandle};

    #[test]
    fn test_invalid_pids_and_constants_are_zero_spawn_safe() {
        assert_eq!(CREATE_NO_WINDOW, 0x0800_0000);
        assert!(!ProcessGroupHandle::is_process_alive(0));
        assert!(!ProcessGroupHandle::is_process_alive(u32::MAX));
        assert!(!ProcessGroupHandle::is_process_group_alive(0));
        assert!(!ProcessGroupHandle::is_process_group_alive(-1));
    }

    #[cfg(target_os = "ios")]
    #[test]
    fn test_ios_seatbelt_never_probes_or_spawns_subprocesses() {
        assert!(!ProcessGroupHandle::is_process_alive(std::process::id()));
    }

    #[cfg(all(unix, not(target_os = "ios")))]
    #[test]
    fn test_unix_zero_spawn_liveness_and_zombie_reap() {
        use std::os::unix::process::CommandExt as _;

        use super::Duration;

        assert!(ProcessGroupHandle::is_process_alive(std::process::id()));

        let mut child = std::process::Command::new("sleep")
            .arg("5")
            .process_group(0)
            .spawn()
            .expect("spawn sleep in isolated process group");
        let child_id = child.id();
        let group_id = i32::try_from(child_id).expect("pid fits i32");
        assert!(ProcessGroupHandle::is_process_alive(child_id));
        assert!(ProcessGroupHandle::is_process_group_alive(group_id));

        let handle = ProcessGroupHandle::from_child_pid(child_id);
        assert!(!handle.is_terminated());
        assert!(handle.terminate_group());
        assert!(handle.is_terminated());
        assert!(ProcessGroupHandle::wait_until_reaped(
            child_id,
            Duration::from_secs(2)
        ));
        if let Err(err) = child.wait() {
            tracing::trace!(error = %err, child_id, "child already reaped by waitpid WNOHANG");
        }
        assert!(!ProcessGroupHandle::is_process_alive(child_id));
        assert!(!ProcessGroupHandle::is_process_group_alive(group_id));
    }
}
