//! Process-group registry and lock-free out-of-band PTY resize/interrupt control (`L92.A.3`, `L181.B`).

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{process_group::ProcessGroupHandle, terminal::error::TerminalError};

#[derive(Debug)]
pub(super) struct PtyLiveInner {
    #[cfg(unix)]
    pub(super) master_dup: std::fs::File,
    pub(super) child_pid: u32,
    #[cfg(unix)]
    pub(super) pgid: i32,
}

/// Thread-safe out-of-band control handle for [`super::PtyHostEngine`] (`L181.B`).
///
/// Permits concurrent `TIOCSWINSZ` + `SIGWINCH` viewport resizes, atomic `SIGINT` (`Ctrl+C`)
/// interruption, and immediate process-group teardown while a command executes on the PTY.
#[derive(Debug, Clone, Default)]
pub struct PtyLiveControl {
    inner: Arc<Mutex<Option<PtyLiveInner>>>,
    live_sigwinch: Arc<AtomicU64>,
}

impl PtyLiveControl {
    pub(super) fn attach(&self, state: PtyLiveInner) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(state);
    }

    pub(super) fn detach(&self) -> Option<PtyLiveInner> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.take()
    }

    /// Returns the count of out-of-band `TIOCSWINSZ`/`SIGWINCH` resizes applied.
    #[must_use]
    pub fn sigwinch_count(&self) -> u64 {
        self.live_sigwinch.load(Ordering::Acquire)
    }

    /// Applies `TIOCSWINSZ` + `SIGWINCH` immediately without locking command execution (`L181.B`).
    ///
    /// Returns `Ok(true)` if an active PTY child received the resize, or `Ok(false)` if not yet spawned.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if `TIOCSWINSZ` fails on an open PTY master descriptor.
    #[cfg(unix)]
    pub fn resize_live(&self, cols: u16, rows: u16) -> Result<bool, TerminalError> {
        use std::os::fd::AsRawFd;
        let pgid = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let Some(ref state) = *guard else {
                return Ok(false);
            };
            let ws = libc::winsize {
                ws_row: rows,
                ws_col: cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            let master_fd = state.master_dup.as_raw_fd();
            let active_pgid = state.pgid;
            // SAFETY: master_fd is a valid duplicated PTY master descriptor kept open by guard.
            let rc = unsafe { libc::ioctl(master_fd, libc::TIOCSWINSZ, &raw const ws) };
            drop(guard);
            if rc != 0 {
                return Err(TerminalError::ExecutionFailed(format!(
                    "live TIOCSWINSZ ioctl failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            active_pgid
        };
        if pgid > 0 {
            let nix_pgid = nix::unistd::Pid::from_raw(pgid);
            if let Err(err) = nix::sys::signal::killpg(nix_pgid, nix::sys::signal::Signal::SIGWINCH)
            {
                tracing::debug!(error = %err, pgid, "live SIGWINCH killpg warning");
            }
        }
        let _prev = self.live_sigwinch.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }

    /// Applies an immediate resize when supported by the host OS (`Ok(false)` on non-Unix targets).
    ///
    /// # Errors
    /// Infallible on non-Unix targets.
    #[cfg(not(unix))]
    pub fn resize_live(&self, _cols: u16, _rows: u16) -> Result<bool, TerminalError> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        drop(guard);
        Ok(false)
    }

    /// Sends an immediate `SIGINT` (`Ctrl+C`) to the active PTY foreground process group (`L181.B`).
    #[cfg(unix)]
    #[must_use]
    pub fn interrupt_live(&self) -> bool {
        let maybe_pgid = match self.inner.lock() {
            Ok(g) => g.as_ref().map(|s| s.pgid),
            Err(poisoned) => poisoned.into_inner().as_ref().map(|s| s.pgid),
        };
        let Some(pgid) = maybe_pgid else {
            return false;
        };
        if pgid > 0 {
            let nix_pgid = nix::unistd::Pid::from_raw(pgid);
            return nix::sys::signal::killpg(nix_pgid, nix::sys::signal::Signal::SIGINT).is_ok();
        }
        false
    }

    /// Sends an immediate interrupt (`TerminateProcess` on Windows, `false` on wasm/other).
    #[cfg(not(unix))]
    #[must_use]
    pub fn interrupt_live(&self) -> bool {
        let maybe_pid = match self.inner.lock() {
            Ok(g) => g.as_ref().map(|s| s.child_pid),
            Err(poisoned) => poisoned.into_inner().as_ref().map(|s| s.child_pid),
        };
        #[cfg(windows)]
        if let Some(pid) = maybe_pid
            && pid > 0
        {
            return crate::subagents::win32_process::terminate_process_tree(pid);
        }
        #[cfg(not(windows))]
        if let Some(pid) = maybe_pid {
            tracing::trace!(
                pid,
                "PTY interrupt unsupported on non-unix/non-windows target"
            );
        }
        false
    }

    /// Immediately terminates and reaps the active PTY process group for non-blocking `close()` (`L181.B`).
    #[must_use]
    pub fn terminate_live(&self, registry: &ProcessGroupRegistry) -> bool {
        let Some(state) = self.detach() else {
            return false;
        };
        let killed_local = registry.kill_and_unregister(state.child_pid);
        let killed_global = ProcessGroupRegistry::global().kill_and_unregister(state.child_pid);
        #[cfg(unix)]
        if !killed_local && !killed_global && state.pgid > 0 {
            crate::ownership::reap_process_group_graceful(
                state.pgid,
                crate::process_group::DEFAULT_PROCESS_GROUP_GRACE,
            );
            return true;
        }
        killed_local || killed_global
    }
}

/// Registry tracking active PTY and subprocess [`ProcessGroupHandle`]s (`L90.C.1`, `L92.A.3`).
#[derive(Debug, Clone, Default)]
pub struct ProcessGroupRegistry {
    groups: Arc<RwLock<BTreeMap<u32, ProcessGroupHandle>>>,
}

impl ProcessGroupRegistry {
    /// Creates a new empty [`ProcessGroupRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            groups: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    /// Returns the process-wide shared [`ProcessGroupRegistry`].
    #[must_use]
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<ProcessGroupRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// Registers a [`ProcessGroupHandle`] keyed by its leader `child_pid`.
    pub fn register(&self, handle: ProcessGroupHandle) {
        let Some(pid) = handle.child_pid() else {
            return;
        };
        let mut guard = match self.groups.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(pid, handle);
    }

    /// Unregisters and returns the [`ProcessGroupHandle`] for `pid`, if present.
    #[must_use]
    pub fn unregister(&self, pid: u32) -> Option<ProcessGroupHandle> {
        let mut guard = match self.groups.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(&pid)
    }

    /// Terminates the process group for `pid` via two-phase `SIGTERM` -> `SIGKILL` and removes it from the registry.
    #[must_use]
    pub fn kill_and_unregister(&self, pid: u32) -> bool {
        let handle_opt = self.unregister(pid);
        if let Some(handle) = handle_opt {
            match i32::try_from(pid) {
                Ok(group_id) if group_id > 0 => {
                    crate::ownership::reap_process_group_graceful(
                        group_id,
                        crate::process_group::DEFAULT_PROCESS_GROUP_GRACE,
                    );
                }
                _ => {}
            }
            let _terminated = handle.terminate_group();
            true
        } else {
            false
        }
    }

    /// Terminates and unregisters all tracked process groups in this registry.
    pub fn kill_all(&self) {
        let pids = self.active_pids();
        for pid in pids {
            let _killed = self.kill_and_unregister(pid);
        }
    }

    /// Returns `true` if `pid` is currently registered.
    #[must_use]
    pub fn is_registered(&self, pid: u32) -> bool {
        let guard = match self.groups.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.contains_key(&pid)
    }

    /// Returns the registered [`ProcessGroupHandle`] for `pid`, if present.
    #[must_use]
    pub fn handle(&self, pid: u32) -> Option<ProcessGroupHandle> {
        let guard = match self.groups.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(&pid).cloned()
    }

    /// Returns all currently registered process group leader PIDs.
    #[must_use]
    pub fn active_pids(&self) -> Vec<u32> {
        let guard = match self.groups.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.keys().copied().collect()
    }

    /// Returns the number of currently registered process groups.
    #[must_use]
    pub fn active_count(&self) -> usize {
        let guard = match self.groups.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }
}
