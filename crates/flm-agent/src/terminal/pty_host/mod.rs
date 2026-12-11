//! Host PTY / persistent OS pseudoterminal execution engine (`L92.A.1`, `L92.A.3`, `L181.B`).

mod control;

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use control::PtyLiveInner;
pub use control::{ProcessGroupRegistry, PtyLiveControl};
use flm_common::terminal::TerminalEngineKind;

use super::{
    TerminalEngine, TerminalEvent,
    block::{CommandBlockIdGenerator, TerminalCommandBlock, TerminalExecutionOrigin},
    error::{TerminalError, validate_terminal_cwd_path},
    slicer::TerminalTracebackSlicer,
};
use crate::process_group::{ProcessGroupGuard, ProcessGroupHandle};

const DEFAULT_HOST_SHELL: &str = "/bin/bash";
const FALLBACK_HOST_SHELL: &str = "sh";
const PTY_SENTINEL_PREFIX: &str = "__FLM_PTY_SENTINEL_";
const OSC_133_PROMPT_START: &str = "\x1b]133;A\x07";
const OSC_133_COMMAND_START: &str = "\x1b]133;B\x07";
const OSC_133_EXEC_START: &str = "\x1b]133;C\x07";
const OSC_133_DONE_PREFIX: &str = "\x1b]133;D;";
const EXIT_CODE_SIGINT: i32 = 130;

static NEXT_PTY_STDERR_NONCE: AtomicU64 = AtomicU64::new(1);

/// Default initial terminal column width for [`PtyHostEngine`] (`L92.A.3`).
pub const DEFAULT_PTY_COLS: u16 = 80;

/// Default initial terminal row height for [`PtyHostEngine`] (`L92.A.3`).
pub const DEFAULT_PTY_ROWS: u16 = 24;

fn posix_single_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\\''"))
}

struct PersistentPtySession {
    #[cfg(unix)]
    master: std::fs::File,
    #[cfg(not(unix))]
    stdin: std::process::ChildStdin,
    #[cfg(not(unix))]
    stdout: std::process::ChildStdout,
    child: Child,
    child_pid: u32,
    pgid: i32,
    guard: ProcessGroupGuard,
}

impl std::fmt::Debug for PersistentPtySession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentPtySession")
            .field("child_pid", &self.child_pid)
            .field("pgid", &self.pgid)
            .finish_non_exhaustive()
    }
}

/// Host system terminal and persistent OS PTY execution engine (`L92.A.1`, `L92.A.3`).
#[derive(Debug)]
pub struct PtyHostEngine {
    cwd: PathBuf,
    cols: u16,
    rows: u16,
    sigwinch_count: u64,
    last_osc133_marker: Option<String>,
    id_gen: CommandBlockIdGenerator,
    output_stream: Vec<u8>,
    events: Vec<TerminalEvent>,
    registry: ProcessGroupRegistry,
    live_control: PtyLiveControl,
    interrupt: super::sandboxed_shell::EngineInterruptHandle,
    session: Option<PersistentPtySession>,
}

impl PtyHostEngine {
    /// Creates a new [`PtyHostEngine`] initialized at the specified working directory.
    #[must_use]
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self::with_registry(cwd, ProcessGroupRegistry::global().clone())
    }

    /// Creates a new [`PtyHostEngine`] bound to an explicit [`ProcessGroupRegistry`].
    #[must_use]
    pub fn with_registry(cwd: impl Into<PathBuf>, registry: ProcessGroupRegistry) -> Self {
        Self {
            cwd: cwd.into(),
            cols: DEFAULT_PTY_COLS,
            rows: DEFAULT_PTY_ROWS,
            sigwinch_count: 0,
            last_osc133_marker: None,
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
            registry,
            live_control: PtyLiveControl::default(),
            interrupt: super::sandboxed_shell::EngineInterruptHandle::new(),
            session: None,
        }
    }

    /// Returns a cloneable [`PtyLiveControl`] for lock-free resize, `Ctrl+C`, and teardown (`L181.B`).
    #[must_use]
    pub fn live_control(&self) -> PtyLiveControl {
        self.live_control.clone()
    }

    /// Returns a cloneable [`super::EngineInterruptHandle`] to cancel an in-flight PTY command.
    #[must_use]
    pub fn interrupt_handle(&self) -> super::sandboxed_shell::EngineInterruptHandle {
        self.interrupt.clone()
    }

    /// Fallibly updates the working directory, rejecting `\0`/`\r`/`\n` and propagating
    /// shell `cd` failures without corrupting [`Self::cwd`] (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` is empty, contains `\0`/`\r`/`\n`, or
    /// is not an existing directory, or [`TerminalError::ExecutionFailed`] if PTY `cd` fails.
    pub fn try_set_cwd(&mut self, cwd: &Path) -> Result<PathBuf, TerminalError> {
        validate_terminal_cwd_path(cwd)?;
        if cwd.as_os_str().is_empty() {
            return Err(TerminalError::InvalidCwd(
                "terminal working directory must not be empty".to_owned(),
            ));
        }
        let next = cwd.to_path_buf();
        if self.session.is_none() {
            let meta = std::fs::metadata(&next).map_err(|err| {
                TerminalError::InvalidCwd(format!(
                    "directory '{}' is inaccessible: {err}",
                    next.display()
                ))
            })?;
            if !meta.is_dir() {
                return Err(TerminalError::InvalidCwd(format!(
                    "'{}' is not a directory",
                    next.display()
                )));
            }
            if next != self.cwd {
                self.cwd.clone_from(&next);
            }
            return Ok(self.cwd.clone());
        }
        let quoted = posix_single_quote(&next.to_string_lossy());
        let cmd = format!("cd -- {quoted}");
        let block_id = self.id_gen.allocate_next();
        match self.exec_in_persistent_pty(block_id, &cmd, None) {
            Ok((_out, _err, 0, Some(resolved))) => {
                validate_terminal_cwd_path(&resolved)?;
                self.cwd.clone_from(&resolved);
                Ok(resolved)
            }
            Ok((_out, _err, 0, None)) => {
                self.cwd.clone_from(&next);
                Ok(next)
            }
            Ok((_out, err_bytes, code, _)) => {
                let stderr = String::from_utf8_lossy(&err_bytes);
                let detail = stderr.trim();
                Err(TerminalError::ExecutionFailed(format!(
                    "PTY cd to '{}' failed (exit {code}){}",
                    next.display(),
                    if detail.is_empty() {
                        String::new()
                    } else {
                        format!(": {detail}")
                    }
                )))
            }
            Err(err) => Err(err),
        }
    }

    /// Updates the working directory directly (or via POSIX single-quoted `cd --` when active, `L181.B`).
    ///
    /// Leaves [`Self::cwd`] unchanged if `cwd` is invalid or PTY `cd` fails; prefer [`Self::try_set_cwd`].
    pub fn set_cwd(&mut self, cwd: &Path) {
        if let Err(err) = self.try_set_cwd(cwd) {
            tracing::debug!(error = %err, path = %cwd.display(), "PtyHostEngine::set_cwd rejected directory");
        }
    }

    /// Borrows the active working directory.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Returns the current terminal viewport dimensions `(cols, rows)` (`L92.A.3`).
    #[must_use]
    pub const fn dimensions(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    /// Returns the number of `TIOCSWINSZ` / `SIGWINCH` resize signals dispatched to the PTY (`L92.A.3`).
    #[must_use]
    pub fn sigwinch_count(&self) -> u64 {
        self.sigwinch_count
            .saturating_add(self.live_control.sigwinch_count())
    }

    /// Returns the last OSC 133 command-boundary completion marker emitted by the PTY (`L92.A.3`).
    #[must_use]
    pub fn last_osc133_marker(&self) -> Option<&str> {
        self.last_osc133_marker.as_deref()
    }

    /// Borrows the [`ProcessGroupRegistry`] associated with this engine (`L92.A.3`).
    #[must_use]
    pub const fn process_group_registry(&self) -> &ProcessGroupRegistry {
        &self.registry
    }

    /// Returns the PID of the persistent PTY shell child process, if active (`L92.A.3`).
    #[must_use]
    pub const fn child_pid(&self) -> Option<u32> {
        if let Some(ref s) = self.session {
            return Some(s.child_pid);
        }
        None
    }

    /// Returns the Unix process group ID (`pgid`) of the persistent PTY child, if active (`L92.A.3`).
    #[must_use]
    pub const fn pgid(&self) -> Option<i32> {
        if let Some(ref s) = self.session {
            return Some(s.pgid);
        }
        None
    }

    /// Resizes the persistent PTY to `(cols, rows)` via `TIOCSWINSZ` and dispatches `SIGWINCH` (`L92.A.3`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if spawning the PTY or applying `TIOCSWINSZ` fails.
    pub fn resize(&mut self, cols: u16, rows: u16) -> Result<(), TerminalError> {
        self.cols = cols;
        self.rows = rows;
        self.ensure_persistent_session()?;
        if let Some(ref mut sess) = self.session {
            #[cfg(unix)]
            {
                use std::os::fd::AsRawFd;
                let ws = libc::winsize {
                    ws_row: rows,
                    ws_col: cols,
                    ws_xpixel: 0,
                    ws_ypixel: 0,
                };
                let master_raw = sess.master.as_raw_fd();
                // SAFETY: master_raw is a valid open PTY master descriptor and ws is a valid winsize struct.
                let ioctl_rc = unsafe { libc::ioctl(master_raw, libc::TIOCSWINSZ, &raw const ws) };
                if ioctl_rc != 0 {
                    return Err(TerminalError::ExecutionFailed(format!(
                        "TIOCSWINSZ ioctl failed: {}",
                        std::io::Error::last_os_error()
                    )));
                }
                if sess.pgid > 0 {
                    let nix_pgid = nix::unistd::Pid::from_raw(sess.pgid);
                    if let Err(err) =
                        nix::sys::signal::killpg(nix_pgid, nix::sys::signal::Signal::SIGWINCH)
                    {
                        tracing::debug!(error = %err, pgid = sess.pgid, "SIGWINCH killpg warning");
                    }
                }
                let resize_marker = format!("__FLM_PTY_RESIZE_{cols}X{rows}__");
                let env_sync = format!(
                    "stty rows {rows} cols {cols} 2>/dev/null; export COLUMNS={cols} LINES={rows}; printf '\\n{resize_marker}\\n'\n"
                );
                sess.master
                    .write_all(env_sync.as_bytes())
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                sess.master
                    .flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                Self::drain_until_marker(&mut sess.master, &resize_marker)?;
                self.sigwinch_count = self.sigwinch_count.saturating_add(1);
            }
            #[cfg(not(unix))]
            {
                let resize_marker = format!("__FLM_PTY_RESIZE_{cols}X{rows}__");
                let env_sync =
                    format!("export COLUMNS={cols} LINES={rows}; printf '\\n{resize_marker}\\n'\n");
                sess.stdin
                    .write_all(env_sync.as_bytes())
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                sess.stdin
                    .flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                Self::drain_until_marker(&mut sess.stdout, &resize_marker)?;
                self.sigwinch_count = self.sigwinch_count.saturating_add(1);
            }
        }
        Ok(())
    }
}

type PersistentPtyExecOutput = (Vec<u8>, Vec<u8>, i32, Option<PathBuf>);
type PtyChunkCallback<'a> = &'a mut dyn FnMut(bool, &str);

impl PtyHostEngine {
    fn drain_until_marker(reader: &mut impl Read, marker: &str) -> Result<(), TerminalError> {
        let mut accum = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            if n == 0 {
                break;
            }
            accum.extend_from_slice(buf.get(..n).unwrap_or(&[]));
            let text = String::from_utf8_lossy(&accum);
            if let Some(pos) = text.find(marker)
                && text
                    .get(pos + marker.len()..)
                    .is_some_and(|s| s.contains('\n'))
            {
                break;
            }
        }
        Ok(())
    }

    fn resolve_shell_binary() -> PathBuf {
        if Path::new(DEFAULT_HOST_SHELL).exists() {
            return PathBuf::from(DEFAULT_HOST_SHELL);
        }
        #[cfg(windows)]
        {
            const ENV_PROGRAM_FILES: &str = "ProgramFiles";
            const ENV_PROGRAM_FILES_X86: &str = "ProgramFiles(x86)";
            const ENV_LOCALAPPDATA: &str = "LOCALAPPDATA";
            const GIT_USR_BIN_BASH: &str = r"Git\usr\bin\bash.exe";
            const GIT_BIN_BASH: &str = r"Git\bin\bash.exe";
            const GIT_LOCAL_USR_BIN_BASH: &str = r"Programs\Git\usr\bin\bash.exe";
            const GIT_LOCAL_BIN_BASH: &str = r"Programs\Git\bin\bash.exe";

            for env_key in [ENV_PROGRAM_FILES, ENV_PROGRAM_FILES_X86] {
                if let Some(base) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
                    let root = PathBuf::from(base);
                    for rel in [GIT_USR_BIN_BASH, GIT_BIN_BASH] {
                        let cand = root.join(rel);
                        if cand.is_file() {
                            return cand;
                        }
                    }
                }
            }
            if let Some(base) = std::env::var_os(ENV_LOCALAPPDATA).filter(|v| !v.is_empty()) {
                let root = PathBuf::from(base);
                for rel in [GIT_LOCAL_USR_BIN_BASH, GIT_LOCAL_BIN_BASH] {
                    let cand = root.join(rel);
                    if cand.is_file() {
                        return cand;
                    }
                }
            }
        }
        PathBuf::from(FALLBACK_HOST_SHELL)
    }

    fn build_persistent_pty_command(&self, shell_bin: &Path, cwd: &Path) -> Command {
        let mut cmd = Command::new(shell_bin);
        let is_bash = shell_bin == Path::new(DEFAULT_HOST_SHELL)
            || shell_bin
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("bash.exe"));
        if is_bash {
            cmd.args(["--norc", "--noprofile", "--noediting"]);
        }
        cmd.current_dir(cwd)
            .env("PS1", "")
            .env("PS2", "")
            .env("PROMPT_COMMAND", "")
            .env("TERM", "xterm-256color")
            .env("COLUMNS", self.cols.to_string())
            .env("LINES", self.rows.to_string());
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        crate::tools::shell_env::apply_workspace_venv_to_std_command(&mut cmd, cwd, None);
        cmd
    }

    fn ensure_persistent_session(&mut self) -> Result<(), TerminalError> {
        validate_terminal_cwd_path(&self.cwd)?;
        if let Some(ref mut existing) = self.session {
            match existing.child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(_)) => self.terminate_session(),
                Err(err) => {
                    tracing::debug!(error = %err, "try_wait failed on persistent PTY child; recycling session");
                    self.terminate_session();
                }
            }
        }

        #[cfg(unix)]
        {
            use std::os::{fd::FromRawFd, unix::process::CommandExt};

            let fork_guard = match super::live_pty::PTY_FORK_CLOEXEC_LOCK.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut master_fd: libc::c_int = -1;
            let mut slave_fd: libc::c_int = -1;
            let mut ws = libc::winsize {
                ws_row: self.rows,
                ws_col: self.cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };

            // SAFETY: master_fd, slave_fd, and ws are valid stack-allocated out-pointers;
            // null pointers for name and termp are explicitly permitted by POSIX openpty(3).
            let open_rc = unsafe {
                libc::openpty(
                    &raw mut master_fd,
                    &raw mut slave_fd,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &raw mut ws,
                )
            };
            if open_rc != 0 {
                return Err(TerminalError::ExecutionFailed(format!(
                    "openpty failed: {}",
                    std::io::Error::last_os_error()
                )));
            }

            // SAFETY: openpty succeeded and returned a new open master file descriptor.
            let master_owned = unsafe { std::os::fd::OwnedFd::from_raw_fd(master_fd) };
            // SAFETY: openpty succeeded and returned a new open slave file descriptor.
            let slave_owned = unsafe { std::os::fd::OwnedFd::from_raw_fd(slave_fd) };

            for fd in [master_fd, slave_fd] {
                // SAFETY: `fd` is a valid open PTY descriptor returned by `openpty`.
                let prev_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
                if prev_flags >= 0 {
                    // SAFETY: `fd` is valid; `FD_CLOEXEC` prevents leaking `master_fd` across `execve`.
                    let set_rc =
                        unsafe { libc::fcntl(fd, libc::F_SETFD, prev_flags | libc::FD_CLOEXEC) };
                    if set_rc < 0 {
                        tracing::debug!(
                            error = %std::io::Error::last_os_error(),
                            "fcntl FD_CLOEXEC note on PtyHost descriptor"
                        );
                    }
                }
            }

            // Disable input echo and ONLCR on the PTY slave so commands written to master are not echoed back.
            // SAFETY: zeroed libc::termios is valid prior to populating via tcgetattr.
            let mut term: libc::termios = unsafe { std::mem::zeroed() };
            // SAFETY: slave_fd is a valid open PTY slave descriptor and term is a valid out-pointer.
            let getattr_rc = unsafe { libc::tcgetattr(slave_fd, &raw mut term) };
            if getattr_rc == 0 {
                term.c_lflag &= !(libc::ECHO | libc::ECHONL);
                term.c_oflag &= !libc::ONLCR;
                // SAFETY: slave_fd is a valid open PTY slave descriptor and term is initialized.
                let setattr_rc =
                    unsafe { libc::tcsetattr(slave_fd, libc::TCSANOW, &raw const term) };
                if setattr_rc != 0 {
                    tracing::debug!(
                        error = %std::io::Error::last_os_error(),
                        "tcsetattr failed on PTY slave"
                    );
                }
            }

            let slave_stdin = slave_owned
                .try_clone()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            let slave_stdout = slave_owned
                .try_clone()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            let slave_stderr = slave_owned;

            let shell_bin = Self::resolve_shell_binary();
            let mut cmd = self.build_persistent_pty_command(&shell_bin, &self.cwd);
            cmd.process_group(0)
                .stdin(Stdio::from(slave_stdin))
                .stdout(Stdio::from(slave_stdout))
                .stderr(Stdio::from(slave_stderr));

            let child = cmd
                .spawn()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            drop(fork_guard);
            let child_pid = child.id();
            let pgid = match i32::try_from(child_pid).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };

            let handle = ProcessGroupHandle::from_child_pid(child_pid);
            self.registry.register(handle.clone());
            ProcessGroupRegistry::global().register(handle);
            let guard = ProcessGroupGuard::new(Some(child_pid));

            let mut master_file = std::fs::File::from(master_owned);
            let init_marker = "__FLM_PTY_INIT_READY__";
            let init_line = format!(
                "trap ':' INT; stty -echo -onlcr rows {} cols {} 2>/dev/null; set +m +H 2>/dev/null; export PS1='' PS2='' COLUMNS={} LINES={}; printf '\\n{init_marker}\\n'\n",
                self.rows, self.cols, self.cols, self.rows
            );
            master_file
                .write_all(init_line.as_bytes())
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            master_file
                .flush()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            Self::drain_until_marker(&mut master_file, init_marker)?;

            match master_file.try_clone() {
                Ok(master_dup) => {
                    self.live_control.attach(PtyLiveInner {
                        master_dup,
                        child_pid,
                        pgid,
                    });
                }
                Err(err) => {
                    tracing::warn!(
                        child_pid,
                        error = %err,
                        "PtyHostEngine master fd clone failed; live out-of-band resize unavailable"
                    );
                }
            }

            self.session = Some(PersistentPtySession {
                master: master_file,
                child,
                child_pid,
                pgid,
                guard,
            });
            Ok(())
        }

        #[cfg(not(unix))]
        {
            let clean_cwd = flm_config::security::strip_windows_verbatim(self.cwd.clone());
            let shell_bin = Self::resolve_shell_binary();
            let mut cmd = self.build_persistent_pty_command(&shell_bin, &clean_cwd);
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());

            let mut child = cmd.spawn().map_err(|e| {
                TerminalError::ExecutionFailed(format!(
                    "failed to spawn persistent shell '{}': {e} (install Git Bash or add sh to PATH, or use the built-in FlmBox terminal engine)",
                    shell_bin.display()
                ))
            })?;
            let child_pid = child.id();
            let pgid = match i32::try_from(child_pid).as_ref() {
                Ok(&p) => p,
                Err(_overflow) => 0,
            };

            let mut stdin = child.stdin.take().ok_or_else(|| {
                TerminalError::ExecutionFailed(
                    "failed to capture persistent shell stdin".to_owned(),
                )
            })?;
            let mut stdout = child.stdout.take().ok_or_else(|| {
                TerminalError::ExecutionFailed(
                    "failed to capture persistent shell stdout".to_owned(),
                )
            })?;

            let handle = ProcessGroupHandle::from_child_pid(child_pid);
            self.registry.register(handle.clone());
            ProcessGroupRegistry::global().register(handle);
            let guard = ProcessGroupGuard::new(Some(child_pid));

            let init_marker = "__FLM_PTY_INIT_READY__";
            let init_line = format!(
                "set +m +H 2>/dev/null; stty() {{ if [ \"$1\" = \"size\" ]; then printf '%s %s\\n' \"$LINES\" \"$COLUMNS\"; elif [ \"$1\" = \"rows\" ]; then export LINES=\"$2\" COLUMNS=\"$4\"; fi; }}; pwd() {{ __p=$(command pwd -W 2>/dev/null || command pwd); case \"$__p\" in /cygdrive/?/*) __d=$(printf '%s' \"${{__p#/cygdrive/}}\" | cut -c1 | tr 'a-z' 'A-Z'); __r=$(printf '%s' \"${{__p#/cygdrive/?}}\" | tr '/' '\\\\'); printf '\\\\\\\\?\\\\%s:%s\\n' \"$__d\" \"$__r\";; /?/*) __d=$(printf '%s' \"${{__p#/}}\" | cut -c1 | tr 'a-z' 'A-Z'); __r=$(printf '%s' \"${{__p#/?}}\" | tr '/' '\\\\'); printf '\\\\\\\\?\\\\%s:%s\\n' \"$__d\" \"$__r\";; [A-Za-z]:/*) __d=$(printf '%s' \"$__p\" | cut -c1 | tr 'a-z' 'A-Z'); __r=$(printf '%s' \"${{__p#?:}}\" | tr '/' '\\\\'); printf '\\\\\\\\?\\\\%s:%s\\n' \"$__d\" \"$__r\";; *) printf '%s\\n' \"$__p\";; esac; }}; export PS1='' PS2='' COLUMNS={} LINES={}; printf '\\n{init_marker}\\n'\n",
                self.cols, self.rows
            );
            stdin
                .write_all(init_line.as_bytes())
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            stdin
                .flush()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            Self::drain_until_marker(&mut stdout, init_marker)?;

            self.live_control.attach(PtyLiveInner { child_pid });
            self.session = Some(PersistentPtySession {
                stdin,
                stdout,
                child,
                child_pid,
                pgid,
                guard,
            });
            Ok(())
        }
    }

    fn terminate_session(&mut self) {
        let _detached = self.live_control.detach();
        self.interrupt.set_active_pid(0);
        if let Some(mut sess) = self.session.take() {
            sess.guard.kill_group();
            let unreg_local = self.registry.kill_and_unregister(sess.child_pid);
            let unreg_global = ProcessGroupRegistry::global().kill_and_unregister(sess.child_pid);
            tracing::trace!(
                pid = sess.child_pid,
                unreg_local,
                unreg_global,
                "unregistered persistent PTY child process group"
            );
            if let Err(err) = sess.child.kill() {
                tracing::debug!(pid = sess.child_pid, error = %err, "failed killing persistent PTY child");
            }
            if let Err(err) = sess.child.wait() {
                tracing::debug!(pid = sess.child_pid, error = %err, "failed waiting on persistent PTY child");
            }
        }
    }

    fn normalize_shell_cwd(raw: &str) -> PathBuf {
        flm_config::security::normalize_shell_path(raw)
    }

    fn create_exclusive_stderr_file(block_num: u64) -> Result<PathBuf, TerminalError> {
        static STDERR_NONCE: AtomicU64 = AtomicU64::new(1);
        let base_dir = std::env::temp_dir();
        let pid = std::process::id();
        for attempt in 0_u32..16 {
            let seq = STDERR_NONCE.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0_u128, |d| d.as_nanos());
            let candidate = base_dir.join(format!(
                ".flm_pty_stderr_{pid}_{block_num}_{seq}_{nanos:x}_{attempt}"
            ));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(_created_file) => {
                    return Ok(candidate);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(TerminalError::ExecutionFailed(format!(
                        "failed creating exclusive PTY stderr temp file: {err}"
                    )));
                }
            }
        }
        Err(TerminalError::ExecutionFailed(
            "exhausted attempts creating exclusive PTY stderr temp file".to_owned(),
        ))
    }

    #[cfg(unix)]
    fn poll_pty_master_readable(
        master: &std::fs::File,
        timeout_ms: libc::c_int,
    ) -> Result<bool, TerminalError> {
        use std::os::fd::AsRawFd;
        let mut pfd = libc::pollfd {
            fd: master.as_raw_fd(),
            events: libc::POLLIN | libc::POLLHUP | libc::POLLERR,
            revents: 0,
        };
        // SAFETY: `pfd` is a single stack-allocated valid `pollfd` referencing an open `OwnedFd`.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(TerminalError::ExecutionFailed(format!(
                "PTY poll failed: {err}"
            )));
        }
        Ok(rc > 0)
    }

    fn exec_in_persistent_pty(
        &mut self,
        block_id: super::block::CommandBlockId,
        command: &str,
        mut on_chunk: Option<PtyChunkCallback<'_>>,
    ) -> Result<PersistentPtyExecOutput, TerminalError> {
        self.ensure_persistent_session()?;
        self.interrupt.reset();
        let id_num = block_id.as_u64();
        let err_nonce = NEXT_PTY_STDERR_NONCE.fetch_add(1, Ordering::Relaxed);
        let sentinel_token = format!("{PTY_SENTINEL_PREFIX}{id_num}_{err_nonce}__:");
        let err_file_path = Self::create_exclusive_stderr_file(id_num)?;
        let err_path_str = err_file_path.to_string_lossy().replace('\\', "/");
        let quoted_err_path = posix_single_quote(&err_path_str);

        #[cfg(unix)]
        let pwd_expr = "$(pwd)";
        #[cfg(not(unix))]
        let pwd_expr = "$(command pwd -W 2>/dev/null || command pwd)";

        let payload = format!(
            "printf '{OSC_133_PROMPT_START}{OSC_133_COMMAND_START}{OSC_133_EXEC_START}'\n{{\n{command}\n}} 2>{quoted_err_path}\n__flm_ec=$?\nprintf '\\n{OSC_133_DONE_PREFIX}%d\\007\\n{sentinel_token}%d:%s\\n' \"$__flm_ec\" \"$__flm_ec\" \"{pwd_expr}\"\n"
        );

        let sess = self.session.as_mut().ok_or_else(|| {
            TerminalError::ExecutionFailed("persistent PTY session unavailable".to_owned())
        })?;
        self.interrupt.set_active_pid(sess.child_pid);

        #[cfg(unix)]
        {
            sess.master
                .write_all(payload.as_bytes())
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            sess.master
                .flush()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
        }
        #[cfg(not(unix))]
        {
            sess.stdin
                .write_all(payload.as_bytes())
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            sess.stdin
                .flush()
                .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
        }

        let mut raw_accum = Vec::new();
        let mut streamed_line_count: usize = 0;
        let mut buf = [0u8; 4096];
        let mut exit_code: i32 = 0;
        let mut detected_cwd: Option<PathBuf> = None;
        let mut shell_exited = false;
        let mut was_cancelled = false;

        loop {
            if self.interrupt.is_cancelled() {
                was_cancelled = true;
                exit_code = EXIT_CODE_SIGINT;
                break;
            }
            #[cfg(unix)]
            let read_res = {
                if !Self::poll_pty_master_readable(&sess.master, 20)? {
                    continue;
                }
                sess.master.read(&mut buf)
            };
            #[cfg(not(unix))]
            let read_res = sess.stdout.read(&mut buf);

            let n = match read_res {
                Ok(0) => {
                    if self.interrupt.is_cancelled() {
                        was_cancelled = true;
                        exit_code = EXIT_CODE_SIGINT;
                    } else {
                        shell_exited = true;
                    }
                    break;
                }
                Ok(count) => count,
                Err(io_err) => {
                    if self.interrupt.is_cancelled() {
                        tracing::trace!(error = %io_err, "PTY read exited after interrupt");
                        was_cancelled = true;
                        exit_code = EXIT_CODE_SIGINT;
                        break;
                    }
                    if io_err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    // On Linux, when the shell exits (`exit N`) or is killed, PTY master yields EIO.
                    #[cfg(unix)]
                    if io_err.raw_os_error() == Some(libc::EIO) {
                        shell_exited = true;
                        break;
                    }
                    return Err(TerminalError::ExecutionFailed(io_err.to_string()));
                }
            };
            if let Some(slice) = buf.get(..n) {
                raw_accum.extend_from_slice(slice);
            }
            let current_str = String::from_utf8_lossy(&raw_accum);
            if let Some(ref mut cb) = on_chunk {
                emit_incremental_pty_lines(
                    &current_str,
                    &sentinel_token,
                    &mut streamed_line_count,
                    cb,
                );
            }
            if let Some(pos) = current_str.find(&sentinel_token)
                && let Some(tail) = current_str.get(pos + sentinel_token.len()..)
                && let Some(nl_idx) = tail.find('\n')
            {
                let meta = tail.get(..nl_idx).map_or("", |s| s.trim_end_matches('\r'));
                if let Some((ec_str, pwd_str)) = meta.split_once(':') {
                    exit_code = match ec_str.trim().parse::<i32>() {
                        Ok(ec) => ec,
                        Err(err) => {
                            tracing::debug!(error = %err, ec_str, "Failed to parse exit code from PTY sentinel");
                            1
                        }
                    };
                    let clean_pwd = pwd_str.trim_end_matches('\r');
                    if !clean_pwd.is_empty() {
                        let candidate = Self::normalize_shell_cwd(clean_pwd);
                        if validate_terminal_cwd_path(&candidate).is_ok() {
                            detected_cwd = Some(candidate);
                        }
                    }
                }
                break;
            }
        }

        if shell_exited {
            let _detached = self.live_control.detach();
            if let Some(mut exited_sess) = self.session.take() {
                exit_code = match exited_sess.child.wait() {
                    Ok(status) => resolve_pty_child_exit_code(status),
                    Err(err) => {
                        tracing::debug!(error = %err, "failed reaping exited PTY shell");
                        EXIT_CODE_SIGINT
                    }
                };
                let _unreg_local = self.registry.unregister(exited_sess.child_pid);
                let _unreg_global =
                    ProcessGroupRegistry::global().unregister(exited_sess.child_pid);
            } else {
                exit_code = EXIT_CODE_SIGINT;
            }
        }
        self.interrupt.set_active_pid(0);
        if was_cancelled {
            self.terminate_session();
        }

        self.last_osc133_marker = Some(format!("{OSC_133_DONE_PREFIX}{exit_code}\x07"));

        let normalized = String::from_utf8_lossy(&raw_accum).replace("\r\n", "\n");
        let mut clean_lines = Vec::new();
        for line in normalized.lines() {
            if line.contains(&sentinel_token) {
                continue;
            }
            let stripped = line
                .replace(OSC_133_PROMPT_START, "")
                .replace(OSC_133_COMMAND_START, "")
                .replace(OSC_133_EXEC_START, "");
            if stripped.starts_with(OSC_133_DONE_PREFIX) && stripped.ends_with('\x07') {
                continue;
            }
            clean_lines.push(stripped);
        }

        while clean_lines.first().is_some_and(String::is_empty) {
            clean_lines.remove(0);
        }
        while clean_lines.last().is_some_and(String::is_empty) {
            clean_lines.pop();
        }

        let mut clean_stdout = clean_lines.join("\n");
        if !clean_stdout.is_empty() {
            clean_stdout.push('\n');
        }

        let stderr_bytes = std::fs::read(&err_file_path).unwrap_or_else(|err| {
            tracing::debug!(error = %err, path = %err_file_path.display(), "Failed to read temporary PTY stderr capture file");
            Vec::new()
        });
        if err_file_path.exists()
            && let Err(err) = std::fs::remove_file(&err_file_path)
        {
            tracing::debug!(
                error = %err,
                path = %err_file_path.display(),
                "Failed removing temporary PTY stderr capture file"
            );
        }

        if !stderr_bytes.is_empty()
            && let Some(cb) = on_chunk
        {
            let err_text = String::from_utf8_lossy(&stderr_bytes);
            cb(true, &err_text);
        }

        Ok((
            clean_stdout.into_bytes(),
            stderr_bytes,
            exit_code,
            detected_cwd,
        ))
    }

    fn exec_block_internal(
        &mut self,
        command: &str,
        on_chunk: Option<PtyChunkCallback<'_>>,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        let block_id = self.id_gen.allocate_next();
        let start_time = Instant::now();
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| match u64::try_from(d.as_millis()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "Epoch millis overflowed u64 in PtyHostEngine::exec");
                    u64::MAX
                }
            });

        let (stdout_bytes, stderr_bytes, exit_code, detected_cwd) =
            self.exec_in_persistent_pty(block_id, command, on_chunk)?;

        let duration_ms = match u64::try_from(start_time.elapsed().as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Elapsed millis overflowed u64 in PtyHostEngine::exec");
                u64::MAX
            }
        };

        if let Some(new_cwd) = detected_cwd
            && new_cwd != self.cwd
            && new_cwd.exists()
        {
            self.events.push(TerminalEvent::CwdChanged {
                new_cwd: new_cwd.clone(),
            });
            self.cwd = new_cwd;
        }

        self.output_stream.extend_from_slice(&stdout_bytes);
        self.output_stream.extend_from_slice(&stderr_bytes);

        if !stdout_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: false,
                text: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            });
        }
        if !stderr_bytes.is_empty() {
            self.events.push(TerminalEvent::Output {
                is_stderr: true,
                text: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            });
        }

        self.events.push(TerminalEvent::Exit { exit_code });

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&stdout_bytes),
            String::from_utf8_lossy(&stderr_bytes)
        );
        let diagnostics = TerminalTracebackSlicer::slice(&combined);

        Ok(TerminalCommandBlock::new(
            block_id,
            TerminalEngineKind::PtyHost,
            command,
            TerminalExecutionOrigin::UserInteractive,
            (started_at, duration_ms),
            (stdout_bytes, stderr_bytes),
            (Some(exit_code), diagnostics),
        ))
    }
}

fn resolve_pty_child_exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        const SIGNAL_EXIT_BASE: i32 = 128;
        if let Some(sig) = status.signal() {
            return SIGNAL_EXIT_BASE.saturating_add(sig);
        }
    }
    EXIT_CODE_SIGINT
}

fn emit_incremental_pty_lines(
    current: &str,
    sentinel_token: &str,
    streamed_line_count: &mut usize,
    cb: &mut dyn FnMut(bool, &str),
) {
    let Some(last_nl) = current.rfind('\n') else {
        return;
    };
    let Some(complete) = current.get(..last_nl) else {
        return;
    };
    for (idx, raw_line) in complete.split('\n').enumerate() {
        if idx < *streamed_line_count {
            continue;
        }
        *streamed_line_count = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        if line.contains(sentinel_token) || line.contains(PTY_SENTINEL_PREFIX) {
            continue;
        }
        let stripped = line
            .replace(OSC_133_PROMPT_START, "")
            .replace(OSC_133_COMMAND_START, "")
            .replace(OSC_133_EXEC_START, "");
        if stripped.is_empty()
            || (stripped.starts_with(OSC_133_DONE_PREFIX) && stripped.ends_with('\x07'))
        {
            continue;
        }
        let chunk = format!("{stripped}\n");
        cb(false, &chunk);
    }
}

impl Default for PtyHostEngine {
    fn default() -> Self {
        let current = match std::env::current_dir() {
            Ok(dir) => dir,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to get current_dir in PtyHostEngine::default");
                PathBuf::from("/")
            }
        };
        Self::new(current)
    }
}

impl Drop for PtyHostEngine {
    fn drop(&mut self) {
        self.terminate_session();
    }
}

impl TerminalEngine for PtyHostEngine {
    fn engine_kind(&self) -> TerminalEngineKind {
        TerminalEngineKind::PtyHost
    }

    fn init(&mut self) -> Result<(), TerminalError> {
        self.output_stream.clear();
        self.events.clear();
        self.ensure_persistent_session()?;
        Ok(())
    }

    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        self.exec_block_internal(command, None)
    }

    fn exec_streaming(
        &mut self,
        command: &str,
        on_chunk: &mut dyn FnMut(bool, &str),
    ) -> Result<TerminalCommandBlock, TerminalError> {
        self.exec_block_internal(command, Some(on_chunk))
    }

    fn set_cwd(&mut self, cwd: &Path) {
        Self::set_cwd(self, cwd);
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(self.cwd.clone())
    }

    fn stream_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.output_stream)
    }

    fn send_input(&mut self, input: &str) -> Result<(), TerminalError> {
        if let Some(ref mut sess) = self.session {
            #[cfg(unix)]
            {
                sess.master
                    .write_all(input.as_bytes())
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                sess.master
                    .flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            }
            #[cfg(not(unix))]
            {
                sess.stdin
                    .write_all(input.as_bytes())
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                sess.stdin
                    .flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
            }
        }
        self.output_stream.extend_from_slice(input.as_bytes());
        Ok(())
    }

    fn kill(&mut self) -> Result<(), TerminalError> {
        self.terminate_session();
        Ok(())
    }

    fn resize(&mut self, cols: u16, rows: u16) -> Result<(), TerminalError> {
        Self::resize(self, cols, rows)
    }

    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        std::mem::take(&mut self.events)
    }

    fn complete_session_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> super::completion::TerminalCompletionResult {
        let cwd_str = self.cwd.to_string_lossy();
        let cwd_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &cwd_str) {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(error = %err, "normalize cwd in PtyHostEngine completion");
                cwd_str.into_owned()
            }
        };
        let vfs = flm_box::OsBoxVfs::with_virtual_root(&cwd_norm, &cwd_norm);
        let env = flm_box::BoxEnv::new(&cwd_norm);
        super::completion::complete_terminal_input(
            TerminalEngineKind::PtyHost,
            line,
            cursor_byte_pos,
            Some(&vfs),
            Some(&env),
            &BTreeMap::new(),
        )
    }

    fn sync_cwd(&mut self, cwd: &Path) {
        if cwd != self.cwd && cwd.exists() {
            self.cwd = cwd.to_path_buf();
        }
    }
}
