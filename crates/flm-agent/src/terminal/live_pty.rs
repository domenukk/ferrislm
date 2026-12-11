//! Live asynchronous OS pseudoterminal session backed by [`Vt100Emulator`].
//!
//! Spawns a genuine interactive controlling terminal (`openpty` + `FD_CLOEXEC` + `setsid` + `TIOCSCTTY`
//! + full POSIX `termios` line discipline on Unix) paired with an event-driven `poll(..., -1)` reader
//! thread (zero idle wakeups via a self-pipe shutdown signal) that feeds raw PTY bytes into
//! [`Vt100Emulator`], responds to `DSR`/`DA` terminal queries (`\x1b[6n`, `\x1b[5n`, `\x1b[c`),
//! tracks live foreground `cwd` (`OSC 7` + `/proc/<fg_pid>/cwd`), delivers single-shot `TIOCSWINSZ`
//! resizes without duplicate `SIGWINCH`, and reaps the entire session process group on close or drop.

use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
};

use super::{
    error::TerminalError,
    pty_host::{DEFAULT_PTY_COLS, DEFAULT_PTY_ROWS, ProcessGroupRegistry},
    vt100_emulator::{Vt100Emulator, Vt100FrameSnapshot, Vt100InputEvent},
};
use crate::process_group::{ProcessGroupGuard, ProcessGroupHandle};

#[cfg(unix)]
const DEFAULT_INTERACTIVE_SHELL: &str = "/bin/bash";
#[cfg(unix)]
const FALLBACK_INTERACTIVE_SHELL: &str = "/bin/sh";
#[cfg(windows)]
const WIN_FALLBACK_SHELL: &str = "cmd.exe";
#[cfg(unix)]
const ENV_SHELL_KEY: &str = "SHELL";
const ENV_TERM_KEY: &str = "TERM";
const ENV_TERM_VAL: &str = "xterm-256color";
const ENV_COLORTERM_KEY: &str = "COLORTERM";
const ENV_COLORTERM_VAL: &str = "truecolor";
const ENV_COLUMNS_KEY: &str = "COLUMNS";
const ENV_LINES_KEY: &str = "LINES";
const READER_THREAD_NAME: &str = "flm-vt100-pty";
#[cfg(not(unix))]
const STDERR_THREAD_NAME: &str = "flm-vt100-err";
const PTY_READ_BUF_BYTES: usize = 16_384;
#[cfg(unix)]
const POLL_INFINITE_TIMEOUT: libc::c_int = -1;
#[cfg(unix)]
const WAKE_BYTE: &[u8] = b"q";
#[cfg(unix)]
const TIOCSCTTY_ARG: libc::c_int = 0;
#[cfg(unix)]
const SIGNAL_EXIT_OFFSET: i32 = 128;
const FALLBACK_EXIT_CODE: i32 = 1;
const MIN_COLS: u16 = 2;
const MIN_ROWS: u16 = 1;

/// Launch specification for an [`InteractivePtySession`].
#[derive(Debug, Clone)]
pub struct InteractivePtyConfig {
    /// Initial working directory.
    pub cwd: PathBuf,
    /// Initial viewport width in columns.
    pub cols: u16,
    /// Initial viewport height in rows.
    pub rows: u16,
    /// Optional explicit program to spawn instead of the default interactive shell.
    pub program: Option<String>,
    /// Arguments passed when `program` is `Some` (or extra shell flags when `None`).
    pub args: Vec<String>,
    /// Additional environment variables injected into the child process.
    pub env: Vec<(String, String)>,
    /// Scrollback line capacity for the primary screen buffer.
    pub scrollback_rows: usize,
    /// Whether interactive shells load user rc/profile dotfiles (`true` by default; `false` passes `--norc --noprofile`).
    pub load_shell_rc: bool,
}

impl InteractivePtyConfig {
    /// Creates an interactive shell configuration rooted at `cwd` with viewport `(cols, rows)`.
    #[must_use]
    pub fn shell(cwd: impl Into<PathBuf>, cols: u16, rows: u16) -> Self {
        Self {
            cwd: cwd.into(),
            cols: cols.max(MIN_COLS),
            rows: rows.max(MIN_ROWS),
            program: None,
            args: Vec::new(),
            env: Vec::new(),
            scrollback_rows: super::vt100_emulator::DEFAULT_VT100_SCROLLBACK_ROWS,
            load_shell_rc: true,
        }
    }

    /// Creates a configuration spawning an explicit `program` with `args` inside a live PTY.
    #[must_use]
    pub fn command(
        program: impl Into<String>,
        args: Vec<String>,
        cwd: impl Into<PathBuf>,
        cols: u16,
        rows: u16,
    ) -> Self {
        Self {
            cwd: cwd.into(),
            cols: cols.max(MIN_COLS),
            rows: rows.max(MIN_ROWS),
            program: Some(program.into()),
            args,
            env: Vec::new(),
            scrollback_rows: super::vt100_emulator::DEFAULT_VT100_SCROLLBACK_ROWS,
            load_shell_rc: false,
        }
    }

    /// Disables user shell rc/profile loading (`--norc --noprofile`) for deterministic test shells.
    #[must_use]
    pub const fn without_shell_rc(mut self) -> Self {
        self.load_shell_rc = false;
        self
    }
}

impl Default for InteractivePtyConfig {
    fn default() -> Self {
        let cwd = match std::env::current_dir() {
            Ok(dir) => dir,
            Err(err) => {
                tracing::debug!(error = %err, "InteractivePtyConfig::default current_dir fallback");
                PathBuf::from("/")
            }
        };
        Self::shell(cwd, DEFAULT_PTY_COLS, DEFAULT_PTY_ROWS)
    }
}

enum PtyWriter {
    #[cfg(unix)]
    UnixMaster(std::fs::File),
    #[cfg(not(unix))]
    PipedStdin(std::process::ChildStdin),
}

impl PtyWriter {
    fn write_all_and_flush(&mut self, bytes: &[u8]) -> Result<(), TerminalError> {
        if bytes.is_empty() {
            return Ok(());
        }
        match self {
            #[cfg(unix)]
            Self::UnixMaster(file) => {
                file.write_all(bytes)
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                file.flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))
            }
            #[cfg(not(unix))]
            Self::PipedStdin(stdin) => {
                stdin
                    .write_all(bytes)
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
                stdin
                    .flush()
                    .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn macos_pid_cwd(pid: libc::pid_t) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt as _;
    if pid <= 0 {
        return None;
    }
    let Ok(buf_size) = libc::c_int::try_from(size_of::<libc::proc_vnodepathinfo>()) else {
        return None;
    };
    // SAFETY: `proc_vnodepathinfo` is a plain C POD struct populated by `proc_pidinfo`.
    let mut info: libc::proc_vnodepathinfo = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is valid for `buf_size` writable bytes for `PROC_PIDVNODEPATHINFO`.
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDVNODEPATHINFO,
            0,
            (&raw mut info).cast::<libc::c_void>(),
            buf_size,
        )
    };
    if written <= 0 {
        return None;
    }
    let ptr = info.pvi_cdir.vip_path.as_ptr().cast::<u8>();
    let len = size_of_val(&info.pvi_cdir.vip_path);
    // SAFETY: `vip_path` is a contiguous initialized `[c_char; 1024]` (`[[c_char; 32]; 32]`).
    let flat = unsafe { std::slice::from_raw_parts(ptr, len) };
    let nul = flat.iter().position(|&b| b == 0).unwrap_or(flat.len());
    let path_bytes = flat.get(..nul).filter(|b| !b.is_empty())?;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(path_bytes)))
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
fn unix_pid_cwd(pid: libc::pid_t) -> Option<PathBuf> {
    if pid <= 0 {
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let proc_path = format!("/proc/{pid}/cwd");
        match std::fs::read_link(&proc_path) {
            Ok(resolved) => Some(resolved),
            Err(err) => {
                tracing::trace!(error = %err, proc_path, "pid cwd read_link note");
                None
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        macos_pid_cwd(pid)
    }
}

/// Live full-duplex interactive PTY session backed by a [`Vt100Emulator`] cell grid.
pub struct InteractivePtySession {
    emulator: Arc<Mutex<Vt100Emulator>>,
    latest_seq: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    alive_flag: Arc<AtomicBool>,
    writer: Arc<Mutex<PtyWriter>>,
    #[cfg(unix)]
    wake_writer: Mutex<Option<std::fs::File>>,
    child: Arc<Mutex<Child>>,
    child_pid: u32,
    cwd: PathBuf,
    registry: ProcessGroupRegistry,
    guard: Mutex<Option<ProcessGroupGuard>>,
    reader_thread: Mutex<Option<JoinHandle<()>>>,
    #[cfg(not(unix))]
    stderr_thread: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for InteractivePtySession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InteractivePtySession")
            .field("child_pid", &self.child_pid)
            .field("cwd", &self.cwd)
            .field("latest_seq", &self.latest_seq.load(Ordering::Acquire))
            .field("alive", &self.alive_flag.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

#[cfg(unix)]
pub(super) static PTY_FORK_CLOEXEC_LOCK: Mutex<()> = Mutex::new(());

#[cfg(unix)]
fn set_fd_cloexec(fd: libc::c_int) -> Result<(), TerminalError> {
    // SAFETY: `fd` is a valid open descriptor owned by this process.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return Err(TerminalError::ExecutionFailed(format!(
            "fcntl F_GETFD failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: `fd` is valid; setting `FD_CLOEXEC` prevents leaking master/pipe descriptors across `execve`.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
    if rc < 0 {
        return Err(TerminalError::ExecutionFailed(format!(
            "fcntl F_SETFD FD_CLOEXEC failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn set_fd_nonblock(fd: libc::c_int) -> Result<(), TerminalError> {
    // SAFETY: `fd` is a valid open descriptor owned by this process.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(TerminalError::ExecutionFailed(format!(
            "fcntl F_GETFL failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: `fd` is valid; `O_NONBLOCK` ensures shutdown wakeups never block.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    if rc < 0 {
        return Err(TerminalError::ExecutionFailed(format!(
            "fcntl F_SETFL O_NONBLOCK failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn create_wakeup_pipe() -> Result<(std::fs::File, std::fs::File), TerminalError> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let mut fds: [libc::c_int; 2] = [-1, -1];
    // SAFETY: `fds` is a valid 2-element stack array for `pipe(2)`.
    let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(TerminalError::ExecutionFailed(format!(
            "pipe failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: `pipe` succeeded and returned two fresh owned file descriptors.
    let read_owned = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    // SAFETY: `pipe` succeeded and returned two fresh owned file descriptors.
    let write_owned = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    set_fd_cloexec(read_owned.as_raw_fd())?;
    set_fd_cloexec(write_owned.as_raw_fd())?;
    set_fd_nonblock(read_owned.as_raw_fd())?;
    set_fd_nonblock(write_owned.as_raw_fd())?;
    Ok((
        std::fs::File::from(read_owned),
        std::fs::File::from(write_owned),
    ))
}

#[cfg(unix)]
fn configure_interactive_termios(slave_fd: libc::c_int) {
    // SAFETY: zeroed `libc::termios` is immediately populated by `tcgetattr`.
    let mut term: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: `slave_fd` is a valid open PTY slave descriptor and `term` is a valid out-pointer.
    if unsafe { libc::tcgetattr(slave_fd, &raw mut term) } != 0 {
        return;
    }
    term.c_iflag |= libc::ICRNL | libc::IXON;
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
    {
        term.c_iflag |= libc::IUTF8;
    }
    term.c_oflag |= libc::OPOST | libc::ONLCR;
    term.c_cflag |= libc::CREAD | libc::CS8;
    term.c_lflag |=
        libc::ISIG | libc::ICANON | libc::ECHO | libc::ECHOE | libc::ECHOK | libc::IEXTEN;
    // SAFETY: `slave_fd` is a valid open PTY slave descriptor and `term` is initialized.
    let rc = unsafe { libc::tcsetattr(slave_fd, libc::TCSANOW, &raw const term) };
    if rc != 0 {
        tracing::debug!(
            error = %std::io::Error::last_os_error(),
            "tcsetattr note on interactive PTY slave"
        );
    }
}

#[cfg(unix)]
fn extract_exit_status(status: std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    if let Some(code) = status.code() {
        code
    } else if let Some(sig) = status.signal() {
        SIGNAL_EXIT_OFFSET.saturating_add(sig)
    } else {
        FALLBACK_EXIT_CODE
    }
}

#[cfg(not(unix))]
fn extract_exit_status(status: std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(FALLBACK_EXIT_CODE)
}

#[cfg(unix)]
fn build_shell_flags(shell_path: &str, load_shell_rc: bool) -> Vec<String> {
    if !load_shell_rc && shell_path.ends_with("/bash") {
        vec![
            "--norc".to_owned(),
            "--noprofile".to_owned(),
            "-i".to_owned(),
        ]
    } else if !load_shell_rc && shell_path.ends_with("/zsh") {
        vec!["-f".to_owned(), "-i".to_owned()]
    } else {
        vec!["-i".to_owned()]
    }
}

fn resolve_default_shell(custom: Option<&str>, load_shell_rc: bool) -> (String, Vec<String>) {
    if let Some(prog) = custom {
        return (prog.to_owned(), Vec::new());
    }
    #[cfg(unix)]
    {
        match std::env::var(ENV_SHELL_KEY) {
            Ok(user_shell) => {
                let trimmed = user_shell.trim();
                if !trimmed.is_empty() && Path::new(trimmed).exists() {
                    return (
                        trimmed.to_owned(),
                        build_shell_flags(trimmed, load_shell_rc),
                    );
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "SHELL env unset; falling back to default shell");
            }
        }
        if Path::new(DEFAULT_INTERACTIVE_SHELL).exists() {
            (
                DEFAULT_INTERACTIVE_SHELL.to_owned(),
                build_shell_flags(DEFAULT_INTERACTIVE_SHELL, load_shell_rc),
            )
        } else {
            (FALLBACK_INTERACTIVE_SHELL.to_owned(), vec!["-i".to_owned()])
        }
    }
    #[cfg(not(unix))]
    {
        tracing::trace!(load_shell_rc, "non-Unix shell ignores load_shell_rc");
        (WIN_FALLBACK_SHELL.to_owned(), Vec::new())
    }
}

fn feed_and_reply(
    chunk: &[u8],
    emulator: &Arc<Mutex<Vt100Emulator>>,
    latest_seq: &Arc<AtomicU64>,
    writer: &Arc<Mutex<PtyWriter>>,
) {
    let (replies, seq) = {
        let mut emu = match emulator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let rep = emu.process(chunk);
        (rep, emu.seq())
    };
    latest_seq.store(seq, Ordering::Release);
    if !replies.is_empty() {
        let mut w = match writer.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Err(err) = w.write_all_and_flush(&replies) {
            tracing::trace!(error = %err, "PTY query reply write ended");
        }
    }
}

fn finalize_child_exit(
    child: &Arc<Mutex<Child>>,
    emulator: &Arc<Mutex<Vt100Emulator>>,
    latest_seq: &Arc<AtomicU64>,
    alive_flag: &Arc<AtomicBool>,
) {
    let code = {
        let mut ch = match child.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match ch.try_wait() {
            Ok(Some(st)) => extract_exit_status(st),
            Ok(None) => match ch.wait() {
                Ok(st) => extract_exit_status(st),
                Err(err) => {
                    tracing::debug!(error = %err, "interactive PTY child wait note");
                    FALLBACK_EXIT_CODE
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "interactive PTY child try_wait note");
                FALLBACK_EXIT_CODE
            }
        }
    };
    alive_flag.store(false, Ordering::Release);
    let seq = {
        let mut emu = match emulator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        emu.mark_exited(code);
        emu.seq()
    };
    latest_seq.store(seq, Ordering::Release);
}

#[cfg(unix)]
struct UnixReaderContext {
    reader: std::fs::File,
    wake_reader: std::fs::File,
    emulator: Arc<Mutex<Vt100Emulator>>,
    latest_seq: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    alive_flag: Arc<AtomicBool>,
    writer: Arc<Mutex<PtyWriter>>,
    child: Arc<Mutex<Child>>,
}

#[cfg(unix)]
fn spawn_unix_reader(rctx: UnixReaderContext) -> Result<JoinHandle<()>, TerminalError> {
    use std::os::fd::AsRawFd;
    std::thread::Builder::new()
        .name(READER_THREAD_NAME.to_owned())
        .spawn(move || {
            let UnixReaderContext {
                mut reader,
                wake_reader,
                emulator,
                latest_seq,
                stop_flag,
                alive_flag,
                writer,
                child,
            } = rctx;
            let mut buf = vec![0u8; PTY_READ_BUF_BYTES];
            let raw_fd = reader.as_raw_fd();
            let wake_fd = wake_reader.as_raw_fd();
            while !stop_flag.load(Ordering::Acquire) {
                let mut pfds = [
                    libc::pollfd {
                        fd: raw_fd,
                        events: libc::POLLIN | libc::POLLHUP | libc::POLLERR,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: wake_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                // SAFETY: `pfds` is a valid 2-element stack array referencing live `reader` and `wake_reader`.
                let rc = unsafe { libc::poll(pfds.as_mut_ptr(), 2, POLL_INFINITE_TIMEOUT) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break;
                }
                if (pfds[1].revents & libc::POLLIN) != 0 || stop_flag.load(Ordering::Acquire) {
                    break;
                }
                if (pfds[0].revents & libc::POLLIN) != 0 {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if let Some(slice) = buf.get(..n) {
                                feed_and_reply(slice, &emulator, &latest_seq, &writer);
                            }
                        }
                        Err(err)
                            if err.kind() == std::io::ErrorKind::Interrupted
                                || err.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(err) if err.raw_os_error() == Some(libc::EIO) => break,
                        Err(err) => {
                            tracing::debug!(error = %err, "interactive PTY master read closed");
                            break;
                        }
                    }
                } else if (pfds[0].revents & (libc::POLLHUP | libc::POLLERR)) != 0 {
                    break;
                }
            }
            drop(wake_reader);
            if stop_flag.load(Ordering::Acquire) {
                alive_flag.store(false, Ordering::Release);
            } else {
                finalize_child_exit(&child, &emulator, &latest_seq, &alive_flag);
            }
        })
        .map_err(|e| TerminalError::ExecutionFailed(format!("failed spawning PTY reader: {e}")))
}

struct PtySpawnContext {
    cols: u16,
    rows: u16,
    prog: String,
    full_args: Vec<String>,
    env: Vec<(String, String)>,
    work_cwd: PathBuf,
    emulator: Arc<Mutex<Vt100Emulator>>,
    latest_seq: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    alive_flag: Arc<AtomicBool>,
    registry: ProcessGroupRegistry,
}

/// `TIOCSCTTY` widened to the platform's `ioctl` request type: Apple's libc declares the constant as
/// `c_uint` while `ioctl` takes `c_ulong`; Linux/Android already declare matching types.
#[cfg(target_vendor = "apple")]
fn tiocsctty_request() -> libc::c_ulong {
    libc::c_ulong::from(libc::TIOCSCTTY)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
const fn tiocsctty_request() -> libc::Ioctl {
    libc::TIOCSCTTY
}

#[cfg(all(
    unix,
    not(any(target_vendor = "apple", target_os = "linux", target_os = "android"))
))]
const fn tiocsctty_request() -> libc::c_ulong {
    libc::TIOCSCTTY
}

#[cfg(unix)]
fn setup_session_controlling_tty() -> std::io::Result<()> {
    // SAFETY: `setsid` is an async-signal-safe POSIX syscall creating a new session.
    let sid_rc = unsafe { libc::setsid() };
    if sid_rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: fd `0` is the freshly dup2'd PTY slave; `TIOCSCTTY` attaches it as controlling terminal.
    let ctty_rc = unsafe { libc::ioctl(0, tiocsctty_request(), TIOCSCTTY_ARG) };
    if ctty_rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn spawn_unix_pty(ctx: PtySpawnContext) -> Result<InteractivePtySession, TerminalError> {
    use std::os::{
        fd::{FromRawFd, OwnedFd},
        unix::process::CommandExt,
    };

    let fork_guard = match PTY_FORK_CLOEXEC_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let mut master_fd: libc::c_int = -1;
    let mut slave_fd: libc::c_int = -1;
    let mut ws = libc::winsize {
        ws_row: ctx.rows,
        ws_col: ctx.cols,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: stack out-pointers are valid; null `name`/`termp` are permitted by `openpty(3)`.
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
    // SAFETY: `openpty` returned a fresh owned master descriptor.
    let master_owned = unsafe { OwnedFd::from_raw_fd(master_fd) };
    // SAFETY: `openpty` returned a fresh owned slave descriptor.
    let slave_owned = unsafe { OwnedFd::from_raw_fd(slave_fd) };
    set_fd_cloexec(master_fd)?;
    set_fd_cloexec(slave_fd)?;
    configure_interactive_termios(slave_fd);

    let (wake_reader, wake_writer) = create_wakeup_pipe()?;
    let slave_in = slave_owned
        .try_clone()
        .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
    let slave_out = slave_owned
        .try_clone()
        .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
    let slave_err = slave_owned;
    let reader_fd = master_owned
        .try_clone()
        .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;

    let mut cmd = Command::new(&ctx.prog);
    cmd.args(&ctx.full_args)
        .current_dir(&ctx.work_cwd)
        .env(ENV_TERM_KEY, ENV_TERM_VAL)
        .env(ENV_COLORTERM_KEY, ENV_COLORTERM_VAL)
        .env(ENV_COLUMNS_KEY, ctx.cols.to_string())
        .env(ENV_LINES_KEY, ctx.rows.to_string())
        .stdin(Stdio::from(slave_in))
        .stdout(Stdio::from(slave_out))
        .stderr(Stdio::from(slave_err));
    for (k, v) in &ctx.env {
        cmd.env(k, v);
    }
    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
    crate::tools::shell_env::apply_workspace_venv_to_std_command(&mut cmd, &ctx.work_cwd, None);
    // SAFETY: `setup_session_controlling_tty` invokes only async-signal-safe `setsid` and `ioctl`.
    unsafe {
        cmd.pre_exec(setup_session_controlling_tty);
    }

    let child_proc = cmd
        .spawn()
        .map_err(|e| TerminalError::ExecutionFailed(format!("spawn '{}' failed: {e}", ctx.prog)))?;
    drop(fork_guard);
    let child_pid = child_proc.id();
    let handle = ProcessGroupHandle::from_child_pid(child_pid);
    ctx.registry.register(handle.clone());
    ProcessGroupRegistry::global().register(handle);
    let guard = ProcessGroupGuard::new(Some(child_pid));

    let writer = Arc::new(Mutex::new(PtyWriter::UnixMaster(std::fs::File::from(
        master_owned,
    ))));
    let child = Arc::new(Mutex::new(child_proc));
    let reader_handle = spawn_unix_reader(UnixReaderContext {
        reader: std::fs::File::from(reader_fd),
        wake_reader,
        emulator: Arc::clone(&ctx.emulator),
        latest_seq: Arc::clone(&ctx.latest_seq),
        stop_flag: Arc::clone(&ctx.stop_flag),
        alive_flag: Arc::clone(&ctx.alive_flag),
        writer: Arc::clone(&writer),
        child: Arc::clone(&child),
    })?;

    Ok(InteractivePtySession {
        emulator: ctx.emulator,
        latest_seq: ctx.latest_seq,
        stop_flag: ctx.stop_flag,
        alive_flag: ctx.alive_flag,
        writer,
        wake_writer: Mutex::new(Some(wake_writer)),
        child,
        child_pid,
        cwd: ctx.work_cwd,
        registry: ctx.registry,
        guard: Mutex::new(Some(guard)),
        reader_thread: Mutex::new(Some(reader_handle)),
    })
}

#[cfg(not(unix))]
fn spawn_non_unix_pty(ctx: PtySpawnContext) -> Result<InteractivePtySession, TerminalError> {
    let clean_cwd = flm_config::security::strip_windows_verbatim(ctx.work_cwd.clone());
    let mut cmd = Command::new(&ctx.prog);
    cmd.args(&ctx.full_args)
        .current_dir(&clean_cwd)
        .env(ENV_TERM_KEY, ENV_TERM_VAL)
        .env(ENV_COLORTERM_KEY, ENV_COLORTERM_VAL)
        .env(ENV_COLUMNS_KEY, ctx.cols.to_string())
        .env(ENV_LINES_KEY, ctx.rows.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in &ctx.env {
        cmd.env(k, v);
    }
    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
    crate::tools::shell_env::apply_workspace_venv_to_std_command(&mut cmd, &clean_cwd, None);
    let mut child_proc = cmd
        .spawn()
        .map_err(|e| TerminalError::ExecutionFailed(format!("spawn '{}' failed: {e}", ctx.prog)))?;
    let child_pid = child_proc.id();
    let stdin = child_proc.stdin.take().ok_or_else(|| {
        TerminalError::ExecutionFailed("missing piped stdin on non-Unix PTY".to_owned())
    })?;
    let mut stdout = child_proc.stdout.take().ok_or_else(|| {
        TerminalError::ExecutionFailed("missing piped stdout on non-Unix PTY".to_owned())
    })?;
    let mut stderr = child_proc.stderr.take().ok_or_else(|| {
        TerminalError::ExecutionFailed("missing piped stderr on non-Unix PTY".to_owned())
    })?;
    let handle = ProcessGroupHandle::from_child_pid(child_pid);
    ctx.registry.register(handle.clone());
    ProcessGroupRegistry::global().register(handle);
    let guard = ProcessGroupGuard::new(Some(child_pid));
    let writer = Arc::new(Mutex::new(PtyWriter::PipedStdin(stdin)));
    let child = Arc::new(Mutex::new(child_proc));

    let err_emu = Arc::clone(&ctx.emulator);
    let err_seq = Arc::clone(&ctx.latest_seq);
    let err_stop = Arc::clone(&ctx.stop_flag);
    let err_writer = Arc::clone(&writer);
    let stderr_handle = std::thread::Builder::new()
        .name(STDERR_THREAD_NAME.to_owned())
        .spawn(move || {
            let mut buf = vec![0u8; PTY_READ_BUF_BYTES];
            while !err_stop.load(Ordering::Acquire) {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(slice) = buf.get(..n) {
                            feed_and_reply(slice, &err_emu, &err_seq, &err_writer);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "non-Unix PTY stderr closed");
                        break;
                    }
                }
            }
        })
        .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;

    let emu_c = Arc::clone(&ctx.emulator);
    let seq_c = Arc::clone(&ctx.latest_seq);
    let stop_c = Arc::clone(&ctx.stop_flag);
    let alive_c = Arc::clone(&ctx.alive_flag);
    let writer_c = Arc::clone(&writer);
    let child_c = Arc::clone(&child);
    let reader_handle = std::thread::Builder::new()
        .name(READER_THREAD_NAME.to_owned())
        .spawn(move || {
            let mut buf = vec![0u8; PTY_READ_BUF_BYTES];
            while !stop_c.load(Ordering::Acquire) {
                match stdout.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(slice) = buf.get(..n) {
                            feed_and_reply(slice, &emu_c, &seq_c, &writer_c);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "non-Unix PTY stdout closed");
                        break;
                    }
                }
            }
            if stop_c.load(Ordering::Acquire) {
                alive_c.store(false, Ordering::Release);
            } else {
                finalize_child_exit(&child_c, &emu_c, &seq_c, &alive_c);
            }
        })
        .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;

    Ok(InteractivePtySession {
        emulator: ctx.emulator,
        latest_seq: ctx.latest_seq,
        stop_flag: ctx.stop_flag,
        alive_flag: ctx.alive_flag,
        writer,
        child,
        child_pid,
        cwd: ctx.work_cwd,
        registry: ctx.registry,
        guard: Mutex::new(Some(guard)),
        reader_thread: Mutex::new(Some(reader_handle)),
        stderr_thread: Mutex::new(Some(stderr_handle)),
    })
}

impl InteractivePtySession {
    /// Spawns a live interactive PTY session using `config` and registers its process group in `registry`.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if allocating the kernel PTY or spawning the child process fails.
    pub fn spawn(
        config: InteractivePtyConfig,
        registry: ProcessGroupRegistry,
    ) -> Result<Self, TerminalError> {
        let cols = config.cols.max(MIN_COLS);
        let rows = config.rows.max(MIN_ROWS);
        let emulator = Arc::new(Mutex::new(Vt100Emulator::with_scrollback(
            cols,
            rows,
            config.scrollback_rows,
        )));
        let (prog, mut full_args) =
            resolve_default_shell(config.program.as_deref(), config.load_shell_rc);
        full_args.extend(config.args);
        let work_cwd = if config.cwd.exists() {
            config.cwd
        } else {
            match std::env::current_dir() {
                Ok(d) => d,
                Err(err) => {
                    tracing::debug!(error = %err, "fallback cwd in InteractivePtySession::spawn");
                    PathBuf::from("/")
                }
            }
        };
        let ctx = PtySpawnContext {
            cols,
            rows,
            prog,
            full_args,
            env: config.env,
            work_cwd,
            emulator,
            latest_seq: Arc::new(AtomicU64::new(1)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            alive_flag: Arc::new(AtomicBool::new(true)),
            registry,
        };
        #[cfg(unix)]
        {
            spawn_unix_pty(ctx)
        }
        #[cfg(not(unix))]
        {
            spawn_non_unix_pty(ctx)
        }
    }

    /// Convenience helper spawning an interactive shell at `cwd` with viewport `(cols, rows)`.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if spawning fails.
    pub fn spawn_shell(
        cwd: impl Into<PathBuf>,
        cols: u16,
        rows: u16,
        registry: ProcessGroupRegistry,
    ) -> Result<Self, TerminalError> {
        Self::spawn(InteractivePtyConfig::shell(cwd, cols, rows), registry)
    }

    /// Returns the OS PID of the session leader process.
    #[must_use]
    pub const fn child_pid(&self) -> u32 {
        self.child_pid
    }

    /// Returns `true` while the session leader process is still running.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.alive_flag.load(Ordering::Acquire)
    }

    /// Returns the initial working directory of the session.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Resolves the live foreground working directory via OS `/proc/<pid>/cwd`, `OSC 7`, or initial `cwd`.
    #[must_use]
    pub fn live_cwd(&self) -> PathBuf {
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
        {
            use std::os::fd::AsRawFd;
            let fg_pgrp = {
                let w = match self.writer.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                match &*w {
                    PtyWriter::UnixMaster(master) => {
                        let fd = master.as_raw_fd();
                        // SAFETY: `fd` is a valid open PTY master descriptor.
                        unsafe { libc::tcgetpgrp(fd) }
                    }
                }
            };
            if let Some(resolved) = unix_pid_cwd(fg_pgrp) {
                return resolved;
            }
            match libc::pid_t::try_from(self.child_pid) {
                Ok(child_pid) => {
                    if let Some(resolved) = unix_pid_cwd(child_pid) {
                        return resolved;
                    }
                }
                Err(err) => {
                    tracing::trace!(pid = self.child_pid, error = %err, "pid_t conversion note");
                }
            }
        }
        let osc_opt = {
            let emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            emu.osc_cwd().map(PathBuf::from)
        };
        osc_opt.unwrap_or_else(|| self.cwd.clone())
    }

    /// Returns the latest frame sequence number without acquiring the screen mutex.
    #[must_use]
    pub fn latest_seq(&self) -> u64 {
        self.latest_seq.load(Ordering::Acquire)
    }

    /// Writes raw bytes verbatim to the PTY master and snaps scrollback to live bottom.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if writing to the PTY fails.
    pub fn write_raw(&self, bytes: &[u8]) -> Result<(), TerminalError> {
        {
            let mut emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            emu.snap_to_bottom();
            self.latest_seq.store(emu.seq(), Ordering::Release);
        }
        let mut w = match self.writer.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        w.write_all_and_flush(bytes)
    }

    /// Encodes and delivers a structured [`Vt100InputEvent`] (`Key`, `Paste`, `Mouse`, `Scroll`, `Raw`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if writing encoded bytes to the PTY fails.
    pub fn dispatch_input(&self, event: &Vt100InputEvent) -> Result<usize, TerminalError> {
        let encoded = {
            let mut emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let bytes = emu.encode_input(event);
            self.latest_seq.store(emu.seq(), Ordering::Release);
            bytes
        };
        let len = encoded.len();
        if len > 0 {
            let mut w = match self.writer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            w.write_all_and_flush(&encoded)?;
        }
        Ok(len)
    }

    /// Resizes both the kernel PTY (`TIOCSWINSZ`, which atomically delivers `SIGWINCH` once on change)
    /// and the [`Vt100Emulator`] grid without injecting any text into the terminal stream.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if the `TIOCSWINSZ` ioctl fails.
    pub fn resize(&self, cols: u16, rows: u16) -> Result<(), TerminalError> {
        let safe_cols = cols.max(MIN_COLS);
        let safe_rows = rows.max(MIN_ROWS);
        let changed = {
            let mut emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let prev = emu.dimensions();
            emu.resize(safe_cols, safe_rows);
            self.latest_seq.store(emu.seq(), Ordering::Release);
            drop(emu);
            prev != (safe_cols, safe_rows)
        };
        if !changed {
            return Ok(());
        }
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let ws = libc::winsize {
                ws_row: safe_rows,
                ws_col: safe_cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            let w = match self.writer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            match &*w {
                PtyWriter::UnixMaster(master) => {
                    let fd = master.as_raw_fd();
                    // SAFETY: `fd` is a valid open PTY master descriptor and `ws` is initialized;
                    // the kernel automatically delivers a single `SIGWINCH` to `tcgetpgrp(fd)`.
                    let rc = unsafe { libc::ioctl(fd, libc::TIOCSWINSZ, &raw const ws) };
                    if rc != 0 {
                        return Err(TerminalError::ExecutionFailed(format!(
                            "TIOCSWINSZ failed: {}",
                            std::io::Error::last_os_error()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn enrich_snapshot_cwd(&self, mut snap: Vt100FrameSnapshot) -> Vt100FrameSnapshot {
        if snap.cwd.is_none() {
            snap.cwd = Some(self.live_cwd().to_string_lossy().into_owned());
        }
        snap
    }

    /// Captures a non-destructive [`Vt100FrameSnapshot`] enriched with the live foreground `cwd`.
    #[must_use]
    pub fn snapshot(&self) -> Vt100FrameSnapshot {
        let snap = {
            let emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            emu.snapshot()
        };
        self.enrich_snapshot_cwd(snap)
    }

    /// Captures a [`Vt100FrameSnapshot`] only if `seq > since_seq` (`O(1)` atomic fast path when idle),
    /// draining any one-shot `clipboard_osc52` event so subsequent frames do not re-send it.
    #[must_use]
    pub fn snapshot_if_newer(&self, since_seq: u64) -> Option<Vt100FrameSnapshot> {
        if self.latest_seq.load(Ordering::Acquire) <= since_seq {
            return None;
        }
        let snap = {
            let mut emu = match self.emulator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if emu.seq() <= since_seq {
                return None;
            }
            emu.take_snapshot()
        };
        Some(self.enrich_snapshot_cwd(snap))
    }

    /// Terminates the PTY session process group, wakes the `poll` reader via the self-pipe, and joins deterministically.
    pub fn shutdown(&self) {
        self.stop_flag.store(true, Ordering::Release);
        self.alive_flag.store(false, Ordering::Release);
        #[cfg(unix)]
        {
            let wake_opt = match self.wake_writer.lock() {
                Ok(mut g) => g.take(),
                Err(poisoned) => poisoned.into_inner().take(),
            };
            if let Some(mut wf) = wake_opt
                && let Err(err) = wf.write_all(WAKE_BYTE)
            {
                tracing::trace!(pid = self.child_pid, error = %err, "PTY wake pipe write note");
            }
        }
        let guard_opt = match self.guard.lock() {
            Ok(mut g) => g.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(mut g) = guard_opt {
            g.kill_group();
        }
        let unreg_local = self.registry.kill_and_unregister(self.child_pid);
        let unreg_global = ProcessGroupRegistry::global().kill_and_unregister(self.child_pid);
        tracing::trace!(
            pid = self.child_pid,
            unreg_local,
            unreg_global,
            "reaped interactive VT100 PTY process group"
        );
        {
            let mut ch = match self.child.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Err(err) = ch.kill() {
                tracing::trace!(pid = self.child_pid, error = %err, "interactive PTY kill note");
            }
            if let Err(err) = ch.wait() {
                tracing::trace!(pid = self.child_pid, error = %err, "interactive PTY wait note");
            }
        }
        let handle_opt = match self.reader_thread.lock() {
            Ok(mut g) => g.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(handle) = handle_opt
            && let Err(_panic) = handle.join()
        {
            tracing::warn!(
                pid = self.child_pid,
                "interactive PTY reader thread panicked on join"
            );
        }
        #[cfg(not(unix))]
        {
            let err_opt = match self.stderr_thread.lock() {
                Ok(mut g) => g.take(),
                Err(poisoned) => poisoned.into_inner().take(),
            };
            if let Some(handle) = err_opt
                && let Err(_panic) = handle.join()
            {
                tracing::warn!(pid = self.child_pid, "non-Unix PTY stderr thread panicked");
            }
        }
    }
}

impl Drop for InteractivePtySession {
    fn drop(&mut self) {
        self.shutdown();
    }
}
