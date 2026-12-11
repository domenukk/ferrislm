//! Sandboxed host shell terminal engine with directory, environment, Landlock/Seatbelt containment,
//! live streaming, and process-group cancellation (`L92.A.1`, `L71.C.2`, `L181.B`).

use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use flm_common::terminal::TerminalEngineKind;

use super::{
    TerminalEngine, TerminalEvent,
    block::{CommandBlockIdGenerator, TerminalCommandBlock, TerminalExecutionOrigin},
    completion::{TerminalCompletionResult, complete_terminal_input},
    error::{TerminalError, validate_terminal_cwd_path},
    slicer::TerminalTracebackSlicer,
};
use crate::{
    process_group::ProcessGroupHandle,
    rust_diagnostics::{
        DEFAULT_CARGO_BUILD_JOBS, DEFAULT_CARGO_DEBUG_ZERO, DEFAULT_RUST_TEST_THREADS,
        ENV_CARGO_BUILD_JOBS, ENV_CARGO_PROFILE_DEV_DEBUG, ENV_CARGO_PROFILE_TEST_DEBUG,
        ENV_RUST_TEST_THREADS, apply_safe_cargo_env_std,
    },
};

pub(super) const CWD_SENTINEL: &str = "__FLM_TERM_PWD__:";
pub(super) const ENV_SENTINEL: &str = "__FLM_TERM_ENV__:";
const DEFAULT_SHELL_PROGRAM: &str = "sh";
pub(super) const ARG_COMMAND_FLAG: &str = "-c";
#[cfg(windows)]
const WINDOWS_CMD_PROGRAM: &str = "cmd.exe";
#[cfg(windows)]
const WINDOWS_CMD_DELAYED_EXPANSION_FLAG: &str = "/V:ON";
#[cfg(windows)]
const WINDOWS_CMD_EXEC_FLAG: &str = "/C";
const EXIT_CODE_SIGINT: i32 = 130;
#[cfg(unix)]
const EXIT_CODE_SIGNAL_BASE: i32 = 128;
const EXIT_CODE_FALLBACK_ERR: i32 = 1;
const NO_ACTIVE_PGID: i32 = 0;
const NO_ACTIVE_PID: u32 = 0;

/// Thread-safe handle allowing callers to interrupt an in-flight shell or PTY command
/// without acquiring a mutable borrow on the owning [`TerminalEngine`].
#[derive(Debug, Clone, Default)]
pub struct EngineInterruptHandle {
    cancel_flag: Arc<AtomicBool>,
    active_pid: Arc<AtomicU32>,
}

impl EngineInterruptHandle {
    /// Creates a new idle [`EngineInterruptHandle`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the cancellation flag before launching a new command.
    pub fn reset(&self) {
        self.cancel_flag.store(false, Ordering::SeqCst);
    }

    /// Records the currently running child process-group leader PID (`0` when idle).
    pub fn set_active_pid(&self, pid: u32) {
        self.active_pid.store(pid, Ordering::SeqCst);
    }

    /// Returns `true` if cancellation has been requested for the in-flight command.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::SeqCst)
    }

    /// Signals cancellation and terminates any active child process group immediately.
    ///
    /// Returns `true` if an active process group was signalled.
    #[must_use]
    pub fn interrupt(&self) -> bool {
        self.cancel_flag.store(true, Ordering::SeqCst);
        let pid = self.active_pid.swap(NO_ACTIVE_PID, Ordering::SeqCst);
        if pid != NO_ACTIVE_PID {
            return ProcessGroupHandle::from_child_pid(pid).terminate_group();
        }
        false
    }
}

type ShellChunkCallback<'a> = &'a mut dyn FnMut(bool, &str);

/// Thread-safe out-of-band cancellation handle for [`SandboxedShellEngine`] (`L181.B`).
#[derive(Debug, Clone)]
pub struct SandboxedShellControl {
    active_pgid: Arc<AtomicI32>,
    interrupted: Arc<AtomicBool>,
    in_flight: Arc<AtomicBool>,
}

impl Default for SandboxedShellControl {
    fn default() -> Self {
        Self {
            active_pgid: Arc::new(AtomicI32::new(NO_ACTIVE_PGID)),
            interrupted: Arc::new(AtomicBool::new(false)),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl SandboxedShellControl {
    fn begin_command(&self) {
        self.interrupted.store(false, Ordering::Release);
        self.active_pgid.store(NO_ACTIVE_PGID, Ordering::Release);
        self.in_flight.store(true, Ordering::Release);
    }

    fn set_pgid(&self, pgid: i32) {
        self.active_pgid.store(pgid, Ordering::Release);
        if self.interrupted.load(Ordering::Acquire) {
            let sent = Self::send_sigint_to_pgid(pgid);
            tracing::trace!(
                pgid,
                sent,
                "applied deferred interrupt to newly spawned shell"
            );
        }
    }

    fn clear_pgid(&self) {
        self.active_pgid.store(NO_ACTIVE_PGID, Ordering::Release);
        self.in_flight.store(false, Ordering::Release);
    }

    fn was_interrupted(&self) -> bool {
        self.interrupted.load(Ordering::Acquire)
    }

    #[cfg(unix)]
    fn send_sigint_to_pgid(pgid: i32) -> bool {
        if pgid > NO_ACTIVE_PGID {
            let nix_pgid = nix::unistd::Pid::from_raw(pgid);
            return nix::sys::signal::killpg(nix_pgid, nix::sys::signal::Signal::SIGINT).is_ok();
        }
        false
    }

    #[cfg(windows)]
    fn terminate_windows_pgid(pgid: i32) -> bool {
        if pgid <= NO_ACTIVE_PGID {
            return false;
        }
        match u32::try_from(pgid) {
            Ok(target) => crate::subagents::win32_process::terminate_process_tree(target),
            Err(err) => {
                tracing::debug!(pgid, %err, "failed to convert positive pgid to Windows pid");
                false
            }
        }
    }

    #[cfg(windows)]
    fn send_sigint_to_pgid(pgid: i32) -> bool {
        Self::terminate_windows_pgid(pgid)
    }

    #[cfg(not(any(unix, windows)))]
    const fn send_sigint_to_pgid(_pgid: i32) -> bool {
        false
    }

    /// Sends an immediate `SIGINT` (`Ctrl+C`) to any in-flight subprocess group (`L181.B`).
    #[must_use]
    pub fn interrupt_live(&self) -> bool {
        self.interrupted.store(true, Ordering::Release);
        let pgid = self.active_pgid.load(Ordering::Acquire);
        if Self::send_sigint_to_pgid(pgid) {
            return true;
        }
        self.in_flight.load(Ordering::Acquire)
    }

    /// Terminates and reaps any in-flight subprocess group for non-blocking `close()` (`L181.B`).
    #[must_use]
    pub fn terminate_live(&self) -> bool {
        self.interrupted.store(true, Ordering::Release);
        #[cfg(unix)]
        {
            let pgid = self.active_pgid.swap(NO_ACTIVE_PGID, Ordering::AcqRel);
            if pgid > NO_ACTIVE_PGID {
                crate::ownership::reap_process_group_graceful(
                    pgid,
                    crate::process_group::DEFAULT_PROCESS_GROUP_GRACE,
                );
                return true;
            }
            false
        }
        #[cfg(windows)]
        {
            let pgid = self.active_pgid.swap(NO_ACTIVE_PGID, Ordering::AcqRel);
            Self::terminate_windows_pgid(pgid)
        }
        #[cfg(not(any(unix, windows)))]
        {
            self.active_pgid.store(NO_ACTIVE_PGID, Ordering::Release);
            false
        }
    }
}

/// Workspace-contained shell execution engine (`L92.A.1`, `L181.B`).
#[derive(Debug)]
pub struct SandboxedShellEngine {
    workspace_root: PathBuf,
    cwd: PathBuf,
    enforce_kernel_sandbox: bool,
    interrupt: EngineInterruptHandle,
    env_vars: BTreeMap<String, String>,
    control: SandboxedShellControl,
    id_gen: CommandBlockIdGenerator,
    output_stream: Vec<u8>,
    events: Vec<TerminalEvent>,
}

impl SandboxedShellEngine {
    /// Creates a new [`SandboxedShellEngine`] running directly in `cwd` (zero shell `cd`, `L181.B`).
    #[must_use]
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        let initial = cwd.into();
        let canonical = match flm_config::security::canonicalize_clean(&initial) {
            Ok(c) => c,
            Err(err) => {
                tracing::debug!(
                    path = %initial.display(),
                    error = %err,
                    "using non-canonical root for SandboxedShellEngine"
                );
                initial
            }
        };
        let mut env_vars = BTreeMap::new();
        env_vars.insert(
            ENV_CARGO_BUILD_JOBS.to_owned(),
            DEFAULT_CARGO_BUILD_JOBS.to_owned(),
        );
        env_vars.insert(
            ENV_CARGO_PROFILE_DEV_DEBUG.to_owned(),
            DEFAULT_CARGO_DEBUG_ZERO.to_owned(),
        );
        env_vars.insert(
            ENV_CARGO_PROFILE_TEST_DEBUG.to_owned(),
            DEFAULT_CARGO_DEBUG_ZERO.to_owned(),
        );
        env_vars.insert(
            ENV_RUST_TEST_THREADS.to_owned(),
            DEFAULT_RUST_TEST_THREADS.to_owned(),
        );
        Self {
            workspace_root: canonical.clone(),
            cwd: canonical,
            enforce_kernel_sandbox: false,
            interrupt: EngineInterruptHandle::new(),
            env_vars,
            control: SandboxedShellControl::default(),
            id_gen: CommandBlockIdGenerator::new(),
            output_stream: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Returns a cloneable [`SandboxedShellControl`] for atomic `Ctrl+C` and teardown (`L181.B`).
    #[must_use]
    pub fn live_control(&self) -> SandboxedShellControl {
        self.control.clone()
    }

    /// Creates a [`SandboxedShellEngine`] with OS kernel filesystem containment (Linux Landlock /
    /// macOS Seatbelt) restricting writes to `workspace_root` and its ephemeral turn temp dir.
    #[must_use]
    pub fn with_kernel_containment(workspace_root: impl Into<PathBuf>) -> Self {
        let mut eng = Self::new(workspace_root);
        eng.enforce_kernel_sandbox = true;
        eng
    }

    /// Returns a cloneable [`EngineInterruptHandle`] that can cancel in-flight commands from another thread.
    #[must_use]
    pub fn interrupt_handle(&self) -> EngineInterruptHandle {
        self.interrupt.clone()
    }

    /// Returns the workspace root path governed by this engine.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Borrows the current working directory path.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Borrows the persisted session environment variables.
    #[must_use]
    pub const fn env_vars(&self) -> &BTreeMap<String, String> {
        &self.env_vars
    }

    /// Fallibly updates the active working directory directly without shell interpolation,
    /// rejecting `\0`, `\r`, `\n`, and non-directory paths (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `cwd` is empty, contains `\0`/`\r`/`\n`, or is not a directory.
    pub fn try_set_cwd(&mut self, cwd: impl AsRef<Path>) -> Result<PathBuf, TerminalError> {
        let target = cwd.as_ref();
        validate_terminal_cwd_path(target)?;
        if target.as_os_str().is_empty() {
            return Err(TerminalError::InvalidCwd(
                "terminal working directory must not be empty".to_owned(),
            ));
        }
        let meta = std::fs::metadata(target).map_err(|err| {
            TerminalError::InvalidCwd(format!(
                "directory '{}' is inaccessible: {err}",
                target.display()
            ))
        })?;
        if !meta.is_dir() {
            return Err(TerminalError::InvalidCwd(format!(
                "'{}' is not a directory",
                target.display()
            )));
        }
        let next = target.to_path_buf();
        self.cwd.clone_from(&next);
        Ok(next)
    }

    /// Updates the active working directory directly without shell interpolation (`L181.B`).
    ///
    /// Leaves [`Self::cwd`] unchanged if `cwd` contains `\0`, `\r`, or `\n`.
    pub fn set_cwd(&mut self, cwd: impl Into<PathBuf>) {
        let next = cwd.into();
        if let Err(err) = validate_terminal_cwd_path(&next) {
            tracing::debug!(error = %err, "SandboxedShellEngine::set_cwd rejected control character in path");
            return;
        }
        self.cwd = next;
    }

    fn spawn_wrapped_shell(&self, command: &str) -> Result<std::process::Child, TerminalError> {
        validate_terminal_cwd_path(&self.cwd)?;
        let mut cmd =
            build_sandboxed_shell_command(&self.workspace_root, &self.cwd, &self.env_vars, command);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        #[cfg(all(unix, feature = "tool-shell", not(target_arch = "wasm32")))]
        if self.enforce_kernel_sandbox {
            maybe_attach_kernel_containment(&mut cmd, &self.workspace_root);
        }
        let child = cmd
            .spawn()
            .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
        let child_pid = child.id();
        #[cfg(windows)]
        crate::subagents::win32_process::attach_job_object(child_pid);
        self.interrupt.set_active_pid(child_pid);
        match i32::try_from(child_pid) {
            Ok(pgid) => self.control.set_pgid(pgid),
            Err(overflow) => {
                tracing::warn!(
                    pid = child_pid,
                    error = %overflow,
                    "SandboxedShellEngine child PID exceeded i32::MAX"
                );
            }
        }
        if self.interrupt.is_cancelled() {
            let _terminated = ProcessGroupHandle::from_child_pid(child_pid).terminate_group();
        }
        Ok(child)
    }

    fn apply_shell_trailer_and_cwd(&mut self, raw_stdout: &str) -> Result<Vec<u8>, TerminalError> {
        let sentinel_pattern = format!("\n{CWD_SENTINEL}");
        let (raw_command_stdout, trailer) = if let Some(pos) = raw_stdout.rfind(&sentinel_pattern) {
            (&raw_stdout[..pos], &raw_stdout[pos + 1..])
        } else if let Some(pos) = raw_stdout.find(CWD_SENTINEL) {
            (&raw_stdout[..pos], &raw_stdout[pos..])
        } else {
            (raw_stdout, "")
        };

        let mut detected_cwd: Option<PathBuf> = None;
        for line in trailer.lines() {
            if let Some(pwd_str) = line.strip_prefix(CWD_SENTINEL) {
                let clean = pwd_str.trim();
                if !clean.is_empty() {
                    detected_cwd = Some(flm_config::security::normalize_shell_path(clean));
                }
            } else if let Some(env_spec) = line.strip_prefix(ENV_SENTINEL)
                && let Some((raw_k, raw_v)) = env_spec.trim().split_once('=')
            {
                let key = raw_k.trim();
                let val = raw_v.trim().trim_matches('\'').trim_matches('"');
                if !key.is_empty()
                    && !matches!(key, "PWD" | "OLDPWD" | "SHLVL" | "_")
                    && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    self.env_vars.insert(key.to_owned(), val.to_owned());
                }
            }
        }

        let stdout_bytes = raw_command_stdout.as_bytes().to_vec();

        if let Some(new_cwd) = detected_cwd
            && new_cwd != self.cwd
            && validate_terminal_cwd_path(&new_cwd).is_ok()
            && new_cwd.exists()
        {
            if self.enforce_kernel_sandbox {
                match flm_config::security::canonicalize_clean(&new_cwd) {
                    Ok(resolved) => {
                        if !resolved.starts_with(&self.workspace_root) {
                            return Err(TerminalError::ExecutionFailed(format!(
                                "working directory '{}' escapes workspace root '{}'",
                                resolved.display(),
                                self.workspace_root.display()
                            )));
                        }
                        self.events.push(TerminalEvent::CwdChanged {
                            new_cwd: resolved.clone(),
                        });
                        self.cwd = resolved;
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            path = %new_cwd.display(),
                            "failed canonicalizing sandboxed cwd change"
                        );
                    }
                }
            } else {
                self.events.push(TerminalEvent::CwdChanged {
                    new_cwd: new_cwd.clone(),
                });
                self.cwd = new_cwd;
            }
        }

        Ok(stdout_bytes)
    }

    fn exec_internal(
        &mut self,
        command: &str,
        mut on_chunk: Option<ShellChunkCallback<'_>>,
    ) -> Result<TerminalCommandBlock, TerminalError> {
        let block_id = self.id_gen.allocate_next();
        let start_time = Instant::now();
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| match u64::try_from(d.as_millis()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "Epoch millis overflowed u64 in SandboxedShellEngine::exec");
                    u64::MAX
                }
            });

        self.control.begin_command();
        self.interrupt.reset();
        let mut child = self.spawn_wrapped_shell(command)?;

        #[cfg(not(target_arch = "wasm32"))]
        let stderr_handle = child.stderr.take().map(|pipe| {
            std::thread::spawn(move || {
                let mut reader = BufReader::new(pipe);
                let mut bytes = Vec::new();
                let mut line = Vec::new();
                loop {
                    line.clear();
                    match reader.read_until(b'\n', &mut line) {
                        Ok(0) => break,
                        Ok(_) => bytes.extend_from_slice(&line),
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(err) => {
                            tracing::trace!(error = %err, "SandboxedShellEngine stderr read stopped");
                            break;
                        }
                    }
                }
                bytes
            })
        });
        #[cfg(target_arch = "wasm32")]
        let stderr_bytes_wasm: Vec<u8> = {
            let _taken = child.stderr.take().is_some();
            Vec::new()
        };

        let mut raw_stdout_bytes = Vec::new();
        let mut saw_trailer = false;
        if let Some(stdout_pipe) = child.stdout.take() {
            let mut reader = BufReader::new(stdout_pipe);
            let mut line_buf = Vec::new();
            loop {
                line_buf.clear();
                match reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        let line_text = String::from_utf8_lossy(&line_buf);
                        if line_text.starts_with(CWD_SENTINEL)
                            || line_text.starts_with(ENV_SENTINEL)
                        {
                            saw_trailer = true;
                        }
                        if !saw_trailer
                            && !line_text.is_empty()
                            && let Some(ref mut cb) = on_chunk
                        {
                            cb(false, &line_text);
                        }
                        raw_stdout_bytes.extend_from_slice(&line_buf);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(err) => {
                        tracing::debug!(error = %err, "SandboxedShellEngine stdout read stopped");
                        break;
                    }
                }
            }
        }

        let status = child
            .wait()
            .map_err(|e| TerminalError::ExecutionFailed(e.to_string()))?;
        self.control.clear_pgid();
        self.interrupt.set_active_pid(NO_ACTIVE_PID);

        #[cfg(not(target_arch = "wasm32"))]
        let stderr_bytes: Vec<u8> = match stderr_handle {
            Some(handle) => match handle.join() {
                Ok(b) => b,
                Err(_panic) => {
                    tracing::warn!("SandboxedShellEngine stderr reader thread panicked");
                    Vec::new()
                }
            },
            None => Vec::new(),
        };
        #[cfg(target_arch = "wasm32")]
        let stderr_bytes = stderr_bytes_wasm;

        if !stderr_bytes.is_empty()
            && let Some(cb) = on_chunk
        {
            cb(true, &String::from_utf8_lossy(&stderr_bytes));
        }

        let duration_ms = match u64::try_from(start_time.elapsed().as_millis()) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "Elapsed millis overflowed u64 in SandboxedShellEngine::exec");
                u64::MAX
            }
        };

        let raw_stdout = String::from_utf8_lossy(&raw_stdout_bytes);
        let stdout_bytes = self.apply_shell_trailer_and_cwd(&raw_stdout)?;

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

        let exit_code = if self.interrupt.is_cancelled() {
            EXIT_CODE_SIGINT
        } else {
            resolve_exit_status(status, self.control.was_interrupted())
        };
        self.events.push(TerminalEvent::Exit { exit_code });

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&stdout_bytes),
            String::from_utf8_lossy(&stderr_bytes)
        );
        let diagnostics = TerminalTracebackSlicer::slice(&combined);

        Ok(TerminalCommandBlock::new(
            block_id,
            TerminalEngineKind::SandboxedShell,
            command,
            TerminalExecutionOrigin::UserInteractive,
            (started_at, duration_ms),
            (stdout_bytes, stderr_bytes),
            (Some(exit_code), diagnostics),
        ))
    }
}

fn resolve_exit_status(status: std::process::ExitStatus, interrupted: bool) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return EXIT_CODE_SIGNAL_BASE.saturating_add(sig);
        }
    }
    if interrupted {
        EXIT_CODE_SIGINT
    } else {
        EXIT_CODE_FALLBACK_ERR
    }
}

impl Default for SandboxedShellEngine {
    fn default() -> Self {
        let initial_dir = match std::env::current_dir() {
            Ok(dir) => dir,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to get current_dir in SandboxedShellEngine::default");
                PathBuf::from("/")
            }
        };
        Self::new(initial_dir)
    }
}

#[cfg(all(unix, feature = "tool-shell", not(target_arch = "wasm32")))]
fn maybe_attach_kernel_containment(cmd: &mut Command, workspace_root: &Path) {
    use std::os::unix::process::CommandExt;

    use crate::tools::shell_sandbox::{ProcessSandboxConfig, SandboxPolicy};

    let cfg = ProcessSandboxConfig::from_workspace_root(workspace_root);
    match cfg.prepare(SandboxPolicy::WarnUnconfined) {
        Ok(prepared) => {
            let (kernel_opt, warning_opt) = prepared.into_parts();
            if let Some(warning) = warning_opt {
                tracing::debug!(?warning, "SandboxedShellEngine containment note");
            }
            if let Some(kernel) = kernel_opt {
                // SAFETY: `KernelContainment::apply_in_child` is explicitly async-signal-safe
                // (issues only raw `prctl` + `landlock_restrict_self` / `sandbox_init` syscalls).
                unsafe {
                    cmd.pre_exec(move || kernel.apply_in_child());
                }
            }
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                root = %workspace_root.display(),
                "SandboxedShellEngine kernel containment setup skipped"
            );
        }
    }
}

#[cfg(windows)]
fn has_windows_posix_sh() -> bool {
    use std::sync::OnceLock;
    static HAS_SH: OnceLock<bool> = OnceLock::new();
    *HAS_SH.get_or_init(|| {
        match Command::new(DEFAULT_SHELL_PROGRAM)
            .args([ARG_COMMAND_FLAG, "true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            Ok(status) => status.success(),
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "POSIX sh unavailable on Windows; falling back to cmd.exe in SandboxedShellEngine"
                );
                false
            }
        }
    })
}

fn build_sandboxed_shell_command(
    workspace_root: &Path,
    cwd: &Path,
    env_vars: &BTreeMap<String, String>,
    command: &str,
) -> Command {
    #[cfg(windows)]
    if !has_windows_posix_sh() {
        let wrapped = format!(
            "({command}) & set __flm_ec=!ERRORLEVEL! & echo. & echo {CWD_SENTINEL}!CD! & exit /B !__flm_ec!"
        );
        let mut cmd = Command::new(WINDOWS_CMD_PROGRAM);
        apply_safe_cargo_env_std(&mut cmd, Some(cwd));
        for (k, v) in env_vars {
            cmd.env(k, v);
        }
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        {
            let venv_root = crate::tools::shell_env::resolve_venv_workspace_root(
                Some(cwd),
                Some(workspace_root),
            )
            .unwrap_or(workspace_root);
            crate::tools::shell_env::apply_workspace_venv_to_std_command(
                &mut cmd,
                venv_root,
                Some(env_vars),
            );
        }
        cmd.args([
            WINDOWS_CMD_DELAYED_EXPANSION_FLAG,
            WINDOWS_CMD_EXEC_FLAG,
            &wrapped,
        ])
        .current_dir(cwd);
        return cmd;
    }

    #[cfg(windows)]
    let pwd_expr = "$(command pwd -W 2>/dev/null || pwd)";
    #[cfg(not(windows))]
    let pwd_expr = "$(pwd)";
    let wrapped = format!(
        "{command}\n__flm_ec=$?\nprintf '\\n{CWD_SENTINEL}%s\\n' \"{pwd_expr}\"\nexport -p | sed 's/^export /{ENV_SENTINEL}/'\nexit $__flm_ec"
    );
    let mut cmd = Command::new(DEFAULT_SHELL_PROGRAM);
    apply_safe_cargo_env_std(&mut cmd, Some(cwd));
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
    {
        let venv_root =
            crate::tools::shell_env::resolve_venv_workspace_root(Some(cwd), Some(workspace_root))
                .unwrap_or(workspace_root);
        crate::tools::shell_env::apply_workspace_venv_to_std_command(
            &mut cmd,
            venv_root,
            Some(env_vars),
        );
    }
    #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
    tracing::trace!(workspace = %workspace_root.display(), "venv lookup disabled for this target");
    cmd.arg(ARG_COMMAND_FLAG).arg(&wrapped).current_dir(cwd);
    cmd
}

impl TerminalEngine for SandboxedShellEngine {
    fn engine_kind(&self) -> TerminalEngineKind {
        TerminalEngineKind::SandboxedShell
    }

    fn init(&mut self) -> Result<(), TerminalError> {
        self.output_stream.clear();
        self.events.clear();
        Ok(())
    }

    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        self.exec_internal(command, None)
    }

    fn exec_streaming(
        &mut self,
        command: &str,
        on_chunk: &mut dyn FnMut(bool, &str),
    ) -> Result<TerminalCommandBlock, TerminalError> {
        self.exec_internal(command, Some(on_chunk))
    }

    fn set_cwd(&mut self, cwd: &Path) {
        self.cwd = cwd.to_path_buf();
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(self.cwd.clone())
    }

    fn stream_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.output_stream)
    }

    fn send_input(&mut self, input: &str) -> Result<(), TerminalError> {
        if input.contains('\u{3}') {
            let _sent = self.control.interrupt_live();
            return Ok(());
        }
        self.output_stream.extend_from_slice(input.as_bytes());
        Ok(())
    }

    fn kill(&mut self) -> Result<(), TerminalError> {
        let killed = self.control.terminate_live();
        let signalled = self.interrupt.interrupt();
        tracing::trace!(killed, signalled, "SandboxedShellEngine::kill invoked");
        Ok(())
    }

    fn drain_events(&mut self) -> Vec<TerminalEvent> {
        std::mem::take(&mut self.events)
    }

    fn complete_session_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> TerminalCompletionResult {
        let root_str = self.workspace_root.to_string_lossy();
        let root_norm = match flm_box::normalize_vfs_path(flm_box::ROOT_SLASH, &root_str) {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(error = %err, "normalize root in SandboxedShellEngine completion");
                root_str.into_owned()
            }
        };
        let cwd_str = self.cwd.to_string_lossy();
        let cwd_norm = match flm_box::normalize_vfs_path(&root_norm, &cwd_str) {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(error = %err, "normalize cwd in SandboxedShellEngine completion");
                cwd_str.into_owned()
            }
        };
        let vfs = flm_box::OsBoxVfs::with_virtual_root(&root_norm, &root_norm);
        let mut env = flm_box::BoxEnv::new(&cwd_norm);
        for (k, v) in &self.env_vars {
            env.set_var(k, v);
        }
        complete_terminal_input(
            TerminalEngineKind::SandboxedShell,
            line,
            cursor_byte_pos,
            Some(&vfs),
            Some(&env),
            &BTreeMap::new(),
        )
    }

    fn sync_cwd(&mut self, cwd: &Path) {
        self.set_cwd(cwd.to_path_buf());
    }
}
