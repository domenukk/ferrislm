#![forbid(unsafe_code)]
//! POSIX Job Control (`Ctrl+Z` `SIGTSTP`, `jobs`, `fg`, `bg`, `kill`, `&`) for `flm-box` (`L116.B.1`).

use serde::{Deserialize, Serialize};

/// Lifecycle state of a shell job in [`ShellJobTable`] (`L116.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShellJobState {
    /// Currently running in the background (`&` or `bg`).
    Running,
    /// Suspended via `Ctrl+Z` (`SIGTSTP`) or `kill -STOP`.
    Stopped,
    /// Completed with an exit code.
    Done(i32),
    /// Terminated by a signal (e.g. `SIGINT` / `SIGKILL`).
    Terminated(String),
}

impl ShellJobState {
    /// Human-readable status label matching bash/zsh `jobs` output.
    #[must_use]
    pub const fn label(&self) -> &str {
        match self {
            Self::Running => "Running",
            Self::Stopped => "Stopped",
            Self::Done(0) => "Done",
            Self::Done(_) => "Exit",
            Self::Terminated(sig) => sig.as_str(),
        }
    }
}

/// Entry representing a background or suspended job inside [`ShellJobTable`] (`L116.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellJobEntry {
    /// 1-based job number (`%1`, `%2`, ...).
    pub job_id: usize,
    /// Synthetic in-process PID (`1000 + job_id`).
    pub pid: u32,
    /// Original command line string.
    pub command: String,
    /// Current state (`Running`, `Stopped`, `Done`, `Terminated`).
    pub state: ShellJobState,
    /// Buffered stdout produced while running or before suspension.
    pub stdout: String,
    /// Buffered stderr produced while running or before suspension.
    pub stderr: String,
}

/// Interactive POSIX job table attached to [`crate::BoxEnv`] (`L116.B.1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShellJobTable {
    jobs: Vec<ShellJobEntry>,
    next_job_id: usize,
    current_job_id: Option<usize>,
    last_foreground_command: Option<String>,
}

impl ShellJobTable {
    /// Create a new empty [`ShellJobTable`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            jobs: Vec::new(),
            next_job_id: 1,
            current_job_id: None,
            last_foreground_command: None,
        }
    }

    /// Record the command currently executing in the foreground so `Ctrl+Z` can suspend it.
    pub fn set_foreground_command(&mut self, cmd: impl Into<String>) {
        self.last_foreground_command = Some(cmd.into());
    }

    /// Spawn or register a job in `state`, returning `(job_id, pid)`.
    pub fn spawn_job(
        &mut self,
        command: impl Into<String>,
        state: ShellJobState,
        stdout: String,
        stderr: String,
    ) -> (usize, u32) {
        let job_id = if self.next_job_id == 0 {
            1
        } else {
            self.next_job_id
        };
        self.next_job_id = job_id.saturating_add(1);
        let pid = 1000_u32.saturating_add(u32::try_from(job_id).unwrap_or(1));
        self.current_job_id = Some(job_id);
        self.jobs.push(ShellJobEntry {
            job_id,
            pid,
            command: command.into(),
            state,
            stdout,
            stderr,
        });
        (job_id, pid)
    }

    /// Handle `Ctrl+Z` (`SIGTSTP`): suspends the active/last foreground command or running job into `ShellJobState::Stopped`.
    pub fn suspend_foreground_or_latest(
        &mut self,
        cmd_hint: Option<&str>,
    ) -> Option<ShellJobEntry> {
        if let Some(running) = self
            .jobs
            .iter_mut()
            .rev()
            .find(|j| j.state == ShellJobState::Running)
        {
            running.state = ShellJobState::Stopped;
            self.current_job_id = Some(running.job_id);
            return Some(running.clone());
        }
        let cmd = cmd_hint
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| self.last_foreground_command.clone())
            .unwrap_or_else(|| "sh (interactive)".to_owned());
        let (job_id, _) = self.spawn_job(cmd, ShellJobState::Stopped, String::new(), String::new());
        self.get_job(job_id).cloned()
    }

    /// Look up a job by 1-based `job_id`.
    #[must_use]
    pub fn get_job(&self, job_id: usize) -> Option<&ShellJobEntry> {
        self.jobs.iter().find(|j| j.job_id == job_id)
    }

    /// Parse a job spec (`"%1"`, `"1"`, `"%+"`, `"%%"`, or `None` for current job) into a `job_id`.
    #[must_use]
    pub fn resolve_job_spec(&self, spec: Option<&str>) -> Option<usize> {
        match spec.map(str::trim) {
            None | Some("" | "%" | "%%" | "%+") => self
                .current_job_id
                .or_else(|| self.jobs.last().map(|j| j.job_id)),
            Some(s) => {
                let digits = s.strip_prefix('%').unwrap_or(s);
                let Ok(id) = digits.parse::<usize>() else {
                    return None;
                };
                self.jobs
                    .iter()
                    .find(|j| j.job_id == id || (j.pid as usize) == id)
                    .map(|j| j.job_id)
            }
        }
    }

    /// Resume a job in the foreground (`fg`), marking it `Done(0)` and returning its entry + buffered output.
    ///
    /// # Errors
    ///
    /// Returns an error string if the job specification does not match any active job.
    pub fn resume_foreground(&mut self, spec: Option<&str>) -> Result<ShellJobEntry, String> {
        let Some(job_id) = self.resolve_job_spec(spec) else {
            return Err("fg: current: no such job".to_owned());
        };
        let Some(job) = self.jobs.iter_mut().find(|j| j.job_id == job_id) else {
            return Err(format!("fg: %{job_id}: no such job"));
        };
        job.state = ShellJobState::Done(0);
        self.current_job_id = Some(job_id);
        Ok(job.clone())
    }

    /// Resume a stopped job in the background (`bg`).
    ///
    /// # Errors
    ///
    /// Returns an error string if the job specification does not match any active job.
    pub fn resume_background(&mut self, spec: Option<&str>) -> Result<ShellJobEntry, String> {
        let Some(job_id) = self.resolve_job_spec(spec) else {
            return Err("bg: current: no such job".to_owned());
        };
        let Some(job) = self.jobs.iter_mut().find(|j| j.job_id == job_id) else {
            return Err(format!("bg: %{job_id}: no such job"));
        };
        job.state = ShellJobState::Running;
        self.current_job_id = Some(job_id);
        Ok(job.clone())
    }

    /// Signal or terminate a job (`kill`).
    ///
    /// # Errors
    ///
    /// Returns an error string if the job specification does not match any active job.
    pub fn signal_job(&mut self, sig: &str, spec: &str) -> Result<ShellJobEntry, String> {
        let Some(job_id) = self.resolve_job_spec(Some(spec)) else {
            return Err(format!("kill: {spec}: no such job or process"));
        };
        let Some(job) = self.jobs.iter_mut().find(|j| j.job_id == job_id) else {
            return Err(format!("kill: %{job_id}: no such job"));
        };
        let upper = sig.trim_start_matches('-').to_ascii_uppercase();
        match upper.as_str() {
            "STOP" | "TSTP" | "20" | "19" => {
                job.state = ShellJobState::Stopped;
            }
            "CONT" | "18" => {
                job.state = ShellJobState::Running;
            }
            "9" | "KILL" | "SIGKILL" => {
                job.state = ShellJobState::Terminated("Killed".to_owned());
            }
            _ => {
                job.state = ShellJobState::Terminated("Terminated".to_owned());
            }
        }
        Ok(job.clone())
    }

    /// Render the `jobs` output table (`-l` includes PIDs, `-p` prints PIDs only).
    #[must_use]
    pub fn format_jobs(&self, include_pids: bool, pids_only: bool) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for job in &self.jobs {
            if pids_only {
                let _wrote = writeln!(out, "{}", job.pid);
                continue;
            }
            let marker = if Some(job.job_id) == self.current_job_id {
                '+'
            } else {
                '-'
            };
            if include_pids {
                let _wrote = writeln!(
                    out,
                    "[{}]{}  {} {:<18} {}",
                    job.job_id,
                    marker,
                    job.pid,
                    job.state.label(),
                    job.command
                );
            } else {
                let _wrote = writeln!(
                    out,
                    "[{}]{}  {:<18} {}",
                    job.job_id,
                    marker,
                    job.state.label(),
                    job.command
                );
            }
        }
        out
    }

    /// Return all tracked jobs.
    #[must_use]
    pub fn jobs(&self) -> &[ShellJobEntry] {
        &self.jobs
    }
}

/// Dispatches POSIX job control applets (`jobs`, `fg`, `bg`, `kill`) against [`crate::vfs::BoxEnv`].
#[must_use]
pub fn execute_job_control_applet(
    applet: &str,
    args: &[String],
    env: &mut crate::vfs::BoxEnv,
) -> crate::vfs::CommandOutput {
    use crate::vfs::{CommandOutput, EXIT_CODE_ERROR};
    match applet {
        "jobs" => {
            let include_pids = args.iter().any(|a| a == "-l");
            let pids_only = args.iter().any(|a| a == "-p");
            CommandOutput::success(env.jobs.format_jobs(include_pids, pids_only))
        }
        "fg" => match env.jobs.resume_foreground(args.first().map(String::as_str)) {
            Ok(job) => CommandOutput::success(format!("{}\n{}", job.command, job.stdout)),
            Err(msg) => CommandOutput {
                stdout: String::new(),
                stderr: format!("{msg}\n"),
                exit_code: EXIT_CODE_ERROR,
            },
        },
        "bg" => match env.jobs.resume_background(args.first().map(String::as_str)) {
            Ok(job) => CommandOutput::success(format!("[{}]+ {} &\n", job.job_id, job.command)),
            Err(msg) => CommandOutput {
                stdout: String::new(),
                stderr: format!("{msg}\n"),
                exit_code: EXIT_CODE_ERROR,
            },
        },
        _ => {
            let (sig, spec) = match (args.first(), args.get(1)) {
                (Some(first), Some(second)) if first.starts_with('-') => {
                    (first.as_str(), second.as_str())
                }
                (Some(first), _) => ("-TERM", first.as_str()),
                (None, _) => {
                    return CommandOutput {
                        stdout: String::new(),
                        stderr: "kill: usage: kill [-s sigspec | -n signum | -sigspec] pid | jobspec ...\n"
                            .to_owned(),
                        exit_code: EXIT_CODE_ERROR,
                    };
                }
            };
            match env.jobs.signal_job(sig, spec) {
                Ok(job) => CommandOutput::success(format!(
                    "[{}]  {}  {}\n",
                    job.job_id,
                    job.state.label(),
                    job.command
                )),
                Err(msg) => CommandOutput {
                    stdout: String::new(),
                    stderr: format!("{msg}\n"),
                    exit_code: EXIT_CODE_ERROR,
                },
            }
        }
    }
}
