//! `flm status` CLI subcommand (`L131.D.2`).
//!
//! Gathers and outputs structured status reports across workspace, model catalogue & routing tiers,
//! compute devices / hardware, daemon / server, and background tasks.

#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use clap::Args;
use flm_agent::HostDeviceBridge;
use flm_common::{Error, Result, tiers::ModelTierSlot};
use flm_config::AgentConfig;
use serde::{Deserialize, Serialize};

use super::DesktopCliDeviceBridge;
use crate::backend::BackendKind;

/// Section constant for all subsystems.
pub const SECTION_ALL: &str = "all";
/// Section constant for workspace subsystem.
pub const SECTION_WORKSPACE: &str = "workspace";
/// Section constant for models subsystem.
pub const SECTION_MODELS: &str = "models";
/// Section constant for device / compute subsystem.
pub const SECTION_DEVICE: &str = "device";
/// Section constant for background daemon / server subsystem.
pub const SECTION_DAEMON: &str = "daemon";
/// Section constant for background tasks subsystem.
pub const SECTION_TASKS: &str = "tasks";

/// Probe timeout for checking if `flm-serve` is listening on TCP port.
pub const DEFAULT_SERVER_PROBE_TIMEOUT: Duration = Duration::from_millis(80);
/// Maximum HTTP response bytes read when probing `flm-serve` `/health`.
pub const MAX_HEALTH_PROBE_RESPONSE_BYTES: usize = 2048;
/// Bytes in 1 GiB for floating point conversion.
pub const BYTES_PER_GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
/// Default models subdirectory.
pub const DEFAULT_MODELS_DIR_STR: &str = "models";
/// Default server URL string.
pub const DEFAULT_SERVER_URL_STR: &str = "http://127.0.0.1:8080";
/// Default server socket address string.
pub const DEFAULT_SERVER_ADDR_STR: &str = "127.0.0.1:8080";
/// Git VCS identifier.
pub const VCS_GIT: &str = "git";
/// Jujutsu VCS identifier.
pub const VCS_JJ: &str = "jj";
/// No VCS detected.
pub const VCS_NONE: &str = "none";
/// Detached or unknown branch.
pub const UNKNOWN_BRANCH: &str = "detached";
/// Default Jujutsu revision label when `.jj/vcs_state.json` is absent.
pub const DEFAULT_JJ_BRANCH: &str = "default";
/// Git ref prefix in .git/HEAD.
pub const HEAD_REF_PREFIX: &str = "ref: refs/heads/";
/// Task file prefix in `tasks/` store directory.
pub const TASK_FILE_PREFIX: &str = "task_";
/// Timer file prefix in `tasks/` store directory.
pub const TIMER_FILE_PREFIX: &str = "tmr_";
/// Goal file prefix in `tasks/` store directory.
pub const GOAL_FILE_PREFIX: &str = "goal_";

/// CLI arguments for `flm status`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct StatusCliArgs {
    /// Format output as JSON.
    #[arg(long)]
    pub json: bool,

    /// Subsystem section to display (`all`, `workspace`, `models`, `device`, `daemon`, `tasks`).
    #[arg(long, default_value = SECTION_ALL)]
    pub section: String,

    /// Path to `agent.toml` configuration file.
    #[arg(long, default_value = crate::cmd::DEFAULT_AGENT_TOML_FILENAME)]
    pub config: PathBuf,

    /// Base directory where local models are stored (default: `models`).
    #[arg(long, default_value = DEFAULT_MODELS_DIR_STR)]
    pub models_dir: PathBuf,

    /// Server base URL for daemon probing (default: `http://127.0.0.1:8080`).
    #[arg(long, default_value = DEFAULT_SERVER_URL_STR)]
    pub server_url: String,
}

/// Strongly-typed status information for the workspace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceStatusDto {
    /// Current working directory path.
    pub pwd: String,
    /// Detected VCS (`git`, `jj`, or `none`).
    pub vcs: String,
    /// Active VCS branch or revision.
    pub branch: String,
    /// Whether the working copy has uncommitted changes.
    pub is_clean: bool,
    /// Number of entries in the current directory.
    pub entries_count: usize,
    /// Active conversation/session identifier if present.
    pub active_session_id: Option<String>,
}

/// Status of an active tier assignment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TierSlotStatusDto {
    /// Tier slot name (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
    pub slot: String,
    /// Assigned model identifier if set.
    pub model_id: Option<String>,
    /// Source of model assignment (`local`, `os`, `remote`, or `unassigned`).
    pub source: String,
}

/// Strongly-typed status information for models and tier routing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelsStatusDto {
    /// Active default model identifier.
    pub default_model: String,
    /// Number of local models installed on disk.
    pub installed_count: usize,
    /// List of local model identifiers found in `models_dir`.
    pub installed_models: Vec<String>,
    /// Active 7-tier assignments.
    pub tiers: Vec<TierSlotStatusDto>,
}

/// Strongly-typed hardware and compute device status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceStatusDto {
    /// Configured compute backend (`vulkan`, `cpu`, or `wgpu`).
    pub backend: String,
    /// Primary accelerator or processor description.
    pub accelerator: String,
    /// Total host RAM in bytes.
    pub total_ram_bytes: u64,
    /// Available host RAM in bytes.
    pub available_ram_bytes: u64,
    /// Host thermal state.
    pub thermal_state: String,
    /// Battery level percentage (`0..=100`), or `None` on AC desktops/servers without a battery.
    pub battery_percent: Option<u8>,
    /// Whether the device is currently charging.
    pub is_charging: bool,
    /// Power source description (`AC / Desktop Host` or `Battery`).
    pub power_source: String,
}

/// Strongly-typed status for the `flm-serve` daemon.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonStatusDto {
    /// Server base URL.
    pub server_url: String,
    /// Whether the server process is listening.
    pub is_running: bool,
    /// Informational status message.
    pub status_message: String,
}

/// Strongly-typed status for background tasks, timers, and goals.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TasksStatusDto {
    /// Number of currently running tasks.
    pub running_tasks: usize,
    /// Number of completed tasks in session.
    pub completed_tasks: usize,
    /// Number of armed scheduled timers.
    pub scheduled_timers: usize,
    /// Number of active persistent goals.
    pub active_goals: usize,
}

/// Comprehensive structured status report for `flm status`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StatusReportDto {
    /// Workspace status details.
    pub workspace: WorkspaceStatusDto,
    /// Model catalogue & routing status.
    pub models: ModelsStatusDto,
    /// Hardware device & compute status.
    pub device: DeviceStatusDto,
    /// Server / daemon status.
    pub daemon: DaemonStatusDto,
    /// Background tasks status.
    pub tasks: TasksStatusDto,
}

fn format_bytes_as_gib(bytes: u64) -> String {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes.to_le_bytes();
    let bytes_f64 = f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    let gib = bytes_f64 / BYTES_PER_GIB_F64;
    format!("{gib:.2} GiB")
}

/// Git reftable placeholder ref name in `.git/HEAD`.
pub const REFTABLE_INVALID_BRANCH: &str = ".invalid";

fn probe_git_branch_via_cli(pwd: &Path) -> Option<String> {
    match Command::new(VCS_GIT)
        .current_dir(pwd)
        .args(["symbolic-ref", "--short", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let branch = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !branch.is_empty() && branch != REFTABLE_INVALID_BRANCH {
                return Some(branch);
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::debug!(target: "flm_cli::status", error = %err, "git symbolic-ref probe failed");
        }
    }
    match Command::new(VCS_GIT)
        .current_dir(pwd)
        .args(["rev-parse", "--short=7", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let rev = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !rev.is_empty() {
                return Some(rev);
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::debug!(target: "flm_cli::status", error = %err, "git rev-parse probe failed");
        }
    }
    None
}

fn probe_git_branch_from_head(head_path: &Path, pwd: &Path) -> Option<String> {
    match std::fs::read_to_string(head_path) {
        Ok(content) => {
            let trimmed = content.trim();
            if let Some(branch) = trimmed.strip_prefix(HEAD_REF_PREFIX) {
                if branch == REFTABLE_INVALID_BRANCH {
                    probe_git_branch_via_cli(pwd)
                } else {
                    Some(branch.to_owned())
                }
            } else if trimmed.len() >= 7 {
                Some(trimmed.chars().take(7).collect())
            } else {
                Some(trimmed.to_owned())
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, path = %head_path.display(), "Failed reading git HEAD file");
            probe_git_branch_via_cli(pwd)
        }
    }
}

fn probe_git_working_tree_clean(pwd: &Path) -> bool {
    match Command::new(VCS_GIT)
        .current_dir(pwd)
        .args(["status", "--porcelain", "--untracked-files=normal"])
        .output()
    {
        Ok(output) if output.status.success() => output.stdout.iter().all(u8::is_ascii_whitespace),
        Ok(output) => {
            tracing::debug!(
                status = ?output.status.code(),
                pwd = %pwd.display(),
                "git status --porcelain exited non-zero; assuming clean synthetic repo"
            );
            true
        }
        Err(err) => {
            tracing::debug!(error = %err, pwd = %pwd.display(), "Failed running git status --porcelain");
            true
        }
    }
}

fn probe_git_info(pwd: &Path) -> (String, String, bool) {
    let git_dir = pwd.join(".git");
    if git_dir.is_dir() {
        let head_file = git_dir.join("HEAD");
        let branch = probe_git_branch_from_head(&head_file, pwd)
            .unwrap_or_else(|| UNKNOWN_BRANCH.to_owned());
        let is_clean = probe_git_working_tree_clean(pwd);
        (VCS_GIT.to_owned(), branch, is_clean)
    } else if git_dir.is_file() {
        let is_clean = probe_git_working_tree_clean(pwd);
        match std::fs::read_to_string(&git_dir) {
            Ok(content) => {
                let trimmed = content.trim();
                if let Some(gitdir) = trimmed.strip_prefix("gitdir:") {
                    let resolved = pwd.join(gitdir.trim());
                    let head_file = resolved.join("HEAD");
                    let branch = probe_git_branch_from_head(&head_file, pwd)
                        .unwrap_or_else(|| UNKNOWN_BRANCH.to_owned());
                    (VCS_GIT.to_owned(), branch, is_clean)
                } else {
                    (VCS_GIT.to_owned(), UNKNOWN_BRANCH.to_owned(), is_clean)
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading .git pointer file");
                (VCS_GIT.to_owned(), UNKNOWN_BRANCH.to_owned(), is_clean)
            }
        }
    } else {
        (VCS_NONE.to_owned(), VCS_NONE.to_owned(), true)
    }
}

fn probe_jj_info(pwd: &Path) -> (String, String, bool) {
    let state_file = pwd.join(flm_vcs::STATE_FILE_SUBPATH);
    let mut branch = DEFAULT_JJ_BRANCH.to_owned();
    if state_file.is_file() {
        match std::fs::read(&state_file) {
            Ok(bytes) => match serde_json::from_slice::<flm_vcs::VcsPersistedState>(&bytes) {
                Ok(state) => {
                    let change_str = state.current_change_id.as_str();
                    if !change_str.is_empty() && change_str != flm_vcs::ROOT_CHANGE_ID_HEX {
                        change_str.clone_into(&mut branch);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %state_file.display(), "Failed parsing .jj/vcs_state.json");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, path = %state_file.display(), "Failed reading .jj/vcs_state.json");
            }
        }
    }
    let is_clean = if pwd.join(".git").exists() {
        probe_git_working_tree_clean(pwd)
    } else {
        true
    };
    (VCS_JJ.to_owned(), branch, is_clean)
}

fn count_directory_entries(dir: &Path) -> usize {
    match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .filter_map(|e| match e {
                Ok(_) => Some(()),
                Err(err) => {
                    tracing::debug!(error = %err, "Unreadable directory entry");
                    None
                }
            })
            .count(),
        Err(err) => {
            tracing::debug!(error = %err, path = %dir.display(), "Failed reading directory entries");
            0
        }
    }
}

/// Gather workspace status.
#[must_use]
pub fn probe_workspace_status(pwd: &Path) -> WorkspaceStatusDto {
    let pwd_str = pwd.display().to_string();
    let entries_count = count_directory_entries(pwd);

    let (vcs, branch, is_clean) = if pwd.join(".jj").exists() {
        probe_jj_info(pwd)
    } else {
        probe_git_info(pwd)
    };

    let active_session_id = match std::env::var("FLM_SESSION_ID") {
        Ok(s) if !s.trim().is_empty() => Some(s),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(error = %err, "No FLM_SESSION_ID env var");
            None
        }
    };

    WorkspaceStatusDto {
        pwd: pwd_str,
        vcs,
        branch,
        is_clean,
        entries_count,
        active_session_id,
    }
}

fn discover_installed_models(models_dir: &Path) -> Vec<String> {
    let effective_dir = if models_dir == Path::new(DEFAULT_MODELS_DIR_STR) && !models_dir.exists() {
        std::env::var_os("FLM_MODELS_DIR").map_or_else(|| models_dir.to_path_buf(), PathBuf::from)
    } else {
        models_dir.to_path_buf()
    };
    super::models_cmd::discover_installed_local_models_in(&effective_dir)
        .into_iter()
        .map(|m| m.name)
        .collect()
}

fn load_agent_config_safe(config_path: &Path) -> AgentConfig {
    let resolved_path = if config_path.exists() {
        config_path.to_path_buf()
    } else {
        let store_candidate = super::state_cmd::resolve_shared_store_dir(None)
            .join(crate::cmd::DEFAULT_AGENT_TOML_FILENAME);
        if store_candidate.exists() {
            store_candidate
        } else {
            return AgentConfig::default();
        }
    };
    match std::fs::read_to_string(&resolved_path) {
        Ok(raw) => match AgentConfig::from_toml(&raw) {
            Ok(cfg) => cfg,
            Err(err) => {
                tracing::debug!(error = %err, path = %resolved_path.display(), "Failed parsing agent config TOML");
                AgentConfig::default()
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, path = %resolved_path.display(), "Failed reading agent config");
            AgentConfig::default()
        }
    }
}

/// Gather model catalogue and active tier routing status.
#[must_use]
pub fn probe_models_status(models_dir: &Path, config_path: &Path) -> ModelsStatusDto {
    let installed_models = discover_installed_models(models_dir);
    let cfg = load_agent_config_safe(config_path);

    let active_roster = &cfg.model_tiers.active;
    let all_slots = ModelTierSlot::ALL;

    let mut tiers = Vec::with_capacity(all_slots.len());
    for slot in all_slots {
        let assigned = active_roster.get(slot).map(ToOwned::to_owned);
        let source = match assigned.as_deref() {
            None => "unassigned".to_owned(),
            Some(id) if flm_config::is_os_system_model_id(id) => "os".to_owned(),
            Some(_) if slot.is_cloud() => "remote".to_owned(),
            Some(_) => "local".to_owned(),
        };
        tiers.push(TierSlotStatusDto {
            slot: slot.as_str().to_owned(),
            model_id: assigned,
            source,
        });
    }

    let default_model = installed_models
        .first()
        .cloned()
        .unwrap_or_else(|| "none".to_owned());

    ModelsStatusDto {
        default_model,
        installed_count: installed_models.len(),
        installed_models,
        tiers,
    }
}

/// Gather hardware and compute device status.
#[must_use]
pub fn probe_device_status(backend: BackendKind) -> DeviceStatusDto {
    let bridge = DesktopCliDeviceBridge::new();
    let info = bridge.probe_device_info();
    let status = bridge.probe_device_status();

    let (total_ram, accelerator) = match info {
        Ok(inf) => (
            inf.total_ram_bytes,
            inf.gpu_npu_adapter
                .unwrap_or_else(|| format!("{backend:?} (Host CPU)")),
        ),
        Err(err) => {
            tracing::debug!(error = %err, "probe_device_info fallback");
            let total = flm_common::sys_mem::probe_host_memory().map_or(0, |m| m.total_bytes);
            (total, format!("{backend:?} (Host CPU)"))
        }
    };

    let (avail_ram, thermal, bat_pct, charging, power_src) = match status {
        Ok(st) => {
            let source_label = match st.battery_percent {
                Some(pct) => format!("Battery ({pct}%)"),
                None => match st.power_source {
                    flm_agent::DevicePowerSource::AcMains => "AC / Desktop Host".to_owned(),
                    flm_agent::DevicePowerSource::NoBattery
                    | flm_agent::DevicePowerSource::Battery => {
                        "AC / Desktop Host (no battery)".to_owned()
                    }
                },
            };
            (
                st.available_ram_bytes,
                format!("{:?}", st.thermal_state),
                st.battery_percent,
                st.is_charging,
                source_label,
            )
        }
        Err(err) => {
            tracing::debug!(error = %err, "probe_device_status fallback");
            let avail = flm_common::sys_mem::probe_host_memory().map_or(0, |m| m.available_bytes);
            (
                avail,
                "Nominal".to_owned(),
                None,
                false,
                "AC / Desktop Host (no battery)".to_owned(),
            )
        }
    };

    DeviceStatusDto {
        backend: backend.as_str().to_owned(),
        accelerator,
        total_ram_bytes: total_ram,
        available_ram_bytes: avail_ram,
        thermal_state: thermal,
        battery_percent: bat_pct,
        is_charging: charging,
        power_source: power_src,
    }
}

enum DaemonHealthProbeOutcome {
    Running { model: String },
    PortOccupiedByNonFlmService,
    NotListening,
}

fn parse_flm_health_http_response(raw_http: &str) -> Option<String> {
    let (headers, body) = raw_http
        .split_once("\r\n\r\n")
        .or_else(|| raw_http.split_once("\n\n"))?;
    let status_line = headers.lines().next()?;
    if !status_line.starts_with("HTTP/1.1 200") && !status_line.starts_with("HTTP/1.0 200") {
        return None;
    }
    let parsed: serde_json::Value = match serde_json::from_str(body.trim()) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "Health probe HTTP 200 body is not JSON");
            return None;
        }
    };
    let status = parsed.get("status").and_then(serde_json::Value::as_str)?;
    if !status.eq_ignore_ascii_case("ok") {
        return None;
    }
    let model = parsed.get("model").and_then(serde_json::Value::as_str)?;
    Some(model.to_owned())
}

fn probe_flm_serve_health(addr: &SocketAddr, host_header: &str) -> DaemonHealthProbeOutcome {
    let mut stream = match TcpStream::connect_timeout(addr, DEFAULT_SERVER_PROBE_TIMEOUT) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, addr = %addr, "TCP connect_timeout failed for daemon probe");
            return DaemonHealthProbeOutcome::NotListening;
        }
    };
    if let Err(err) = stream.set_read_timeout(Some(DEFAULT_SERVER_PROBE_TIMEOUT)) {
        tracing::debug!(error = %err, "Failed setting read timeout on daemon probe stream");
    }
    if let Err(err) = stream.set_write_timeout(Some(DEFAULT_SERVER_PROBE_TIMEOUT)) {
        tracing::debug!(error = %err, "Failed setting write timeout on daemon probe stream");
    }
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {host_header}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    if let Err(err) = stream.write_all(req.as_bytes()) {
        tracing::debug!(error = %err, "Failed writing GET /health probe");
        return DaemonHealthProbeOutcome::PortOccupiedByNonFlmService;
    }
    let mut buf = [0_u8; MAX_HEALTH_PROBE_RESPONSE_BYTES];
    let bytes_read = match stream.read(&mut buf) {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading GET /health response");
            return DaemonHealthProbeOutcome::PortOccupiedByNonFlmService;
        }
    };
    if bytes_read == 0 {
        return DaemonHealthProbeOutcome::PortOccupiedByNonFlmService;
    }
    let raw_resp = String::from_utf8_lossy(buf.get(..bytes_read).unwrap_or(&[]));
    match parse_flm_health_http_response(&raw_resp) {
        Some(model) => DaemonHealthProbeOutcome::Running { model },
        None => DaemonHealthProbeOutcome::PortOccupiedByNonFlmService,
    }
}

/// Probe daemon server status via short TCP connect and `/health` verification.
#[must_use]
pub fn probe_daemon_status(server_url: &str) -> DaemonStatusDto {
    let clean_url = server_url.trim();
    let addr_str = clean_url
        .strip_prefix("http://")
        .or_else(|| clean_url.strip_prefix("https://"))
        .unwrap_or(clean_url)
        .trim_end_matches('/');

    let parsed_addr: std::result::Result<SocketAddr, _> = addr_str.parse();
    let outcome = match parsed_addr {
        Ok(addr) => probe_flm_serve_health(&addr, addr_str),
        Err(err) => {
            tracing::debug!(error = %err, addr = %addr_str, "Could not parse server socket address");
            DaemonHealthProbeOutcome::NotListening
        }
    };

    let (is_running, status_message) = match outcome {
        DaemonHealthProbeOutcome::Running { model } => (
            true,
            format!("Running (listening on {clean_url}, model: {model})"),
        ),
        DaemonHealthProbeOutcome::PortOccupiedByNonFlmService => (
            false,
            format!("Stopped (port occupied by non-flm service on {clean_url})"),
        ),
        DaemonHealthProbeOutcome::NotListening => {
            (false, format!("Stopped (not listening on {clean_url})"))
        }
    };

    DaemonStatusDto {
        server_url: clean_url.to_owned(),
        is_running,
        status_message,
    }
}

fn read_json_state_field(path: &Path) -> Option<String> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "Failed reading task/goal JSON file");
            return None;
        }
    };
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "Task/goal file is not JSON");
            return None;
        }
    };
    parsed
        .get("state")
        .or_else(|| parsed.get("status"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_ascii_lowercase)
}

fn is_active_task_state(state: Option<&str>) -> bool {
    matches!(
        state,
        Some("running" | "pending" | "in_progress" | "spawned" | "active")
    )
}

fn is_active_goal_state(state: Option<&str>) -> bool {
    !matches!(
        state,
        Some("completed" | "cancelled" | "canceled" | "failed" | "done")
    )
}

/// Gather summary of active tasks and timers.
#[must_use]
pub fn probe_tasks_status() -> TasksStatusDto {
    let store_dir = super::state_cmd::resolve_shared_store_dir(None);
    let tasks_dir = store_dir.join("tasks");

    let mut running_tasks = 0usize;
    let mut completed_tasks = 0usize;
    let mut scheduled_timers = 0usize;
    let mut active_goals = 0usize;

    if tasks_dir.exists() && tasks_dir.is_dir() {
        match std::fs::read_dir(&tasks_dir) {
            Ok(entries) => {
                for entry in entries {
                    let entry = match entry {
                        Ok(e) => e,
                        Err(err) => {
                            tracing::debug!(error = %err, "Skipping unreadable task directory entry");
                            continue;
                        }
                    };
                    let path = entry.path();
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with(TASK_FILE_PREFIX) {
                        let state = read_json_state_field(&path);
                        if is_active_task_state(state.as_deref()) {
                            running_tasks = running_tasks.saturating_add(1);
                        } else {
                            completed_tasks = completed_tasks.saturating_add(1);
                        }
                    } else if name.starts_with(TIMER_FILE_PREFIX) {
                        scheduled_timers = scheduled_timers.saturating_add(1);
                    } else if name.starts_with(GOAL_FILE_PREFIX) {
                        let state = read_json_state_field(&path);
                        if is_active_goal_state(state.as_deref()) {
                            active_goals = active_goals.saturating_add(1);
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %tasks_dir.display(), "Failed reading tasks store directory");
            }
        }
    }

    TasksStatusDto {
        running_tasks,
        completed_tasks,
        scheduled_timers,
        active_goals,
    }
}

/// Build complete [`StatusReportDto`] report.
#[must_use]
pub fn build_status_report(args: &StatusCliArgs, backend: BackendKind) -> StatusReportDto {
    let current_dir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "Failed determining current directory; falling back to dot");
        PathBuf::from(".")
    });
    let workspace = probe_workspace_status(&current_dir);
    let models = probe_models_status(&args.models_dir, &args.config);
    let device = probe_device_status(backend);
    let daemon = probe_daemon_status(&args.server_url);
    let tasks = probe_tasks_status();

    StatusReportDto {
        workspace,
        models,
        device,
        daemon,
        tasks,
    }
}

macro_rules! append_fmt {
    ($dst:expr, $($arg:tt)*) => {
        match write!($dst, $($arg)*) {
            Ok(()) => {}
            Err(err) => {
                tracing::error!("Status report formatting error: {err}");
            }
        }
    };
}

fn render_models_and_daemon_sections(out: &mut String, report: &StatusReportDto, section: &str) {
    use std::fmt::Write as _;
    let show_all = section == SECTION_ALL;

    if show_all || section == SECTION_MODELS {
        if show_all {
            out.push_str("\n  [Model Routing Tiers]\n");
        }
        append_fmt!(
            out,
            "    Installed:    {} local model(s)",
            report.models.installed_count
        );
        if report.models.installed_models.is_empty() {
            out.push_str(" (none in ./models)\n");
        } else {
            append_fmt!(out, " ({})\n", report.models.installed_models.join(", "));
        }
        for tier in &report.models.tiers {
            let model_display = tier.model_id.as_deref().unwrap_or("auto");
            append_fmt!(
                out,
                "    {:12}  {} ({})\n",
                tier.slot,
                model_display,
                tier.source
            );
        }
    }

    if show_all || section == SECTION_DAEMON {
        if show_all {
            out.push_str("\n  [Daemon & Background Tasks]\n");
        }
        append_fmt!(out, "    flm-serve:    {}\n", report.daemon.status_message);
    }

    if show_all || section == SECTION_TASKS {
        if !show_all {
            out.push_str("  [Background Tasks]\n");
        }
        append_fmt!(
            out,
            "    Tasks:        {} running, {} completed, {} timer(s), {} goal(s)\n",
            report.tasks.running_tasks,
            report.tasks.completed_tasks,
            report.tasks.scheduled_timers,
            report.tasks.active_goals
        );
    }
}

fn render_terminal_report(report: &StatusReportDto, section: &str) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let show_all = section == SECTION_ALL;

    if show_all {
        out.push_str("  🦀 ferrisLM Status Report\n");
        out.push_str("  ──────────────────────────────────────────────────────────\n");
    }

    if show_all || section == SECTION_WORKSPACE {
        append_fmt!(
            &mut out,
            "  Workspace:    {} ({}: {}, {})\n",
            report.workspace.pwd,
            report.workspace.vcs,
            report.workspace.branch,
            if report.workspace.is_clean {
                "clean"
            } else {
                "modified"
            }
        );
        append_fmt!(
            &mut out,
            "  Entries:      {} items in directory\n",
            report.workspace.entries_count
        );
        if let Some(ref session) = report.workspace.active_session_id {
            append_fmt!(&mut out, "  Session:      {session}\n");
        }
    }

    if show_all || section == SECTION_DEVICE {
        if show_all {
            out.push_str("\n  [Compute & Device]\n");
        }
        append_fmt!(&mut out, "    Backend:      {}\n", report.device.backend);
        append_fmt!(
            &mut out,
            "    Accelerator:  {}\n",
            report.device.accelerator
        );
        append_fmt!(
            &mut out,
            "    Host RAM:     {} available / {} total\n",
            format_bytes_as_gib(report.device.available_ram_bytes),
            format_bytes_as_gib(report.device.total_ram_bytes)
        );
        append_fmt!(
            &mut out,
            "    Thermal:      {} | Power: {}\n",
            report.device.thermal_state,
            report.device.power_source
        );
    }

    render_models_and_daemon_sections(&mut out, report, section);

    if show_all {
        out.push_str("  ──────────────────────────────────────────────────────────\n");
    }

    out
}

/// Executes `flm status` command logic and returns formatted output string (`L131.D.2`).
///
/// # Errors
/// Returns [`Error::Json`] if JSON serialization fails.
pub fn execute_status_command(
    args: &StatusCliArgs,
    json_output: bool,
    backend: BackendKind,
) -> Result<String> {
    let report = build_status_report(args, backend);
    if json_output || args.json {
        match args.section.as_str() {
            SECTION_WORKSPACE => {
                serde_json::to_string_pretty(&report.workspace).map_err(Error::Json)
            }
            SECTION_MODELS => serde_json::to_string_pretty(&report.models).map_err(Error::Json),
            SECTION_DEVICE => serde_json::to_string_pretty(&report.device).map_err(Error::Json),
            SECTION_DAEMON => serde_json::to_string_pretty(&report.daemon).map_err(Error::Json),
            SECTION_TASKS => serde_json::to_string_pretty(&report.tasks).map_err(Error::Json),
            _ => serde_json::to_string_pretty(&report).map_err(Error::Json),
        }
    } else {
        Ok(render_terminal_report(&report, &args.section))
    }
}

/// Entrypoint invoked by `flm status` (`L131.D.2`).
///
/// # Errors
/// Returns [`Error`] if execution or serialization fails.
pub fn run_status_cmd(args: &StatusCliArgs, json_output: bool, backend: BackendKind) -> Result<()> {
    let output = execute_status_command(args, json_output, backend)?;
    if json_output || !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{output}"));
    }
    Ok(())
}
