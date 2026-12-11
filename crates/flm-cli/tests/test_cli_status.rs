// verification-level: V5
//! CLI integration tests for `flm status` and `flm benchmark` alias (`L131.D.2`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};

const STATUS_SUBCOMMAND: &str = "status";
const FLAG_JSON: &str = "--json";
const FLAG_SECTION: &str = "--section";
const FLAG_HELP: &str = "--help";
const SECTION_WORKSPACE: &str = "workspace";
const SECTION_MODELS: &str = "models";
const SECTION_DEVICE: &str = "device";
const SECTION_DAEMON: &str = "daemon";
const SECTION_TASKS: &str = "tasks";
const BENCHMARK_ALIAS: &str = "benchmark";

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(Path::parent) {
        Some(root) => root.to_path_buf(),
        None => panic!("failed to resolve workspace root from CARGO_MANIFEST_DIR"),
    }
}

fn run_flm(args: &[&str], store_dir: &Path) -> Output {
    let bin = env!("CARGO_BIN_EXE_flm");
    match Command::new(bin)
        .current_dir(workspace_root())
        .env("FLM_STORE_DIR", store_dir)
        .args(args)
        .output()
    {
        Ok(out) => out,
        Err(err) => panic!("failed to execute flm binary with args {args:?}: {err}"),
    }
}

fn assert_ok_stdout(args: &[&str], store_dir: &Path) -> String {
    let out = run_flm(args, store_dir);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "`flm {}` failed (status={:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args.join(" "),
        out.status.code()
    );
    stdout
}

#[test]
fn test_flm_status_plain_terminal_output() {
    let temp_store = tempfile::tempdir().expect("create temp store");
    let stdout = assert_ok_stdout(&[STATUS_SUBCOMMAND], temp_store.path());

    assert!(stdout.contains("ferrisLM Status Report"));
    assert!(stdout.contains("Workspace:"));
    assert!(stdout.contains("[Compute & Device]"));
    assert!(stdout.contains("[Model Routing Tiers]"));
    assert!(stdout.contains("[Daemon & Background Tasks]"));
}

#[test]
fn test_flm_status_json_full_payload() {
    let temp_store = tempfile::tempdir().expect("create temp store");
    let stdout = assert_ok_stdout(&[STATUS_SUBCOMMAND, FLAG_JSON], temp_store.path());

    let parsed: serde_json::Value =
        serde_json::from_str(&stdout).expect("output must be valid JSON");
    assert!(parsed.is_object());
    assert!(parsed.get("workspace").is_some());
    assert!(parsed.get("models").is_some());
    assert!(parsed.get("device").is_some());
    assert!(parsed.get("daemon").is_some());
    assert!(parsed.get("tasks").is_some());

    let workspace = parsed.get("workspace").expect("workspace object");
    assert!(workspace.get("pwd").is_some());
    assert!(workspace.get("vcs").is_some());

    let device = parsed.get("device").expect("device object");
    assert!(device.get("backend").is_some());
    assert!(device.get("total_ram_bytes").is_some());
}

#[test]
fn test_flm_status_sections() {
    let temp_store = tempfile::tempdir().expect("create temp store");

    let ws_txt = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_WORKSPACE],
        temp_store.path(),
    );
    assert!(ws_txt.contains("Workspace:"));

    let dev_json = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_DEVICE, FLAG_JSON],
        temp_store.path(),
    );
    let dev_parsed: serde_json::Value = serde_json::from_str(&dev_json).expect("valid device JSON");
    assert!(dev_parsed.get("backend").is_some());
    assert!(dev_parsed.get("total_ram_bytes").is_some());

    let models_json = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_MODELS, FLAG_JSON],
        temp_store.path(),
    );
    let models_parsed: serde_json::Value =
        serde_json::from_str(&models_json).expect("valid models JSON");
    assert!(models_parsed.get("default_model").is_some());
    assert!(models_parsed.get("tiers").is_some());

    let daemon_txt = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_DAEMON],
        temp_store.path(),
    );
    assert!(daemon_txt.contains("flm-serve:"));

    let tasks_txt = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_TASKS],
        temp_store.path(),
    );
    assert!(tasks_txt.contains("Tasks:"));
}

#[test]
fn test_flm_benchmark_alias_help() {
    let temp_store = tempfile::tempdir().expect("create temp store");
    let stdout = assert_ok_stdout(&[BENCHMARK_ALIAS, FLAG_HELP], temp_store.path());

    assert!(stdout.contains("Benchmark throughput") || stdout.contains("bench"));
    assert!(stdout.contains("--tokens"));
    assert!(stdout.contains("--baseline"));
}

#[test]
fn test_probe_workspace_status_detects_dirty_git_and_jj_change_id() {
    let temp_ws = tempfile::tempdir().expect("create temp workspace");
    let ws_path = temp_ws.path();

    let init_out = Command::new("git")
        .current_dir(ws_path)
        .args(["init", "-b", "main"])
        .output()
        .expect("git init");
    assert!(init_out.status.success(), "git init must succeed");

    for (key, val) in [("user.email", "test@ferrislm.dev"), ("user.name", "Test")] {
        let cfg_out = Command::new("git")
            .current_dir(ws_path)
            .args(["config", key, val])
            .output()
            .expect("git config");
        assert!(cfg_out.status.success());
    }

    std::fs::write(ws_path.join("README.md"), "# clean\n").expect("write readme");
    let add_out = Command::new("git")
        .current_dir(ws_path)
        .args(["add", "README.md"])
        .output()
        .expect("git add");
    assert!(add_out.status.success());
    let commit_out = Command::new("git")
        .current_dir(ws_path)
        .args(["commit", "-m", "initial"])
        .output()
        .expect("git commit");
    assert!(commit_out.status.success());

    let clean_dto = flm_cli::cmd::probe_workspace_status(ws_path);
    assert_eq!(clean_dto.vcs, "git");
    assert_eq!(clean_dto.branch, "main");
    assert!(
        clean_dto.is_clean,
        "clean repo must report is_clean == true"
    );

    std::fs::write(ws_path.join("untracked.txt"), "dirty\n").expect("write dirty file");
    let dirty_dto = flm_cli::cmd::probe_workspace_status(ws_path);
    assert!(
        !dirty_dto.is_clean,
        "dirty repo must report is_clean == false"
    );

    let jj_dir = ws_path.join(".jj");
    std::fs::create_dir_all(&jj_dir).expect("create .jj dir");
    let state = flm_vcs::VcsPersistedState {
        commits: std::collections::BTreeMap::new(),
        operations: std::collections::BTreeMap::new(),
        op_sequence: 1,
        change_sequence: 42,
        current_op_id: flm_vcs::OperationId("op-0000000000000001".to_owned()),
        current_commit_id: flm_vcs::CommitId("0123456789abcdef0123456789abcdef".to_owned()),
        current_change_id: flm_vcs::ChangeId("chg-000000000000002a".to_owned()),
        reviews: std::collections::BTreeMap::new(),
    };
    std::fs::write(
        ws_path.join(flm_vcs::STATE_FILE_SUBPATH),
        serde_json::to_vec(&state).expect("serialize state"),
    )
    .expect("write vcs_state.json");

    let jj_dto = flm_cli::cmd::probe_workspace_status(ws_path);
    assert_eq!(jj_dto.vcs, "jj");
    assert_eq!(jj_dto.branch, "chg-000000000000002a");
    assert!(!jj_dto.is_clean);
}

#[test]
fn test_probe_daemon_status_distinguishes_non_flm_port_vs_health_ok() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    let non_flm_listener = TcpListener::bind("127.0.0.1:0").expect("bind non-flm listener");
    let non_flm_addr = non_flm_listener.local_addr().expect("local addr");
    let non_flm_handle = std::thread::spawn(move || {
        let (mut stream, _) = non_flm_listener.accept().expect("accept non-flm client");
        let mut req_buf = [0_u8; 512];
        if let Err(err) = stream.read(&mut req_buf) {
            panic!("failed reading probe request: {err}");
        }
        stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 7\r\n\r\nnot flm")
            .expect("write 404");
    });

    let non_flm_dto = flm_cli::cmd::probe_daemon_status(&format!("http://{non_flm_addr}"));
    non_flm_handle.join().expect("join non-flm server thread");
    assert!(
        !non_flm_dto.is_running,
        "non-flm TCP listener must not report flm-serve as running"
    );
    assert!(
        non_flm_dto
            .status_message
            .contains("port occupied by non-flm service"),
        "unexpected status_message: {}",
        non_flm_dto.status_message
    );

    let flm_listener = TcpListener::bind("127.0.0.1:0").expect("bind flm listener");
    let flm_addr = flm_listener.local_addr().expect("local addr");
    let flm_handle = std::thread::spawn(move || {
        let (mut stream, _) = flm_listener.accept().expect("accept flm client");
        let mut req_buf = [0_u8; 512];
        if let Err(err) = stream.read(&mut req_buf) {
            panic!("failed reading probe request: {err}");
        }
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\",\"model\":\"qwen3-4b\"}",
            )
            .expect("write 200 health json");
    });

    let flm_dto = flm_cli::cmd::probe_daemon_status(&format!("http://{flm_addr}"));
    flm_handle.join().expect("join flm server thread");
    assert!(
        flm_dto.is_running,
        "valid /health response must report flm-serve as running"
    );
    assert!(
        flm_dto.status_message.contains("model: qwen3-4b"),
        "unexpected status_message: {}",
        flm_dto.status_message
    );
}

#[test]
fn test_flm_status_tasks_counts_running_completed_timers_and_active_goals() {
    let temp_store = tempfile::tempdir().expect("create temp store");
    let tasks_dir = temp_store.path().join("tasks");
    std::fs::create_dir_all(&tasks_dir).expect("create tasks dir");

    std::fs::write(
        tasks_dir.join("task_running_1.json"),
        r#"{"state":"running"}"#,
    )
    .expect("write running task");
    std::fs::write(
        tasks_dir.join("task_done_1.json"),
        r#"{"state":"completed"}"#,
    )
    .expect("write completed task");
    std::fs::write(tasks_dir.join("tmr_1.json"), r#"{"state":"armed"}"#).expect("write timer");
    std::fs::write(tasks_dir.join("goal_active.json"), r#"{"status":"active"}"#)
        .expect("write active goal");
    std::fs::write(
        tasks_dir.join("goal_done.json"),
        r#"{"status":"completed"}"#,
    )
    .expect("write completed goal");

    let tasks_json = assert_ok_stdout(
        &[STATUS_SUBCOMMAND, FLAG_SECTION, SECTION_TASKS, FLAG_JSON],
        temp_store.path(),
    );
    let parsed: serde_json::Value = serde_json::from_str(&tasks_json).expect("valid tasks JSON");
    assert_eq!(
        parsed
            .get("running_tasks")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );
    assert_eq!(
        parsed
            .get("completed_tasks")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );
    assert_eq!(
        parsed
            .get("scheduled_timers")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );
    assert_eq!(
        parsed
            .get("active_goals")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );
}
