// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L90.C.1`: POSIX Process Group Containment (`ProcessGroupGuard` with `killpg`
//! + Graceful 200ms Escalation) & Cascade Termination in `TaskOwnershipTree` and `ShellTool`.
#![cfg(test)]

use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

use flm_agent::{DEFAULT_PROCESS_GROUP_GRACE, SUBPROCESS_TERM_GRACE};
#[cfg(unix)]
use flm_agent::{
    ProcessGroupGuard, ProcessGroupHandle, TaskId, TaskOwnershipTree,
    config::{AgentConfig, Decision, FlmConfig},
    tool::{Tool, ToolError},
    tools::ShellTool,
};
#[cfg(unix)]
use serde_json::json;

#[test]
fn test_process_group_guard_grace_constant_is_200ms() {
    assert_eq!(DEFAULT_PROCESS_GROUP_GRACE, Duration::from_millis(200));
    assert_eq!(SUBPROCESS_TERM_GRACE, Duration::from_millis(200));
}

#[cfg(unix)]
#[tokio::test]
async fn test_process_group_guard_drop_two_phase_sigterm_200ms_sigkill_reaps_grandchildren() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pid_file = temp.path().join("grandchild.pid");

    // Spawn a process group leader (`process_group(0)`) that ignores SIGTERM (`trap '' TERM`)
    // and spawns a grandchild (`sleep 60 &`) that also inherits the ignored SIGTERM disposition.
    // This forces ProcessGroupGuard::drop to wait the 200ms graceful window and escalate to SIGKILL.
    let script = format!(
        "trap '' TERM; sleep 60 & echo $! > '{}'; wait",
        pid_file.display()
    );
    let mut cmd = tokio::process::Command::new("sh");
    cmd.args(["-c", &script]).process_group(0);
    let mut child = cmd.spawn().expect("spawn sh leader");
    let leader_pid = child.id().expect("leader pid");
    let pgid = i32::try_from(leader_pid).expect("pgid fits i32");

    let guard = ProcessGroupGuard::new(Some(leader_pid));
    assert_eq!(guard.pgid(), Some(pgid));

    // Wait for grandchild.pid to be written
    let wait_start = Instant::now();
    let grandchild_pid: u32 = loop {
        match std::fs::read_to_string(&pid_file) {
            Ok(raw) => match raw.trim().parse::<u32>() {
                Ok(parsed) => break parsed,
                Err(_incomplete) => {}
            },
            Err(_not_ready) => {}
        }
        assert!(
            wait_start.elapsed() < Duration::from_secs(3),
            "timed out waiting for grandchild pid file"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };

    assert!(
        ProcessGroupHandle::is_process_alive(grandchild_pid),
        "grandchild must be alive before guard drop"
    );
    assert!(
        ProcessGroupHandle::is_process_group_alive(pgid),
        "process group must be alive before guard drop"
    );

    let drop_start = Instant::now();
    drop(guard);
    let drop_elapsed = drop_start.elapsed();
    let _reaped = child.wait().await;

    // Because `trap '' TERM` ignored SIGTERM, `drop(guard)` had to wait the ~200ms grace period before SIGKILL.
    assert!(
        drop_elapsed >= Duration::from_millis(180),
        "expected ~200ms graceful wait before SIGKILL escalation, got {drop_elapsed:?}"
    );
    assert!(
        ProcessGroupHandle::wait_until_reaped(grandchild_pid, Duration::from_millis(500)),
        "grandchild pid {grandchild_pid} must be killed and reaped after ProcessGroupGuard drop"
    );
    assert!(
        !ProcessGroupHandle::is_process_group_alive(pgid),
        "process group {pgid} must have zero surviving processes"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn test_shell_tool_and_task_ownership_tree_leave_zero_orphaned_pids() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pid_file = temp.path().join("bg_orphan.pid");

    let mut cfg: AgentConfig = FlmConfig::default();
    cfg.policy.dangerous = Decision::Approve;
    cfg.shell.full_shell = true;
    let shell_tool = ShellTool::new(cfg).with_default_cwd(temp.path().to_path_buf());

    // 1. ShellTool command that backgrounds `sleep 60 &` and exits immediately:
    // ProcessGroupGuard::disarm must detect the surviving member in `pgid` and reap it!
    let out = shell_tool
        .execute(&json!({
            "command": format!("sleep 60 & echo $! > '{}' && echo done", pid_file.display()),
            "timeout_secs": 5
        }))
        .await
        .expect("shell tool command should complete");
    assert_eq!(out["exit_code"], json!(0));

    let bg_pid: u32 = std::fs::read_to_string(&pid_file)
        .expect("read bg_orphan.pid")
        .trim()
        .parse()
        .expect("parse bg_pid");
    assert!(
        ProcessGroupHandle::wait_until_reaped(bg_pid, Duration::from_millis(500)),
        "backgrounded grandchild pid {bg_pid} must not survive ShellTool completion"
    );

    // 2. ShellTool command that times out with a grandchild (`sleep 60`):
    let timeout_pid_file = temp.path().join("timeout_orphan.pid");
    let timeout_err = shell_tool
        .execute(&json!({
            "command": format!("sleep 60 & echo $! > '{}'; sleep 60", timeout_pid_file.display()),
            "timeout_secs": 1
        }))
        .await
        .expect_err("shell command should time out");
    assert!(matches!(timeout_err, ToolError::Timeout { .. }));

    let timeout_bg_pid: u32 = std::fs::read_to_string(&timeout_pid_file)
        .expect("read timeout_orphan.pid")
        .trim()
        .parse()
        .expect("parse timeout_bg_pid");
    assert!(
        ProcessGroupHandle::wait_until_reaped(timeout_bg_pid, Duration::from_millis(500)),
        "timed-out grandchild pid {timeout_bg_pid} must not survive ShellTool timeout"
    );

    // 3. TaskOwnershipTree cascade cancellation reaps child task's process group (`pgid`)
    let tree = TaskOwnershipTree::new();
    let parent_id = TaskId::new("turn_root");
    let child_id = TaskId::new("sub_shell");
    let _p_tok = tree.register_node(
        parent_id.clone(),
        None,
        flm_agent::ownership::AsyncTaskKind::Turn,
    );
    let _c_tok = tree.register_node(
        child_id.clone(),
        Some(parent_id.clone()),
        flm_agent::ownership::AsyncTaskKind::Subprocess,
    );

    let tree_pid_file = temp.path().join("tree_orphan.pid");
    let mut cmd = tokio::process::Command::new("sh");
    cmd.args([
        "-c",
        &format!("sleep 60 & echo $! > '{}'; wait", tree_pid_file.display()),
    ])
    .process_group(0);
    let mut tree_child = cmd.spawn().expect("spawn tree child");
    let tree_leader_pid = tree_child.id().expect("tree leader pid");
    let _pg_handle = tree.register_subprocess(&child_id, tree_leader_pid);

    let wait_start = Instant::now();
    let tree_grandchild_pid: u32 = loop {
        match std::fs::read_to_string(&tree_pid_file) {
            Ok(raw) => match raw.trim().parse::<u32>() {
                Ok(parsed) => break parsed,
                Err(_incomplete) => {}
            },
            Err(_not_ready) => {}
        }
        assert!(wait_start.elapsed() < Duration::from_secs(3));
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(ProcessGroupHandle::is_process_alive(tree_grandchild_pid));

    tree.cancel_cascade(&parent_id);
    let _reaped = tree_child.wait().await;
    assert!(
        ProcessGroupHandle::wait_until_reaped(tree_grandchild_pid, Duration::from_millis(500)),
        "cascade cancellation on parent task must reap grandchild pid {tree_grandchild_pid}"
    );
}
