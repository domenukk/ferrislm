// verification-level: V5
//! Acceptance test for `TODO L72.C.4`: Cross-Platform Background Task Cancellation & Child-Process Cleanup.
#![cfg(test)]
#![forbid(unsafe_code)]
#![cfg(unix)]
//!
//! Spawns a child process that spawns a grandchild (`sleep`), cancels the task (and tests lease expiry),
//! and asserts **both** child and grandchild PIDs are terminated and reaped.

use std::time::Duration;

use flm_agent::{
    AsyncHandle, AsyncToolRuntime, ProcessGroupHandle, inbox::AgentInbox, task_lease::TaskLease,
};

#[tokio::test]
async fn test_cancel_task_and_lease_expiry_reap_both_child_and_grandchild_process_group() {
    let tmp_dir = tempfile::tempdir().expect("create tempdir");
    let grandchild_pid_file = tmp_dir.path().join("grandchild.pid");

    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone());

    // 1. Spawn a background shell command whose child (`sh`) spawns a background grandchild (`sleep 60`)
    // in the same process group and writes the grandchild's PID to `grandchild.pid`.
    let script = format!(
        "sleep 60 & echo $! > '{}'; wait",
        grandchild_pid_file.display()
    );
    let (task_id, child_pid) = runtime
        .spawn_background_shell_command("run_pg_test", &script, Some(tmp_dir.path()), 1_000)
        .expect("spawn_background_shell_command should succeed");

    assert!(child_pid > 0, "child PID must be positive");

    // Wait for the grandchild PID file to be written
    let mut grandchild_pid: Option<u32> = None;
    for _ in 0..100 {
        match std::fs::read_to_string(&grandchild_pid_file) {
            Ok(raw) => match raw.trim().parse::<u32>() {
                Ok(parsed) if parsed > 0 => {
                    grandchild_pid = Some(parsed);
                    break;
                }
                Ok(_) => {
                    tracing::trace!("grandchild pid parsed as 0, waiting");
                }
                Err(parse_err) => {
                    tracing::trace!(error = %parse_err, "reading incomplete grandchild pid");
                }
            },
            Err(io_err) => {
                tracing::trace!(error = %io_err, "grandchild pid file not ready yet");
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let grandchild_pid = grandchild_pid.expect("grandchild sleep process must write its PID");

    // Verify both child (`sh`) and grandchild (`sleep 60`) are alive before cancellation
    assert!(
        ProcessGroupHandle::is_process_alive(child_pid),
        "child process {child_pid} should be alive before cancel_task"
    );
    assert!(
        ProcessGroupHandle::is_process_alive(grandchild_pid),
        "grandchild process {grandchild_pid} should be alive before cancel_task"
    );

    // 2. Cancel the background task via `cancel_task`
    let cancelled = runtime.cancel_task(task_id.as_str(), 2_000);
    assert!(cancelled, "cancel_task must return true for running task");

    // Yield briefly so tokio drops the cancelled child handle and reaps zombies
    tokio::task::yield_now().await;

    // Assert BOTH child and grandchild are dead and reaped within 500ms
    assert!(
        ProcessGroupHandle::wait_until_reaped(child_pid, Duration::from_millis(500)),
        "child process {child_pid} must be killed and reaped on cancel_task"
    );
    assert!(
        ProcessGroupHandle::wait_until_reaped(grandchild_pid, Duration::from_millis(500)),
        "grandchild process {grandchild_pid} must be killed and reaped via process group killpg"
    );

    // 3. Also verify that lease expiry (`reap_expired_leases`) kills the entire process group
    let grandchild_pid_file_2 = tmp_dir.path().join("grandchild_lease.pid");
    let script_2 = format!(
        "sleep 60 & echo $! > '{}'; wait",
        grandchild_pid_file_2.display()
    );
    let (task_id_2, child_pid_2) = runtime
        .spawn_background_shell_command("run_pg_test", &script_2, Some(tmp_dir.path()), 3_000)
        .expect("spawn second background shell command");

    runtime.set_task_lease(
        AsyncHandle::Task(task_id_2),
        TaskLease::new(3_000, 1_000, 1_000),
    );

    let mut grandchild_pid_2: Option<u32> = None;
    for _ in 0..100 {
        match std::fs::read_to_string(&grandchild_pid_file_2) {
            Ok(raw) => match raw.trim().parse::<u32>() {
                Ok(parsed) if parsed > 0 => {
                    grandchild_pid_2 = Some(parsed);
                    break;
                }
                Ok(_) => {
                    tracing::trace!("grandchild 2 pid parsed as 0, waiting");
                }
                Err(parse_err) => {
                    tracing::trace!(error = %parse_err, "reading incomplete grandchild 2 pid");
                }
            },
            Err(io_err) => {
                tracing::trace!(error = %io_err, "grandchild 2 pid file not ready yet");
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let grandchild_pid_2 =
        grandchild_pid_2.expect("second grandchild sleep process must write its PID");
    assert!(ProcessGroupHandle::is_process_alive(child_pid_2));
    assert!(ProcessGroupHandle::is_process_alive(grandchild_pid_2));

    let reaped = runtime.reap_expired_leases(5_000);
    assert_eq!(reaped, vec![AsyncHandle::Task(task_id_2)]);
    tokio::task::yield_now().await;

    assert!(
        ProcessGroupHandle::wait_until_reaped(child_pid_2, Duration::from_millis(500)),
        "child process {child_pid_2} must be killed and reaped on lease expiry"
    );
    assert!(
        ProcessGroupHandle::wait_until_reaped(grandchild_pid_2, Duration::from_millis(500)),
        "grandchild process {grandchild_pid_2} must be killed and reaped on lease expiry"
    );
}
