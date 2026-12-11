// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `TaskOwnershipTree::spawn_owned`, `#[must_use] OwnedTask` abort-on-drop,
//! and Unix process-group (`-pgid`) cascade reaping (`L75.D.1`).
#![cfg(test)]

#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use flm_agent::{ProcessGroupHandle, TaskOwnershipTree, ownership::AsyncTaskKind, task::TaskId};

#[cfg(unix)]
const PARENT_TASK_ID: &str = "turn_parent_l75_d1";
#[cfg(unix)]
const CHILD_SUBAGENT_ID: &str = "subagent_child_l75_d1";
#[cfg(unix)]
const GRANDCHILD_SUBPROC_ID: &str = "subproc_grandchild_l75_d1";
#[cfg(unix)]
const MAX_REAP_LATENCY: Duration = Duration::from_millis(200);

#[cfg(unix)]
#[tokio::test]
async fn test_parent_cancel_cascades_to_child_subagent_and_reaps_grandchild_sleep_within_200ms() {
    let tree = TaskOwnershipTree::new();
    let parent_id = TaskId::new(PARENT_TASK_ID);
    let child_id = TaskId::new(CHILD_SUBAGENT_ID);
    let grandchild_id = TaskId::new(GRANDCHILD_SUBPROC_ID);

    let (pid_tx, pid_rx) = tokio::sync::oneshot::channel::<u32>();
    let tree_for_parent = tree.clone();
    let parent_id_for_child = parent_id.clone();
    let child_id_for_spawn = child_id.clone();
    let grandchild_id_for_spawn = grandchild_id.clone();

    let parent_task =
        tree.spawn_owned_with_id(parent_id.clone(), None, AsyncTaskKind::Turn, async move {
            let tree_for_child = tree_for_parent.clone();
            let child_id_inner = child_id_for_spawn.clone();
            let _child_subagent = tree_for_parent.spawn_owned_with_id(
                child_id_for_spawn,
                Some(parent_id_for_child),
                AsyncTaskKind::Subagent,
                async move {
                    let mut cmd = tokio::process::Command::new("sh");
                    cmd.arg("-c").arg("sleep 60");
                    cmd.process_group(0);
                    let mut child_proc = cmd.spawn().expect("spawn sh -c 'sleep 60'");
                    let pid = child_proc.id().expect("child process PID");

                    let _grandchild_node = tree_for_child.register_node(
                        grandchild_id_for_spawn.clone(),
                        Some(child_id_inner),
                        AsyncTaskKind::Subprocess,
                    );
                    let _pg_handle =
                        tree_for_child.register_subprocess(&grandchild_id_for_spawn, pid);
                    assert!(
                        pid_tx.send(pid).is_ok(),
                        "deliver grandchild PID to test harness"
                    );

                    let _wait_res = child_proc.wait().await;
                },
            );

            tokio::time::sleep(Duration::from_mins(1)).await;
        });

    let spawned_grandchild_pid = tokio::time::timeout(Duration::from_secs(2), pid_rx)
        .await
        .expect("timed out waiting for grandchild PID")
        .expect("grandchild PID channel closed");

    assert!(
        ProcessGroupHandle::is_process_alive(spawned_grandchild_pid),
        "grandchild sleep process must be alive before parent cancellation"
    );

    let cancel_started = Instant::now();
    // Dropping or cancelling `parent_task` must abort the parent, cascade to the child subagent,
    // and reap the grandchild `sh -c 'sleep 60'` process group (`kill(spawned_grandchild_pid, 0) == ESRCH`).
    parent_task.cancel();
    drop(parent_task);

    let raw_pid = i32::try_from(spawned_grandchild_pid).expect("valid grandchild pid");
    let nix_pid = nix::unistd::Pid::from_raw(raw_pid);

    let mut observed_esrch = false;
    while cancel_started.elapsed() <= MAX_REAP_LATENCY {
        // Attempt waitpid in case we are the direct parent or subreaper of the leader
        let _reap = nix::sys::wait::waitpid(nix_pid, Some(nix::sys::wait::WaitPidFlag::WNOHANG));
        match nix::sys::signal::kill(nix_pid, None) {
            Err(nix::errno::Errno::ESRCH) => {
                observed_esrch = true;
                break;
            }
            Ok(()) => {
                if !ProcessGroupHandle::is_process_alive(spawned_grandchild_pid) {
                    observed_esrch = true;
                    break;
                }
            }
            Err(_err) => {
                observed_esrch = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    let elapsed = cancel_started.elapsed();
    assert!(
        observed_esrch,
        "expected grandchild pid {spawned_grandchild_pid} to be reaped (ESRCH) within 200ms, elapsed={elapsed:?}"
    );
    assert!(
        elapsed <= MAX_REAP_LATENCY,
        "grandchild process group termination exceeded 200ms budget: {elapsed:?}"
    );
}
