// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L80.F.6`: Atomic side-file writes & 200x randomized `SIGKILL` crash-loop harness.
//!
//! Spawns a child worker process 200 times, sending `SIGKILL` at randomized microsecond offsets
//! seeded by `fast_rands::RomuDuoJrRand` while the child continuously writes to `RedbTrajectoryStore`,
//! the event journal, `RedbDurableLedgerStore` (`Running` async tasks), `WorkspaceRootRegistry`
//! (`workspace_roots.toml`), `FileProjectStore` (`projects.json`), and `VfsSnapshotCoordinator`
//! (`vfs_snapshots/*.json`). After 200 abrupt kills, verifies:
//! 1. `RedbTrajectoryStore::open` succeeds without corruption.
//! 2. The conversation event journal sequence numbers are strictly contiguous (`1..=N`).
//! 3. No committed `Running` task record vanished from `RedbDurableLedgerStore`.
//! 4. Every side file (`workspace_roots.toml`, `projects.json`, `vfs_snapshots/*.json`) parses cleanly.
#![cfg(test)]

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableLedgerSnapshot, DurableLedgerStore, ToolIdempotencyClass,
};
use flm_box::{BoxVfs as _, InMemoryBoxVfs};
use flm_chat::{
    ChatEvent, ChatEventRecord, ConversationId, ConversationStore, EventId, FileProjectStore,
    ProjectId, ProjectStore, ProjectWorkspace, RedbDurableLedgerStore, RedbTrajectoryStore, TurnId,
    VfsSnapshotCoordinator,
};
use flm_config::workspace::{WorkspaceRootKind, WorkspaceRootRecord, WorkspaceRootsConfig};

const CRASH_LOOP_CHILD_ENV: &str = "FLM_TEST_CRASH_LOOP_STORE_DIR";
const CRASH_LOOP_ITER_ENV: &str = "FLM_TEST_CRASH_LOOP_ITER";
const TOTAL_KILL_ITERATIONS: usize = 200;

async fn run_crash_loop_child(store_dir: &Path, base_iter: u64) {
    let redb_store = RedbTrajectoryStore::open(store_dir)
        .await
        .expect("child open RedbTrajectoryStore");
    let ledger_store =
        RedbDurableLedgerStore::open_in_dir(store_dir).expect("child open RedbDurableLedgerStore");
    let project_store = FileProjectStore::new(store_dir)
        .await
        .expect("child open FileProjectStore");
    let vfs_coords = VfsSnapshotCoordinator::new(store_dir);
    let vfs = InMemoryBoxVfs::new("/workspace");

    let conv_id = ConversationId::new("conv_crash_loop");
    let existing_events = redb_store
        .load_events(&conv_id)
        .await
        .expect("child load existing events");
    let start_seq = (match u64::try_from(existing_events.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }) + 1;

    for (step, seq) in (0..32u64).zip(start_seq..) {
        let fault_offset = if step == 5 && std::env::var("FLM_TEST_INJECT_CRASH_LOOP_FAULT").is_ok()
        {
            999
        } else {
            0
        };
        let rec = ChatEventRecord {
            id: EventId::new(format!("ev_{base_iter}_{step}_{seq}")),
            conversation_id: conv_id.clone(),
            turn_id: Some(TurnId::new("turn_loop")),
            timestamp: 1_700_000_000 + seq + fault_offset,
            event: ChatEvent::Delta {
                text: format!("chunk_{seq} "),
            },
        };
        redb_store
            .append_events(&conv_id, &[rec])
            .await
            .expect("child append event");

        let mut snap = if let Some(s) = ledger_store
            .load_ledger_snapshot()
            .expect("child load ledger")
        {
            s
        } else {
            tracing::debug!("no ledger snapshot in test, starting from default");
            DurableLedgerSnapshot::default()
        };
        let task_id = AsyncTaskId::from_seq(base_iter * 1000 + step + 1);
        snap.async_tasks.insert(
            task_id,
            DurableAsyncTaskRecord {
                task_id,
                owner_run_id: "run_loop".to_owned(),
                tool_name: "shell".to_owned(),
                kind: AsyncTaskKind::default(),
                args_json: r#"{"cmd":"echo ok"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                pre_edit_vfs_snapshot_id: None,
                child_subagent_run_id: None,
                live_output_tail: String::new(),
                state: DurableAsyncTaskState::Running,
                started_at_ms: 1_700_000_000_000 + seq,
                workspace_context: None,
            },
        );
        ledger_store
            .save_ledger_snapshot(&snap)
            .expect("child save ledger");

        // Write side files atomically (`workspace_roots.toml`, `projects.json`, `vfs_snapshots/snap_latest.json`):
        let mut reg = WorkspaceRootsConfig::default();
        let _inserted = reg.upsert(WorkspaceRootRecord {
            id: format!("root_{base_iter}_{step}"),
            display_name: "Crash Loop Workspace".to_owned(),
            kind: WorkspaceRootKind::SandboxWorkspace,
            path_or_uri: store_dir.to_string_lossy().into_owned(),
            writable: true,
        });
        reg.save(&store_dir.join("workspace_roots.toml"))
            .expect("child save workspace_roots.toml");

        let mut proj = ProjectWorkspace::new(format!("Project {base_iter} {step}"));
        proj.id = ProjectId::new("proj_loop").expect("valid project id");
        proj.conversation_ids = vec![conv_id.clone()];
        proj.created_at_ms = 1_700_000_000_000;
        proj.updated_at_ms = 1_700_000_000_000
            + (match i64::try_from(seq).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
        project_store
            .save_project(&proj)
            .await
            .expect("child save_project");

        vfs.write_file(
            "/workspace/state.txt",
            format!("iter={base_iter} step={step}").as_bytes(),
        )
        .expect("vfs write");
        let _snap = vfs_coords
            .capture_snapshot("snap_latest", &vfs)
            .expect("capture vfs snapshot");
    }
}

#[tokio::test]
async fn test_crash_loop_200_randomized_sigkills_preserves_store_journal_and_side_files() {
    match std::env::var(CRASH_LOOP_CHILD_ENV) {
        Ok(store_dir_str) => {
            let iter = match std::env::var(CRASH_LOOP_ITER_ENV) {
                Ok(s) => match s.parse::<u64>().as_ref() {
                    Ok(&v) => v,
                    Err(_parse_err) => 0,
                },
                Err(_err) => 0,
            };
            run_crash_loop_child(Path::new(&store_dir_str), iter).await;
            return;
        }
        Err(_err) => {}
    }

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir: PathBuf = temp_dir.path().to_path_buf();

    // Seed initial baseline records before starting the 200x kill loop so there is always at least
    // one committed event, one Running record, and every side file on disk from iteration 0.
    run_crash_loop_child(&store_dir, 0).await;

    let exe = std::env::current_exe().expect("resolve current test binary");
    let mut rng = RomuDuoJrRand::with_seed(0xC0FF_EE42_2026_0921);
    let mut prev_committed_tasks_count = {
        let ledger = RedbDurableLedgerStore::open_in_dir(&store_dir).expect("open initial ledger");
        ledger
            .load_ledger_snapshot()
            .expect("load initial ledger")
            .map_or(0, |s| s.async_tasks.len())
    };

    for i in 1..=TOTAL_KILL_ITERATIONS {
        let mut child = Command::new(&exe)
            .arg("--exact")
            .arg("test_crash_loop_200_randomized_sigkills_preserves_store_journal_and_side_files")
            .env(CRASH_LOOP_CHILD_ENV, &store_dir)
            .env(CRASH_LOOP_ITER_ENV, i.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn crash-loop child");

        // Randomized microsecond offset between 500 us and 6,500 us.
        let delay_micros = 500 + (rng.next() % 6_000);
        tokio::time::sleep(Duration::from_micros(delay_micros)).await;
        let _kill_res = child.kill();
        let _wait_res = child.wait().expect("wait for killed child");

        if i % 50 == 0 || i == TOTAL_KILL_ITERATIONS {
            let ledger = RedbDurableLedgerStore::open_in_dir(&store_dir)
                .expect("open ledger after SIGKILL batch");
            let current_tasks_count = ledger
                .load_ledger_snapshot()
                .expect("load ledger after SIGKILL batch")
                .map_or(0, |s| s.async_tasks.len());
            assert!(
                current_tasks_count >= prev_committed_tasks_count,
                "no committed Running task record may vanish (before={prev_committed_tasks_count}, after={current_tasks_count})"
            );
            prev_committed_tasks_count = current_tasks_count;
        }
    }

    // Final verification after 200 SIGKILLs:
    // 1. Store opens cleanly:
    let redb_store = RedbTrajectoryStore::open(&store_dir)
        .await
        .expect("open RedbTrajectoryStore after 200 SIGKILLs");
    let conv_id = ConversationId::new("conv_crash_loop");
    let events = redb_store
        .load_events(&conv_id)
        .await
        .expect("load events after 200 SIGKILLs");
    assert!(!events.is_empty(), "journal must contain committed events");

    // 2. Journal timestamps/sequence numbers are strictly contiguous (`1..=events.len`):
    for (idx, ev) in events.iter().enumerate() {
        let expected_seq = u64::try_from(idx).unwrap_or(0) + 1;
        assert_eq!(
            ev.timestamp,
            1_700_000_000 + expected_seq,
            "journal sequence discontinuity at index {idx}"
        );
    }

    // 3. No committed `Running` record vanished:
    let ledger = RedbDurableLedgerStore::open_in_dir(&store_dir).expect("open final ledger store");
    let final_snap = ledger
        .load_ledger_snapshot()
        .expect("load final ledger snapshot")
        .expect("final ledger snapshot must exist");
    assert!(
        final_snap.async_tasks.len() >= prev_committed_tasks_count,
        "Running task records must be monotonically preserved"
    );
    assert!(
        final_snap
            .async_tasks
            .values()
            .all(|t| t.state == DurableAsyncTaskState::Running),
        "all task records must remain Running"
    );

    // 4. Every side file parses without corruption:
    let ws_roots = WorkspaceRootsConfig::load(&store_dir.join("workspace_roots.toml"))
        .expect("parse workspace_roots.toml after 200 SIGKILLs");
    assert_ne!(ws_roots.roots.len(), 0);

    let proj_store = FileProjectStore::new(&store_dir)
        .await
        .expect("parse projects.json after 200 SIGKILLs");
    let projects = proj_store
        .list_projects()
        .await
        .expect("list projects after 200 SIGKILLs");
    assert_eq!(projects.len(), 1);

    let vfs_coords = VfsSnapshotCoordinator::new(&store_dir);
    let restored_vfs = InMemoryBoxVfs::new("/workspace");
    let restored_files = vfs_coords
        .restore_snapshot("snap_latest", &restored_vfs)
        .expect("parse and restore vfs_snapshots/snap_latest.json after 200 SIGKILLs");
    assert_eq!(restored_files, 1);
}
