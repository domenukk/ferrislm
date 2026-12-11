// verification-level: V5
//! Tests for checkpoint rewind
#![cfg(test)]
use std::fs;

use flm_chat::{
    checkpoint::{
        CheckpointError, FileDeltaPreview, RetentionPolicy, RewindMode, SideEffectKind,
        SideEffectRecord, WorkspaceCheckpointManager,
    },
    run::SessionExecutionMode,
    types::{BranchId, TurnId},
};
use tempfile::TempDir;

#[test]
fn test_checkpoint_rewind() {
    let tmp = TempDir::new().unwrap();
    let store_dir = tmp.path().join("store");
    let ws_dir = tmp.path().join("ws");

    fs::create_dir_all(&ws_dir).unwrap();
    let manager = WorkspaceCheckpointManager::new(
        store_dir,
        RetentionPolicy {
            max_snapshots: 5,
            max_physical_bytes: 1024 * 1024,
        },
    )
    .unwrap();

    fs::write(ws_dir.join("file.txt"), "hello").unwrap();

    let t1 = TurnId::new("t1");
    let b1 = BranchId::new("b1");

    let chk = manager
        .create_checkpoint(SessionExecutionMode::Standard, &t1, b1.clone(), &ws_dir)
        .unwrap();
    assert_eq!(chk.files.len(), 1);

    let err = manager.create_checkpoint(SessionExecutionMode::Anonymous, &t1, b1, &ws_dir);
    assert!(matches!(err, Err(CheckpointError::AnonymousModeProhibited)));

    // Test plan rewind (RestoreAndContinue) showing file added if we delete it
    fs::remove_file(ws_dir.join("file.txt")).unwrap();

    let side_effects = vec![SideEffectRecord {
        turn_id: t1.clone(),
        tool_name: "shell".to_owned(),
        kind: SideEffectKind::ShellExecution {
            command: "echo test".to_owned(),
        },
        description: "echo".to_owned(),
    }];

    let plan = manager
        .plan_rewind(
            &t1,
            RewindMode::RestoreAndContinue,
            side_effects.clone(),
            &ws_dir,
        )
        .unwrap();
    assert_eq!(plan.files_to_restore.len(), 1);
    assert!(matches!(
        plan.files_to_restore[0],
        FileDeltaPreview::Added { .. }
    ));
    assert_eq!(plan.irreversible_side_effects, side_effects);

    manager.apply_rewind(&plan, t1, &ws_dir).unwrap();
    assert!(ws_dir.join("file.txt").exists());
}
