// verification-level: V5
//! Integration tests for Ensemble & Parallel Split Turns: on-disk scratch spill isolation,
//! attribution, and 3-way algebraic tree synthesis (`Track L112.B`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use flm_box::OsBoxVfs;
use flm_chat::ensemble::EnsembleCoordinator;
use flm_vcs::{
    engine::{CommitId, JjWorkspaceEngine, MerkleTreeSnapshot},
    provenance::{VcsActorKind, compute_tree_digest},
};

fn create_test_merkle_tree(files: &[(&str, &[u8])]) -> MerkleTreeSnapshot {
    let mut file_map = BTreeMap::new();
    for (path, content) in files {
        file_map.insert((*path).to_owned(), Arc::from(*content));
    }
    let digest = compute_tree_digest(&file_map);
    MerkleTreeSnapshot {
        tree_digest: digest,
        files: file_map,
    }
}

#[test]
fn test_ensemble_coordinator_scratch_dir_and_isolation() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path().to_path_buf();
    let vfs = Arc::new(OsBoxVfs::new(&ws_root.to_string_lossy()));
    let coordinator = EnsembleCoordinator::new(&ws_root, vfs);

    let branch_a = flm_chat::types::BranchId::new("branch_coder_a");
    let branch_b = flm_chat::types::BranchId::new("branch_auditor_b");

    let scratch_a = coordinator
        .prepare_branch_scratch_dir(&branch_a)
        .expect("prepare scratch A");
    let scratch_b = coordinator
        .prepare_branch_scratch_dir(&branch_b)
        .expect("prepare scratch B");

    assert!(scratch_a.exists(), "scratch dir A must exist on disk");
    assert!(scratch_b.exists(), "scratch dir B must exist on disk");
    assert_ne!(
        scratch_a, scratch_b,
        "scratch dirs must be isolated per branch"
    );

    // Simulate Agent A writing a scratch file to its disk spill
    let file_a = scratch_a.join("lib.rs");
    std::fs::write(&file_a, b"pub fn solution_a() -> u32 { 42 }\n").expect("write file a");

    // Verify Agent B's scratch directory does not see Agent A's file
    let file_b = scratch_b.join("lib.rs");
    assert!(
        !file_b.exists(),
        "file in scratch A must not leak into scratch B"
    );

    // Verify user's workspace root remains untouched
    let root_file = ws_root.join("lib.rs");
    assert!(
        !root_file.exists(),
        "user working copy root must remain untouched during parallel execution"
    );

    // Cleanup
    coordinator
        .clean_scratch_spill(&branch_a)
        .expect("clean scratch A");
    assert!(
        !scratch_a.exists(),
        "scratch dir A must be deleted on cleanup"
    );
}

#[test]
fn test_ensemble_commit_branch_mutation_and_attribution() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path().to_path_buf();
    let vfs = Arc::new(OsBoxVfs::new(&ws_root.to_string_lossy()));
    let coordinator = EnsembleCoordinator::new(&ws_root, vfs.clone());

    let mut engine = JjWorkspaceEngine::new_virtual("/workspace", vfs).expect("engine init");

    let branch_a = flm_chat::types::BranchId::new("branch_a");
    let tree_a = create_test_merkle_tree(&[
        (
            "src/lib.rs",
            b"pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        ),
        (
            "Cargo.toml",
            b"[package]\nname = \"test\"\nversion = \"0.1.0\"\n",
        ),
    ]);

    let commit_a = coordinator
        .commit_branch_mutation(
            &mut engine,
            &branch_a,
            "Performance Optimizer",
            tree_a,
            "Implement fast add",
        )
        .expect("commit mutation");

    let retrieved = engine.get_commit(&commit_a).expect("get commit");
    assert_eq!(retrieved.description, "Implement fast add");

    let attribution = retrieved
        .attribution
        .as_ref()
        .expect("attribution must be stamped");
    assert_eq!(attribution.actor_kind, VcsActorKind::Subagent);
    assert_eq!(attribution.agent_id, "ensemble:branch_a");
    assert_eq!(attribution.agent_role, "Performance Optimizer");
    assert_eq!(attribution.tool_name.as_deref(), Some("ensemble_dispatch"));
}

#[test]
fn test_ensemble_3way_algebraic_merge_disjoint_and_conflicts() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path().to_path_buf();
    let vfs = Arc::new(OsBoxVfs::new(&ws_root.to_string_lossy()));
    let coordinator = EnsembleCoordinator::new(&ws_root, vfs.clone());

    let mut engine = JjWorkspaceEngine::new_virtual("/workspace", vfs).expect("engine init");

    // Base commit C_0
    let base_tree = create_test_merkle_tree(&[
        (
            "src/core.rs",
            b"pub fn original_core() -> &'static str {\n    \"v1\"\n}\n",
        ),
        (
            "src/utils.rs",
            b"pub fn original_util() -> &'static str {\n    \"util_v1\"\n}\n",
        ),
    ]);
    let cid_base = CommitId("commit_base_0".to_owned());
    engine
        .insert_commit_node(flm_vcs::engine::CommitNode {
            commit_id: cid_base.clone(),
            change_id: flm_vcs::engine::ChangeId("ch_base".to_owned()),
            parents: Vec::new(),
            description: "Base commit".to_owned(),
            tree: base_tree,
            attribution: None,
        })
        .expect("insert base");

    // Side A: modifies core.rs
    let branch_a = flm_chat::types::BranchId::new("branch_a");
    let tree_a = create_test_merkle_tree(&[
        (
            "src/core.rs",
            b"pub fn original_core() -> &'static str {\n    \"v1_optimized\"\n}\n",
        ),
        (
            "src/utils.rs",
            b"pub fn original_util() -> &'static str {\n    \"util_v1\"\n}\n",
        ),
    ]);
    let cid_a = coordinator
        .commit_branch_mutation(
            &mut engine,
            &branch_a,
            "Core Coder",
            tree_a,
            "Optimize core",
        )
        .expect("commit a");

    // Side B (disjoint): modifies utils.rs
    let branch_b = flm_chat::types::BranchId::new("branch_b");
    let tree_b = create_test_merkle_tree(&[
        (
            "src/core.rs",
            b"pub fn original_core() -> &'static str {\n    \"v1\"\n}\n",
        ),
        (
            "src/utils.rs",
            b"pub fn original_util() -> &'static str {\n    \"util_v2_hardened\"\n}\n",
        ),
    ]);
    let cid_b = coordinator
        .commit_branch_mutation(
            &mut engine,
            &branch_b,
            "Security Auditor",
            tree_b,
            "Harden utils",
        )
        .expect("commit b");

    // 3-way merge of disjoint changes
    let outcome = coordinator
        .merge_branches(&engine, &cid_base, &cid_a, &cid_b)
        .expect("merge disjoint");

    assert!(
        !outcome.has_conflict(),
        "disjoint file changes must merge with zero conflicts"
    );
    assert_eq!(outcome.conflicts.len(), 0);

    let core_merged = String::from_utf8(
        outcome
            .tree
            .files
            .get("src/core.rs")
            .expect("core in merged")
            .to_vec(),
    )
    .expect("utf8");
    let utils_merged = String::from_utf8(
        outcome
            .tree
            .files
            .get("src/utils.rs")
            .expect("utils in merged")
            .to_vec(),
    )
    .expect("utf8");

    assert!(
        core_merged.contains("\"v1_optimized\""),
        "merged core must contain Side A's edit"
    );
    assert!(
        utils_merged.contains("\"util_v2_hardened\""),
        "merged utils must contain Side B's edit"
    );

    // Now test overlapping line collision on core.rs
    let tree_c_conflicting = create_test_merkle_tree(&[
        (
            "src/core.rs",
            b"pub fn original_core() -> &'static str {\n    \"v1_conflicting_alternative\"\n}\n",
        ),
        (
            "src/utils.rs",
            b"pub fn original_util() -> &'static str {\n    \"util_v1\"\n}\n",
        ),
    ]);
    let cid_c = coordinator
        .commit_branch_mutation(
            &mut engine,
            &flm_chat::types::BranchId::new("branch_c"),
            "Alternative Coder",
            tree_c_conflicting,
            "Alternative core edit",
        )
        .expect("commit c");

    let conflict_outcome = coordinator
        .merge_branches(&engine, &cid_base, &cid_a, &cid_c)
        .expect("merge conflicting");

    assert!(
        conflict_outcome.has_conflict(),
        "overlapping line changes on core.rs must produce conflict"
    );
    assert_eq!(conflict_outcome.conflicts.len(), 1);
    let hunk = &conflict_outcome.conflicts[0];
    assert_eq!(hunk.path, "src/core.rs");
    assert!(
        hunk.formatted_jj_marker.contains("<<<<<<< Conflict"),
        "must format standard Jujutsu conflict marker"
    );
}

#[test]
fn test_ensemble_gate_r_red_before_green_invariants() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path().to_path_buf();
    let vfs = Arc::new(OsBoxVfs::new(&ws_root.to_string_lossy()));
    let coordinator = EnsembleCoordinator::new(&ws_root, vfs.clone());
    let mut engine = JjWorkspaceEngine::new_virtual("/workspace", vfs).expect("engine init");

    let branch = flm_chat::types::BranchId::new("gate_r_branch");
    let tree = create_test_merkle_tree(&[("test.txt", b"gate_r_content\n")]);

    let cid = coordinator
        .commit_branch_mutation(&mut engine, &branch, "Gate R Auditor", tree, "Gate R test")
        .expect("commit");

    let node = engine.get_commit(&cid).expect("node");
    let attr = node.attribution.as_ref().expect("attr");

    // Mutation 1: Asserting attribution agent_id is strictly ensemble:gate_r_branch
    assert_eq!(
        attr.agent_id, "ensemble:gate_r_branch",
        "Gate R: must tag attribution with ensemble branch prefix"
    );

    // Mutation 2: Scratch dir path must strictly contain .jj/scratch/branches
    let scratch = coordinator.branch_scratch_dir(&branch);
    assert!(
        scratch.to_string_lossy().contains(".jj/scratch/branches"),
        "Gate R: scratch directory must reside in .jj/scratch/branches on disk"
    );
}
