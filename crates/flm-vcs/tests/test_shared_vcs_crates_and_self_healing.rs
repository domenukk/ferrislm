// verification-level: V5
//! End-to-end integration tests for `agent-vcs-core` and `jj-tree-sync` inside `flm-vcs`:
//! - `BloatGuard` (512-byte ELF/GGUF/Tar/Zstd magic probe + `.gitbloatallow`) & hierarchical `.gitignore`/`.jjignore`
//! - Content-addressed `.jj/repo/store/blobs/<sha256>` and `TreeManifest` deduplication
//! - Pure-Rust colocated `.git` object/ref/reflog writer (`git fsck --full` verified)
//! - Crash-truncation self-healing (`.jj/vcs_state.json.bak` recovery, 0-byte `.git/objects` pruning,
//!   NUL reflog sanitization, orphan `.lock` reaping, and nested `.git` cleanup)
//! - $O(\text{depth})$ deleted file/directory history discovery (`find_latest_deleted_path` & `git restore`)
//! - Histogram diff line blame across shifted line numbers (`blame_file`)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    process::Command,
    sync::{Arc, Mutex},
};

use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
use flm_vcs::{
    BinaryMagicKind, BloatReason, JJ_STORE_BLOBS_DIR_SUBPATH, JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH,
    JjVcsBoxCommandHandler, JjWorkspaceEngine, TreeManifest, VcsActorKind, VcsAttribution,
    VcsError, WorkspaceCheckpointStore, compute_sha256_hex, read_git_branch_commit_hex,
    split_sha1_fanout,
};

fn seed_workspace_with_ignore_and_bloat_fixtures(vfs: &dyn BoxVfs) -> Result<(), VcsError> {
    vfs.write_file(
        "/workspace/.gitignore",
        b"# Root ignore rules\n*.part\n/build_out/\n!keep.part\n",
    )?;
    vfs.write_file("/workspace/crates/sub/.jjignore", b"generated/*.tmp\n")?;
    vfs.write_file("/workspace/.gitbloatallow", b"fixtures/*.elf\n")?;

    vfs.write_file("/workspace/src/main.rs", b"fn main() {}\n")?;
    vfs.write_file("/workspace/downloads/keep.part", b"important partial\n")?;
    vfs.write_file(
        "/workspace/fixtures/golden.elf",
        b"\x7fELF\x02\x01\x01\x00golden_allowed",
    )?;

    vfs.write_file(
        "/workspace/downloads/model.safetensors.part",
        b"transient download shard",
    )?;
    vfs.write_file("/workspace/build_out/app.o", b"object output")?;
    vfs.write_file(
        "/workspace/crates/sub/generated/cache.tmp",
        b"nested ignored file",
    )?;
    vfs.write_file(
        "/workspace/build/app_binary",
        b"\x7fELF\x02\x01\x01\x00compiled_elf_binary",
    )?;
    vfs.write_file(
        "/workspace/build/weights.bin",
        b"GGUF\x03\x00\x00\x00quantized_weights",
    )?;
    Ok(())
}

#[test]
fn test_bloat_guard_and_hierarchical_gitignore_in_working_copy_and_checkpoints()
-> Result<(), Box<dyn std::error::Error>> {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    seed_workspace_with_ignore_and_bloat_fixtures(vfs.as_ref())?;

    let engine = JjWorkspaceEngine::new_box_vfs(vfs.clone(), "/workspace")?;
    let (snap, bloat_report) = engine.lock_working_copy().snapshot_with_bloat_report()?;

    assert!(snap.files.contains_key("/workspace/src/main.rs"));
    assert!(snap.files.contains_key("/workspace/downloads/keep.part"));
    assert!(snap.files.contains_key("/workspace/fixtures/golden.elf"));

    assert!(
        !snap
            .files
            .contains_key("/workspace/downloads/model.safetensors.part")
    );
    assert!(!snap.files.contains_key("/workspace/build_out/app.o"));
    assert!(
        !snap
            .files
            .contains_key("/workspace/crates/sub/generated/cache.tmp")
    );
    assert!(!snap.files.contains_key("/workspace/build/app_binary"));
    assert!(!snap.files.contains_key("/workspace/build/weights.bin"));

    assert!(bloat_report.iter().any(|(path, reason)| {
        path == "build/app_binary"
            && matches!(
                reason,
                BloatReason::BinaryMagic {
                    kind: BinaryMagicKind::Elf,
                    ..
                }
            )
    }));
    assert!(bloat_report.iter().any(|(path, reason)| {
        path == "build/weights.bin"
            && matches!(
                reason,
                BloatReason::BinaryMagic {
                    kind: BinaryMagicKind::Gguf,
                    ..
                }
            )
    }));

    let main_sha = compute_sha256_hex(b"fn main() {}\n");
    let blob_path = format!("/workspace/{JJ_STORE_BLOBS_DIR_SUBPATH}/{main_sha}");
    assert!(vfs.exists(&blob_path));
    assert_eq!(vfs.read_file(&blob_path)?, b"fn main() {}\n");

    let manifest_path = format!(
        "/workspace/{JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH}/{}",
        snap.tree_digest
    );
    let manifest_bytes = vfs.read_file(&manifest_path)?;
    let manifest: TreeManifest = serde_json::from_slice(&manifest_bytes)?;
    assert_eq!(
        manifest
            .entries
            .get("/workspace/src/main.rs")
            .map(|b| b.sha256.as_str()),
        Some(main_sha.as_str())
    );

    let temp_ws = tempfile::tempdir()?;
    std::fs::write(temp_ws.path().join(".gitignore"), b"*.part\n")?;
    std::fs::write(temp_ws.path().join("clean.rs"), b"pub const OK: u8 = 1;\n")?;
    std::fs::write(temp_ws.path().join("shard.part"), b"partial download")?;
    std::fs::write(
        temp_ws.path().join("compiled_bin"),
        b"\x7fELF\x02\x01\x01\x00binary",
    )?;

    let mut ckpt_store = WorkspaceCheckpointStore::new_in_memory_anonymous();
    let ckpt_id = ckpt_store.capture_turn_checkpoint("conv-1", "turn-1", temp_ws.path())?;
    let ckpt = ckpt_store
        .get_checkpoint(&ckpt_id)
        .ok_or("missing checkpoint")?;
    assert!(ckpt.files.contains_key("clean.rs"));
    assert!(!ckpt.files.contains_key("shard.part"));
    assert!(!ckpt.files.contains_key("compiled_bin"));

    Ok(())
}

#[test]
fn test_colocated_pure_rust_git_fsck_and_crash_truncation_self_healing()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let host_path = temp_dir.path();
    let host_str = host_path.to_str().ok_or("non-utf8 temp path")?;

    let mut engine = JjWorkspaceEngine::new_native_colocated(host_str, "/workspace")?;
    let vfs = engine.vfs().clone();

    let g1 = engine.begin_tool_step()?;
    vfs.write_file("/workspace/Cargo.toml", b"[package]\nname = \"demo\"\n")?;
    vfs.write_file("/workspace/src/lib.rs", b"pub fn v1() -> u32 { 1 }\n")?;
    let d1 = engine.finish_tool_step(&g1)?;
    let jj_c1 = d1.commit_after;
    let git_c1 = read_git_branch_commit_hex(host_path, "main").ok_or("missing git c1")?;

    let g2 = engine.begin_tool_step()?;
    vfs.write_file("/workspace/src/lib.rs", b"pub fn v2() -> u32 { 2 }\n")?;
    let d2 = engine.finish_tool_step(&g2)?;
    let jj_c2 = d2.commit_after;
    let git_c2 = read_git_branch_commit_hex(host_path, "main").ok_or("missing git c2")?;
    assert_ne!(git_c1, git_c2);

    let fsck_out = Command::new("git")
        .args(["fsck", "--full"])
        .current_dir(host_path)
        .output()?;
    assert!(
        fsck_out.status.success(),
        "git fsck failed: {}",
        String::from_utf8_lossy(&fsck_out.stderr)
    );

    // Simulate crash truncation, NUL reflog corruption, stale lockfile, and nested .git
    std::fs::write(host_path.join(".jj/vcs_state.json"), b"")?;
    let (c2_fanout, c2_rest) = split_sha1_fanout(&git_c2);
    let c2_loose_path = host_path.join(".git/objects").join(c2_fanout).join(c2_rest);
    std::fs::write(&c2_loose_path, b"")?;
    let mut head_reflog = std::fs::read(host_path.join(".git/logs/HEAD"))?;
    head_reflog.extend_from_slice(b"\0\0\0corrupt_line\n");
    std::fs::write(host_path.join(".git/logs/HEAD"), head_reflog)?;
    std::fs::write(host_path.join(".git/index.lock"), b"stale_lock")?;
    std::fs::create_dir_all(host_path.join("crates/nested_crate/.git"))?;

    let mut reopened = JjWorkspaceEngine::new_native_colocated(host_str, "/workspace")?;
    assert_eq!(reopened.jj_commit_id(), &jj_c2);
    assert!(!host_path.join(".git/index.lock").exists());
    assert!(!c2_loose_path.exists());
    assert_eq!(
        read_git_branch_commit_hex(host_path, "main").as_deref(),
        Some(git_c1.as_str())
    );

    let g3 = reopened.begin_tool_step()?;
    reopened
        .vfs()
        .write_file("/workspace/src/lib.rs", b"pub fn v3() -> u32 { 3 }\n")?;
    let _d3 = reopened.finish_tool_step(&g3)?;
    assert!(!host_path.join("crates/nested_crate/.git").exists());

    let fsck_after = Command::new("git")
        .args(["fsck", "--full"])
        .current_dir(host_path)
        .output()?;
    assert!(
        fsck_after.status.success(),
        "git fsck after self-heal failed: {}",
        String::from_utf8_lossy(&fsck_after.stderr)
    );
    assert_ne!(jj_c1, jj_c2);

    Ok(())
}

#[test]
fn test_deleted_path_history_recovery_and_shifted_histogram_line_blame() -> Result<(), VcsError> {
    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let mut engine = JjWorkspaceEngine::new_box_vfs(vfs.clone(), "/workspace")?;

    vfs.write_file(
        "/workspace/src/core.rs",
        b"pub fn core_alpha() {}\npub fn core_beta() {}\n",
    )?;
    vfs.write_file(
        "/workspace/src/helper.rs",
        b"pub fn compute_helper() -> bool { true }\n",
    )?;

    let agent_attr = VcsAttribution::from_tool_invocation(
        VcsActorKind::PrimaryAgent,
        "agent-main",
        "Primary Agent",
        (Some("conv-1".to_owned()), Some("turn-1".to_owned())),
        "edit_file",
        "call-1",
        &serde_json::json!({"path": "/workspace/src/core.rs"}),
    );
    let g1 = engine.begin_tool_step_with_attribution(Some(agent_attr))?;
    vfs.write_file(
        "/workspace/src/core.rs",
        b"// Header 1\n// Header 2\n// Header 3\npub fn core_alpha() {}\npub fn core_beta() {}\n",
    )?;
    let s1 = engine.finish_tool_step(&g1)?;
    let c_agent = s1.commit_after;

    let sub_attr = VcsAttribution::from_tool_invocation(
        VcsActorKind::Subagent,
        "subagent:reviewer",
        "Code Reviewer",
        (Some("conv-1".to_owned()), Some("turn-2".to_owned())),
        "fs_delete",
        "call-2",
        &serde_json::json!({"path": "/workspace/src/helper.rs"}),
    );
    let g2 = engine.begin_tool_step_with_attribution(Some(sub_attr))?;
    vfs.remove_file("/workspace/src/helper.rs")?;
    vfs.write_file(
        "/workspace/src/core.rs",
        b"// Header 1\n// Header 2\n// Header 3\npub fn core_alpha() {}\npub fn core_beta() {}\npub fn subagent_tail() {}\n",
    )?;
    let s2 = engine.finish_tool_step(&g2)?;
    let c_deleter = s2.commit_after;

    let blames = engine.blame_file("/workspace/src/core.rs")?;
    assert_eq!(blames.len(), 6);
    assert_eq!(blames.first().map(|b| &b.commit_id), Some(&c_agent));
    assert_eq!(blames.get(2).map(|b| &b.commit_id), Some(&c_agent));
    assert_eq!(
        blames
            .get(3)
            .and_then(|b| b.attribution.as_ref().map(|a| a.actor_kind)),
        Some(VcsActorKind::ExternalUser)
    );
    assert_eq!(
        blames.get(3).map(|b| b.line_content.as_str()),
        Some("pub fn core_alpha() {}")
    );
    assert_eq!(
        blames
            .get(4)
            .and_then(|b| b.attribution.as_ref().map(|a| a.actor_kind)),
        Some(VcsActorKind::ExternalUser)
    );
    assert_eq!(blames.get(5).map(|b| &b.commit_id), Some(&c_deleter));

    let recovery = engine
        .find_latest_deleted_path("/workspace/src/helper.rs")
        .ok_or_else(|| VcsError::InvalidOperation {
            detail: "expected deleted path recovery".to_owned(),
        })?;
    assert_eq!(recovery.restored_from_commit, c_agent);
    assert_eq!(recovery.removed_by_commit, Some(c_deleter));

    let shared_engine = Arc::new(Mutex::new(engine));
    let mut env = BoxEnv::new("/workspace")
        .with_external_handler(Arc::new(JjVcsBoxCommandHandler::new(shared_engine)));
    let restore_out = execute_pipeline(
        "git restore /workspace/src/helper.rs",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(restore_out.is_success());
    assert_eq!(
        vfs.read_to_string("/workspace/src/helper.rs")?,
        "pub fn compute_helper() -> bool { true }\n"
    );

    Ok(())
}
