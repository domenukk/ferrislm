// verification-level: V3
#![forbid(unsafe_code)]
//! Integration tests for `L78.E.3`: `/verify [recipe] [--save-skill]` Live Build-Launch-Probe
//! Verification & `/batch <instruction>` Worktree Fan-Out.
#![cfg(test)]

use std::sync::Arc;

use flm_box::{BoxVfs, InMemoryBoxVfs};
use flm_chat::{
    BatchExecutionPlan, BatchWorkUnit, MAX_CONCURRENT_BATCH_SUBAGENTS, TaskOwnershipTree,
    VerifyProbeSpec, VerifyRecipe, execute_batch_plan_in_worktrees, execute_verify_recipe,
};
use flm_vcs::JjWorkspaceEngine;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

#[tokio::test]
async fn test_verify_launches_and_probes_live_server_under_task_ownership_tree_and_saves_skill() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let tree = TaskOwnershipTree::new();

    // Bind a lightweight loopback HTTP test server to probe in Stage 3
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let local_addr = listener.local_addr().expect("local_addr").to_string();

    let server_handle = tokio::spawn(async move {
        let (mut socket, _peer) = listener.accept().await.expect("accept probe connection");
        let mut req_buf = [0_u8; 512];
        let _n = socket.read(&mut req_buf).await.expect("read probe request");
        let response = b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
        socket.write_all(response).await.expect("write response");
    });

    let recipe = VerifyRecipe {
        target_name: "health-api".to_owned(),
        build_command: "echo building_health_api_ok".to_owned(),
        launch_command: format!("serve --listen {local_addr}"),
        probe: VerifyProbeSpec::HttpGetContains {
            addr: local_addr,
            path: "/healthz".to_owned(),
            expected_status: 200,
            expected_body_substring: "{\"status\":\"ok\"}".to_owned(),
        },
        save_skill: true,
    };

    let receipt = execute_verify_recipe(temp_dir.path(), &tree, &recipe)
        .await
        .expect("execute_verify_recipe must succeed");

    server_handle.await.expect("join test server");

    assert!(receipt.build_output.contains("building_health_api_ok"));
    assert!(receipt.probe_passed);
    assert!(receipt.task_reaped_after_probe);
    assert!(receipt.probe_output.contains("{\"status\":\"ok\"}"));

    let saved_skill = receipt
        .saved_skill_path
        .expect("--save-skill must write skill.tmpl.md");
    assert!(saved_skill.exists());
    let skill_text = std::fs::read_to_string(&saved_skill).expect("read saved skill.tmpl.md");
    assert!(skill_text.contains("name: verify-health-api"));
    assert!(skill_text.contains("building_health_api_ok"));
}

#[tokio::test]
async fn test_batch_executes_isolated_worktree_units_and_merges_clean_diffs() {
    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    vfs.write_file("/workspace/src/mod_a.rs", b"pub const A: u32 = 1;\n")
        .expect("seed mod_a.rs");
    vfs.write_file("/workspace/src/mod_b.rs", b"pub const B: u32 = 1;\n")
        .expect("seed mod_b.rs");

    let mut engine =
        JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace").expect("init jj engine");

    let units = vec![
        BatchWorkUnit {
            unit_id: "unit_a".to_owned(),
            description: "Upgrade constant A to 10".to_owned(),
            target_files: vec!["/workspace/src/mod_a.rs".to_owned()],
            verify_command: "cargo test -p mod_a".to_owned(),
            file_edits: vec![(
                "/workspace/src/mod_a.rs".to_owned(),
                "pub const A: u32 = 10;\n".to_owned(),
            )],
        },
        BatchWorkUnit {
            unit_id: "unit_b".to_owned(),
            description: "Upgrade constant B to 20".to_owned(),
            target_files: vec!["/workspace/src/mod_b.rs".to_owned()],
            verify_command: "cargo test -p mod_b".to_owned(),
            file_edits: vec![(
                "/workspace/src/mod_b.rs".to_owned(),
                "pub const B: u32 = 20;\n".to_owned(),
            )],
        },
    ];

    let mut plan = BatchExecutionPlan::new("Upgrade constants A and B across modules", units);
    let table_md = plan.render_approval_table();
    assert!(table_md.contains("`unit_a`"));
    assert!(table_md.contains("`unit_b`"));

    // Executing before `/plan approve` must be rejected
    let unapproved_err = execute_batch_plan_in_worktrees(&mut engine, vfs.as_ref(), &plan).await;
    assert!(unapproved_err.is_err());

    plan.approve();
    let outcome = execute_batch_plan_in_worktrees(&mut engine, vfs.as_ref(), &plan)
        .await
        .expect("approved batch plan must execute and merge cleanly");

    assert_eq!(outcome.unit_receipts.len(), 2);
    assert!(outcome.max_observed_concurrency <= MAX_CONCURRENT_BATCH_SUBAGENTS);
    assert!(outcome.conflict_card.is_none());
    assert_ne!(outcome.base_commit, outcome.merged_commit);

    // Verify that both isolated worktree diffs are present in the merged working copy!
    let merged_a = vfs
        .read_to_string("/workspace/src/mod_a.rs")
        .expect("read merged mod_a.rs");
    let merged_b = vfs
        .read_to_string("/workspace/src/mod_b.rs")
        .expect("read merged mod_b.rs");
    assert_eq!(merged_a, "pub const A: u32 = 10;\n");
    assert_eq!(merged_b, "pub const B: u32 = 20;\n");
}
