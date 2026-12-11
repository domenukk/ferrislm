// verification-level: V5
//! Acceptance tests for L71.C.3:
//! End-to-End `ConversationTree` <-> `JjWorkspaceEngine` Branch Checkout & Swarm Merge in `flm-chat`
//! (`docs/agent/jj_workspace_vcs.md` §5–§6).
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_box::{BoxVfs, InMemoryBoxVfs};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId, events::ChatEvent,
    redb_store::RedbTrajectoryStore, store::ConversationStore, tree::ConversationTree,
    types::ConversationId,
};
use flm_vcs::JjWorkspaceEngine;
use tempfile::TempDir;

const TEST_CHANGE_ID: &str = "kkmpptxz";
const TEST_COMMIT_ID: &str = "c0ffee1234567890abcdef1234567890abcdef12";
const TEST_OP_ID: &str = "op-0000000000000042";

const WORKSPACE_DIR: &str = "/workspace";
const TEST_FILE_SHARED: &str = "/workspace/src/shared.rs";
const TEST_FILE_A: &str = "/workspace/src/a.rs";
const TEST_FILE_B: &str = "/workspace/src/b.rs";
const TEST_CONFIG_FILE: &str = "/workspace/config.txt";

const CONTENT_BASE: &str = "line 1\nshared base line\nline 3\n";
const CONTENT_SA1: &str = "line 1\nsubagent 1 edit\nline 3\n";
const CONTENT_SA2: &str = "line 1\nsubagent 2 edit\nline 3\n";

const CONFIG_BASE: &str = "config=base\n";
const CONFIG_BRANCH_A: &str = "config=branch_a\n";
const CONFIG_BRANCH_B: &str = "config=branch_b\n";

#[derive(Debug, Clone)]
struct MockInferenceBackend {
    caps: flm_agent::BackendCaps,
}

impl MockInferenceBackend {
    fn new() -> Self {
        Self {
            caps: flm_agent::BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: flm_agent::TokenCount::new(4096),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

impl flm_agent::InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }

    fn generate(&self, _request: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(MockHandle);
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockHandle;

impl flm_agent::GenerationHandle for MockHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { None })
    }

    fn abort(&mut self) {}
}

async fn open_test_chat_app(temp_dir: &TempDir) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(MockInferenceBackend::new())).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

#[tokio::test]
async fn test_message_lineage_metadata_roundtrips_redb_and_tree() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let store = RedbTrajectoryStore::open(tmp.path()).await?;

    let conv_id = ConversationId::new("conv-lineage-test");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());

    let msg1_id = tree.append_user_message("hello from branch root".to_owned(), Vec::new())?;
    let msg2_id = tree.append_assistant_placeholder(None)?;

    if let Some(node) = tree.nodes.get_mut(&msg2_id) {
        node.message.meta.jj_change_id = Some(TEST_CHANGE_ID.to_owned());
        node.message.meta.jj_commit_id = Some(TEST_COMMIT_ID.to_owned());
        node.message.meta.jj_op_id = Some(TEST_OP_ID.to_owned());
    }

    // Verify in-memory accessors
    let node = tree
        .nodes
        .get(&msg2_id)
        .ok_or_else(|| flm_chat::ChatError::NodeNotFound {
            id: msg2_id.clone(),
        })?;
    assert_eq!(node.jj_change_id(), Some(TEST_CHANGE_ID));
    assert_eq!(node.jj_commit_id(), Some(TEST_COMMIT_ID));
    assert_eq!(node.jj_op_id(), Some(TEST_OP_ID));

    // Persist tree to RedbTrajectoryStore
    store.save_snapshot(&conv_id, &tree).await?;

    // Reload tree from store
    let loaded_tree = store.load_conversation(&conv_id).await?;
    let loaded_node =
        loaded_tree
            .nodes
            .get(&msg2_id)
            .ok_or_else(|| flm_chat::ChatError::NodeNotFound {
                id: msg2_id.clone(),
            })?;

    assert_eq!(loaded_node.jj_change_id(), Some(TEST_CHANGE_ID));
    assert_eq!(loaded_node.jj_commit_id(), Some(TEST_COMMIT_ID));
    assert_eq!(loaded_node.jj_op_id(), Some(TEST_OP_ID));

    // Ancestor commit lookup finds nearest stamped ancestor
    let ancestor_cid = ChatApp::find_ancestor_commit_id(&loaded_tree, &msg2_id);
    assert_eq!(ancestor_cid.as_deref(), Some(TEST_COMMIT_ID));

    // Root user message has no commit ID
    let root_ancestor = ChatApp::find_ancestor_commit_id(&loaded_tree, &msg1_id);
    assert_eq!(root_ancestor, None);

    Ok(())
}

#[tokio::test]
async fn test_conversational_branch_switching_and_checkout_syncs_workspace()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let app = open_test_chat_app(&tmp).await?;

    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new(WORKSPACE_DIR));
    vfs.write_file(TEST_CONFIG_FILE, CONFIG_BASE.as_bytes())?;

    let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), WORKSPACE_DIR)?;
    let c0 = engine.jj_commit_id().clone();

    // Create branch A
    let _branch_a_lineage = engine.create_branch_from(&c0, "branch a")?;
    let guard_a = engine.begin_tool_step()?;
    vfs.write_file(TEST_CONFIG_FILE, CONFIG_BRANCH_A.as_bytes())?;
    let diff_a = engine.finish_tool_step(&guard_a)?;
    let commit_a = diff_a.commit_after;

    // Create branch B from c0
    let _branch_b_lineage = engine.create_branch_from(&c0, "branch b")?;
    let guard_b = engine.begin_tool_step()?;
    vfs.write_file(TEST_CONFIG_FILE, CONFIG_BRANCH_B.as_bytes())?;
    let diff_b = engine.finish_tool_step(&guard_b)?;
    let commit_b = diff_b.commit_after;

    // Attach workspace VCS engine to ChatApp
    app.attach_workspace_vcs(engine).await;

    // Build conversation tree with 2 branches matching commit_a and commit_b
    let conv = app.create(PresetId::assistant()).await?;
    let mut tree = app.get_conversation(&conv).await?;

    // Message on root
    let root_msg = tree.append_user_message("prompt root".to_owned(), Vec::new())?;
    if let Some(node) = tree.nodes.get_mut(&root_msg) {
        node.message.meta.jj_commit_id = Some(c0.0.clone());
    }

    // Branch A
    let (first_user_node, first_asst_node) =
        tree.branch_user_message(&root_msg, "branch a prompt".to_owned())?;
    let first_branch_id = tree.active_branch();
    if let Some(node) = tree.nodes.get_mut(&first_user_node) {
        node.message.meta.jj_commit_id = Some(commit_a.0.clone());
    }
    if let Some(node) = tree.nodes.get_mut(&first_asst_node) {
        node.message.meta.jj_commit_id = Some(commit_a.0.clone());
    }

    // Branch B from root_msg
    let (_second_user_node, second_asst_node) =
        tree.branch_user_message(&root_msg, "branch b prompt".to_owned())?;
    let second_branch_id = tree.active_branch();
    if let Some(node) = tree.nodes.get_mut(&second_asst_node) {
        node.message.meta.jj_commit_id = Some(commit_b.0.clone());
    }

    // Save conversation tree through ChatApp
    app.save_conversation(&conv, tree).await?;

    // Checkout Branch A: working copy config file must switch to Branch A content
    app.checkout_branch(&conv, &first_branch_id).await?;
    assert_eq!(
        vfs.read_to_string(TEST_CONFIG_FILE)?,
        CONFIG_BRANCH_A,
        "workspace config file should match branch A snapshot"
    );

    // Checkout Branch B: working copy config file must switch to Branch B content
    app.switch_branch(&conv, &second_branch_id).await?;
    assert_eq!(
        vfs.read_to_string(TEST_CONFIG_FILE)?,
        CONFIG_BRANCH_B,
        "workspace config file should match branch B snapshot"
    );

    // Edit and branch off first_user_node: working copy must automatically sync back to commit_a!
    let mut turn_stream = app
        .edit_and_branch(
            conv.clone(),
            first_user_node,
            "edited prompt branching from a".to_owned(),
        )
        .await?;
    while let Some(event) = turn_stream.next().await {
        assert_ne!(event.event_type(), "");
    }
    assert_eq!(
        vfs.read_to_string(TEST_CONFIG_FILE)?,
        CONFIG_BRANCH_A,
        "edit_and_branch must restore working copy files to the branched message commit"
    );

    Ok(())
}

#[tokio::test]
async fn test_subagent_swarm_merge_emits_conflict_resolution_event_on_overlapping_edits()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let app = open_test_chat_app(&tmp).await?;

    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new(WORKSPACE_DIR));
    vfs.write_file(TEST_FILE_SHARED, CONTENT_BASE.as_bytes())?;

    let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), WORKSPACE_DIR)?;
    let c0 = engine.jj_commit_id().clone();

    // Subagent 1 edits line 2
    let _sa1_lineage = engine.create_branch_from(&c0, "subagent 1")?;
    let g1 = engine.begin_tool_step()?;
    vfs.write_file(TEST_FILE_SHARED, CONTENT_SA1.as_bytes())?;
    let d1 = engine.finish_tool_step(&g1)?;
    let c1 = d1.commit_after;

    // Subagent 2 edits line 2 (overlapping conflict)
    let _sa2_lineage = engine.create_branch_from(&c0, "subagent 2")?;
    let g2 = engine.begin_tool_step()?;
    vfs.write_file(TEST_FILE_SHARED, CONTENT_SA2.as_bytes())?;
    let d2 = engine.finish_tool_step(&g2)?;
    let c2 = d2.commit_after;

    app.attach_workspace_vcs(engine).await;

    let conv = app.create(PresetId::assistant()).await?;
    let mut event_rx = app.subscribe_events();

    // Perform subagent swarm merge
    let (_merged_cid, conflict_card_opt) = app
        .merge_subagent_swarm_commits(&conv, &c0, &[c1, c2])
        .await?;

    // Verify conflict card is present
    let card = conflict_card_opt.ok_or_else(|| flm_chat::ChatError::Internal {
        details: "expected conflict card on overlapping edits".to_owned(),
    })?;
    assert!(
        card.conflicted_paths.contains(&TEST_FILE_SHARED.to_owned()),
        "conflicted paths must include {TEST_FILE_SHARED}"
    );

    // Verify broadcast event was emitted
    let mut received_conflict_event = false;
    while let Ok(event) = event_rx.try_recv() {
        if let ChatEvent::ConflictResolutionRequired(emitted_card) = event {
            assert_eq!(emitted_card.conflicted_paths, card.conflicted_paths);
            received_conflict_event = true;
            break;
        }
    }
    assert!(
        received_conflict_event,
        "ChatEvent::ConflictResolutionRequired must be emitted on swarm merge conflict"
    );

    Ok(())
}

#[tokio::test]
async fn test_subagent_swarm_merge_clean_on_disjoint_edits() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let app = open_test_chat_app(&tmp).await?;

    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new(WORKSPACE_DIR));
    vfs.write_file(TEST_FILE_SHARED, CONTENT_BASE.as_bytes())?;

    let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), WORKSPACE_DIR)?;
    let c0 = engine.jj_commit_id().clone();

    // Subagent 1 adds file A
    let _sa1_lineage = engine.create_branch_from(&c0, "subagent 1")?;
    let g1 = engine.begin_tool_step()?;
    vfs.write_file(TEST_FILE_A, b"pub fn func_a() {}\n")?;
    let d1 = engine.finish_tool_step(&g1)?;
    let c1 = d1.commit_after;

    // Subagent 2 adds file B
    let _sa2_lineage = engine.create_branch_from(&c0, "subagent 2")?;
    let g2 = engine.begin_tool_step()?;
    vfs.write_file(TEST_FILE_B, b"pub fn func_b() {}\n")?;
    let d2 = engine.finish_tool_step(&g2)?;
    let c2 = d2.commit_after;

    app.attach_workspace_vcs(engine).await;

    let conv = app.create(PresetId::assistant()).await?;
    let mut event_rx = app.subscribe_events();

    // Complete swarm merge
    let merged_cid = app.complete_subagent_swarm(&conv, &c0, &[c1, c2]).await?;
    assert_ne!(merged_cid.0, "");

    // Verify both disjoint files are present in the merged working copy
    assert!(
        vfs.exists(TEST_FILE_A),
        "file A should exist after clean merge"
    );
    assert!(
        vfs.exists(TEST_FILE_B),
        "file B should exist after clean merge"
    );

    // Verify NO conflict resolution event was emitted
    while let Ok(event) = event_rx.try_recv() {
        assert!(
            !matches!(event, ChatEvent::ConflictResolutionRequired(_)),
            "no ConflictResolutionRequired event should be emitted on disjoint clean merge"
        );
    }

    Ok(())
}
