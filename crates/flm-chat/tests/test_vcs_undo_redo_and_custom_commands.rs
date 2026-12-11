// verification-level: V5
//! Integration tests for `L130.C.1`:
//! 1. Bidirectional `/undo` (`Ctrl+X U`) and `/redo` (`Ctrl+X R`) wired with [`TurnVcsGuard`],
//!    [`RedoStack`], and per-turn [`TurnDiffSummary`] (`crates/flm-chat/src/rewind.rs` &
//!    `crates/flm-chat/src/commands/slash_commands.rs`).
//! 2. User and project custom Markdown slash command templates (`.flm/commands/*.md` &
//!    `.opencode/command/*.md`) with YAML frontmatter, `$ARGUMENTS`, `$1`..`$9`, `@file`
//!    attachments, and policy-gated `` !`cmd` `` shell output interpolation
//!    (`crates/flm-chat/src/commands/custom_markdown_commands.rs`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    Message, MessageMeta, Role, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig,
    commands::{
        CommandSafetyPolicy, CustomCommandSourceKind, CustomMarkdownCommandRegistry, RedoStack,
        TurnDiffSummary, TurnVcsGuard, UndoRedoDirection, execute_vcs_redo, execute_vcs_undo,
    },
    slash_commands::SlashCommandOutcome,
    types::{BranchId, MessageId, PresetId, TurnExecutionStatus, current_timestamp_secs},
};
use flm_vcs::{DiffFileStatus, JjWorkspaceEngine};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 4096;

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock generation uncalled".to_owned()) })
    }
}

async fn create_test_app_with_workspace() -> (ChatApp, tempfile::TempDir, tempfile::TempDir) {
    let store_dir = tempdir().expect("store tempdir created");
    let workspace_dir = tempdir().expect("workspace tempdir created");
    let backend = Arc::new(MockBackend::new());
    let app = ChatApp::open(ChatConfig::new(store_dir.path()), backend)
        .await
        .expect("chat app opened");

    let initial_file = workspace_dir.path().join("src_lib.rs");
    std::fs::write(&initial_file, "pub fn answer() -> u32 {\n    41\n}\n")
        .expect("initial workspace file written");

    let ws_str = workspace_dir
        .path()
        .to_str()
        .expect("valid UTF-8 workspace path");
    let engine = JjWorkspaceEngine::new_native_colocated(ws_str, "/workspace")
        .expect("colocated JjWorkspaceEngine initialized");
    app.attach_workspace_vcs(engine).await;

    (app, store_dir, workspace_dir)
}

fn append_turn_node(
    app_tree: &mut flm_chat::tree::ConversationTree,
    id_str: &str,
    text: &str,
) -> MessageId {
    let now = current_timestamp_secs();
    let msg_id = MessageId::new(id_str.to_owned());
    let parent_id = app_tree.cursor.clone();
    let node = flm_chat::tree::MessageNode {
        id: msg_id.clone(),
        parent: parent_id.clone(),
        children: Vec::new(),
        message: Message {
            id: msg_id.clone(),
            role: Role::Assistant,
            content: vec![ContentPart::Text(text.to_owned())],
            meta: MessageMeta {
                created_at: Some(now),
                parent: parent_id.clone(),
                ..Default::default()
            },
        },
        branch_id: BranchId::new("main"),
        created_at: now,
        attachments: Vec::new(),
        resolved_content_parts: Vec::new(),
        tool_timings: Vec::new(),
        execution_status: Some(TurnExecutionStatus::Completed),
        checkpoint_id: None,
        model_binding: None,
    };
    if let Some(ref pid) = parent_id {
        if let Some(pnode) = app_tree.nodes.get_mut(pid) {
            pnode.children.push(msg_id.clone());
        }
    } else {
        app_tree.root = Some(msg_id.clone());
    }
    app_tree.nodes.insert(msg_id.clone(), node);
    app_tree.cursor = Some(msg_id.clone());
    app_tree.updated_at = now;
    msg_id
}

#[tokio::test]
async fn bidirectional_slash_undo_and_redo_restores_vcs_files_and_diff_summary() {
    let (app, _store_dir, workspace_dir) = create_test_app_with_workspace().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let lib_file = workspace_dir.path().join("src_lib.rs");
    let added_file = workspace_dir.path().join("new_module.rs");

    // 1. Begin a TurnVcsGuard before the mutating turn
    let guard: TurnVcsGuard = app
        .begin_turn_vcs_guard()
        .await
        .expect("begin_turn_vcs_guard succeeded")
        .expect("VCS engine is attached");

    // 2. Perform file mutations in the workspace during the turn
    std::fs::write(&lib_file, "pub fn answer() -> u32 {\n    42\n}\n")
        .expect("modified src_lib.rs");
    std::fs::write(&added_file, "pub const EXTRA: &str = \"hello\";\n")
        .expect("created new_module.rs");

    let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
    let root_cursor = tree.cursor.clone();
    let turn1_node_id = append_turn_node(
        &mut tree,
        "msg_turn_1",
        "Updated answer() to 42 and added new_module.rs",
    );
    app.save_tree(&conv_id, tree, Vec::new())
        .await
        .expect("saved tree");

    // 3. Finish TurnVcsGuard and verify TurnDiffSummary
    let diff_summary: TurnDiffSummary = app
        .finish_turn_vcs_guard(&conv_id, &guard, Some(turn1_node_id.clone()))
        .await
        .expect("finish_turn_vcs_guard succeeded");

    assert_eq!(diff_summary.files.len(), 2);
    assert!(diff_summary.total_lines_added >= 2);
    assert!(diff_summary.total_lines_removed >= 1);
    assert!(
        diff_summary
            .files
            .iter()
            .any(|f| f.path.ends_with("new_module.rs") && f.status == DiffFileStatus::Added)
    );
    assert!(
        diff_summary
            .files
            .iter()
            .any(|f| f.path.ends_with("src_lib.rs") && f.status == DiffFileStatus::Modified)
    );
    assert_eq!(app.redo_stack_depth(&conv_id), 0);

    // 4. Execute `/undo` slash command -> rewinds cursor AND rolls back workspace files on disk
    let undo_outcome = app
        .execute_slash_command(&conv_id, "/undo")
        .await
        .expect("/undo succeeded");
    assert_eq!(
        undo_outcome,
        SlashCommandOutcome::Undone { message_count: 1 }
    );
    assert_eq!(app.redo_stack_depth(&conv_id), 1);

    let tree_after_undo = app
        .get_conversation(&conv_id)
        .await
        .expect("tree after undo");
    assert_eq!(tree_after_undo.cursor, root_cursor);
    assert_eq!(
        std::fs::read_to_string(&lib_file).expect("src_lib.rs exists"),
        "pub fn answer() -> u32 {\n    41\n}\n"
    );
    assert!(
        !added_file.exists(),
        "new_module.rs should be removed on /undo rollback"
    );

    // 5. Execute `/redo` slash command -> pops RedoStack, restores cursor AND re-applies workspace files
    let redo_outcome = app
        .execute_slash_command(&conv_id, "/redo")
        .await
        .expect("/redo succeeded");
    match redo_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(
                msg.contains("Redid 1 turn(s)") && msg.contains("src_lib.rs"),
                "expected redo summary badge, got: {msg}"
            );
        }
        other => panic!("expected SlashCommandOutcome::Message from /redo, got: {other:?}"),
    }
    assert_eq!(app.redo_stack_depth(&conv_id), 0);

    let tree_after_redo = app
        .get_conversation(&conv_id)
        .await
        .expect("tree after redo");
    assert_eq!(tree_after_redo.cursor, Some(turn1_node_id));
    assert_eq!(
        std::fs::read_to_string(&lib_file).expect("src_lib.rs restored"),
        "pub fn answer() -> u32 {\n    42\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(&added_file).expect("new_module.rs restored"),
        "pub const EXTRA: &str = \"hello\";\n"
    );

    // 6. Direct execute_vcs_undo / execute_vcs_redo roundtrip verification
    let mut standalone_stack = RedoStack::new();
    standalone_stack.record_turn_completion(
        tree_after_redo.cursor.clone(),
        guard.clone(),
        diff_summary.clone(),
    );
    let mut tree_copy = tree_after_redo.clone();
    let mut vcs_lock = app.workspace_vcs().write().await;
    let undo_direct = execute_vcs_undo(
        &conv_id,
        &mut tree_copy,
        vcs_lock.as_mut(),
        &mut standalone_stack,
    )
    .expect("direct execute_vcs_undo");
    assert_eq!(undo_direct.direction, UndoRedoDirection::Undo);
    assert_eq!(standalone_stack.len(), 1);

    let redo_direct = execute_vcs_redo(&mut tree_copy, vcs_lock.as_mut(), &mut standalone_stack)
        .expect("direct execute_vcs_redo");
    drop(vcs_lock);
    assert_eq!(redo_direct.direction, UndoRedoDirection::Redo);
    assert_eq!(standalone_stack.len(), 0);
}

#[tokio::test]
async fn custom_markdown_commands_support_yaml_frontmatter_positional_args_file_attachments_and_policy_gated_shell()
 {
    let (app, _store_dir, workspace_dir) = create_test_app_with_workspace().await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let ws = workspace_dir.path();
    let flm_cmd_dir = ws.join(".flm/commands");
    let opencode_cmd_dir = ws.join(".opencode/command");
    std::fs::create_dir_all(&flm_cmd_dir).expect("created .flm/commands");
    std::fs::create_dir_all(&opencode_cmd_dir).expect("created .opencode/command");

    std::fs::write(
        ws.join("notes.txt"),
        "release_checklist: verify migrations and benchmarks\n",
    )
    .expect("wrote notes.txt");

    std::fs::write(
        opencode_cmd_dir.join("audit.md"),
        "---\ndescription: OpenCode fallback audit\nagent: explore\n---\nFallback $ARGUMENTS",
    )
    .expect("wrote .opencode/command/audit.md");

    std::fs::write(
        flm_cmd_dir.join("audit.md"),
        "---\ndescription: Deep security & release audit\nagent: review\nmodel: anthropic/claude-sonnet-4-5\nsubtask: true\n---\nTarget: $1 | Scope: $2 | All: $ARGUMENTS\nEnv: !`printf 'SAFE_SHELL_OK'`\nContext: @notes.txt",
    )
    .expect("wrote .flm/commands/audit.md");

    std::fs::write(
        opencode_cmd_dir.join("triage.md"),
        "---\ndescription: Triage issue\nagent: plan\nsubtask: false\n---\nTriage issue #$1 ($2) with args: $ARGUMENTS",
    )
    .expect("wrote .opencode/command/triage.md");

    std::fs::write(
        flm_cmd_dir.join("unsafe-nuke.md"),
        "---\ndescription: Dangerous command\n---\nRun: !`rm -rf / --no-preserve-root`",
    )
    .expect("wrote unsafe-nuke.md");

    std::fs::write(
        flm_cmd_dir.join("escape-path.md"),
        "---\ndescription: Traversal attempt\n---\nRead @../outside_secret.txt",
    )
    .expect("wrote escape-path.md");

    let registry = CustomMarkdownCommandRegistry::discover(ws, None);
    let audit_tpl = registry.get("audit").expect("audit command discovered");
    assert_eq!(audit_tpl.source_kind, CustomCommandSourceKind::ProjectFlm);
    assert_eq!(
        audit_tpl.frontmatter.description.as_deref(),
        Some("Deep security & release audit")
    );
    assert_eq!(audit_tpl.frontmatter.agent.as_deref(), Some("review"));
    assert_eq!(
        audit_tpl.frontmatter.model.as_deref(),
        Some("anthropic/claude-sonnet-4-5")
    );
    assert!(audit_tpl.frontmatter.subtask);

    let triage_tpl = registry.get("triage").expect("triage command discovered");
    assert_eq!(
        triage_tpl.source_kind,
        CustomCommandSourceKind::ProjectOpenCode
    );
    assert_eq!(triage_tpl.frontmatter.agent.as_deref(), Some("plan"));
    assert!(!triage_tpl.frontmatter.subtask);

    let expanded = registry
        .expand(
            "audit",
            r#"auth_service "strict mode""#,
            ws,
            &CommandSafetyPolicy::permissive(),
        )
        .expect("audit expansion succeeded");
    assert_eq!(
        expanded.positional_args,
        vec!["auth_service", "strict mode"]
    );
    assert!(expanded.expanded_prompt.contains(
        r#"Target: auth_service | Scope: strict mode | All: auth_service "strict mode""#
    ));
    assert!(expanded.expanded_prompt.contains("Env: SAFE_SHELL_OK"));
    assert_eq!(expanded.attached_files.len(), 1);
    assert_eq!(expanded.attached_files[0].relative_path, "notes.txt");
    assert!(
        expanded
            .expanded_prompt
            .contains(r#"<attached_file path="notes.txt">"#)
    );
    assert!(
        expanded
            .expanded_prompt
            .contains("release_checklist: verify migrations and benchmarks")
    );

    let blocked_res = registry.expand("unsafe-nuke", "", ws, &CommandSafetyPolicy::permissive());
    assert!(
        blocked_res.is_err(),
        "Forbidden shell command inside !`...` must be rejected by CommandSafetyPolicy"
    );

    let traversal_res = registry.expand("escape-path", "", ws, &CommandSafetyPolicy::permissive());
    assert!(
        traversal_res.is_err(),
        "@../outside_secret.txt path traversal must be rejected"
    );

    let slash_outcome = app
        .execute_slash_command(&conv_id, r#"/audit payment_gateway "pci-dss""#)
        .await
        .expect("ChatApp executed /audit custom markdown command");
    match slash_outcome {
        SlashCommandOutcome::Message(rendered) => {
            assert!(rendered.contains("Target: payment_gateway | Scope: pci-dss"));
            assert!(rendered.contains("Env: SAFE_SHELL_OK"));
            assert!(rendered.contains(r#"<attached_file path="notes.txt">"#));
        }
        other => panic!("expected SlashCommandOutcome::Message for /audit, got: {other:?}"),
    }
}

#[tokio::test]
async fn test_multi_turn_undo_redo_rewind_continue_fork_and_queue_invariants() {
    let store_dir = tempdir().expect("store tempdir created");
    let workspace_dir = tempdir().expect("workspace tempdir created");
    let initial_file = workspace_dir.path().join("src_lib.rs");
    let added_file = workspace_dir.path().join("new_module.rs");
    std::fs::write(&initial_file, "pub fn answer() -> u32 {\n    41\n}\n")
        .expect("initial workspace file written");

    let cfg = ChatConfig::new(store_dir.path()).with_workdir(workspace_dir.path());
    let backend = Arc::new(MockBackend::new());
    let app = ChatApp::open(cfg, backend).await.expect("chat app opened");
    let ws_str = workspace_dir
        .path()
        .to_str()
        .expect("valid UTF-8 workspace path");
    let engine = JjWorkspaceEngine::new_native_colocated(ws_str, "/workspace")
        .expect("colocated JjWorkspaceEngine initialized");
    app.attach_workspace_vcs(engine).await;

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    // 1. Append a real 2-node Turn 1 (User -> Assistant) and Turn 2 (User -> Assistant) with VCS + Checkpoint mutations
    let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
    let u1 = tree
        .append_user_message("Turn 1: check answer()".to_owned(), Vec::new())
        .expect("append u1");
    let a1 = tree
        .append_assistant_message("answer() currently returns 41.".to_owned())
        .expect("append a1");

    let guard_t2 = app
        .begin_turn_vcs_guard()
        .await
        .expect("begin_turn_vcs_guard")
        .expect("vcs attached");
    let u2 = tree
        .append_user_message("Turn 2: update answer() to 42".to_owned(), Vec::new())
        .expect("append u2");
    let a2 = tree
        .append_assistant_message("Updated answer() to 42 and added new_module.rs.".to_owned())
        .expect("append a2");
    {
        let mut cp_store = app
            .inner()
            .runtime_persistence
            .checkpoint_store
            .lock()
            .expect("lock checkpoint_store");
        let _cp = flm_chat::rewind::ensure_pre_mutation_checkpoint(
            &mut tree,
            &a2,
            "file_write",
            workspace_dir.path(),
            &mut cp_store,
        )
        .expect("capture pre-mutation checkpoint");
    }
    std::fs::write(&initial_file, "pub fn answer() -> u32 {\n    42\n}\n")
        .expect("mutate src_lib.rs");
    std::fs::write(&added_file, "pub const EXTRA: u32 = 99;\n").expect("create new_module.rs");
    app.save_tree(&conv_id, tree, Vec::new())
        .await
        .expect("save tree after turn 2");
    let _diff_t2 = app
        .finish_turn_vcs_guard(&conv_id, &guard_t2, Some(a2.clone()))
        .await
        .expect("finish_turn_vcs_guard");

    // 2. Enqueue follow-up prompts in the queue before rolling back
    let q_depth = app
        .queue_message(
            conv_id.clone(),
            flm_chat::queue::QueuedMessageItem::next_turn("Queued Step 3", Vec::new()),
        )
        .await
        .expect("enqueue item 1");
    assert_eq!(q_depth, 1);

    // 3. Execute `/undo` -> must step back BOTH (u2, a2) (message_count == 2), land on a1, roll back files, and pause the queue!
    let undo_out = app
        .execute_slash_command(&conv_id, "/undo")
        .await
        .expect("/undo succeeded");
    assert_eq!(undo_out, SlashCommandOutcome::Undone { message_count: 2 });

    let tree_after_undo = app
        .get_conversation(&conv_id)
        .await
        .expect("tree after undo");
    tree_after_undo
        .validate_invariants()
        .expect("tree invariants valid after undo");
    assert_eq!(tree_after_undo.cursor, Some(a1.clone()));
    assert_eq!(
        tree_after_undo.active_messages().len(),
        2,
        "Active messages after /undo must be [u1, a1] (got {:?})",
        tree_after_undo
            .active_messages()
            .iter()
            .map(|m| (&m.id, m.role))
            .collect::<Vec<_>>()
    );
    assert_eq!(tree_after_undo.active_messages()[0].id, u1);
    assert_eq!(tree_after_undo.active_messages()[1].id, a1);
    assert_eq!(
        std::fs::read_to_string(&initial_file).expect("read src_lib.rs"),
        "pub fn answer() -> u32 {\n    41\n}\n"
    );
    assert!(!added_file.exists());

    let queue_after_undo = app.get_queue(&conv_id).await;
    assert_eq!(queue_after_undo.len(), 1);
    assert!(
        queue_after_undo.state.is_paused(),
        "Non-empty queue must be paused on /undo so queued items do not auto-fire onto rolled-back state"
    );

    // 4. Execute `/redo` via `send` (`execute_slash_command_turn`) -> must restore (u2, a2) WITHOUT appending a synthetic `/redo` message!
    let mut redo_stream = app
        .send(conv_id.clone(), flm_chat::UserInput::text("/redo"))
        .await
        .expect("send /redo");
    while redo_stream.next().await.is_some() {}

    let tree_after_redo = app
        .get_conversation(&conv_id)
        .await
        .expect("tree after redo");
    assert_eq!(tree_after_redo.cursor, Some(a2.clone()));
    assert_eq!(
        tree_after_redo.active_messages().len(),
        4,
        "/redo via send() must restore [u1, a1, u2, a2] without appending synthetic slash turn nodes"
    );
    assert_eq!(
        std::fs::read_to_string(&initial_file).expect("read src_lib.rs after redo"),
        "pub fn answer() -> u32 {\n    42\n}\n"
    );
    assert!(added_file.exists());

    // 5. Execute `/rewind 1 both` via `send` (`execute_slash_command_turn`) -> must step back (u2, a2) to a1 and restore v1 files!
    let mut rewind_stream = app
        .send(conv_id.clone(), flm_chat::UserInput::text("/rewind 1 both"))
        .await
        .expect("send /rewind 1 both");
    while rewind_stream.next().await.is_some() {}

    let tree_after_rewind = app
        .get_conversation(&conv_id)
        .await
        .expect("tree after rewind");
    assert_eq!(tree_after_rewind.cursor, Some(a1.clone()));
    assert_eq!(tree_after_rewind.active_messages().len(), 2);
    assert_eq!(
        std::fs::read_to_string(&initial_file).expect("read src_lib.rs after rewind"),
        "pub fn answer() -> u32 {\n    41\n}\n"
    );
    assert!(!added_file.exists());

    // 6. Continue chatting from the rewound state ("works on from there"): append Turn 2b (u2_b -> a2_b)
    let guard_t2b = app
        .begin_turn_vcs_guard()
        .await
        .expect("begin_turn_vcs_guard t2b")
        .expect("vcs attached");
    let mut tree_branch = app.get_conversation(&conv_id).await.expect("get tree");
    let u2_b = tree_branch
        .append_user_message(
            "Turn 2b: alternative implementation returning 100".to_owned(),
            Vec::new(),
        )
        .expect("append u2_b");
    let a2_b = tree_branch
        .append_assistant_message("Updated answer() to 100 on branch B.".to_owned())
        .expect("append a2_b");
    std::fs::write(&initial_file, "pub fn answer() -> u32 {\n    100\n}\n")
        .expect("mutate src_lib.rs to 100");
    app.save_tree(&conv_id, tree_branch, Vec::new())
        .await
        .expect("save branched tree");
    let _diff_t2b = app
        .finish_turn_vcs_guard(&conv_id, &guard_t2b, Some(a2_b.clone()))
        .await
        .expect("finish_turn_vcs_guard t2b");

    let tree_continued = app
        .get_conversation(&conv_id)
        .await
        .expect("tree continued");
    tree_continued
        .validate_invariants()
        .expect("tree invariants valid after continuing from rewind");
    let active_continued = tree_continued.active_messages();
    assert_eq!(active_continued.len(), 4);
    assert_eq!(active_continued[0].id, u1);
    assert_eq!(active_continued[1].id, a1);
    assert_eq!(active_continued[2].id, u2_b);
    assert_eq!(active_continued[3].id, a2_b);
    // Original u2 remains as a sibling child under a1!
    let a1_children = &tree_continued.nodes.get(&a1).expect("a1 node").children;
    assert!(a1_children.contains(&u2) && a1_children.contains(&u2_b));

    verify_fork_introspection_and_clear(&app, &conv_id, &a1).await;
}

async fn verify_fork_introspection_and_clear(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    a1: &MessageId,
) {
    // 7. Fork the conversation twice (`fork_1` and `fork_2`) and verify:
    //    - clean empty queue on forks
    //    - `/undo` works inside the forked conversation (inherited RedoStack)
    //    - `list_trajectories` and `to="parent"` introspection see parent, children, and siblings!
    let fork_1 = app
        .fork_conversation(conv_id, None, Some("Fork Alpha".to_owned()))
        .await
        .expect("fork 1");
    let fork_1_id = fork_1.conversation_id.clone();
    let fork_2 = app
        .fork_conversation(conv_id, Some(a1.clone()), Some("Fork Beta".to_owned()))
        .await
        .expect("fork 2");
    let fork_2_id = fork_2.conversation_id.clone();

    assert!(
        app.get_queue(&fork_1_id).await.is_empty(),
        "Forked conversation must start with a clean empty TurnQueueController"
    );

    // `/undo` inside `fork_1` must undo Turn 2b (u2_b, a2_b) back to a1!
    let fork_undo = app
        .execute_slash_command(&fork_1_id, "/undo")
        .await
        .expect("/undo in fork_1");
    assert_eq!(fork_undo, SlashCommandOutcome::Undone { message_count: 2 });
    let fork_1_after_undo = app.get_conversation(&fork_1_id).await.expect("get fork_1");
    assert_eq!(fork_1_after_undo.cursor, Some(a1.clone()));
    assert_eq!(fork_1_after_undo.active_messages().len(), 2);

    // Verify trajectory introspection (`list_trajectories` and `to="parent"`) across parent and sibling forks
    let hub = &app.inner().execution_context.mailbox_hub;
    let listed = hub.introspect_list_trajectories(None).content;
    assert!(
        listed.contains(&format!("parent_id={conv_id}")),
        "list_trajectories must include parent_id for forked conversations:\n{listed}"
    );
    assert!(
        listed.contains("children=[")
            && listed.contains("siblings=[")
            && listed.contains(fork_2_id.as_str()),
        "list_trajectories must include children and siblings across forked conversations:\n{listed}"
    );
    assert_eq!(
        hub.resolve_recipient_for_parent("parent", Some(fork_1_id.as_str())),
        Some(conv_id.to_string()),
        "Forked conversation must resolve 'parent' recipient to source conversation ID"
    );

    // Verify `inspect_sibling_branch` and `conversation_search` tools on the forked conversation's ToolRegistry
    let scoped_tools = app.tools_for_conversation(&fork_1_id);
    let inspect_tool = scoped_tools
        .get(&flm_agent::ToolName::new("inspect_sibling_branch"))
        .expect("inspect_sibling_branch registered");
    let inspect_res = inspect_tool
        .execute(&serde_json::json!({
            "branch_id": fork_2_id.as_str(),
            "mode": "summary_and_diff"
        }))
        .await
        .expect("inspect_sibling_branch on sibling fork succeeded");
    assert!(
        inspect_res["final_summary"]
            .as_str()
            .is_some_and(|s| s.contains("41")),
        "inspect_sibling_branch must return sibling fork's assistant summary: {inspect_res}"
    );
    let conv_search_tool = scoped_tools
        .get(&flm_agent::ToolName::new("conversation_search"))
        .expect("conversation_search registered");
    let conv_search_res = conv_search_tool
        .execute(&serde_json::json!({ "query": "41" }))
        .await
        .expect("conversation_search succeeded");
    assert!(
        conv_search_res["count"].as_u64().unwrap_or(0) >= 1,
        "conversation_search must find active turns synced from ConversationTree: {conv_search_res}"
    );

    // 8. `/clear` on `conv_id` must also clear the conversation's queue and RedoStack
    let clear_out = app
        .execute_slash_command(conv_id, "/clear")
        .await
        .expect("/clear on conv_id");
    assert_eq!(clear_out, SlashCommandOutcome::Clear);
    assert!(
        app.get_queue(conv_id).await.is_empty(),
        "/clear must clear queued items for the conversation"
    );
    assert_eq!(app.redo_stack_depth(conv_id), 0);
}
