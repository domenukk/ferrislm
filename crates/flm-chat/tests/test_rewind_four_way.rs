// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L78.C.1`: Automatic Pre-Mutation `WorkspaceCheckpoint` Capture &
//! 4-Way `/rewind` (`CodeAndConversation`, `ConversationOnly`, `CodeOnly`, `SummarizeRange`).
#![cfg(test)]

use flm_agent::{BookmarkKind, BookmarkStore};
use flm_chat::{
    ConversationId, ConversationTree, PresetId, RewindMode, SummarizeDirection,
    ensure_pre_mutation_checkpoint, execute_rewind,
};
use flm_vcs::{MAX_CHECKPOINTS_PER_CONVERSATION, WorkspaceCheckpointStore};

#[test]
fn test_rewind_four_way_all_modes_and_pre_mutation_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir must succeed");
    let ws_root = tmp.path().join("workspace");
    let store_root = tmp.path().join("store");
    std::fs::create_dir_all(&ws_root).expect("create ws_root");
    std::fs::create_dir_all(&store_root).expect("create store_root");

    let main_rs = ws_root.join("main.rs");
    std::fs::write(&main_rs, b"fn main() { println!(\"v1\"); }\n").expect("write initial main.rs");

    let mut cp_store = WorkspaceCheckpointStore::new(Some(store_root), false);
    let mut tree =
        ConversationTree::new(ConversationId::new("conv_rewind_01"), PresetId::assistant());

    // Turn 1 (clean state v1):
    let u1 = tree
        .append_user_message("Inspect main.rs".to_owned(), Vec::new())
        .expect("append u1");
    let a1 = tree
        .append_assistant_message("main.rs prints v1.".to_owned())
        .expect("append a1");

    // Read-only tool must NOT capture a pre-mutation checkpoint:
    let ro_cp =
        ensure_pre_mutation_checkpoint(&mut tree, &a1, "file_read", &ws_root, &mut cp_store)
            .expect("read-only check");
    assert!(
        ro_cp.is_none(),
        "read-only tool must not capture checkpoint"
    );

    // Turn 2 (mutating turn modifies main.rs -> v2 and creates extra.rs):
    let _u2 = tree
        .append_user_message(
            "Update main.rs to v2 and add extra.rs".to_owned(),
            Vec::new(),
        )
        .expect("append u2");
    let a2 = tree
        .append_assistant_message("Applying file_write mutations.".to_owned())
        .expect("append a2");

    // Automatic pre-mutation checkpoint capture before the first mutating tool (`file_write`):
    let cp_id =
        ensure_pre_mutation_checkpoint(&mut tree, &a2, "file_write", &ws_root, &mut cp_store)
            .expect("capture pre-mutation checkpoint")
            .expect("checkpoint id must be returned for file_write");

    // Verify CheckpointId is attached to ConversationNode.checkpoint_id:
    assert_eq!(
        tree.nodes.get(&a2).and_then(|n| n.checkpoint_id()),
        Some(cp_id.to_hex().as_str()),
        "CheckpointId must be attached to ConversationNode.checkpoint_id"
    );

    // Perform the workspace mutations:
    let extra_rs = ws_root.join("extra.rs");
    std::fs::write(&main_rs, b"fn main() { println!(\"v2_mutated\"); }\n").expect("mutate main.rs");
    std::fs::write(&extra_rs, b"pub const EXTRA: u32 = 42;\n").expect("create extra.rs");

    // -------------------------------------------------------------------------
    // Mode 1: ConversationOnly — rewinds tree.cursor to a1, keeps v2 files intact
    // -------------------------------------------------------------------------
    let mut tree_conv_only = tree.clone();
    let out_conv_only = execute_rewind(
        &mut tree_conv_only,
        &a1,
        RewindMode::ConversationOnly,
        &ws_root,
        &cp_store,
        None,
    )
    .expect("execute ConversationOnly rewind");
    assert_eq!(out_conv_only.new_cursor, Some(a1.clone()));
    assert_eq!(out_conv_only.restored_files.len(), 0);
    assert_eq!(
        std::fs::read_to_string(&main_rs).expect("read main.rs"),
        "fn main() { println!(\"v2_mutated\"); }\n",
        "ConversationOnly must preserve modified workspace files"
    );
    assert!(
        extra_rs.exists(),
        "ConversationOnly must preserve newly created files"
    );

    // -------------------------------------------------------------------------
    // Mode 2: CodeOnly — restores v1 files, keeps conversation history, injects <system_note>
    // -------------------------------------------------------------------------
    let mut tree_code_only = tree.clone();
    let out_code_only = execute_rewind(
        &mut tree_code_only,
        &a1,
        RewindMode::CodeOnly,
        &ws_root,
        &cp_store,
        None,
    )
    .expect("execute CodeOnly rewind");
    assert_eq!(out_code_only.restored_checkpoint_id, Some(cp_id));
    assert_eq!(
        std::fs::read_to_string(&main_rs).expect("read main.rs after CodeOnly"),
        "fn main() { println!(\"v1\"); }\n",
        "CodeOnly must restore main.rs to pre-mutation v1"
    );
    assert!(
        !extra_rs.exists(),
        "CodeOnly must remove extra.rs created after checkpoint"
    );
    let note_id = out_code_only
        .injected_node_id
        .expect("CodeOnly must inject a <system_note> node");
    let note_text = tree_code_only
        .nodes
        .get(&note_id)
        .expect("note node exists")
        .content_text();
    assert!(
        note_text.contains("<system_note>") && note_text.contains("rolled back"),
        "CodeOnly system note must document rollback: {note_text}"
    );

    // Re-apply mutations so we can test CodeAndConversation restoration:
    std::fs::write(&main_rs, b"fn main() { println!(\"v2_mutated\"); }\n")
        .expect("re-mutate main.rs");
    std::fs::write(&extra_rs, b"pub const EXTRA: u32 = 42;\n").expect("re-create extra.rs");

    // -------------------------------------------------------------------------
    // Mode 3: CodeAndConversation — restores v1 files + rewinds tree.cursor + RadixKvCache anchor
    // -------------------------------------------------------------------------
    let mut tree_both = tree.clone();
    let out_both = execute_rewind(
        &mut tree_both,
        &a1,
        RewindMode::CodeAndConversation,
        &ws_root,
        &cp_store,
        None,
    )
    .expect("execute CodeAndConversation rewind");
    assert_eq!(out_both.new_cursor, Some(a1.clone()));
    assert_eq!(out_both.radix_kv_reanchor_node, Some(a1.clone()));
    assert_eq!(out_both.restored_checkpoint_id, Some(cp_id));
    assert_eq!(
        std::fs::read_to_string(&main_rs).expect("read main.rs after CodeAndConversation"),
        "fn main() { println!(\"v1\"); }\n"
    );
    assert!(!extra_rs.exists());

    // -------------------------------------------------------------------------
    // Mode 4: SummarizeRange (FromHere & UpToHere) preserving bookmarks & focus
    // -------------------------------------------------------------------------
    let bookmarks = BookmarkStore::new();
    let _bm = bookmarks.add(
        BookmarkKind::Constraint {
            source: "architecture_spec".to_owned(),
        },
        "Zero Unwrap Invariant",
        "Never use unwrap in library code",
        1,
    );
    let mut tree_sum = tree.clone();
    let out_sum = execute_rewind(
        &mut tree_sum,
        &u1,
        RewindMode::SummarizeRange {
            direction: SummarizeDirection::FromHere,
            focus_instructions: Some("retain main.rs version lineage".to_owned()),
        },
        &ws_root,
        &cp_store,
        Some(&bookmarks),
    )
    .expect("execute SummarizeRange rewind");
    assert_eq!(out_sum.preserved_bookmarks_count, 1);
    let sum_node_id = out_sum
        .injected_node_id
        .expect("summary node must be created");
    let sum_text = tree_sum
        .nodes
        .get(&sum_node_id)
        .expect("summary node in tree")
        .content_text();
    assert!(sum_text.contains("<range_summary>"));
    assert!(sum_text.contains("<focus_directive>retain main.rs version lineage</focus_directive>"));
    assert!(sum_text.contains("<preserved_bookmarks>"));
    assert!(sum_text.contains("Zero Unwrap Invariant"));

    // Verify Anonymous mode holds checkpoints strictly in-memory without writing to disk:
    let anon_dir = tmp.path().join("anon_store");
    let mut anon_store = WorkspaceCheckpointStore::new(Some(anon_dir.clone()), true);
    assert!(anon_store.is_anonymous_mode());
    let _anon_cp = anon_store
        .capture_turn_checkpoint("conv_anon", "node_1", &ws_root)
        .expect("anon capture");
    assert!(
        !anon_dir.exists(),
        "Anonymous mode must never write checkpoints to disk"
    );
    assert_eq!(MAX_CHECKPOINTS_PER_CONVERSATION, 100);
}
