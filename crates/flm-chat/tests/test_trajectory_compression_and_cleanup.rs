// verification-level: V5
//! End-to-end tests for scalable trajectory compression, artifact cleanup, retention pruning,
//! and streaming attachment garbage collection across `RedbTrajectoryStore` and `FileConversationStore`.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{ContentPart, Message, MessageMeta, Role};
use flm_chat::{
    AttachmentId, BookmarkEntry, BranchId, ChatEvent, ChatEventRecord, ConversationId,
    ConversationStore, ConversationSummary, ConversationTree, EncryptionCipher, EventId,
    FileConversationStore, MessageId, PresetId, RedbTrajectoryStore, StorageKey,
    TrajectoryRepository, TurnId, artifact::ArtifactKind, is_flmz_compressed, tree::MessageNode,
};
use flm_config::{
    ArtifactCleanupPolicy, ConfigPatch, FlmConfig, SessionConfig, TrajectoryCompressionMode,
};

fn build_long_conversation(
    id_str: &str,
    updated_at: u64,
    num_turns: usize,
    payload_repeat: usize,
    with_abandoned_branch: bool,
) -> (
    ConversationId,
    ConversationSummary,
    ConversationTree,
    Vec<ChatEventRecord>,
) {
    let conv_id = ConversationId::new(id_str.to_owned());
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.title = format!("Conversation {id_str}");
    tree.created_at = updated_at.saturating_sub(3600);
    tree.updated_at = updated_at;

    let main_branch = BranchId::new("b_main");
    let dead_branch = BranchId::new("b_dead");
    let mut last_msg_id: Option<MessageId> = None;
    let bulky_log = "RUST_COMPILER_TRACE_LINE_0123456789_ABCDEF ".repeat(payload_repeat);

    for turn_idx in 0..num_turns {
        let u_id = MessageId::new(format!("{id_str}_u_{turn_idx}"));
        let a_id = MessageId::new(format!("{id_str}_a_{turn_idx}"));

        if let Some(prev) = &last_msg_id
            && let Some(prev_node) = tree.nodes.get_mut(prev)
        {
            prev_node.children.push(u_id.clone());
        } else {
            tree.root = Some(u_id.clone());
        }

        let mut u_children = vec![a_id.clone()];
        if with_abandoned_branch && turn_idx == 0 {
            let dead_id = MessageId::new(format!("{id_str}_abandoned_branch"));
            u_children.push(dead_id.clone());
            let dead_node = MessageNode {
                id: dead_id.clone(),
                parent: Some(u_id.clone()),
                children: Vec::new(),
                message: Message {
                    id: dead_id.clone(),
                    role: Role::Assistant,
                    content: vec![ContentPart::Text(format!(
                        "Abandoned speculative sibling branch: {bulky_log}"
                    ))],
                    meta: MessageMeta::default(),
                },
                branch_id: dead_branch.clone(),
                created_at: updated_at,
                attachments: Vec::new(),
                resolved_content_parts: Vec::new(),
                tool_timings: Vec::new(),
                execution_status: None,
                checkpoint_id: None,
                model_binding: None,
            };
            tree.nodes.insert(dead_id, dead_node);
        }

        let u_node = MessageNode {
            id: u_id.clone(),
            parent: last_msg_id.clone(),
            children: u_children,
            message: Message {
                id: u_id.clone(),
                role: Role::User,
                content: vec![ContentPart::Text(format!(
                    "Investigate module {turn_idx} and summarize findings."
                ))],
                meta: MessageMeta::default(),
            },
            branch_id: main_branch.clone(),
            created_at: updated_at,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: None,
            checkpoint_id: None,
            model_binding: None,
        };
        tree.nodes.insert(u_id.clone(), u_node);

        let a_node = MessageNode {
            id: a_id.clone(),
            parent: Some(u_id),
            children: Vec::new(),
            message: Message {
                id: a_id.clone(),
                role: Role::Assistant,
                content: vec![
                    ContentPart::Reasoning(format!("Deep reasoning trace {turn_idx}: {bulky_log}")),
                    ContentPart::ToolResult {
                        id: flm_agent::ToolCallId::new(format!("call_{turn_idx}")),
                        output: format!("Tool output {turn_idx}: {bulky_log}"),
                        is_error: false,
                    },
                    ContentPart::Text(format!("Completed analysis for module {turn_idx}.")),
                ],
                meta: MessageMeta::default(),
            },
            branch_id: main_branch.clone(),
            created_at: updated_at,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: None,
            checkpoint_id: None,
            model_binding: None,
        };
        tree.nodes.insert(a_id.clone(), a_node);
        tree.cursor = Some(a_id.clone());
        last_msg_id = Some(a_id);
    }

    // Add a multi-version rich artifact (6 versions)
    for ver in 1..=6 {
        tree.artifacts.upsert_version(
            "report_doc",
            ArtifactKind::Document,
            "Architecture Report",
            &format!("# Version {ver}\n\nDetailed body v{ver}: {bulky_log}"),
            (match i64::try_from(updated_at).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 1000
                + ver,
        );
    }

    let events = vec![
        ChatEventRecord {
            id: EventId::new(format!("{id_str}_ev_1")),
            conversation_id: conv_id.clone(),
            turn_id: Some(TurnId::new(format!("{id_str}_turn_0"))),
            timestamp: updated_at,
            event: ChatEvent::Delta {
                text: "streamed delta 1".to_owned(),
            },
        },
        ChatEventRecord {
            id: EventId::new(format!("{id_str}_ev_2")),
            conversation_id: conv_id.clone(),
            turn_id: Some(TurnId::new(format!("{id_str}_turn_0"))),
            timestamp: updated_at,
            event: ChatEvent::Delta {
                text: "streamed delta 2".to_owned(),
            },
        },
    ];

    let mut summary = tree.summary();
    summary.updated_at = updated_at;

    (conv_id, summary, tree, events)
}

#[tokio::test]
async fn test_redb_lossless_and_aggressive_compression_and_artifact_cleanup() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = RedbTrajectoryStore::open(dir.path())
        .await
        .expect("open redb");

    let now_secs: u64 = 1_800_000_000;
    let old_ts = now_secs - 14 * 86_400; // 14 days old
    let recent_ts = now_secs - 3600; // 1 hour old

    let (old_id, old_sum, old_tree, old_events) =
        build_long_conversation("conv_old_1", old_ts, 10, 200, true);
    let (recent_id, recent_sum, recent_tree, recent_events) =
        build_long_conversation("conv_recent_1", recent_ts, 4, 50, false);

    store
        .save_index(&[old_sum.clone(), recent_sum.clone()])
        .await
        .expect("save index");
    store
        .save_snapshot(&old_id, &old_tree)
        .await
        .expect("save old snapshot");
    store
        .append_events(&old_id, &old_events)
        .await
        .expect("append old events");
    store
        .save_snapshot(&recent_id, &recent_tree)
        .await
        .expect("save recent snapshot");
    store
        .append_events(&recent_id, &recent_events)
        .await
        .expect("append recent events");

    assert!(
        !store
            .is_snapshot_compressed(&old_id)
            .await
            .expect("check compressed")
    );

    // 1. Run lossless compression (`CompactDeltasAndZlib`) + `PruneOldVersions` (max 2 versions)
    let cfg_lossless = SessionConfig {
        compress_after_days: 7,
        compression_mode: TrajectoryCompressionMode::CompactDeltasAndZlib,
        retention_days: 0,
        max_retained_conversations: 0,
        artifact_cleanup_policy: ArtifactCleanupPolicy::PruneOldVersions,
        artifact_retention_days: 0,
        max_artifact_versions: 2,
        prune_unreferenced_attachments: true,
        preserve_bookmarked_conversations: true,
        maintenance_batch_size: 8,
        ..SessionConfig::default()
    };

    let report1 = store
        .run_maintenance(&cfg_lossless, now_secs)
        .await
        .expect("run maintenance 1");
    assert_eq!(report1.scanned_conversations, 2);
    assert_eq!(report1.compressed_conversations, 1);
    assert_eq!(report1.removed_conversations, 0);
    assert_eq!(report1.pruned_event_records, 2);
    assert_eq!(report1.pruned_artifact_versions, 4); // 6 versions -> 2 versions
    assert!(report1.reclaimed_bytes > 50_000);

    // Verify snapshot is now FLMZ-compressed on disk and transparently readable
    assert!(
        store
            .is_snapshot_compressed(&old_id)
            .await
            .expect("is compressed")
    );
    assert!(
        !store
            .is_snapshot_compressed(&recent_id)
            .await
            .expect("recent stays uncompressed")
    );
    assert!(
        store
            .load_events(&old_id)
            .await
            .expect("load old events")
            .is_empty(),
        "delta event log should be collapsed into the compressed snapshot"
    );
    assert_eq!(
        store
            .load_events(&recent_id)
            .await
            .expect("load recent events")
            .len(),
        2
    );

    let reloaded_old = store
        .load_conversation(&old_id)
        .await
        .expect("transparently load compressed conversation");
    let art = reloaded_old
        .artifacts
        .get("report_doc")
        .expect("artifact still present");
    assert_eq!(art.version_count(), 2);
    assert!(art.current_content().contains("Version 6"));

    // 2. Re-running maintenance is an O(1) idempotent fast-path skip
    let report_idempotent = store
        .run_maintenance(&cfg_lossless, now_secs)
        .await
        .expect("idempotent run");
    assert_eq!(report_idempotent.already_compressed_conversations, 1);
    assert_eq!(report_idempotent.compressed_conversations, 0);

    // 3. Run `Aggressive` compression + `RemoveOldArtifacts`
    let cfg_aggressive = SessionConfig {
        compress_after_days: 7,
        compression_mode: TrajectoryCompressionMode::Aggressive,
        artifact_cleanup_policy: ArtifactCleanupPolicy::RemoveOldArtifacts,
        artifact_retention_days: 7,
        ..cfg_lossless
    };

    let report_agg = store
        .run_maintenance(&cfg_aggressive, now_secs)
        .await
        .expect("aggressive maintenance");
    assert_eq!(report_agg.compressed_conversations, 1);
    assert_eq!(report_agg.pruned_branch_nodes, 1); // dead-end sibling branch pruned
    assert!(report_agg.truncated_payloads > 0);
    assert_eq!(report_agg.removed_artifacts, 1);

    let reloaded_agg = store
        .load_conversation(&old_id)
        .await
        .expect("reload after aggressive");
    assert!(reloaded_agg.artifacts.is_empty());
    assert!(reloaded_agg.validate_invariants().is_ok());
    assert_eq!(reloaded_agg.active_messages().len(), 20); // all 10 user + 10 assistant messages preserved
}

#[tokio::test]
async fn test_retention_removal_bookmark_preservation_and_streaming_attachment_gc() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cipher_key = StorageKey::from_bytes([0x42u8; 32]);
    let cipher = Arc::new(EncryptionCipher::new(cipher_key));
    let store = RedbTrajectoryStore::open_encrypted(dir.path(), cipher)
        .await
        .expect("open encrypted redb");

    let now_secs: u64 = 1_800_000_000;
    let expired_ts = now_secs - 45 * 86_400; // 45 days old

    let (exp_id, exp_sum, mut exp_tree, _) =
        build_long_conversation("conv_expired", expired_ts, 3, 20, false);
    let (bm_id, bm_sum, mut bm_tree, _) =
        build_long_conversation("conv_bookmarked", expired_ts, 3, 20, false);

    // Store two attachment blobs: one referenced only by `conv_expired`, one by `conv_bookmarked`
    let orphan_att = store
        .store_attachment_blob(
            "expired_trace.txt",
            b"orphan attachment payload bytes",
            Some("text/plain"),
        )
        .await
        .expect("store orphan blob");
    let kept_att = store
        .store_attachment_blob(
            "kept_diagram.svg",
            b"<svg>kept payload</svg>",
            Some("image/svg+xml"),
        )
        .await
        .expect("store kept blob");

    exp_tree
        .nodes
        .values_mut()
        .next()
        .expect("node")
        .attachments
        .push(orphan_att.clone());
    let bm_first_msg_id = bm_tree
        .active_messages()
        .first()
        .expect("first msg")
        .id
        .clone();
    bm_tree
        .nodes
        .values_mut()
        .next()
        .expect("node")
        .attachments
        .push(kept_att.clone());

    store
        .save_index(&[exp_sum, bm_sum])
        .await
        .expect("save index");
    store
        .save_snapshot(&exp_id, &exp_tree)
        .await
        .expect("save exp");
    store
        .save_snapshot(&bm_id, &bm_tree)
        .await
        .expect("save bm");

    // Bookmark `conv_bookmarked`
    store
        .save_bookmark(
            &bm_id,
            &BookmarkEntry {
                id: "bm_1".to_owned(),
                conversation_id: bm_id.clone(),
                branch_id: BranchId::new("b_main"),
                message_id: bm_first_msg_id,
                label: "Important Root Cause".to_owned(),
                note: Some("Never delete this conversation".to_owned()),
                created_at_ms: expired_ts * 1000,
            },
        )
        .await
        .expect("save bookmark");

    let cfg = SessionConfig {
        retention_days: 30,
        compress_after_days: 7,
        compression_mode: TrajectoryCompressionMode::CompactDeltasAndZlib,
        preserve_bookmarked_conversations: true,
        prune_unreferenced_attachments: true,
        maintenance_batch_size: 4,
        ..SessionConfig::default()
    };

    let report = store
        .run_maintenance(&cfg, now_secs)
        .await
        .expect("run maintenance");
    assert_eq!(report.removed_conversations, 1);
    assert_eq!(report.preserved_bookmarked_conversations, 1);
    assert_eq!(report.compressed_conversations, 1);
    assert_eq!(report.deleted_attachment_blobs, 1);

    // `conv_expired` and its attachment are gone; `conv_bookmarked` and its attachment survive and are compressed
    assert!(store.load_conversation(&exp_id).await.is_err());
    assert!(
        store
            .load_attachment_blob(&AttachmentId::new(orphan_att.hash).expect("id"))
            .await
            .is_err()
    );
    assert!(
        store
            .load_attachment_blob(&AttachmentId::new(kept_att.hash).expect("id"))
            .await
            .is_ok()
    );
    let surviving_bm = store
        .load_conversation(&bm_id)
        .await
        .expect("bookmarked conversation survives");
    assert_eq!(surviving_bm.active_messages().len(), 6);
    assert!(
        store
            .is_snapshot_compressed(&bm_id)
            .await
            .expect("compressed")
    );
}

#[tokio::test]
async fn test_scale_many_long_conversations_batched_maintenance_and_file_store() {
    let redb_dir = tempfile::tempdir().expect("redb tempdir");
    let file_dir = tempfile::tempdir().expect("file tempdir");
    let redb_store = RedbTrajectoryStore::open(redb_dir.path())
        .await
        .expect("open redb");
    let file_store = FileConversationStore::new(file_dir.path());

    let now_secs: u64 = 1_800_000_000;
    let total_conversations = 120usize;
    let mut summaries = Vec::with_capacity(total_conversations);

    for idx in 0..total_conversations {
        // 40 expired (>30d), 50 old-to-compress (10d..25d), 30 recent (<2d)
        let age_days = if idx < 40 {
            35 + (idx as u64)
        } else if idx < 90 {
            10 + ((idx - 40) as u64 % 15)
        } else {
            1
        };
        let ts = now_secs - age_days * 86_400;
        let (cid, sum, tree, events) =
            build_long_conversation(&format!("scale_conv_{idx:04}"), ts, 6, 40, idx % 2 == 0);
        summaries.push(sum);
        redb_store
            .save_snapshot(&cid, &tree)
            .await
            .expect("redb snap");
        redb_store
            .append_events(&cid, &events)
            .await
            .expect("redb events");
        file_store
            .save_snapshot(&cid, &tree)
            .await
            .expect("file snap");
        file_store
            .append_events(&cid, &events)
            .await
            .expect("file events");
    }

    redb_store
        .save_index(&summaries)
        .await
        .expect("redb save index");
    file_store
        .save_index(&summaries)
        .await
        .expect("file save index");

    let cfg = SessionConfig {
        retention_days: 30,
        max_retained_conversations: 70, // After removing 40 expired, 80 remain -> evicts 10 oldest of the 80!
        compress_after_days: 7,
        compression_mode: TrajectoryCompressionMode::Aggressive,
        artifact_cleanup_policy: ArtifactCleanupPolicy::RemoveOldArtifacts,
        artifact_retention_days: 7,
        max_artifact_versions: 2,
        prune_unreferenced_attachments: false,
        preserve_bookmarked_conversations: false,
        maintenance_batch_size: 16,
        ..SessionConfig::default()
    };

    let redb_rep = redb_store
        .run_maintenance(&cfg, now_secs)
        .await
        .expect("redb scale maintenance");
    assert_eq!(redb_rep.scanned_conversations, 120);
    assert_eq!(redb_rep.removed_conversations, 50); // 40 expired + 10 over max_retained_conversations cap
    assert_eq!(redb_rep.compressed_conversations, 40); // remaining 40 older conversations compressed
    assert!(redb_rep.batch_commits >= 6);
    assert_eq!(redb_store.load_index().await.expect("index").len(), 70);

    let file_rep = file_store
        .run_maintenance(&cfg, now_secs)
        .await
        .expect("file scale maintenance");
    assert_eq!(file_rep.scanned_conversations, 120);
    assert_eq!(file_rep.removed_conversations, 50);
    assert_eq!(file_rep.compressed_conversations, 40);
    assert_eq!(file_store.load_index().await.expect("index").len(), 70);

    // ConfigPatch & TOML round-trip verification
    let mut flm_cfg = FlmConfig::default();
    ConfigPatch::SessionCompressAfterDays(14)
        .apply_to(&mut flm_cfg)
        .expect("patch compress_after_days");
    ConfigPatch::SessionCompressionMode(TrajectoryCompressionMode::Aggressive)
        .apply_to(&mut flm_cfg)
        .expect("patch compression_mode");
    ConfigPatch::SessionRetentionDays(60)
        .apply_to(&mut flm_cfg)
        .expect("patch retention_days");
    ConfigPatch::SessionArtifactCleanupPolicy(ArtifactCleanupPolicy::RemoveOldArtifacts)
        .apply_to(&mut flm_cfg)
        .expect("patch artifact_cleanup_policy");
    let toml_str = flm_cfg.to_toml().expect("to_toml");
    let parsed = FlmConfig::from_toml(&toml_str).expect("from_toml");
    assert_eq!(parsed.session.compress_after_days, 14);
    assert_eq!(
        parsed.session.compression_mode,
        TrajectoryCompressionMode::Aggressive
    );
    assert_eq!(parsed.session.retention_days, 60);
    assert_eq!(
        parsed.session.artifact_cleanup_policy,
        ArtifactCleanupPolicy::RemoveOldArtifacts
    );
    assert!(is_flmz_compressed(&flm_chat::compress_flmz(&vec![
        b'A';
        1024
    ])));
}
