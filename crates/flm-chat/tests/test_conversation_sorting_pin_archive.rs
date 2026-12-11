// verification-level: V2
//! Tests for conversation auto-sorting, pinning, and archiving.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount,
};
use flm_chat::{
    ChatConfig,
    app::ChatApp,
    error::ChatError,
    overview::{
        ConversationLiveState, ConversationOverviewIndex, PendingDecisionKind, UnreadBadgeKind,
    },
    types::{BranchId, ConversationId, ConversationSummary, PresetId},
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.path));
    }
}

#[derive(Debug, Clone)]
struct MockEngine {
    caps: BackendCaps,
}

impl MockEngine {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct MockHandle;

impl GenerationHandle for MockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { None })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MockEngine {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockHandle);
            Ok(handle)
        })
    }
}

fn make_summary(
    id: &str,
    activity_ms: u64,
    is_pinned: bool,
    is_archived: bool,
    live_state: ConversationLiveState,
) -> ConversationSummary {
    ConversationSummary {
        id: ConversationId::new(id),
        title: format!("Chat {id}"),
        created_at: 1,
        updated_at: activity_ms.div_euclid(1000),
        message_count: 2,
        active_branch: BranchId::new("main"),
        preset: PresetId::new("default"),
        last_activity_at_ms: activity_ms,
        is_pinned,
        is_archived,
        live_state,
        unread_badge: UnreadBadgeKind::None,
        unread_turn_count: 0,
        last_read_at_ms: 0,
        last_message_preview: None,
        last_read_message_id: None,
        total_prompt_tokens: 0,
        total_completion_tokens: 0,
        tokens_per_second: 0,
        ttft_ms: 0,
    }
}

#[test]
fn test_strict_total_ordering_matrix() {
    let dec_unpinned = make_summary(
        "dec_unpinned",
        1_000,
        false,
        false,
        ConversationLiveState::AwaitingDecision {
            decision: PendingDecisionKind::UserQuestion {
                question_id: "q1".to_owned(),
                prompt: "Proceed?".to_owned(),
                options: vec![],
                allow_freeform: true,
            },
            since_ms: 1_000,
        },
    );

    let pinned_older = make_summary(
        "pinned_older",
        2_000,
        true,
        false,
        ConversationLiveState::Idle,
    );
    let pinned_newer = make_summary(
        "pinned_newer",
        5_000,
        true,
        false,
        ConversationLiveState::Idle,
    );

    let running_older = make_summary(
        "running_older",
        500,
        false,
        false,
        ConversationLiveState::RunningTools {
            active_tools: vec!["file_read".to_owned()],
            subagents_running: 0,
        },
    );

    let idle_newer = make_summary(
        "idle_newer",
        10_000,
        false,
        false,
        ConversationLiveState::Idle,
    );
    let idle_older = make_summary(
        "idle_older",
        1_000,
        false,
        false,
        ConversationLiveState::Idle,
    );

    let archived_pinned_candidate = make_summary(
        "archived_high_priority",
        99_000,
        true,
        true,
        ConversationLiveState::Idle,
    );

    let mut list = vec![
        idle_older,
        archived_pinned_candidate,
        pinned_older,
        idle_newer,
        running_older,
        dec_unpinned,
        pinned_newer,
    ];

    list.sort_by(ConversationSummary::cmp_overview_order);

    let ordered_ids: Vec<&str> = list.iter().map(|c| c.id.as_str()).collect();

    // 1. Awaiting decision: dec_unpinned (#1)
    // 2. Pinned: pinned_newer (#2), pinned_older (#3)
    // 3. Running unpinned: running_older (#4, trickles above idle_newer!)
    // 4. Idle unpinned: idle_newer (#5), idle_older (#6)
    // 5. Archived: archived_high_priority (#7)
    assert_eq!(
        ordered_ids,
        vec![
            "dec_unpinned",
            "pinned_newer",
            "pinned_older",
            "running_older",
            "idle_newer",
            "idle_older",
            "archived_high_priority",
        ]
    );
}

#[test]
fn test_overview_index_pin_archive_mutual_exclusion_and_filtering() {
    let index = ConversationOverviewIndex::new();

    let c1 = make_summary("c1", 1_000, false, false, ConversationLiveState::Idle);
    let c2 = make_summary("c2", 2_000, false, false, ConversationLiveState::Idle);

    index.replace_summary(c1);
    index.replace_summary(c2);

    assert_eq!(index.list_active_sorted().len(), 2);
    assert_eq!(index.list_archived_sorted().len(), 0);

    // Pin c1 -> c1 must be first
    let pinned_c1 = index
        .set_pinned(&ConversationId::new("c1"), true)
        .expect("c1 exists");
    assert!(pinned_c1.is_pinned);
    assert!(!pinned_c1.is_archived);
    assert_eq!(index.list_active_sorted()[0].id.as_str(), "c1");

    // Archive c1 -> archiving must automatically unpin c1!
    let archived_c1 = index
        .set_archived(&ConversationId::new("c1"), true)
        .expect("c1 exists");
    assert!(archived_c1.is_archived);
    assert!(!archived_c1.is_pinned, "archiving must reset is_pinned");

    // Active list now only contains c2
    let active = index.list_active_sorted();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id.as_str(), "c2");

    // Archived list contains c1
    let archived = index.list_archived_sorted();
    assert_eq!(archived.len(), 1);
    assert_eq!(archived[0].id.as_str(), "c1");

    // Pinning c1 while archived must automatically unarchive it!
    let repinned_c1 = index
        .set_pinned(&ConversationId::new("c1"), true)
        .expect("c1 exists");
    assert!(repinned_c1.is_pinned);
    assert!(
        !repinned_c1.is_archived,
        "pinning an archived conversation must unarchive it"
    );
    assert_eq!(index.list_active_sorted().len(), 2);
    assert_eq!(index.list_archived_sorted().len(), 0);
}

#[test]
fn test_peeking_vs_interacting_activity_timestamps() {
    let index = ConversationOverviewIndex::new();
    let cid_old = ConversationId::new("c_old");

    let mut old_conv = make_summary("c_old", 1_000, false, false, ConversationLiveState::Idle);
    old_conv.unread_turn_count = 3;
    old_conv.unread_badge = UnreadBadgeKind::CompletedUnread;

    let new_conv = make_summary("c_new", 5_000, false, false, ConversationLiveState::Idle);

    index.replace_summary(old_conv);
    index.replace_summary(new_conv);

    // Initial order: c_new is #1, c_old is #2
    let initial = index.list_active_sorted();
    assert_eq!(initial[0].id.as_str(), "c_new");
    assert_eq!(initial[1].id.as_str(), "c_old");

    // Peeking: mark_read_at clears unread badges but MUST NOT advance last_activity_at_ms
    let peeked = index
        .mark_read_at(&cid_old, Some(flm_chat::types::MessageId::new("msg_123")))
        .expect("c_old found");
    assert_eq!(peeked.unread_turn_count, 0);
    assert_eq!(peeked.unread_badge, UnreadBadgeKind::None);
    assert_eq!(peeked.last_activity_at_ms, 1_000);
    assert!(peeked.last_read_at_ms >= 1_000);
    assert_eq!(
        peeked.last_read_message_id,
        Some(flm_chat::types::MessageId::new("msg_123"))
    );

    // Order remains unchanged: c_new is still #1, c_old is #2
    let after_peek = index.list_active_sorted();
    assert_eq!(after_peek[0].id.as_str(), "c_new");
    assert_eq!(after_peek[1].id.as_str(), "c_old");

    // Interacting: set_live_state bumps last_activity_at_ms -> c_old bubbles to #1!
    let live = index
        .set_live_state(
            &cid_old,
            ConversationLiveState::RunningTools {
                active_tools: vec!["search_files".to_owned()],
                subagents_running: 0,
            },
            Some("Searching files...".to_owned()),
        )
        .expect("c_old found");
    assert!(live.last_activity_at_ms > 5_000);

    let after_live = index.list_active_sorted();
    assert_eq!(after_live[0].id.as_str(), "c_old");
    assert_eq!(after_live[1].id.as_str(), "c_new");
}

#[tokio::test]
async fn test_chatapp_pin_archive_persistence_roundtrip() -> Result<(), ChatError> {
    let temp_dir = TempDir::new("flm-chat-pin-archive-test").map_err(|e| ChatError::Internal {
        details: e.to_string(),
    })?;
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let engine: Arc<dyn InferenceBackend> = Arc::new(MockEngine::new());
    let app = ChatApp::open(cfg, engine).await?;

    let conv1 = app.create(PresetId::assistant()).await?;
    let conv2 = app.create(PresetId::assistant()).await?;

    // Pin conv1
    let pinned = app.set_conversation_pinned(&conv1, true).await?;
    assert!(pinned.is_pinned);
    assert!(!pinned.is_archived);

    // Archive conv2
    let archived = app.set_conversation_archived(&conv2, true).await?;
    assert!(archived.is_archived);
    assert!(!archived.is_pinned);

    // Verify through overview_index
    let active = app.overview_index().list_active_sorted();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, conv1);

    let arch = app.overview_index().list_archived_sorted();
    assert_eq!(arch.len(), 1);
    assert_eq!(arch[0].id, conv2);

    // Re-synchronize from storage to assert full persistence roundtrip
    let reloaded = app.sync_overview_from_store().await?;
    let reloaded_c1 = reloaded
        .iter()
        .find(|c| c.id == conv1)
        .expect("conv1 stored");
    let reloaded_c2 = reloaded
        .iter()
        .find(|c| c.id == conv2)
        .expect("conv2 stored");

    assert!(reloaded_c1.is_pinned);
    assert!(!reloaded_c1.is_archived);

    assert!(reloaded_c2.is_archived);
    assert!(!reloaded_c2.is_pinned);

    Ok(())
}
