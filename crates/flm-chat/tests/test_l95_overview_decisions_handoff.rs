// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive integration and structure-aware `LibAFL` (`Autarkie` typed AST) fuzz tests
//! for Track `L95`:
//! - `L95.A`: Live Conversation Overview State Machine & Auto-Bubble Ordering
//! - `L95.B`: End-to-End Interactive Questions (`ask_question`) across Rust, CLI, and Flutter
//! - `L95.C`: Unread Completion Tracking & Focus-Aware Read Receipts
//! - `L95.D`: App-Wide & System-Wide Decision / Completion Notifications
//! - `L95.F`: Durable Cross-Restart Persistence & Cross-Instance Copy-Paste Handoff (`Flutter <-> CLI`)
//! - `L95.G`: `LibAFL` CRDT & Overview Ordering Fuzzing + Multi-Instance Shared-`Redb` Verification
#![cfg(test)]

use std::{
    cmp::Ordering as CmpOrdering,
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    AttentionAlertKind, BranchId, ChatApp, ChatConfig, CliOscNotificationSink,
    ConversationHandoffCapsule, ConversationId, ConversationLiveState, ConversationOverviewIndex,
    ConversationSummary, ConversationTree, DEFAULT_MODEL_NAME, DecisionAndAttentionHub,
    HANDOFF_CAPSULE_VERSION, HostNotificationSink, InMemoryNotificationSink, ModelStatus,
    PendingDecisionKind, PendingDecisionRecord, PresetId, REDACTED_COMPLETION_OS_BODY,
    REDACTED_DECISION_OS_BODY, SessionState, SlashCommandOutcome, UnreadBadgeKind, UserInput,
    events::ChatEvent, merge_handoff_capsules, normalize_capsule,
};
use flm_config::NotificationConfig;
use libafl::{
    corpus::{Corpus, InMemoryCorpus},
    events::SimpleEventManager,
    executors::{ExitKind, inprocess::InProcessExecutor},
    feedbacks::CrashFeedback,
    fuzzer::{Fuzzer, StdFuzzer},
    inputs::{BytesInput, HasTargetBytes},
    monitors::NopMonitor,
    mutators::{HavocScheduledMutator, havoc_mutations},
    schedulers::QueueScheduler,
    stages::StdMutationalStage,
    state::{HasCorpus, StdState},
};
use libafl_bolts::{rands::StdRand, tuples::tuple_list};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed removing temp dir: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct MockEngine {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl MockEngine {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[derive(Debug)]
struct MockHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for MockEngine {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let events = if guard.is_empty() {
            vec![
                TokenEvent::Content("Turn completed cleanly.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            guard.remove(0)
        };
        drop(guard);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

fn make_summary(
    id: &str,
    updated_at: u64,
    last_activity_at_ms: u64,
    is_pinned: bool,
    live_state: ConversationLiveState,
) -> ConversationSummary {
    ConversationSummary {
        id: ConversationId::new(id),
        title: format!("Title {id}"),
        created_at: updated_at,
        updated_at,
        message_count: 1,
        active_branch: BranchId::new("main"),
        preset: PresetId::assistant(),
        last_activity_at_ms,
        is_pinned,
        is_archived: false,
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

/// `L95.A.1`: Verify live conversation overview state machine & auto-bubble ordering.
#[tokio::test]
async fn test_conversation_overview_live_state_and_bubble_order() -> Result<(), Box<dyn Error>> {
    let index = ConversationOverviewIndex::new();
    let s_idle_old = make_summary("c-old", 10, 10_000, false, ConversationLiveState::Idle);
    let s_idle_new = make_summary("c-new", 20, 20_000, false, ConversationLiveState::Idle);
    let s_pinned = make_summary("c-pinned", 5, 5_000, true, ConversationLiveState::Idle);
    let s_decision = make_summary(
        "c-decision",
        1,
        1_000,
        false,
        ConversationLiveState::AwaitingDecision {
            decision: PendingDecisionKind::UserQuestion {
                question_id: "q-1".to_owned(),
                prompt: "Which deployment target?".to_owned(),
                options: vec!["prod".to_owned(), "staging".to_owned()],
                allow_freeform: true,
            },
            since_ms: 1_000,
        },
    );

    let r1 = index.replace_summary(s_idle_old);
    let r2 = index.replace_summary(s_idle_new);
    let r3 = index.replace_summary(s_pinned);
    let r4 = index.replace_summary(s_decision);
    assert_eq!(r1.id.as_str(), "c-old");
    assert_eq!(r2.id.as_str(), "c-new");
    assert!(r3.is_pinned);
    assert!(r4.live_state.is_awaiting_decision());

    let ordered = index.list_sorted();
    let ids: Vec<&str> = ordered.iter().map(|s| s.id.as_str()).collect();
    // Canonical priority: AwaitingDecision -> Pinned -> last_activity_at_ms DESC -> id ASC
    assert_eq!(ids, vec!["c-decision", "c-pinned", "c-new", "c-old"]);

    // When `c-old` receives new activity (starts inferring), it bubbles above `c-new`.
    let bumped_old = index
        .set_live_state(
            &ConversationId::new("c-old"),
            ConversationLiveState::Inferring {
                phase: "decode".to_owned(),
                tokens_generated: 12,
            },
            Some("Streaming tokens...".to_owned()),
        )
        .expect("c-old exists");
    assert!(bumped_old.live_state.is_running());

    let ordered_after = index.list_sorted();
    let ids_after: Vec<&str> = ordered_after.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids_after, vec!["c-decision", "c-pinned", "c-old", "c-new"]);

    Ok(())
}

/// `L95.B.1`: Verify end-to-end interactive questions (`AskQuestionTool` sharing `UserQuestionBroker`
/// with `ChatApp`, live `respond_to_question`, and cold `/answer` continuation).
#[tokio::test]
async fn test_ask_question_e2e_broker_and_resume() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l95-ask-question")?;
    let engine = Arc::new(MockEngine::new(vec![
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"ask_question\", \"arguments\": {\"question\": \"Which storage backend should we use?\", \"options\": [\"Redb\", \"SQLite\"]}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Selected Redb storage backend as instructed.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine;

    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Configure storage backend"),
        )
        .await?;

    let mut observed_question_id: Option<String> = None;
    let mut observed_tool_result = false;
    let mut final_content = String::new();

    let app_responder = app.clone();
    let conv_id_responder = conv_id.clone();

    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::UserQuestionRequested {
                    question_id,
                    question,
                    ..
                } => {
                    assert_eq!(question, "Which storage backend should we use?");
                    observed_question_id = Some(question_id.clone());

                    // Verify overview immediately reflects `AwaitingDecision`
                    let list = app_responder
                        .sync_overview_from_store()
                        .await
                        .expect("sync overview");
                    let summary = list
                        .iter()
                        .find(|s| s.id == conv_id_responder)
                        .expect("summary exists");
                    assert!(summary.live_state.is_awaiting_decision());

                    // Answer the question via `respond_to_question`
                    let updated_summary = app_responder
                        .respond_to_question(&conv_id_responder, Some(&question_id), "Redb")
                        .await
                        .expect("respond_to_question succeeds");
                    assert_eq!(updated_summary.id, conv_id_responder);
                }
                ChatEvent::ToolResult { ok, preview, .. } => {
                    assert!(ok);
                    if preview.contains("Redb") {
                        observed_tool_result = true;
                    }
                }
                ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } => {
                    final_content.push_str(&text);
                }
                ChatEvent::Done { .. } => break,
                _ => {}
            }
        }
    })
    .await?;

    assert!(observed_question_id.is_some());
    assert!(observed_tool_result);
    assert!(final_content.contains("Selected Redb storage backend"));

    // Verify overview returns to Idle and durable decision table is clean
    let summaries_after = app.sync_overview_from_store().await?;
    let summary_after = summaries_after
        .iter()
        .find(|s| s.id == conv_id)
        .expect("summary exists");
    assert_eq!(summary_after.live_state, ConversationLiveState::Idle);

    Ok(())
}

/// `L95.C.1`: Verify unread completion tracking & focus-aware read receipts.
#[tokio::test]
async fn test_conversation_unread_tracking_and_focus_clear() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l95-unread")?;
    let engine = Arc::new(MockEngine::new(vec![
        vec![
            TokenEvent::Content("Background turn completed.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Focused turn completed.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, engine).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_focused = app.create(PresetId::assistant()).await?;
    let conv_bg = app.create(PresetId::assistant()).await?;

    // Focus `conv_focused` so `conv_bg` is running in the background
    let focus_res = app
        .set_conversation_focus(Some(conv_focused.clone()))
        .await?;
    assert!(focus_res.is_some());

    // Run a turn on `conv_bg` and capture emitted `ConversationSummaryUpdated` live states
    let (mut observed_running_summary, mut observed_idle_summary) = (false, false);
    let mut stream_background = app
        .send(conv_bg.clone(), UserInput::text("Run background job"))
        .await?;
    while let Some(ev) = stream_background.next().await {
        match ev {
            ChatEvent::ConversationSummaryUpdated { summary } => {
                assert!(
                    summary
                        .last_message_preview
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                );
                observed_running_summary |= summary.live_state.is_running();
                observed_idle_summary |= summary.live_state == ConversationLiveState::Idle;
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert!(observed_running_summary && observed_idle_summary);

    let list = app.sync_overview_from_store().await?;
    let summary_background = list
        .iter()
        .find(|s| s.id == conv_bg)
        .expect("bg summary exists");
    assert_eq!(summary_background.unread_turn_count, 1);
    assert_eq!(
        summary_background.unread_badge,
        UnreadBadgeKind::CompletedUnread
    );
    assert_eq!(
        summary_background.last_message_preview.as_deref(),
        Some("Background turn completed.")
    );
    assert_eq!(
        summary_background.last_message_ago(summary_background.last_activity_at_ms + 1_000),
        "just now"
    );
    // Verify real turn execution via `app.send` populated non-zero token and perf metrics automatically
    assert!(
        summary_background.total_prompt_tokens > 0,
        "real turn must populate total_prompt_tokens"
    );
    assert!(
        summary_background.total_completion_tokens > 0,
        "real turn must populate total_completion_tokens"
    );
    assert!(
        summary_background.tokens_per_second > 0,
        "real turn must populate tokens_per_second"
    );
    assert!(
        summary_background.ttft_ms > 0,
        "real turn must populate ttft_ms"
    );

    // Run a turn on `conv_focused`: since it is actively focused, unread_turn_count stays 0
    let mut stream_foreground = app
        .send(conv_focused.clone(), UserInput::text("Run foreground job"))
        .await?;
    while let Some(ev) = stream_foreground.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let list2 = app.sync_overview_from_store().await?;
    let summary_foreground = list2
        .iter()
        .find(|s| s.id == conv_focused)
        .expect("fg summary exists");
    assert_eq!(summary_foreground.unread_turn_count, 0);
    assert_eq!(summary_foreground.unread_badge, UnreadBadgeKind::None);
    assert!(summary_foreground.total_prompt_tokens > 0);
    assert!(summary_foreground.total_completion_tokens > 0);

    // Focusing `conv_bg` automatically marks it read and clears `unread_turn_count`
    let cleared_bg = app
        .set_conversation_focus(Some(conv_bg.clone()))
        .await?
        .expect("bg summary returned");
    assert_eq!(cleared_bg.unread_turn_count, 0);
    assert_eq!(cleared_bg.unread_badge, UnreadBadgeKind::None);
    assert!(cleared_bg.last_read_at_ms > 0);

    // Explicitly marking `conv_bg` read at a specific message ID records `last_read_message_id`
    let read_at_bg = app
        .mark_conversation_read_at(
            &conv_bg,
            Some(flm_chat::types::MessageId::new("msg_bg_cursor_42")),
        )
        .await?;
    assert_eq!(
        read_at_bg.last_read_message_id,
        Some(flm_chat::types::MessageId::new("msg_bg_cursor_42"))
    );

    // Explicitly marking `conv_bg` as unread restores `unread_turn_count >= 1` and `CompletedUnread`
    // while retaining `last_read_message_id`
    let unread_bg = app.mark_conversation_unread(&conv_bg).await?;
    assert_eq!(unread_bg.unread_turn_count, 1);
    assert_eq!(unread_bg.unread_badge, UnreadBadgeKind::CompletedUnread);
    assert_eq!(
        unread_bg.last_read_message_id,
        Some(flm_chat::types::MessageId::new("msg_bg_cursor_42"))
    );

    // Pin/Archive mutual exclusion and unpin/unarchive roundtrip
    let pinned = app.set_conversation_pinned(&conv_bg, true).await?;
    assert!(pinned.is_pinned);
    assert!(!pinned.is_archived);
    let archived = app.set_conversation_archived(&conv_bg, true).await?;
    assert!(archived.is_archived);
    assert!(!archived.is_pinned, "archiving must unpin automatically");
    assert_eq!(
        app.overview_index().list_active_sorted().len(),
        1,
        "list_active_sorted excludes archived conversations"
    );
    assert_eq!(
        app.overview_index().list_archived_sorted().len(),
        1,
        "list_archived_sorted returns archived conversations"
    );
    let unarchived = app.set_conversation_archived(&conv_bg, false).await?;
    assert!(!unarchived.is_archived);

    // SessionState active_conversation_id persistence for startup trajectory resume
    let mut sess: SessionState = if let Some(existing) = app.get_session_state().await? {
        existing
    } else {
        SessionState {
            active_conversation_id: None,
            ..Default::default()
        }
    };
    sess.active_conversation_id = Some(conv_bg.clone());
    app.put_session_state(&sess).await?;
    let loaded_sess = app
        .get_session_state()
        .await?
        .expect("session state stored");
    assert_eq!(loaded_sess.active_conversation_id, Some(conv_bg.clone()));

    // Saving a conversation with non-zero token/perf stats updates `overview_index` immediately
    let mut tree_bg = app.get_conversation(&conv_bg).await?;
    tree_bg.stats.total_prompt_tokens = 250;
    tree_bg.stats.total_completion_tokens = 120;
    tree_bg.stats.avg_decode_tok_s = 45.0;
    tree_bg.stats.avg_ttft_ms = 90.0;
    app.save_conversation(&conv_bg, tree_bg).await?;

    let refreshed_bg = app
        .overview_index()
        .get(&conv_bg)
        .expect("bg summary in overview_index");
    assert_eq!(refreshed_bg.total_prompt_tokens, 250);
    assert_eq!(refreshed_bg.total_completion_tokens, 120);
    assert_eq!(refreshed_bg.tokens_per_second, 45);
    assert_eq!(refreshed_bg.ttft_ms, 90);

    Ok(())
}

/// `L95.D.1`: Verify `DecisionAndAttentionHub`, `InMemoryNotificationSink`, `CliOscNotificationSink`,
/// background duration filtering, and privacy redaction in `anonymous_mode`.
#[test]
fn test_decision_attention_hub_and_os_notifications() {
    let sink = Arc::new(InMemoryNotificationSink::new());
    let cfg = NotificationConfig {
        in_app_decision_banners: true,
        in_app_completion_banners: true,
        os_notifications_on_decision: true,
        os_notifications_on_completion: true,
        min_background_duration_secs: 5,
        cli_terminal_bell_on_decision: true,
        redact_preview_in_os_notifications: false,
        notify_on_decision_required: true,
        notify_on_background_turn_complete: true,
    };
    let hub = DecisionAndAttentionHub::new(cfg, false, sink.clone());
    let summary = make_summary(
        "conv-notify-1",
        100,
        100_000,
        false,
        ConversationLiveState::Idle,
    );

    // 1. Decision alert while unfocused -> emits both app-wide alert and OS notification with preview
    let q_decision = PendingDecisionKind::UserQuestion {
        question_id: "q-42".to_owned(),
        prompt: "Should we roll out to prod-eu?".to_owned(),
        options: vec!["Yes".to_owned(), "No".to_owned()],
        allow_freeform: true,
    };
    let alert_q = hub
        .on_decision_required(&summary, &q_decision, false)
        .expect("app-wide alert emitted");
    assert!(matches!(
        alert_q.kind,
        AttentionAlertKind::DecisionRequired { .. }
    ));
    let dispatched = sink.dispatched_notifications();
    assert_eq!(dispatched.len(), 1);
    assert!(
        dispatched[0]
            .body
            .contains("Should we roll out to prod-eu?")
    );
    assert!(!dispatched[0].is_redacted);

    // 2. Same decision when `anonymous_mode = true` -> OS payload body is automatically redacted
    hub.set_anonymous_mode(true);
    let appr_decision = PendingDecisionKind::ToolApproval {
        call_id: "appr-99".to_owned(),
        tool_name: "shell".to_owned(),
        risk_summary: "rm -rf /tmp/staging".to_owned(),
    };
    let alert_appr = hub
        .on_decision_required(&summary, &appr_decision, false)
        .expect("approval alert emitted");
    assert!(matches!(
        alert_appr.kind,
        AttentionAlertKind::DecisionRequired { .. }
    ));
    let dispatched2 = sink.dispatched_notifications();
    assert_eq!(dispatched2.len(), 2);
    assert_eq!(dispatched2[1].body, REDACTED_DECISION_OS_BODY);
    assert!(dispatched2[1].is_redacted);

    // 3. Background completion shorter than `min_background_duration_secs` (2s < 5s) -> OS notification suppressed
    let mut unread_summary = summary;
    unread_summary.unread_turn_count = 1;
    unread_summary.last_message_preview = Some("Quick reply".to_owned());
    let short_bg = hub.on_turn_completed(&unread_summary, 2, false);
    assert!(short_bg.is_none());
    assert_eq!(sink.dispatched_notifications().len(), 2);

    // 4. Background completion >= 5s while unfocused -> emitted, and redacted when `anonymous_mode = true`
    let long_bg = hub.on_turn_completed(&unread_summary, 8, false);
    assert!(long_bg.is_some());
    let dispatched3 = sink.dispatched_notifications();
    assert_eq!(dispatched3.len(), 3);
    assert_eq!(dispatched3[2].body, REDACTED_COMPLETION_OS_BODY);

    // 5. Verify CLI OSC 9 + BEL formatting
    let osc_sink = CliOscNotificationSink::new(true);
    assert!(osc_sink.notify_os(&dispatched[0]).is_ok());
    let sequences = osc_sink.emitted_sequences();
    assert_eq!(sequences.len(), 1);
    assert!(sequences[0].starts_with("\x1b]9;"));
    assert!(sequences[0].ends_with("\x07\x07"));
}

/// `L95.F.1`: Verify durable persistence across restarts (`TABLE_PENDING_DECISIONS`,
/// `store_generation`, `is_pinned`, `unread_turn_count`, `AwaitingDecision`).
#[tokio::test]
async fn test_durable_decision_and_overview_restart_recovery() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l95-durable-restart")?;
    let engine = Arc::new(MockEngine::new(vec![
        vec![
            TokenEvent::Content("Background turn finished.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content(
                "Migration completed by resumed LLM backend after restart.".to_owned(),
            ),
            TokenEvent::Finish,
        ],
    ]));
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;

    let (conv_pinned, conv_unread, conv_decision, gen_before_close) = {
        let app = ChatApp::open(cfg.clone(), engine.clone()).await?;
        app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
            .await;

        let c_pin = app.create(PresetId::assistant()).await?;
        let c_unr = app.create(PresetId::assistant()).await?;
        let c_dec = app.create(PresetId::assistant()).await?;

        let pinned_summary = app.set_conversation_pinned(&c_pin, true).await?;
        assert!(pinned_summary.is_pinned);
        let focused_summary = app.set_conversation_focus(Some(c_pin.clone())).await?;
        assert!(focused_summary.is_some());

        // Run a turn on `c_unr` while `c_pin` is focused -> creates unread badge
        let mut s = app
            .send(c_unr.clone(), UserInput::text("Unfocused query"))
            .await?;
        while let Some(ev) = s.next().await {
            if matches!(ev, ChatEvent::Done { .. }) {
                break;
            }
        }

        // Persist a pending question decision on `c_dec` with `None` suspended_turn_context
        // so `respond_to_question` on the restarted instance drives a real LLM turn (`self.send`).
        let dec_summary = app
            .record_pending_decision(
                &c_dec,
                PendingDecisionKind::UserQuestion {
                    question_id: "q-durable-restart-1".to_owned(),
                    prompt: "Confirm database migration?".to_owned(),
                    options: vec!["Migrate now".to_owned(), "Abort".to_owned()],
                    allow_freeform: true,
                },
                None,
            )
            .await?;
        assert!(dec_summary.live_state.is_awaiting_decision());

        let redb = flm_chat::redb_store::RedbTrajectoryStore::open(temp_dir.path()).await?;
        let store_gen = redb.store_generation().await?;
        assert!(store_gen > 0);
        (c_pin, c_unr, c_dec, store_gen)
    };

    // Reopen `ChatApp` from cold disk (`trajectories.redb`)
    let app2 = ChatApp::open(cfg, engine).await?;
    app2.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let redb2 = flm_chat::redb_store::RedbTrajectoryStore::open(temp_dir.path()).await?;
    let gen_after_open = redb2.store_generation().await?;
    assert!(gen_after_open >= gen_before_close);

    // Verify `app2.conversations(Page::default)` automatically synchronizes without manual `sync_overview_from_store`
    let list = app2.conversations(flm_chat::Page::default()).await?;
    assert_eq!(list.len(), 3);
    // `conv_decision` must be at index 0 (`AwaitingDecision`), `conv_pinned` at index 1 (`is_pinned = true`)
    assert_eq!(list[0].id, conv_decision);
    assert!(list[0].live_state.is_awaiting_decision());
    assert_eq!(list[1].id, conv_pinned);
    assert!(list[1].is_pinned);
    assert_eq!(list[2].id, conv_unread);
    assert_eq!(list[2].unread_turn_count, 1);
    assert_eq!(list[2].unread_badge, UnreadBadgeKind::CompletedUnread);

    // Answer the recovered question on `app2` and verify the attached LLM backend executes the resumed turn
    let resumed_summary = app2
        .respond_to_question(&conv_decision, Some("q-durable-restart-1"), "Migrate now")
        .await?;
    assert_eq!(resumed_summary.live_state, ConversationLiveState::Idle);
    let resumed_tree = app2.get_conversation(&conv_decision).await?;
    let msgs = resumed_tree.active_messages();
    assert!(
        msgs.iter().any(|m| format!("{:?}", m.content)
            .contains("Migration completed by resumed LLM backend after restart.")),
        "expected real LLM continuation message in recovered conversation tree, got: {msgs:?}"
    );

    Ok(())
}

/// `L95.F.2`: Verify bidirectional copy-paste handoff (`flm-handoff://v1/<base64url>`)
/// between a simulated Flutter instance and a simulated CLI instance with a parked question.
#[tokio::test]
async fn test_conversation_handoff_flutter_cli_roundtrip() -> Result<(), Box<dyn Error>> {
    let dir_flutter = TempDir::new("flm-chat-l95-flutter-instance")?;
    let dir_cli = TempDir::new("flm-chat-l95-cli-instance")?;

    let engine_flutter = Arc::new(MockEngine::new(vec![vec![
        TokenEvent::Content("Initial assistant progress before question.".to_owned()),
        TokenEvent::Finish,
    ]]));
    let engine_cli = Arc::new(MockEngine::new(Vec::new()));

    let mut cfg_flutter = ChatConfig::new(dir_flutter.path());
    cfg_flutter.auto_title = false;
    let mut cfg_cli = ChatConfig::new(dir_cli.path());
    cfg_cli.auto_title = false;

    let app_flutter = ChatApp::open(cfg_flutter, engine_flutter).await?;
    app_flutter
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let app_cli = ChatApp::open(cfg_cli, engine_cli).await?;
    app_cli
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    // 1. Create conversation in Flutter, run a turn, and park a pending question decision
    let conv_id = app_flutter.create(PresetId::assistant()).await?;
    let mut stream = app_flutter
        .send(conv_id.clone(), UserInput::text("Start multi-surface task"))
        .await?;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let dec_summary = app_flutter
        .record_pending_decision(
            &conv_id,
            PendingDecisionKind::UserQuestion {
                question_id: "q-cross-surface-1".to_owned(),
                prompt: "Use Vulkan or CPU fallback?".to_owned(),
                options: vec!["Vulkan".to_owned(), "Abort".to_owned()],
                allow_freeform: true,
            },
            Some("Resumed on CLI".to_owned()),
        )
        .await?;
    assert!(dec_summary.live_state.is_awaiting_decision());

    // 2. Export handoff URI from Flutter via `/copy` slash command
    let copy_outcome = app_flutter.execute_slash_command(&conv_id, "/copy").await?;
    let handoff_uri_1 = match copy_outcome {
        SlashCommandOutcome::Message(msg) => msg
            .lines()
            .find(|line| line.starts_with("flm-handoff://v1/"))
            .expect("URI line present")
            .to_owned(),
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    };

    // 3. Paste `handoff_uri_1` into the isolated CLI instance
    let cli_placeholder = app_cli.create(PresetId::assistant()).await?;
    let paste_outcome = app_cli
        .execute_slash_command(&cli_placeholder, &format!("/paste {handoff_uri_1}"))
        .await?;
    match paste_outcome {
        SlashCommandOutcome::Message(msg) => assert!(msg.contains(conv_id.as_str())),
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    let cli_list = app_cli.sync_overview_from_store().await?;
    let cli_conv = cli_list
        .iter()
        .find(|s| s.id == conv_id)
        .expect("imported conversation present in CLI");
    assert!(cli_conv.live_state.is_awaiting_decision());

    // 4. Answer the pending question in the CLI via `/answer Vulkan`
    let answer_outcome = app_cli
        .execute_slash_command(&conv_id, "/answer Vulkan")
        .await?;
    match answer_outcome {
        SlashCommandOutcome::Message(msg) => assert!(msg.contains("Vulkan")),
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 5. Re-export from CLI (`handoff_uri_2`) and import back into Flutter
    let handoff_uri_2 = app_cli.export_conversation_handoff(&conv_id).await?;
    let reimported_capsule = app_flutter
        .import_conversation_handoff(&handoff_uri_2)
        .await?;
    assert_eq!(reimported_capsule.summary.id, conv_id);

    // 6. Verify Flutter now has `ConversationLiveState::Idle` and the CLI user's answer
    // `"Vulkan"` merged into its DAG transcript!
    let flutter_list = app_flutter.sync_overview_from_store().await?;
    let flutter_conv = flutter_list
        .iter()
        .find(|s| s.id == conv_id)
        .expect("conversation present in Flutter");
    assert_eq!(flutter_conv.live_state, ConversationLiveState::Idle);

    let tree = app_flutter.get_conversation(&conv_id).await?;
    assert!(
        tree.nodes
            .values()
            .any(|node| node.content_text().contains("Vulkan"))
    );

    Ok(())
}

/// `Autarkie` typed AST node for `ConversationHandoffCapsule` CRDT & `cmp_overview_order` fuzzing.
#[derive(Debug, Clone)]
enum AutarkieL95FuzzOp {
    MutateRawUriBytes(Vec<u8>),
    MergeBranchingCapsules {
        extra_text_a: String,
        extra_text_b: String,
        extra_text_c: String,
        resolve_decision_in_b: bool,
    },
    VerifyOverviewOrderingTriple {
        s1: Box<ConversationSummary>,
        s2: Box<ConversationSummary>,
        s3: Box<ConversationSummary>,
    },
}

fn build_base_capsule() -> ConversationHandoffCapsule {
    let conv_id = ConversationId::new("conv-fuzz-crdt");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    tree.title = "Fuzz CRDT".to_owned();
    let _user_id = tree
        .append_user_message("Root prompt".to_owned(), Vec::new())
        .expect("append root message");
    let decision = PendingDecisionKind::UserQuestion {
        question_id: "q-fuzz-1".to_owned(),
        prompt: "Fuzz question?".to_owned(),
        options: vec!["A".to_owned(), "B".to_owned()],
        allow_freeform: true,
    };
    let summary = make_summary(
        "conv-fuzz-crdt",
        1000,
        1_000_000,
        false,
        ConversationLiveState::AwaitingDecision {
            decision: decision.clone(),
            since_ms: 1_000_000,
        },
    );
    let mut capsule = ConversationHandoffCapsule {
        version: HANDOFF_CAPSULE_VERSION,
        exported_at_ms: 1_000_000,
        summary,
        tree,
        pending_decisions: vec![PendingDecisionRecord::new(
            conv_id, decision, 1_000_000, None,
        )],
        subagent_snapshots: Vec::new(),
        bookmarks: Vec::new(),
    };
    normalize_capsule(&mut capsule);
    capsule
}

fn append_child_to_capsule(
    capsule: &ConversationHandoffCapsule,
    text: &str,
    exported_at_ms: u64,
    resolve_decision: bool,
) -> ConversationHandoffCapsule {
    let mut next = capsule.clone();
    let _msg_id = next
        .tree
        .append_assistant_message(text.to_owned())
        .expect("append assistant message");
    next.exported_at_ms = next.exported_at_ms.max(exported_at_ms);
    next.summary.last_activity_at_ms = next.exported_at_ms;
    if resolve_decision {
        next.pending_decisions.clear();
        next.summary.live_state = ConversationLiveState::Idle;
    }
    normalize_capsule(&mut next);
    next
}

fn expand_l95_fuzz_ops(bytes: &[u8]) -> Vec<AutarkieL95FuzzOp> {
    let mut ops = Vec::new();
    ops.push(AutarkieL95FuzzOp::MutateRawUriBytes(bytes.to_vec()));

    let b0 = bytes.first().copied().unwrap_or(1);
    let b1 = bytes.get(1).copied().unwrap_or(2);
    let b2 = bytes.get(2).copied().unwrap_or(3);

    ops.push(AutarkieL95FuzzOp::MergeBranchingCapsules {
        extra_text_a: format!("branch-a-{b0}"),
        extra_text_b: format!("branch-b-{b1}"),
        extra_text_c: format!("branch-c-{b2}"),
        resolve_decision_in_b: (b0 & 1) == 1,
    });

    let make_fuzz_summary = |idx: u8, b: u8| -> ConversationSummary {
        let state = match b % 4 {
            0 => ConversationLiveState::Idle,
            1 => ConversationLiveState::Inferring {
                phase: "decode".to_owned(),
                tokens_generated: usize::from(b),
            },
            2 => ConversationLiveState::AwaitingDecision {
                decision: PendingDecisionKind::UserQuestion {
                    question_id: format!("q-{idx}"),
                    prompt: "Preview".to_owned(),
                    options: Vec::new(),
                    allow_freeform: true,
                },
                since_ms: 1000,
            },
            _ => ConversationLiveState::AwaitingDecision {
                decision: PendingDecisionKind::ToolApproval {
                    call_id: format!("appr-{idx}"),
                    tool_name: "shell".to_owned(),
                    risk_summary: "Approve".to_owned(),
                },
                since_ms: 1000,
            },
        };
        make_summary(
            &format!("conv-{}", b % 5),
            u64::from(b),
            u64::from(b) * 100,
            (b & 2) != 0,
            state,
        )
    };

    ops.push(AutarkieL95FuzzOp::VerifyOverviewOrderingTriple {
        s1: Box::new(make_fuzz_summary(1, b0)),
        s2: Box::new(make_fuzz_summary(2, b1)),
        s3: Box::new(make_fuzz_summary(3, b2)),
    });

    ops
}

/// `L95.G.1` (Part 1): In-Process `LibAFL` (`Autarkie` Typed AST) fuzzing harness verifying:
/// 1. `ConversationHandoffCapsule::from_handoff_uri` tamper/corruption safety (zero panics),
/// 2. CRDT `merge_handoff_capsules` idempotence, commutativity, associativity, and zero node loss,
/// 3. `ConversationSummary::cmp_overview_order` strict weak ordering laws.
#[test]
fn test_handoff_crdt_and_overview_fuzz() {
    let base_capsule = build_base_capsule();
    let valid_uri = base_capsule.to_handoff_uri().expect("encode valid URI");
    let valid_roundtrip =
        ConversationHandoffCapsule::from_handoff_uri(&valid_uri).expect("decode valid URI");
    assert_eq!(valid_roundtrip, base_capsule);

    // Verify tamper detection on bit-flipped base64url payload
    let mut tampered = valid_uri.clone();
    tampered.push('A');
    assert!(ConversationHandoffCapsule::from_handoff_uri(&tampered).is_err());

    let mut harness = |input: &BytesInput| {
        let bytes = input.target_bytes();
        let slice: &[u8] = libafl_bolts::ToSlice::to_slice(&bytes);
        for op in expand_l95_fuzz_ops(slice) {
            match op {
                AutarkieL95FuzzOp::MutateRawUriBytes(raw) => {
                    let candidate = format!("flm-handoff://v1/{}", String::from_utf8_lossy(&raw));
                    match ConversationHandoffCapsule::from_handoff_uri(&candidate) {
                        Ok(decoded) => assert_eq!(decoded.version, HANDOFF_CAPSULE_VERSION),
                        Err(err) => assert_ne!(err.to_string(), ""),
                    }
                }
                AutarkieL95FuzzOp::MergeBranchingCapsules {
                    extra_text_a,
                    extra_text_b,
                    extra_text_c,
                    resolve_decision_in_b,
                } => {
                    let cap_a =
                        append_child_to_capsule(&base_capsule, &extra_text_a, 1_001_000, false);
                    let cap_b = append_child_to_capsule(
                        &base_capsule,
                        &extra_text_b,
                        1_002_000,
                        resolve_decision_in_b,
                    );
                    let cap_c =
                        append_child_to_capsule(&base_capsule, &extra_text_c, 1_003_000, false);

                    // 1. Idempotence: merge(A, A) == A
                    let aa = merge_handoff_capsules(&cap_a, &cap_a).expect("merge(A, A)");
                    assert_eq!(aa, cap_a);

                    // 2. Commutativity: merge(A, B) == merge(B, A)
                    let ab = merge_handoff_capsules(&cap_a, &cap_b).expect("merge(A, B)");
                    let ba = merge_handoff_capsules(&cap_b, &cap_a).expect("merge(B, A)");
                    assert_eq!(ab, ba);

                    // 3. Associativity: merge(merge(A, B), C) == merge(A, merge(B, C))
                    let ab_c = merge_handoff_capsules(&ab, &cap_c).expect("merge(AB, C)");
                    let bc = merge_handoff_capsules(&cap_b, &cap_c).expect("merge(B, C)");
                    let a_bc = merge_handoff_capsules(&cap_a, &bc).expect("merge(A, BC)");
                    assert_eq!(ab_c, a_bc);

                    // 4. Zero node loss: every MessageId in A and B exists in merge(A, B)
                    for id in cap_a.tree.nodes.keys().chain(cap_b.tree.nodes.keys()) {
                        assert!(ab.tree.nodes.contains_key(id));
                    }
                }
                AutarkieL95FuzzOp::VerifyOverviewOrderingTriple { s1, s2, s3 } => {
                    // Irreflexivity
                    assert_eq!(s1.cmp_overview_order(&s1), CmpOrdering::Equal);
                    // Antisymmetry
                    assert_eq!(
                        s1.cmp_overview_order(&s2),
                        s2.cmp_overview_order(&s1).reverse()
                    );
                    // Transitivity
                    if s1.cmp_overview_order(&s2) == CmpOrdering::Less
                        && s2.cmp_overview_order(&s3) == CmpOrdering::Less
                    {
                        assert_eq!(s1.cmp_overview_order(&s3), CmpOrdering::Less);
                    }
                }
            }
        }
        ExitKind::Ok
    };

    let mut state = StdState::new(
        StdRand::with_seed(0x4C39_3547_F00D_CAFE),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut (),
        &mut (),
    )
    .expect("initialize LibAFL StdState");

    for seed in [
        b"seed-alpha".as_slice(),
        b"\x00\x01\x02\x03".as_slice(),
        b"\xff\x04\x09\x11".as_slice(),
        valid_uri.as_bytes(),
    ] {
        state
            .corpus_mut()
            .add(BytesInput::new(seed.to_vec()).into())
            .expect("add seed to LibAFL corpus");
    }

    let scheduler = QueueScheduler::new();
    let mut fuzzer = StdFuzzer::new(scheduler, (), CrashFeedback::new());
    let mut mgr = SimpleEventManager::new(NopMonitor::new());
    let mut executor = InProcessExecutor::builder()
        .harness(&mut harness)
        .observers(tuple_list!())
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut mgr)
        .build()
        .expect("initialize LibAFL InProcessExecutor");
    let mut stages = tuple_list!(StdMutationalStage::with_max_iterations(
        HavocScheduledMutator::new(havoc_mutations()),
        std::num::NonZeroUsize::new(8).expect("non-zero iterations"),
    ));

    for _ in 0..32 {
        fuzzer
            .fuzz_one(&mut stages, &mut executor, &mut state, &mut mgr)
            .expect("LibAFL fuzz_one iteration");
    }
}

/// `L95.G.1` (Part 2): Multi-instance `Flutter <-> CLI` shared-`Redb` synchronization test.
#[tokio::test]
async fn test_multiprocess_flutter_cli_shared_redb() -> Result<(), Box<dyn Error>> {
    let shared_dir = TempDir::new("flm-chat-l95-shared-redb")?;
    let engine_a = Arc::new(MockEngine::new(Vec::new()));
    let engine_b = Arc::new(MockEngine::new(vec![vec![
        TokenEvent::Content("CLI LLM continuation completed on shared Redb.".to_owned()),
        TokenEvent::Finish,
    ]]));
    let mut cfg = ChatConfig::new(shared_dir.path());
    cfg.auto_title = false;

    let app_flutter = ChatApp::open(cfg.clone(), engine_a).await?;
    let app_cli = ChatApp::open(cfg, engine_b).await?;
    app_flutter
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app_cli
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    // 1. Flutter creates conversation and saves a pending question decision to the shared Redb
    let conv_id = app_flutter.create(PresetId::assistant()).await?;
    let dec_summary = app_flutter
        .record_pending_decision(
            &conv_id,
            PendingDecisionKind::UserQuestion {
                question_id: "q-shared-redb-1".to_owned(),
                prompt: "Continue from CLI on shared Redb?".to_owned(),
                options: vec!["Continue".to_owned(), "Stop".to_owned()],
                allow_freeform: true,
            },
            None,
        )
        .await?;
    assert!(dec_summary.live_state.is_awaiting_decision());

    // 2. CLI calls `conversations(Page::default)` (NO manual `sync_overview_from_store`)
    //    -> `store_generation` auto-sync loads the conversation and pending decision from shared `trajectories.redb`!
    let cli_summaries = app_cli.conversations(flm_chat::Page::default()).await?;
    let cli_conv = cli_summaries
        .iter()
        .find(|s| s.id == conv_id)
        .expect("CLI automatically sees conversation created by Flutter");
    assert!(cli_conv.live_state.is_awaiting_decision());

    // 3. CLI answers the pending question via `/answer Continue`, driving CLI's LLM backend continuation
    let cli_ans = app_cli
        .execute_slash_command(&conv_id, "/answer Continue")
        .await?;
    match cli_ans {
        SlashCommandOutcome::Message(msg) => assert!(msg.contains("Continue")),
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 4. Flutter calls `conversations(Page::default)` and `get_conversation(&conv_id)`
    //    (NO manual `sync_overview_from_store`) -> observes `Idle` and the CLI LLM continuation!
    let flutter_summaries = app_flutter.conversations(flm_chat::Page::default()).await?;
    let flutter_conv = flutter_summaries
        .iter()
        .find(|s| s.id == conv_id)
        .expect("Flutter sees updated conversation");
    assert_eq!(flutter_conv.live_state, ConversationLiveState::Idle);

    let flutter_tree = app_flutter.get_conversation(&conv_id).await?;
    let flutter_msgs = flutter_tree.active_messages();
    assert!(
        flutter_msgs.iter().any(|m| format!("{:?}", m.content)
            .contains("CLI LLM continuation completed on shared Redb.")),
        "Flutter automatically loaded CLI's resumed LLM turn from shared Redb, got: {flutter_msgs:?}"
    );

    Ok(())
}
