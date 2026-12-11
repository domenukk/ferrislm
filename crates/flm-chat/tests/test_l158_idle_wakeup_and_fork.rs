// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for Track L158 items:
//! - L158.A.3: Reactive Idle-Conversation Wakeup Loop (`crates/flm-chat/src/app/app_queue.rs`,
//!   `crates/flm-agent/src/inbox/mod.rs`).
//! - L158.B.1: Universal Message-Level Conversation Forking & Measured `CoW` Prefix Sharing
//!   (`crates/flm-chat/src/app/app_mount.rs`, `crates/flm-chat/src/turn/tree_tail.rs`).

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, inbox::AgentInboxMessage,
};
use flm_chat::{ChatApp, ChatConfig, ConversationId, ForkCowMetrics, UserInput, types::PresetId};
use tempfile::tempdir;

const TEST_CONTEXT_CAPACITY: u32 = 8192;
const TEST_WAKEUP_TIMEOUT_MS: u64 = 2000;
const TEST_POLL_INTERVAL_MS: u64 = 25;
const TEST_TIMESTAMP_BASE_MS: u64 = 1_700_000_000_000;

const FIRST_TURN_PROMPT: &str = "Start initialization sequence.";
const FIRST_TURN_ASSISTANT_REPLY: &str = "Initialization completed successfully.";
const PEER_SENDER_MODEL_ID: &str = "auditor-agent-v1";
const PEER_MESSAGE_BODY: &str = "Security audit found zero defects.";
const TIMER_TRIGGER_TEXT: &str = "Timer expired for scheduled maintenance.";
const FORK_TITLE: &str = "Branch Analysis: Performance";

#[derive(Debug)]
struct ScriptedMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for ScriptedMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct L158IntegrationMockBackend {
    caps: BackendCaps,
    turn_count: Arc<AtomicUsize>,
}

impl L158IntegrationMockBackend {
    const fn new(turn_count: Arc<AtomicUsize>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_CAPACITY),
                execution_path: ExecutionPath::Mock,
            },
            turn_count,
        }
    }
}

impl InferenceBackend for L158IntegrationMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let turn_idx = self.turn_count.fetch_add(1, Ordering::SeqCst);
        let reply_text = match turn_idx {
            0 => FIRST_TURN_ASSISTANT_REPLY.to_owned(),
            1 => "Acknowledged peer message and continued autonomously.".to_owned(),
            _ => "Subsequent autonomous response.".to_owned(),
        };
        let events = vec![TokenEvent::Content(reply_text), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

async fn setup_ready_app(
    tmp: &tempfile::TempDir,
    turn_counter: Arc<AtomicUsize>,
) -> Result<ChatApp, Box<dyn std::error::Error>> {
    let mut config = ChatConfig::new(tmp.path());
    config.auto_title = false;
    let backend = Arc::new(L158IntegrationMockBackend::new(turn_counter));
    let app = ChatApp::open(config, backend).await?;
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );
    Ok(app)
}

#[tokio::test]
async fn test_l158_a3_reactive_idle_wakeup_on_peer_message()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempdir()?;
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let app = setup_ready_app(&tmp, Arc::clone(&turn_counter)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Run Turn 1: user initiates conversation.
    let mut turn1_stream = app
        .send(conv_id.clone(), UserInput::text(FIRST_TURN_PROMPT))
        .await?;

    while turn1_stream.next().await.is_some() {}
    assert_eq!(
        turn_counter.load(Ordering::SeqCst),
        1,
        "Turn 1 must have run"
    );

    // Conversation is now idle. Verify conversation tree has 2 nodes (User + Assistant).
    let tree = app.get_conversation(&conv_id).await?;
    assert_eq!(tree.nodes.len(), 2, "Turn 1 must produce 2 nodes");

    // Deliver peer agent message directly into the inbox to trigger autonomous idle wakeup.
    let durable_id = app.inbox().deliver(
        conv_id.as_str(),
        AgentInboxMessage::PeerAgentMessage {
            sender_id: "agent_auditor_01".to_owned(),
            sender_model_id: PEER_SENDER_MODEL_ID.to_owned(),
            mode: flm_agent::mailbox::SteerMode::AfterCurrentTool,
            interrupt: false,
            content: PEER_MESSAGE_BODY.to_owned(),
        },
        1_000,
    );
    assert_ne!(durable_id, "");

    // Poll until Turn 2 finishes via reactive background watcher.
    let start = std::time::Instant::now();
    let mut turn2_completed = false;
    while start.elapsed() < Duration::from_millis(TEST_WAKEUP_TIMEOUT_MS) {
        if turn_counter.load(Ordering::SeqCst) >= 2 {
            let updated_tree = app.get_conversation(&conv_id).await?;
            if updated_tree.nodes.len() >= 4 {
                turn2_completed = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(TEST_POLL_INTERVAL_MS)).await;
    }

    assert!(
        turn2_completed,
        "Reactive idle watcher must wake conversation on PeerAgentMessage and complete continuation turn"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    let content_all: Vec<String> = updated_tree
        .nodes
        .values()
        .map(flm_chat::MessageNode::content_text)
        .collect();

    assert!(
        content_all.iter().any(|c| c.contains(PEER_MESSAGE_BODY)),
        "Continuation turn must record peer message content"
    );

    Ok(())
}

#[tokio::test]
async fn test_l158_a3_reactive_idle_wakeup_on_timer_fired() -> Result<(), Box<dyn std::error::Error>>
{
    let tmp = tempdir()?;
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let app = setup_ready_app(&tmp, Arc::clone(&turn_counter)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Run Turn 1: user initiates conversation.
    let mut turn1_stream = app
        .send(conv_id.clone(), UserInput::text(FIRST_TURN_PROMPT))
        .await?;

    while turn1_stream.next().await.is_some() {}
    assert_eq!(
        turn_counter.load(Ordering::SeqCst),
        1,
        "Turn 1 must have run"
    );

    // Deliver TimerFired autonomous trigger.
    let _durable_id = app.inbox().deliver(
        conv_id.as_str(),
        AgentInboxMessage::TimerFired {
            timer_id: flm_agent::TimerId::from_seq(42),
            prompt: TIMER_TRIGGER_TEXT.to_owned(),
            scheduled_at_ms: TEST_TIMESTAMP_BASE_MS,
            fired_at_ms: TEST_TIMESTAMP_BASE_MS + 100,
            overdue_by_ms: 100,
        },
        1_000,
    );

    // Poll until Turn 2 finishes via reactive background watcher.
    let start = std::time::Instant::now();
    let mut turn2_completed = false;
    while start.elapsed() < Duration::from_millis(TEST_WAKEUP_TIMEOUT_MS) {
        if turn_counter.load(Ordering::SeqCst) >= 2 {
            let updated_tree = app.get_conversation(&conv_id).await?;
            if updated_tree.nodes.len() >= 4 {
                turn2_completed = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(TEST_POLL_INTERVAL_MS)).await;
    }

    assert!(
        turn2_completed,
        "Reactive idle watcher must wake conversation on TimerFired and complete continuation turn"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    let content_all: Vec<String> = updated_tree
        .nodes
        .values()
        .map(flm_chat::MessageNode::content_text)
        .collect();

    assert!(
        content_all.iter().any(|c| c.contains(TIMER_TRIGGER_TEXT)),
        "Continuation turn must contain timer fired prompt"
    );

    Ok(())
}

#[tokio::test]
async fn test_l158_b1_fork_conversation_dag_and_cow_metrics()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempdir()?;
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let app = setup_ready_app(&tmp, Arc::clone(&turn_counter)).await?;

    let parent_id = app.create(PresetId::assistant()).await?;

    let vfs = Arc::new(flm_box::InMemoryBoxVfs::new("/workspace"));
    let engine = flm_vcs::JjWorkspaceEngine::new_virtual("/workspace", vfs)?;
    app.attach_workspace_vcs(engine).await;

    // Turn 1
    let mut turn1_stream = app
        .send(
            parent_id.clone(),
            UserInput::text("Step 1: Set up database migrations."),
        )
        .await?;
    while turn1_stream.next().await.is_some() {}

    // Turn 2
    let mut turn2_stream = app
        .send(
            parent_id.clone(),
            UserInput::text("Step 2: Add foreign key constraints."),
        )
        .await?;
    while turn2_stream.next().await.is_some() {}

    let parent_tree = app.get_conversation(&parent_id).await?;
    assert_eq!(
        parent_tree.nodes.len(),
        4,
        "Parent must have 4 nodes (2 turns)"
    );

    let active_msgs = parent_tree.active_messages();
    assert_eq!(active_msgs.len(), 4, "Parent must have 4 active messages");

    // Find the message ID at Turn 1 assistant reply (index 1) to test forking from a specific ancestor message.
    let target_message_id = active_msgs
        .get(1)
        .map(|m| m.id.clone())
        .ok_or("Parent must have at least 2 messages on active path")?;

    // Fork from Turn 1 assistant message.
    let forked_conv = app
        .fork_conversation(
            &parent_id,
            Some(target_message_id.clone()),
            Some(FORK_TITLE.to_owned()),
        )
        .await?;

    assert_eq!(forked_conv.title, FORK_TITLE);
    assert_eq!(forked_conv.parent_conversation_id, Some(parent_id.clone()));
    assert_eq!(
        forked_conv.forked_from_conversation_id,
        Some(parent_id.clone())
    );

    let forked_id = ConversationId::try_from(forked_conv.conversation_id.as_str())?;
    let forked_tree = app.get_conversation(&forked_id).await?;

    // Forked tree must contain the 2 ancestor nodes up to the fork point.
    assert_eq!(
        forked_tree.nodes.len(),
        2,
        "Forked tree from Turn 1 must contain exactly 2 ancestor nodes"
    );

    // Verify parent metadata has child reference and bidirectional provenance links.
    assert_eq!(
        forked_tree.parent_conversation_id,
        Some(parent_id.clone()),
        "Forked tree must record parent_conversation_id"
    );
    assert_eq!(
        forked_tree.forked_from_conversation_id,
        Some(parent_id.clone()),
        "Forked tree must record forked_from_conversation_id"
    );
    assert_eq!(
        forked_tree.forked_from_message_id(),
        Some(target_message_id),
        "Forked tree must record forked_from_message_id"
    );

    // Assert ForkCowMetrics and 0 re-prefilled tokens on shared prefix (`L158.B.1`).
    let metrics: ForkCowMetrics = forked_tree
        .fork_cow_metrics
        .expect("Forked conversation must record ForkCowMetrics");
    assert_eq!(
        metrics.shared_prefix_tokens,
        forked_conv.shared_kv_prefix_tokens.unwrap_or(0),
        "ForkCowMetrics shared_prefix_tokens must match tree shared_kv_prefix_tokens"
    );
    assert!(
        metrics.shared_prefix_tokens > 0,
        "Shared prefix tokens must be > 0"
    );
    assert_eq!(
        metrics.mla_page_deep_copies, 0,
        "MLA page deep copies must be 0 via Arc CoW page sharing"
    );
    assert_eq!(
        metrics.kda_state_clones, 1,
        "KDA state clone count must be 1 on multi-branch fork"
    );

    let (reused_prefix, reprefilled_tokens) =
        app.evaluate_conversation_kv_prefix(&forked_id).await?;
    assert_eq!(
        reprefilled_tokens, 0,
        "Reprefilled tokens on shared prefix must be 0"
    );
    assert_eq!(reused_prefix, metrics.shared_prefix_tokens);

    // Fork again from the head of the parent (from_message_id = None).
    let forked_head = app
        .fork_conversation(&parent_id, None, Some("Forked Head".to_owned()))
        .await?;
    let forked_head_id = ConversationId::try_from(forked_head.conversation_id.as_str())?;
    let forked_head_tree = app.get_conversation(&forked_head_id).await?;

    assert_eq!(
        forked_head_tree.nodes.len(),
        4,
        "Forked tree from head must contain all 4 parent messages"
    );

    let head_metrics: ForkCowMetrics = forked_head_tree
        .fork_cow_metrics
        .expect("Forked head must record ForkCowMetrics");
    assert!(
        head_metrics.shared_prefix_tokens >= metrics.shared_prefix_tokens,
        "Head fork shared prefix must encompass earlier turn tokens"
    );
    assert_eq!(
        head_metrics.mla_page_deep_copies, 0,
        "MLA page deep copies must be 0 on head fork"
    );
    assert_eq!(
        head_metrics.kda_state_clones, 1,
        "KDA state clones must be 1 on head fork"
    );

    let (head_reused, head_reprefilled) =
        app.evaluate_conversation_kv_prefix(&forked_head_id).await?;
    assert_eq!(
        head_reprefilled, 0,
        "Reprefilled tokens on head fork shared prefix must be 0"
    );
    assert_eq!(head_reused, head_metrics.shared_prefix_tokens);

    // Assert bidirectional provenance links on parent conversation.
    let updated_parent = app.get_conversation(&parent_id).await?;
    let children = updated_parent.forked_children();
    assert!(
        children.iter().any(|(cid, _)| *cid == forked_id),
        "Parent conversation must record child in forked_children"
    );
    assert!(
        children.iter().any(|(cid, _)| *cid == forked_head_id),
        "Parent conversation must record forked_head in forked_children"
    );

    // Assert Jujutsu branch head creation in attached workspace VCS engine.
    let has_forked_head = app
        .workspace_vcs()
        .read()
        .await
        .as_ref()
        .and_then(|engine| engine.resolve_revision(forked_id.as_str()))
        .is_some();
    let has_forked_child = app
        .workspace_vcs()
        .read()
        .await
        .as_ref()
        .and_then(|engine| engine.resolve_revision(forked_head_id.as_str()))
        .is_some();
    assert!(
        has_forked_head,
        "Jujutsu branch head for forked_id must exist"
    );
    assert!(
        has_forked_child,
        "Jujutsu branch head for forked_head_id must exist"
    );

    Ok(())
}

#[derive(Debug)]
struct PeerPingPongBackend {
    caps: BackendCaps,
    step_counter: Arc<AtomicUsize>,
}

impl PeerPingPongBackend {
    const fn new(step_counter: Arc<AtomicUsize>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_CAPACITY),
                execution_path: ExecutionPath::Mock,
            },
            step_counter,
        }
    }
}

impl InferenceBackend for PeerPingPongBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let _step = self.step_counter.fetch_add(1, Ordering::SeqCst);
        let rendered: String = req
            .messages
            .iter()
            .map(|m| format!("{:?}:{:?}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n");
        let last_is_tool = req
            .messages
            .last()
            .is_some_and(|m| m.role == flm_agent::Role::Tool);

        let is_conv_a = rendered.contains("Hello A");
        let reply_text = if is_conv_a && rendered.contains("Schema v2 LGTM") {
            "Received approval from Backend Reviewer; proceeding.".to_owned()
        } else if !is_conv_a && rendered.contains("Please review API schema v2") {
            if last_is_tool {
                "Sent approval back to Frontend Architect.".to_owned()
            } else {
                "<tool_call>{\"name\":\"send_message\",\"arguments\":{\"to\":\"@frontend-architect\",\"content\":\"Schema v2 LGTM\"}}</tool_call>".to_owned()
            }
        } else if rendered.contains("Coordinate with Backend Reviewer") {
            if rendered.contains("@backend-reviewer") {
                if rendered.contains("\"delivered\":true") || rendered.contains("amsg_") {
                    "Dispatched schema review request to Backend Reviewer.".to_owned()
                } else {
                    "<tool_call>{\"name\":\"send_message\",\"arguments\":{\"to\":\"@backend-reviewer\",\"content\":\"Please review API schema v2\"}}</tool_call>".to_owned()
                }
            } else {
                "<tool_call>{\"name\":\"list_agents\",\"arguments\":{}}</tool_call>".to_owned()
            }
        } else {
            "Ready.".to_owned()
        };

        let events = vec![TokenEvent::Content(reply_text), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_l158_peer_conversations_discover_and_ping_pong_end_to_end_across_reopen()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempdir()?;
    let step_counter = Arc::new(AtomicUsize::new(0));

    let (conv_a, conv_b) = {
        let mut cfg1 = ChatConfig::new(tmp.path());
        cfg1.auto_title = false;
        let app1 = ChatApp::open(
            cfg1,
            Arc::new(PeerPingPongBackend::new(Arc::clone(&step_counter))),
        )
        .await?;
        app1.catalogue().write().await.set_status(
            flm_chat::DEFAULT_MODEL_NAME,
            flm_chat::ModelStatus::Ready,
            None,
        );
        let a = app1.create(PresetId::assistant()).await?;
        let b = app1.create(PresetId::assistant()).await?;
        app1.update_conversation_title(&a, "Frontend Architect")
            .await?;
        app1.update_conversation_title(&b, "Backend Reviewer")
            .await?;

        // Seed initial turns so both conversations are persisted in Redb before cold reopen.
        let mut s_a = app1.send(a.clone(), UserInput::text("Hello A")).await?;
        while s_a.next().await.is_some() {}
        let mut s_b = app1.send(b.clone(), UserInput::text("Hello B")).await?;
        while s_b.next().await.is_some() {}
        (a, b)
    };

    // Reopen ChatApp cold from disk: persisted idle conversations must register trajectories + idle watchers!
    let mut cfg2 = ChatConfig::new(tmp.path());
    cfg2.auto_title = false;
    let app2 = ChatApp::open(
        cfg2,
        Arc::new(PeerPingPongBackend::new(Arc::clone(&step_counter))),
    )
    .await?;
    app2.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );

    let mut turn_a = app2
        .send(
            conv_a.clone(),
            UserInput::text("Coordinate with Backend Reviewer on API schema v2."),
        )
        .await?;
    while turn_a.next().await.is_some() {}

    // Idle conv_b must autonomously wake up on conv_a's send_message, reply back to @frontend-architect,
    // and wake idle conv_a to record the final acknowledgment!
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mut ping_pong_complete = false;
    while std::time::Instant::now() < deadline {
        let tree_a = app2.get_conversation(&conv_a).await?;
        let tree_b = app2.get_conversation(&conv_b).await?;
        let texts_a: Vec<String> = tree_a
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        let texts_b: Vec<String> = tree_b
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        let b_received_and_replied = texts_b
            .iter()
            .any(|t| t.contains("Please review API schema v2"))
            && texts_b
                .iter()
                .any(|t| t.contains("Sent approval back to Frontend Architect."));
        let a_received_reply = texts_a.iter().any(|t| t.contains("Schema v2 LGTM"))
            && texts_a
                .iter()
                .any(|t| t.contains("Received approval from Backend Reviewer; proceeding."));
        if b_received_and_replied && a_received_reply {
            ping_pong_complete = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(TEST_POLL_INTERVAL_MS)).await;
    }

    if !ping_pong_complete {
        let tree_a = app2.get_conversation(&conv_a).await?;
        let tree_b = app2.get_conversation(&conv_b).await?;
        let texts_a: Vec<String> = tree_a
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        let texts_b: Vec<String> = tree_b
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        panic!(
            "Expected full autonomous A -> B -> A peer conversation ping-pong;\nconv_a={conv_a}: {texts_a:#?}\nconv_b={conv_b}: {texts_b:#?}"
        );
    }

    Ok(())
}
