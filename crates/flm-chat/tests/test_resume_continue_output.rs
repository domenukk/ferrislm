// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `continue_output` mid-stream resumption.
//!
//! Design: `docs/design/persistence_and_resume.md` §4.2.
//! Verifies:
//! - Mid-stream interrupted generation resumed via [`ChatApp::resume_in_flight_turns`].
//! - Resumed decoding continues into the same assistant message.
//! - Badge event [`ChatEvent::Resumed`] emitted at start of resumption with correct token offset.
//! - Final text matches uninterrupted run byte-for-byte.
//! - PRNG seed state restored from checkpoint (`fast_rands::RomuDuoJrRand`) producing bit-identical sampled continuation.
//! - Completed turn clears `in_flight` from [`SessionState`] and deletes checkpoint from store.
//! - Autoresume policy `Off` skips continuation.
//! - Evaluates [`is_kv_snapshot_restorable`] compatibility matrix.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    error::Error,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
    durable::DurableGenerationCheckpoint,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationTree, DEFAULT_MODEL_NAME, InFlightTurnRef,
    ModelStatus, PresetId, SessionState, TurnExecutionStatus, TurnId, events::ChatEvent,
    is_kv_snapshot_restorable, types::current_timestamp_secs,
};
use flm_common::cache::PrefixCompatibilityKey;

const TEST_MODEL_ID: &str = DEFAULT_MODEL_NAME;
const TEST_CONV_ID_GREEDY: &str = "conv_resume_greedy_101";
const TEST_CONV_ID_SAMPLED: &str = "conv_resume_sampled_202";
const TEST_CONV_ID_OFF: &str = "conv_resume_off_303";
const TEST_TURN_ID_GREEDY: &str = "turn_resume_greedy_101";
const TEST_TURN_ID_SAMPLED: &str = "turn_resume_sampled_202";
const TEST_TURN_ID_OFF: &str = "turn_resume_off_303";
const TEST_RUN_ID: &str = "run_resume_test_01";
const TEST_INPUT_TEXT: &str = "Explain the solar system briefly.";
const TEST_INITIAL_SEED: u64 = 0x1337_D00D_BEEF_FEED;
const TEST_BOUNDARY_TOKEN_COUNT_U32: u32 = 16;
const TEST_TOTAL_TOKEN_COUNT_U32: u32 = 32;
const TEST_BOUNDARY_TOKEN_COUNT: usize = TEST_BOUNDARY_TOKEN_COUNT_U32 as usize;
const TEST_TOTAL_TOKEN_COUNT: usize = TEST_TOTAL_TOKEN_COUNT_U32 as usize;
const TEST_MAX_CONTEXT_TOKENS: u32 = 8192;
const TEST_CHECKPOINT_TIMESTAMP_MS: u64 = 1_726_740_000_000;
const TEST_RADIX_KV_SNAPSHOT_ID: &str = "kv_snap_test_001";
const CONFIG_FILE_NAME: &str = "agent.toml";
const TOML_AUTORESUME_OFF: &str = "[session]\nautoresume = \"off\"\n";

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to clean up test directory: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct MockResumeBackend {
    caps: BackendCaps,
    planned_tokens: Arc<Mutex<Vec<(u32, String)>>>,
    expected_seed_on_resume: Arc<Mutex<Option<u64>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl MockResumeBackend {
    fn new(planned_tokens: Vec<(u32, String)>, expected_seed: Option<u64>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(TEST_MAX_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Mock,
            },
            planned_tokens: Arc::new(Mutex::new(planned_tokens)),
            expected_seed_on_resume: Arc::new(Mutex::new(expected_seed)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl InferenceBackend for MockResumeBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            {
                let mut recorded = match self.recorded_requests.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                recorded.push(req.clone());
            }

            let start_index = match req.partial_token_ids {
                Some(ref ids) => {
                    let expected_seed = match self.expected_seed_on_resume.lock() {
                        Ok(g) => *g,
                        Err(poisoned) => *poisoned.into_inner(),
                    };
                    if let Some(exp) = expected_seed {
                        assert_eq!(
                            req.seed,
                            Some(exp),
                            "resumed backend must receive restored RNG seed state from checkpoint"
                        );
                    }
                    ids.len()
                }
                None => 0,
            };

            let events: std::collections::VecDeque<TokenEvent> = self
                .planned_tokens
                .lock()
                .map_err(|e| format!("lock poisoned: {e}"))?
                .iter()
                .skip(start_index)
                .map(|(_, text)| TokenEvent::Content(text.clone()))
                .chain(std::iter::once(TokenEvent::Finish))
                .collect();

            let handle: Box<dyn GenerationHandle> = Box::new(MockResumeHandle { events });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockResumeHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for MockResumeHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {}
}

fn build_greedy_tokens() -> (Vec<(u32, String)>, String, String, String) {
    let mut tokens = Vec::with_capacity(TEST_TOTAL_TOKEN_COUNT);
    let mut partial_text = String::new();
    let mut remainder_text = String::new();

    for i in 0u32..TEST_TOTAL_TOKEN_COUNT_U32 {
        let token_id = 1000 + i;
        let token_text = format!("word_{i} ");
        if i < TEST_BOUNDARY_TOKEN_COUNT_U32 {
            partial_text.push_str(&token_text);
        } else {
            remainder_text.push_str(&token_text);
        }
        tokens.push((token_id, token_text));
    }

    let full_text = format!("{partial_text}{remainder_text}");
    (tokens, partial_text, remainder_text, full_text)
}

fn build_sampled_tokens_with_prng(
    initial_seed: u64,
) -> (Vec<(u32, String)>, String, String, String, u64) {
    let mut rng = RomuDuoJrRand::with_seed(initial_seed);
    let mut partial_text = String::new();

    let mut tokens = Vec::with_capacity(TEST_TOTAL_TOKEN_COUNT);
    for i in 0u32..TEST_BOUNDARY_TOKEN_COUNT_U32 {
        let token_id = 2000 + i;
        let val = rng.next();
        let token_text = format!("s_{val:04x} ");
        partial_text.push_str(&token_text);
        tokens.push((token_id, token_text));
    }

    let boundary_seed = rng.next();

    let mut resumed_rng = RomuDuoJrRand::with_seed(boundary_seed);
    let mut remainder_text = String::new();
    for i in TEST_BOUNDARY_TOKEN_COUNT_U32..TEST_TOTAL_TOKEN_COUNT_U32 {
        let token_id = 2000 + i;
        let val = resumed_rng.next();
        let token_text = format!("s_{val:04x} ");
        remainder_text.push_str(&token_text);
        tokens.push((token_id, token_text));
    }

    let full_text = format!("{partial_text}{remainder_text}");
    (
        tokens,
        partial_text,
        remainder_text,
        full_text,
        boundary_seed,
    )
}

fn create_prefix_compat_key(checkpoint_id: &str) -> PrefixCompatibilityKey {
    PrefixCompatibilityKey {
        checkpoint_id: checkpoint_id.to_owned(),
        config_revision: "rev_1".to_owned(),
        active_lora_map: BTreeMap::new(),
        quant_struct: "q4_k_m".to_owned(),
        dtype_sizes: BTreeMap::new(),
        shader_revision_hash: "shader_hash_abc".to_owned(),
    }
}

#[tokio::test]
async fn test_resume_continue_output_greedy_byte_identical() -> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-greedy")?;
    let (planned_tokens, partial_text, _remainder_text, full_text) = build_greedy_tokens();

    let backend = Arc::new(MockResumeBackend::new(planned_tokens.clone(), None));

    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(TEST_MODEL_ID, ModelStatus::Ready, None)
        .await;

    let conv_id = ConversationId::new(TEST_CONV_ID_GREEDY);
    let turn_id = TurnId::new(TEST_TURN_ID_GREEDY);

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(TEST_MODEL_ID.to_owned()))?;

    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        node.message
            .content
            .push(ContentPart::Text(partial_text.clone()));
    }
    app.save_conversation(&conv_id, tree).await?;

    let partial_token_ids: Vec<u32> = planned_tokens[..TEST_BOUNDARY_TOKEN_COUNT]
        .iter()
        .map(|(id, _)| *id)
        .collect();

    let checkpoint = DurableGenerationCheckpoint {
        run_id: TEST_RUN_ID.to_owned(),
        trajectory_id: conv_id.as_str().to_owned(),
        turn_index: 0,
        model_id: TEST_MODEL_ID.to_owned(),
        committed_token_count: TEST_BOUNDARY_TOKEN_COUNT,
        partial_assistant_text: partial_text,
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: String::new(),
        rng_seed_state: TEST_INITIAL_SEED,
        partial_token_ids,
        checkpointed_at_ms: TEST_CHECKPOINT_TIMESTAMP_MS,
    };
    app.put_checkpoint(turn_id.as_str(), &checkpoint).await?;

    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let mut resumed = app.resume_in_flight_turns().await?;
    assert_eq!(resumed.len(), 1, "exactly one in-flight turn resumed");

    let mut resumed_turn = resumed.remove(0);
    assert_eq!(resumed_turn.turn_id, turn_id);
    assert_eq!(resumed_turn.conversation_id, conv_id);
    assert_eq!(resumed_turn.asst_msg_id, asst_msg_id);

    let mut received_events = Vec::new();
    while let Some(ev) = resumed_turn.stream.next().await {
        received_events.push(ev);
    }

    assert!(
        !received_events.is_empty(),
        "resumed turn stream yielded events"
    );
    assert!(
        matches!(
            received_events.first(),
            Some(ChatEvent::Resumed {
                turn: t,
                message: m,
                from_token_count: TEST_BOUNDARY_TOKEN_COUNT,
            }) if *t == turn_id && *m == asst_msg_id
        ),
        "first event emitted must be ChatEvent::Resumed badge event"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    let asst_node = updated_tree
        .nodes
        .get(&asst_msg_id)
        .expect("assistant message node exists");
    assert_eq!(
        asst_node.execution_status,
        Some(TurnExecutionStatus::Completed),
        "resumed turn must complete"
    );

    let final_text: String = asst_node
        .message
        .content
        .iter()
        .filter_map(|c| match c {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(
        final_text, full_text,
        "final resumed message content must match full generation byte-for-byte"
    );

    let session_after = app.get_session_state().await?.expect("session exists");
    assert_eq!(
        session_after.in_flight, None,
        "in-flight turn reference cleared from session state"
    );

    let cp_after = app.get_checkpoint(turn_id.as_str()).await?;
    assert_eq!(
        cp_after, None,
        "generation checkpoint deleted from store upon completion"
    );

    Ok(())
}

#[tokio::test]
async fn test_resume_continue_output_sampled_prng_bit_identical() -> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-sampled")?;
    let (planned_tokens, partial_text, _remainder, full_text, boundary_seed) =
        build_sampled_tokens_with_prng(TEST_INITIAL_SEED);

    let backend = Arc::new(MockResumeBackend::new(
        planned_tokens.clone(),
        Some(boundary_seed),
    ));

    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(TEST_MODEL_ID, ModelStatus::Ready, None)
        .await;

    let conv_id = ConversationId::new(TEST_CONV_ID_SAMPLED);
    let turn_id = TurnId::new(TEST_TURN_ID_SAMPLED);

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(TEST_MODEL_ID.to_owned()))?;

    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        node.message
            .content
            .push(ContentPart::Text(partial_text.clone()));
    }
    app.save_conversation(&conv_id, tree).await?;

    let partial_token_ids: Vec<u32> = planned_tokens[..TEST_BOUNDARY_TOKEN_COUNT]
        .iter()
        .map(|(id, _)| *id)
        .collect();

    let checkpoint = DurableGenerationCheckpoint {
        run_id: TEST_RUN_ID.to_owned(),
        trajectory_id: conv_id.as_str().to_owned(),
        turn_index: 0,
        model_id: TEST_MODEL_ID.to_owned(),
        committed_token_count: TEST_BOUNDARY_TOKEN_COUNT,
        partial_assistant_text: partial_text,
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: TEST_RADIX_KV_SNAPSHOT_ID.to_owned(),
        rng_seed_state: boundary_seed,
        partial_token_ids,
        checkpointed_at_ms: TEST_CHECKPOINT_TIMESTAMP_MS,
    };
    app.put_checkpoint(turn_id.as_str(), &checkpoint).await?;

    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let mut resumed = app.resume_in_flight_turns().await?;
    assert_eq!(resumed.len(), 1, "exactly one in-flight turn resumed");

    let mut resumed_turn = resumed.remove(0);
    let mut received_events = Vec::new();
    while let Some(ev) = resumed_turn.stream.next().await {
        received_events.push(ev);
    }

    assert!(
        matches!(
            received_events.first(),
            Some(ChatEvent::Resumed {
                turn: t,
                message: m,
                from_token_count: TEST_BOUNDARY_TOKEN_COUNT,
            }) if *t == turn_id && *m == asst_msg_id
        ),
        "first event emitted must be ChatEvent::Resumed badge event"
    );

    let updated_tree = app.get_conversation(&conv_id).await?;
    let asst_node = updated_tree
        .nodes
        .get(&asst_msg_id)
        .expect("assistant message node exists");

    let final_text: String = asst_node
        .message
        .content
        .iter()
        .filter_map(|c| match c {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(
        final_text, full_text,
        "restored PRNG state must produce bit-identical continuation text"
    );

    Ok(())
}

#[tokio::test]
async fn test_resume_policy_off_skips_continuation() -> Result<(), Box<dyn Error>> {
    let temp_dir = TestTempDir::new("flm-resume-off")?;
    std::fs::write(temp_dir.path().join(CONFIG_FILE_NAME), TOML_AUTORESUME_OFF)?;

    let (planned_tokens, partial_text, _, _) = build_greedy_tokens();
    let backend = Arc::new(MockResumeBackend::new(planned_tokens.clone(), None));

    let config_store = Arc::new(flm_config::FsConfigStore::new(
        flm_config::LayerPaths::user_only(temp_dir.path().join(CONFIG_FILE_NAME)),
    ));
    let loader = flm_config::ConfigLoader::with_store(config_store);
    let config_service = Arc::new(flm_chat::ConfigService::new(loader)?);

    let mut cfg =
        ChatConfig::new(temp_dir.path().to_path_buf()).with_config_service(config_service);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    let snapshot = app.config_service().snapshot()?;
    assert_eq!(
        snapshot.config.session.autoresume,
        flm_config::AutoresumePolicy::Off,
        "autoresume policy must be loaded as Off"
    );
    app.set_model_status(TEST_MODEL_ID, ModelStatus::Ready, None)
        .await;

    let conv_id = ConversationId::new(TEST_CONV_ID_OFF);
    let turn_id = TurnId::new(TEST_TURN_ID_OFF);

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::default());
    tree.append_user_message(TEST_INPUT_TEXT.to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(TEST_MODEL_ID.to_owned()))?;

    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        node.message
            .content
            .push(ContentPart::Text(partial_text.clone()));
    }
    app.save_conversation(&conv_id, tree).await?;

    let partial_token_ids: Vec<u32> = planned_tokens[..TEST_BOUNDARY_TOKEN_COUNT]
        .iter()
        .map(|(id, _)| *id)
        .collect();

    let checkpoint = DurableGenerationCheckpoint {
        run_id: TEST_RUN_ID.to_owned(),
        trajectory_id: conv_id.as_str().to_owned(),
        turn_index: 0,
        model_id: TEST_MODEL_ID.to_owned(),
        committed_token_count: TEST_BOUNDARY_TOKEN_COUNT,
        partial_assistant_text: partial_text,
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: String::new(),
        rng_seed_state: TEST_INITIAL_SEED,
        partial_token_ids,
        checkpointed_at_ms: TEST_CHECKPOINT_TIMESTAMP_MS,
    };
    app.put_checkpoint(turn_id.as_str(), &checkpoint).await?;

    let session = SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    };
    app.put_session_state(&session).await?;

    let resumed = app.resume_in_flight_turns().await?;
    assert!(
        resumed.is_empty(),
        "when autoresume policy is off, no turn should be resumed"
    );

    Ok(())
}

#[test]
fn test_kv_snapshot_restorable_compatibility_matrix() {
    let key_a = create_prefix_compat_key("ckpt_model_1_v1");
    let key_a_clone = create_prefix_compat_key("ckpt_model_1_v1");
    let key_b = create_prefix_compat_key("ckpt_model_1_v2");

    assert!(
        is_kv_snapshot_restorable(
            TEST_MODEL_ID,
            TEST_MODEL_ID,
            Some(&key_a),
            Some(&key_a_clone),
            true
        ),
        "matching model and matching prefix key with snapshot must be restorable"
    );

    assert!(
        !is_kv_snapshot_restorable("model_x", "model_y", Some(&key_a), Some(&key_a_clone), true),
        "model mismatch must reject KV snapshot restoration"
    );

    assert!(
        !is_kv_snapshot_restorable(
            TEST_MODEL_ID,
            TEST_MODEL_ID,
            Some(&key_a),
            Some(&key_b),
            true
        ),
        "prefix compatibility key mismatch must reject KV snapshot restoration"
    );

    assert!(
        !is_kv_snapshot_restorable(
            TEST_MODEL_ID,
            TEST_MODEL_ID,
            Some(&key_a),
            Some(&key_a_clone),
            false
        ),
        "missing KV snapshot must reject KV snapshot restoration"
    );

    assert!(
        is_kv_snapshot_restorable(TEST_MODEL_ID, TEST_MODEL_ID, None, None, true),
        "matching model with snapshot and without prefix keys is restorable"
    );
}
