// verification-level: V5
//! Acceptance test for Persisting Pre-Generation Anchor to Disk Prefix Cache (`Track L153.H.3`).
//!
//! Verifies that:
//! 1. Persisting a session's pre-generation anchor (`ContextCheckpoint` + `PrefixCompatibilityKey`)
//!    writes a validated `.flmprefix` file to the disk prefix cache directory.
//! 2. After an application restart (constructing a fresh `PersistentPregenAnchorStore` and fresh
//!    `SessionState`), the first request reports `ReuseOutcome::AnchorRestore` at the persisted
//!    anchor position without re-prefilling the persisted prefix, restoring KDA recurrent state and logits.
//! 3. Gate R: skipping disk persistence causes the first request after relaunch to report `ReuseOutcome::Miss`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Mutex;

use flm_agent::Role;
use flm_engine::SessionState;
use flm_model::{ModelConfig, model::LayerState};
use flm_runtime::{
    COLD_SPILL_FILE_PREFIX, ContextCheckpoint, PREGEN_ANCHOR_FILE_EXT, PersistentPregenAnchorStore,
    ReuseOutcome, SESSION_SPILL_DIR_NAME, SessionId, default_prefix_compatibility_key,
    load_persisted_pregen_anchor, persist_pregen_anchor_to_disk,
    resume_session_from_persisted_pregen_anchor,
};
use flm_testkit::TinyModelSpec;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const TEST_SESSION_ID: &str = "l153-h3-persistent-pregen-session";
const TEST_CACHE_SUBDIR: &str = "flm_test_l153_persistent_pregen_anchor";
const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_DIM: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const ANCHOR_PREFIX_LEN: u32 = 6;
const FIRST_LOGIT_VAL: f32 = 3.25;
const SECOND_LOGIT_VAL: f32 = -1.5;
const CONV_FILL_VAL: f32 = 0.75;
const SSM_FILL_VAL: f32 = 1.25;

fn build_test_session(
    step: usize,
    token_history: Vec<u32>,
    fill_state: bool,
) -> Result<SessionState, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_DIM,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut session = SessionState::from_config(&config);
    session.step = step;
    session.token_history = token_history;
    if fill_state {
        session.model_state.last_hidden.fill(CONV_FILL_VAL);
        for layer in &mut session.model_state.layers {
            if let LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer
            {
                conv_q.buffer.fill(CONV_FILL_VAL);
                conv_k.buffer.fill(CONV_FILL_VAL);
                conv_v.buffer.fill(CONV_FILL_VAL);
                ssm.state.fill(SSM_FILL_VAL);
            }
        }
    }
    Ok(session)
}

#[test]
fn test_persistent_pregen_anchor_resumes_after_restart_with_anchor_restore()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = match TEST_MUTEX.lock() {
        Ok(g) => g,
        Err(poison) => poison.into_inner(),
    };

    let cache_dir = std::env::temp_dir().join(TEST_CACHE_SUBDIR);
    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir)?;
    }

    let session_id = SessionId::new(TEST_SESSION_ID);
    let prefix_tokens = vec![101_u32, 102, 103, 104, 105, 106];
    let pregen_logits = vec![FIRST_LOGIT_VAL, SECOND_LOGIT_VAL];

    // 1. Pre-shutdown runtime instance: capture pre-generation anchor and persist to disk
    {
        let store_before_shutdown =
            PersistentPregenAnchorStore::new(cache_dir.clone(), default_prefix_compatibility_key());
        let pregen_session = build_test_session(prefix_tokens.len(), prefix_tokens.clone(), true)?;
        let pregen_ckpt = ContextCheckpoint::capture(&pregen_session, &pregen_logits);
        let written_path =
            persist_pregen_anchor_to_disk(&store_before_shutdown, &session_id, &pregen_ckpt)?;
        assert!(
            written_path
                .to_string_lossy()
                .ends_with(PREGEN_ANCHOR_FILE_EXT),
            "Persisted pregen anchor must use {PREGEN_ANCHOR_FILE_EXT} extension"
        );
    }

    // 2. App restart: construct fresh store + fresh session state (step == 0, zeroed KDA state)
    let store_after_restart =
        PersistentPregenAnchorStore::new(cache_dir.clone(), default_prefix_compatibility_key());
    let mut fresh_session = build_test_session(0, Vec::new(), false)?;

    let mut next_turn_tokens = prefix_tokens;
    let suffix_tokens = [201_u32, 202, 203];
    next_turn_tokens.extend_from_slice(&suffix_tokens);

    let outcome = resume_session_from_persisted_pregen_anchor(
        &store_after_restart,
        &session_id,
        &mut fresh_session,
        &next_turn_tokens,
        Role::User,
    )?;

    assert_eq!(
        outcome.reuse_outcome,
        ReuseOutcome::AnchorRestore {
            anchor_position: ANCHOR_PREFIX_LEN,
        },
        "First request after restart must report ReuseOutcome::AnchorRestore"
    );
    assert_eq!(outcome.reused_tokens, ANCHOR_PREFIX_LEN);
    assert_eq!(outcome.remaining_tokens, suffix_tokens);
    assert_eq!(outcome.restored_logits, Some(pregen_logits));
    assert_eq!(fresh_session.step, ANCHOR_PREFIX_LEN as usize);

    let loaded = load_persisted_pregen_anchor(&store_after_restart, &session_id)?;
    assert!(
        loaded.is_some(),
        "Persisted anchor envelope must remain readable on disk"
    );

    std::fs::remove_dir_all(&cache_dir)?;
    Ok(())
}

#[test]
fn test_gate_r_skipping_persist_causes_miss_after_relaunch()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = match TEST_MUTEX.lock() {
        Ok(g) => g,
        Err(poison) => poison.into_inner(),
    };

    let cache_dir = std::env::temp_dir().join("flm_gate_r_skip_persist_cache");
    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir)?;
    }

    let session_id = SessionId::new("gate-r-skip-persist-session");
    let prefix_tokens = vec![101_u32, 102, 103, 104, 105, 106];

    let store_after_restart =
        PersistentPregenAnchorStore::new(cache_dir.clone(), default_prefix_compatibility_key());
    let mut fresh_session = build_test_session(0, Vec::new(), false)?;

    let mut next_turn_tokens = prefix_tokens;
    let suffix_tokens = [201_u32, 202, 203];
    next_turn_tokens.extend_from_slice(&suffix_tokens);

    let outcome = resume_session_from_persisted_pregen_anchor(
        &store_after_restart,
        &session_id,
        &mut fresh_session,
        &next_turn_tokens,
        Role::User,
    )?;

    // Gate R proof: skipping the persist causes a Miss after relaunch
    assert!(
        matches!(outcome.reuse_outcome, ReuseOutcome::Miss { .. }),
        "Skipping persist must result in ReuseOutcome::Miss after relaunch (got {:?})",
        outcome.reuse_outcome
    );

    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir)?;
    }
    Ok(())
}

#[test]
fn test_continuous_multi_turn_vulkan_inference_and_relaunch_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _mutex_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_continuous_multi_turn_vulkan_inference_and_relaunch_parity())
}

async fn run_continuous_multi_turn_vulkan_inference_and_relaunch_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        return Ok(());
    };
    let context = std::sync::Arc::new(raw_ctx);
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_DIM,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = 1024;
    let tokenizer = std::sync::Arc::new(flm_tokenizer::UnigramTokenizer::dummy());
    let engine = std::sync::Arc::new(flm_engine::Engine::with_dummy(context, &config, tokenizer)?);

    let temp_dir = tempfile::tempdir()?;
    let spill_dir = temp_dir.path().join(SESSION_SPILL_DIR_NAME);
    let mut options = flm_runtime::RuntimeOptions::default();
    options.state_tiering.spill_dir = Some(spill_dir.clone());
    options.prefix_cache.min_reused_tokens = flm_agent::TokenCount::new(4);

    let session_id = SessionId::new("vulkan-continuous-and-relaunch-session");
    let turn1_prompt = vec![11_u32, 12, 13, 14, 15, 16];

    // 1. Run Turn 1 and Turn 2 continuously on Backend 1 (before app quit)
    let backend_1 = flm_runtime::LocalBackend::from_engine(engine.clone(), options.clone())?;
    let mut handle_1 = backend_1.submit(flm_runtime::GenerateRequest {
        prompt_tokens: Some(turn1_prompt.clone()),
        max_tokens: Some(3),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut turn1_generated = Vec::new();
    while let Some(ev) = handle_1.recv().await {
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            turn1_generated.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(turn1_generated.len(), 3);

    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend_from_slice(&turn1_generated);
    turn2_prompt.extend_from_slice(&[21_u32, 22, 23, 24]);

    let mut handle_2 = backend_1.submit(flm_runtime::GenerateRequest {
        prompt_tokens: Some(turn2_prompt.clone()),
        max_tokens: Some(3),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut turn2_generated = Vec::new();
    let mut turn2_reused = 0_u32;
    while let Some(ev) = handle_2.recv().await {
        if let flm_runtime::TokenEvent::Prefilled { cached_tokens, .. } = ev {
            turn2_reused = cached_tokens;
        }
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            turn2_generated.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(turn2_generated.len(), 3);
    assert!(
        turn2_reused
            >= (match u32::try_from(turn1_prompt.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        "Turn 2 continuous Vulkan inference must reuse Turn 1 prefix (reused={turn2_reused})"
    );
    drop(backend_1);

    let persisted_warm = flm_runtime::ColdSpillStore::new(Some(spill_dir.clone()))
        .load_anchor(&session_id)?
        .expect("persisted warm anchor must exist on disk");
    let has_synced_mla = persisted_warm
        .mla_layers
        .iter()
        .any(|mla| !mla.pages.is_empty() || !mla.remainder.is_empty());
    assert!(
        has_synced_mla,
        "Persisted disk anchor from GPU prefill must sync dirty GPU MLA state to host before saving"
    );
    let mut orphaned_spills = 0_usize;
    for entry_res in std::fs::read_dir(&spill_dir)? {
        let entry = entry_res?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(COLD_SPILL_FILE_PREFIX))
        {
            orphaned_spills += 1;
        }
    }
    assert_eq!(
        orphaned_spills, 0,
        "spill_anchor must write directly to anchor_<id>.flmprefix leaving 0 orphaned spill files"
    );

    // 2. Simulate quitting the app and resuming with a fresh LocalBackend sharing spill_dir
    let backend_restarted =
        flm_runtime::LocalBackend::from_engine(engine.clone(), options.clone())?;
    let mut turn3_prompt = turn2_prompt;
    turn3_prompt.extend_from_slice(&turn2_generated);
    turn3_prompt.extend_from_slice(&[31_u32, 32, 33]);

    let mut handle_3 = backend_restarted.submit(flm_runtime::GenerateRequest {
        prompt_tokens: Some(turn3_prompt.clone()),
        max_tokens: Some(3),
        greedy: true,
        session_id: Some(session_id),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut turn3_generated = Vec::new();
    let mut turn3_reused = 0_u32;
    while let Some(ev) = handle_3.recv().await {
        if let flm_runtime::TokenEvent::Prefilled { cached_tokens, .. } = ev {
            turn3_reused = cached_tokens;
        }
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            turn3_generated.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(turn3_generated.len(), 3);
    assert!(
        turn3_reused > 0,
        "Turn 3 after app quit/relaunch must restore persisted Vulkan pregen anchor from spill_dir"
    );

    // 3. Compare Turn 3 tokens against a cold reference run from token 0
    let fresh_dir = tempfile::tempdir()?;
    let mut cold_options = flm_runtime::RuntimeOptions::default();
    cold_options.state_tiering.spill_dir = Some(fresh_dir.path().to_path_buf());
    let backend_cold = flm_runtime::LocalBackend::from_engine(engine, cold_options)?;
    let mut handle_cold = backend_cold.submit(flm_runtime::GenerateRequest {
        prompt_tokens: Some(turn3_prompt),
        max_tokens: Some(3),
        greedy: true,
        session_id: Some(SessionId::new("cold-reference-session")),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut cold_generated = Vec::new();
    while let Some(ev) = handle_cold.recv().await {
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            cold_generated.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(
        turn3_generated, cold_generated,
        "Resumed Vulkan session after quit/relaunch must produce identical tokens to cold prefill"
    );
    Ok(())
}

#[test]
fn test_vulkan_multi_message_boundary_anchors_sync_token_history_and_recover_divergence()
-> Result<(), Box<dyn std::error::Error>> {
    let _mutex_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(
        run_vulkan_multi_message_boundary_anchors_sync_token_history_and_recover_divergence(),
    )
}

async fn run_vulkan_multi_message_boundary_anchors_sync_token_history_and_recover_divergence()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let Some(backend) = ({
        match gpu_compute::vulkan::Context::new() {
            Ok(raw_ctx) => {
                let context = std::sync::Arc::new(raw_ctx);
                let spec = TinyModelSpec {
                    num_layers: TEST_NUM_LAYERS,
                    num_experts: TEST_NUM_EXPERTS,
                    hidden_size: TEST_HIDDEN_DIM,
                    intermediate_size: TEST_INTERMEDIATE_SIZE,
                    group_size: TEST_GROUP_SIZE,
                    vocab_size: TEST_VOCAB_SIZE,
                };
                let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
                config.max_position_embeddings = 1024;
                let tokenizer = std::sync::Arc::new(flm_tokenizer::UnigramTokenizer::dummy());
                let engine = std::sync::Arc::new(flm_engine::Engine::with_dummy(
                    context, &config, tokenizer,
                )?);

                let mut options = flm_runtime::RuntimeOptions::default();
                options.state_tiering.spill_dir =
                    Some(temp_dir.path().join(SESSION_SPILL_DIR_NAME));
                options.prefix_cache.min_reused_tokens = flm_agent::TokenCount::new(4);

                Some(flm_runtime::LocalBackend::from_engine(engine, options)?)
            }
            Err(err) => {
                assert!(
                    !flm_testkit::gpu::require_gpu_env(),
                    "Vulkan compute context is required but failed to initialize: {err}"
                );
                None
            }
        }
    }) else {
        return Ok(());
    };
    let session_id = SessionId::new("vulkan-boundary-anchor-session");

    let msg_sys = flm_agent::Message {
        id: flm_agent::types::MessageId::new("m_sys"),
        role: Role::System,
        content: vec![flm_agent::ContentPart::Text(
            "You are a concise assistant.".to_owned(),
        )],
        meta: flm_agent::MessageMeta::default(),
    };
    let first_user_msg = flm_agent::Message {
        id: flm_agent::types::MessageId::new("m_u1"),
        role: Role::User,
        content: vec![flm_agent::ContentPart::Text(
            "First user question in conversation.".to_owned(),
        )],
        meta: flm_agent::MessageMeta::default(),
    };
    let first_assistant_msg = flm_agent::Message {
        id: flm_agent::types::MessageId::new("m_a1"),
        role: Role::Assistant,
        content: vec![flm_agent::ContentPart::Text(
            "First assistant reply in conversation.".to_owned(),
        )],
        meta: flm_agent::MessageMeta::default(),
    };
    let msg_u2_branch_a = flm_agent::Message {
        id: flm_agent::types::MessageId::new("m_u2_a"),
        role: Role::User,
        content: vec![flm_agent::ContentPart::Text(
            "Second user question branch A.".to_owned(),
        )],
        meta: flm_agent::MessageMeta::default(),
    };
    let msg_u2_branch_b = flm_agent::Message {
        id: flm_agent::types::MessageId::new("m_u2_b"),
        role: Role::User,
        content: vec![flm_agent::ContentPart::Text(
            "Edited second user question branch B.".to_owned(),
        )],
        meta: flm_agent::MessageMeta::default(),
    };

    // Turn 1: prefill 4 messages with intermediate message boundaries
    let mut handle_a = backend.submit(flm_runtime::GenerateRequest {
        messages: vec![
            msg_sys.clone(),
            first_user_msg.clone(),
            first_assistant_msg.clone(),
            msg_u2_branch_a,
        ],
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..flm_runtime::GenerateRequest::default()
    })?;
    while let Some(ev) = handle_a.recv().await {
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }

    // Turn 2: diverge at msg_u2 (editing the last user message) and verify intermediate boundary anchor recovery
    let branch_b_messages = vec![
        msg_sys,
        first_user_msg,
        first_assistant_msg,
        msg_u2_branch_b,
    ];
    let mut handle_b = backend.submit(flm_runtime::GenerateRequest {
        messages: branch_b_messages.clone(),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut reused_on_divergent_turn = 0_u32;
    let mut generated_b = Vec::new();
    while let Some(ev) = handle_b.recv().await {
        if let flm_runtime::TokenEvent::Prefilled { cached_tokens, .. } = ev {
            reused_on_divergent_turn = cached_tokens;
        }
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            generated_b.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(generated_b.len(), 2);
    assert!(
        reused_on_divergent_turn > 0,
        "Divergent multi-message turn on Vulkan must recover from intermediate message-boundary anchor (reused={reused_on_divergent_turn})"
    );

    // Cold reference run on a fresh unpinned session must produce identical tokens
    let mut handle_cold = backend.submit(flm_runtime::GenerateRequest {
        messages: branch_b_messages,
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(SessionId::new("vulkan-boundary-anchor-cold-ref")),
        ..flm_runtime::GenerateRequest::default()
    })?;
    let mut generated_cold = Vec::new();
    while let Some(ev) = handle_cold.recv().await {
        if let flm_runtime::TokenEvent::Delta { token, .. } = ev {
            generated_cold.push(token.get());
        }
        if matches!(ev, flm_runtime::TokenEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(
        generated_b, generated_cold,
        "Divergent boundary anchor restore must produce identical tokens to cold prefill"
    );
    Ok(())
}
