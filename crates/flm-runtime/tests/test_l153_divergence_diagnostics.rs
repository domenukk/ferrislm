// verification-level: V5
//! Acceptance tests for prefix cache divergence diagnostics (`L153.F.2`).
//!
//! Validates that when a request diverges from a cached session:
//! 1. The first differing token index is computed.
//! 2. The enclosing message role is resolved from boundary indices (`flm_agent::Role`).
//! 3. The outcome reports `ReuseOutcome::Miss { divergence_index, divergence_role }`.
//! 4. Atomic counters for divergence per role are incremented in `StatsCollector`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown, compute_message_boundary_indices_single_pass, first_divergence_index,
    resolve_divergence_role,
};
use flm_tokenizer::BpeTokenizer;

const TEST_VOCAB_SIZE: usize = 2048;
const MAX_GENERATED_TOKENS: usize = 2;
const TEST_SYS_SESSION_ID: &str = "test-l153-divergence-sys-session";
const TEST_AST_SESSION_ID: &str = "test-l153-divergence-ast-session";

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = match Engine::with_dummy(context, &config, tokenizer) {
        Ok(e) => e,
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            return None;
        }
    };
    engine.force_cpu = true;
    Some(Arc::new(engine))
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

fn extract_breakdown(events: &[TokenEvent]) -> TtftBreakdown {
    let mut breakdown_opt = None;
    for ev in events {
        if let TokenEvent::TtftBreakdown { breakdown } = ev {
            breakdown_opt = Some(breakdown.clone());
        }
    }
    breakdown_opt.unwrap_or_else(|| {
        panic!("Expected TokenEvent::TtftBreakdown in event stream; received events: {events:?}")
    })
}

#[test]
fn test_divergence_index_and_role_helpers() {
    let cached = [10_u32, 20, 30, 40, 50];
    let prompt_exact = [10_u32, 20, 30, 40, 50, 60];
    assert_eq!(first_divergence_index(&cached, &prompt_exact), 5);

    let prompt_diff = [10_u32, 20, 99, 40, 50];
    assert_eq!(first_divergence_index(&cached, &prompt_diff), 2);

    let prompt_short = [10_u32, 20];
    assert_eq!(first_divergence_index(&cached, &prompt_short), 2);

    let prompt_first = [99_u32, 20, 30];
    assert_eq!(first_divergence_index(&cached, &prompt_first), 0);

    let messages = vec![
        Message {
            id: MessageId::new("m0"),
            role: Role::System,
            content: vec![ContentPart::Text("sys".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("m1"),
            role: Role::User,
            content: vec![ContentPart::Text("user".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("m2"),
            role: Role::Assistant,
            content: vec![ContentPart::Text("assistant".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("m3"),
            role: Role::User,
            content: vec![ContentPart::Text("user2".to_owned())],
            meta: MessageMeta::default(),
        },
    ];

    let boundaries = [20usize, 45, 80];
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 0),
        Role::System
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 10),
        Role::System
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 19),
        Role::System
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 20),
        Role::User
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 44),
        Role::User
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 45),
        Role::Assistant
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 79),
        Role::Assistant
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 80),
        Role::User
    );
    assert_eq!(
        resolve_divergence_role(&messages, &boundaries, 100),
        Role::User
    );
}

#[tokio::test]
async fn test_divergence_diagnostics_system_prompt_modification()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new(TEST_SYS_SESSION_ID);

    let sys1 = Message {
        id: MessageId::new("sys-1"),
        role: Role::System,
        content: vec![ContentPart::Text(
            "System prompt common prefix knowledge base: version alpha guidelines.".to_owned(),
        )],
        meta: MessageMeta::default(),
    };
    let user1 = Message {
        id: MessageId::new("usr-1"),
        role: Role::User,
        content: vec![ContentPart::Text("What is the status report?".to_owned())],
        meta: MessageMeta::default(),
    };

    // Turn 1: Initial conversation turn, establishes pinned session state
    let req1 = GenerateRequest {
        messages: vec![sys1, user1.clone()],
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    let mut events_turn1 = Vec::new();
    while let Some(event) = h1.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events_turn1.push(event);
        if is_done {
            break;
        }
    }
    let breakdown1 = extract_breakdown(&events_turn1);
    assert_eq!(breakdown1.reuse_outcome, ReuseOutcome::Cold);

    // Turn 2: Modifying the system prompt while sharing a non-empty common prefix
    let sys2 = Message {
        id: MessageId::new("sys-2"),
        role: Role::System,
        content: vec![ContentPart::Text(
            "System prompt common prefix knowledge base: version beta guidelines.".to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let req2 = GenerateRequest {
        messages: vec![sys2, user1],
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let (boundaries, _passes) = compute_message_boundary_indices_single_pass(
        &*backend.engine().tokenizer,
        backend.engine().model.spec().arch.as_str(),
        &req2.messages,
        &[],
        4096,
        false,
    );
    let system_boundary = match boundaries.first().copied() {
        Some(b) => match u32::try_from(b).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        None => 4096,
    };

    let mut h2 = backend.submit(req2)?;
    let mut events_turn2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events_turn2.push(event);
        if is_done {
            break;
        }
    }
    let breakdown2 = extract_breakdown(&events_turn2);

    match breakdown2.reuse_outcome {
        ReuseOutcome::Miss {
            divergence_index,
            divergence_role,
        } => {
            assert_eq!(
                divergence_role,
                Role::System,
                "Modifying system prompt must report divergence_role: Role::System (divergence_index={divergence_index}, system_boundary={system_boundary}, boundaries={boundaries:?})"
            );
            assert!(
                divergence_index > 0,
                "divergence_index ({divergence_index}) must be > 0 because prefix is shared"
            );
            assert!(
                divergence_index < system_boundary,
                "divergence_index ({divergence_index}) must be inside the system block (< {system_boundary})"
            );
        }
        other => panic!("Expected ReuseOutcome::Miss, got {other:?}"),
    }

    assert!(
        backend
            .stats_collector()
            .prefix_divergence_total(Role::System)
            >= 1,
        "prefix_divergence_total(System) must be incremented"
    );
    let stats_frame = backend.stats();
    assert!(
        stats_frame.prefix_divergence_system.unwrap_or(0) >= 1,
        "backend.stats().prefix_divergence_system must be >= 1"
    );
    let summary = backend.format_stats_summary();
    assert!(
        summary.contains("div[sys="),
        "backend.format_stats_summary() must format divergence counters"
    );

    Ok(())
}

#[tokio::test]
async fn test_divergence_diagnostics_last_assistant_modification()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let mut options = RuntimeOptions::default();
    options.prefix_cache.max_anchors_per_session = 0;
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new(TEST_AST_SESSION_ID);

    let sys = Message {
        id: MessageId::new("sys"),
        role: Role::System,
        content: vec![ContentPart::Text("You are an assistant.".to_owned())],
        meta: MessageMeta::default(),
    };
    let user1 = Message {
        id: MessageId::new("usr-1"),
        role: Role::User,
        content: vec![ContentPart::Text("Hello turn 1.".to_owned())],
        meta: MessageMeta::default(),
    };

    let original_assistant = Message {
        id: MessageId::new("ast-1"),
        role: Role::Assistant,
        content: vec![ContentPart::Text(
            "Original assistant response that was in history.".to_owned(),
        )],
        meta: MessageMeta::default(),
    };
    let user2 = Message {
        id: MessageId::new("usr-2"),
        role: Role::User,
        content: vec![ContentPart::Text("Turn 2 follow up.".to_owned())],
        meta: MessageMeta::default(),
    };

    // Turn 1: 2-turn history with original assistant response
    let req1 = GenerateRequest {
        messages: vec![
            sys.clone(),
            user1.clone(),
            original_assistant,
            user2.clone(),
        ],
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    // Turn 2: Modifying the last assistant message in history
    let modified_assistant = Message {
        id: MessageId::new("ast-1-mod"),
        role: Role::Assistant,
        content: vec![ContentPart::Text(
            "Rewritten assistant response that diverges from cache.".to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let (boundaries_turn2, _passes) = compute_message_boundary_indices_single_pass(
        &*backend.engine().tokenizer,
        backend.engine().model.spec().arch.as_str(),
        &[
            sys.clone(),
            user1.clone(),
            modified_assistant.clone(),
            user2.clone(),
        ],
        &[],
        4096,
        false,
    );
    let user1_end_boundary = match boundaries_turn2.get(1).copied() {
        Some(b) => match u32::try_from(b).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        None => 0,
    };

    let req2 = GenerateRequest {
        messages: vec![sys, user1, modified_assistant, user2],
        max_tokens: Some(MAX_GENERATED_TOKENS),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut h2 = backend.submit(req2)?;
    let mut events_turn2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events_turn2.push(event);
        if is_done {
            break;
        }
    }
    let breakdown2 = extract_breakdown(&events_turn2);

    match breakdown2.reuse_outcome {
        ReuseOutcome::Miss {
            divergence_index,
            divergence_role,
        } => {
            assert_eq!(
                divergence_role,
                Role::Assistant,
                "Modifying last assistant message must report divergence_role: Role::Assistant"
            );
            assert!(
                divergence_index >= user1_end_boundary,
                "divergence_index ({divergence_index}) must be >= user1_end_boundary ({user1_end_boundary})"
            );
        }
        other => panic!("Expected ReuseOutcome::Miss, got {other:?}"),
    }

    assert!(
        backend
            .stats_collector()
            .prefix_divergence_total(Role::Assistant)
            >= 1,
        "prefix_divergence_total(Assistant) must be incremented"
    );
    let stats_frame = backend.stats();
    assert!(
        stats_frame.prefix_divergence_assistant.unwrap_or(0) >= 1,
        "backend.stats().prefix_divergence_assistant must be >= 1"
    );
    let summary = backend.format_stats_summary();
    assert!(
        summary.contains("ast="),
        "backend.format_stats_summary() must format assistant divergence counter"
    );

    Ok(())
}
