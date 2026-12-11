// verification-level: V5
//! Integration tests verifying multi-chat prefill isolation, GPU/CPU state detachment,
//! unpinned/ephemeral session fork isolation, and multi-turn chat message ordering.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{ContentPart, Message, MessageMeta, Role, types::MessageId};
use flm_engine::{Engine, PrefillChunkSize};
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, PrefixLookup, RuntimeOptions, Scheduling, SessionExecutionMode,
    SessionId, TokenEvent, worker::prepare::format_messages_to_prompt_with_tools,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_GROUP_SIZE: usize = 64;
const TEST_DECODE_TOKENS_PER_TURN: usize = 3;
const TEST_SMALL_PREFILL_CHUNK: usize = 4;
const TEST_ROUND_ROBIN_QUANTUM: usize = 2;
const DEFAULT_TEST_MODEL_TYPE: &str = "bailing_moe";

const CHAT_A_SESSION_ID: &str = "chat-isolation-alpha";
const CHAT_B_SESSION_ID: &str = "chat-isolation-beta";
const RR_CHAT_A_SESSION_ID: &str = "rr-chat-isolation-alpha";
const RR_CHAT_B_SESSION_ID: &str = "rr-chat-isolation-beta";
const RR_CHAT_C_SESSION_ID: &str = "rr-chat-isolation-gamma";
const TITLE_GEN_CHAT_A_SESSION_ID: &str = "title_gen:chat-isolation-alpha";

const SHARED_SYS_PREFIX: &[u32] = &[10, 11, 12, 13, 14, 15, 16, 17];
const CHAT_A_TURN1_USER: &[u32] = &[30, 31, 32, 33, 34];
const CHAT_A_TURN2_USER: &[u32] = &[40, 41, 42, 43];
const CHAT_A_TURN3_USER: &[u32] = &[50, 51, 52, 53, 54];

const CHAT_B_TURN1_USER: &[u32] = &[130, 131, 132, 133];
const CHAT_B_TURN2_USER: &[u32] = &[140, 141, 142, 143, 144];
const CHAT_B_TURN3_USER: &[u32] = &[150, 151, 152, 153];

const CHAT_C_TURN1_USER: &[u32] = &[180, 181, 182, 183];
const CHAT_C_TURN2_USER: &[u32] = &[190, 191, 192, 193];

const EPHEMERAL_TITLE_SUFFIX: &[u32] = &[210, 211, 212];
const UNPINNED_SUFFIX: &[u32] = &[220, 221, 222, 223];

fn build_tiny_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    Ok(cfg)
}

fn create_engine(force_cpu: bool) -> Result<Option<Arc<Engine>>, Box<dyn std::error::Error>> {
    let ctx = match gpu_compute::vulkan::Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context required: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(None);
        }
    };
    let cfg = build_tiny_config()?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::with_dummy(ctx, &cfg, tokenizer)?;
    engine.force_cpu = force_cpu;
    engine.prefill_chunk_size =
        PrefillChunkSize::new(TEST_SMALL_PREFILL_CHUNK).unwrap_or(PrefillChunkSize::DEFAULT);
    Ok(Some(Arc::new(engine)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TurnTrace {
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    prefilled_total: u32,
    reused_tokens: u32,
    full_history_after_turn: Vec<u32>,
}

async fn run_single_turn(
    backend: &LocalBackend,
    session_id: Option<SessionId>,
    mode: SessionExecutionMode,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
) -> Result<TurnTrace, Box<dyn std::error::Error>> {
    let req = GenerateRequest {
        prompt_tokens: Some(prompt_tokens.clone()),
        max_tokens: Some(max_tokens),
        greedy: true,
        session_id,
        mode,
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut generated_tokens = Vec::with_capacity(max_tokens);
    let mut prefilled_total = 0u32;
    let mut reused_tokens = 0u32;

    while let Some(ev) = handle.recv().await {
        match ev {
            TokenEvent::Prefilled {
                prompt_tokens: total_tokens,
                cached_tokens,
                ..
            } => {
                prefilled_total = total_tokens.get();
                reused_tokens = cached_tokens;
            }
            TokenEvent::Delta { token, .. } => {
                generated_tokens.push(token.get());
            }
            TokenEvent::Done { usage, .. } => {
                prefilled_total = usage.prompt_tokens;
                if let Some(cached) = usage.cached_tokens {
                    reused_tokens = cached;
                }
                break;
            }
            TokenEvent::Failed(err) => {
                return Err(format!("Turn generation failed: {err}").into());
            }
            _ => {}
        }
    }

    assert_eq!(
        usize::try_from(prefilled_total)?,
        prompt_tokens.len(),
        "prefilled_total reported by runtime must equal prompt_tokens.len()"
    );

    let mut full_history_after_turn = prompt_tokens.clone();
    full_history_after_turn.extend_from_slice(&generated_tokens);

    Ok(TurnTrace {
        prompt_tokens,
        generated_tokens,
        prefilled_total,
        reused_tokens,
        full_history_after_turn,
    })
}

async fn run_isolated_three_turn_reference(
    force_cpu: bool,
    session_name: &str,
    u1: &[u32],
    u2: &[u32],
    u3: &[u32],
) -> Result<Option<[TurnTrace; 3]>, Box<dyn std::error::Error>> {
    let Some(engine) = create_engine(force_cpu)? else {
        return Ok(None);
    };
    let mut opts = RuntimeOptions::default();
    opts.prefix_cache.lookup = PrefixLookup::ExactAndInferred;
    let backend = LocalBackend::from_engine(engine, opts)?;
    let sid = SessionId::new(session_name);

    let mut p1 = SHARED_SYS_PREFIX.to_vec();
    p1.extend_from_slice(u1);
    let t1 = run_single_turn(
        &backend,
        Some(sid.clone()),
        SessionExecutionMode::Standard,
        p1,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;

    let mut p2 = t1.full_history_after_turn.clone();
    p2.extend_from_slice(u2);
    let t2 = run_single_turn(
        &backend,
        Some(sid.clone()),
        SessionExecutionMode::Standard,
        p2,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;

    let mut p3 = t2.full_history_after_turn.clone();
    p3.extend_from_slice(u3);
    let t3 = run_single_turn(
        &backend,
        Some(sid),
        SessionExecutionMode::Standard,
        p3,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;

    Ok(Some([t1, t2, t3]))
}

/// Proves that when multiple chats (`chat-a`, `chat-b`), ephemeral `title_gen:chat-a` requests,
/// and unpinned requests (`session_id: None`) run interleaved on the same engine/runtime (both CPU
/// and GPU), zero prefill tokens or KV/KDA states leak between chats, and every turn of every chat
/// produces the exact same token trajectory and prefix reuse as an isolated single-chat run.
#[tokio::test]
async fn test_multi_chat_interleaved_prefill_and_decode_zero_cross_contamination_cpu_and_gpu()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    for force_cpu in [true, false] {
        let Some(ref_a) = run_isolated_three_turn_reference(
            force_cpu,
            CHAT_A_SESSION_ID,
            CHAT_A_TURN1_USER,
            CHAT_A_TURN2_USER,
            CHAT_A_TURN3_USER,
        )
        .await?
        else {
            continue;
        };
        let Some(ref_b) = run_isolated_three_turn_reference(
            force_cpu,
            CHAT_B_SESSION_ID,
            CHAT_B_TURN1_USER,
            CHAT_B_TURN2_USER,
            CHAT_B_TURN3_USER,
        )
        .await?
        else {
            continue;
        };

        // Ensure Chat A and Chat B actually have distinct trajectories
        assert_ne!(
            ref_a[0].prompt_tokens, ref_b[0].prompt_tokens,
            "Chat A and Chat B Turn 1 prompts must be distinct"
        );

        let Some(shared_engine) = create_engine(force_cpu)? else {
            continue;
        };
        let mut opts = RuntimeOptions::default();
        opts.prefix_cache.lookup = PrefixLookup::ExactAndInferred;
        let backend = LocalBackend::from_engine(shared_engine, opts)?;

        let sid_a = SessionId::new(CHAT_A_SESSION_ID);
        let sid_b = SessionId::new(CHAT_B_SESSION_ID);
        let sid_title_a = SessionId::new(TITLE_GEN_CHAT_A_SESSION_ID);

        // 1. Chat A Turn 1
        let a_t1 = run_single_turn(
            &backend,
            Some(sid_a.clone()),
            SessionExecutionMode::Standard,
            ref_a[0].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            a_t1.generated_tokens, ref_a[0].generated_tokens,
            "force_cpu={force_cpu}: Chat A Turn 1 generated tokens must match isolated reference"
        );

        // 2. Chat B Turn 1 (shares SHARED_SYS_PREFIX with Chat A, diverges on user prompt)
        let b_t1 = run_single_turn(
            &backend,
            Some(sid_b.clone()),
            SessionExecutionMode::Standard,
            ref_b[0].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            b_t1.generated_tokens, ref_b[0].generated_tokens,
            "force_cpu={force_cpu}: Chat B Turn 1 generated tokens must match isolated reference without Chat A prefill leakage"
        );

        // 3. Ephemeral title_gen request extending Chat A's Turn 1 history
        // Must NOT overwrite Chat A's session in SessionRegistry!
        let mut title_prompt = a_t1.full_history_after_turn.clone();
        title_prompt.extend_from_slice(EPHEMERAL_TITLE_SUFFIX);
        let title_trace = run_single_turn(
            &backend,
            Some(sid_title_a),
            SessionExecutionMode::Standard,
            title_prompt,
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            title_trace.generated_tokens.len(),
            TEST_DECODE_TOKENS_PER_TURN
        );

        // 4. Unpinned request (`session_id = None`) extending Chat A's Turn 1 history
        // Must fork into its own turn-scoped SessionId and NEVER hijack/overwrite `chat-isolation-alpha`!
        let mut unpinned_prompt = a_t1.full_history_after_turn.clone();
        unpinned_prompt.extend_from_slice(UNPINNED_SUFFIX);
        let unpinned_trace = run_single_turn(
            &backend,
            None,
            SessionExecutionMode::Standard,
            unpinned_prompt,
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            unpinned_trace.reused_tokens, ref_a[1].reused_tokens,
            "force_cpu={force_cpu}: Unpinned request must reuse donor prefix via fork without hijacking donor session"
        );
        assert_eq!(
            usize::try_from(unpinned_trace.reused_tokens)?,
            a_t1.full_history_after_turn.len() - 1,
            "force_cpu={force_cpu}: Unpinned request reused_tokens must equal all KV-cached tokens from Turn 1"
        );

        // 5. Chat A Turn 2: must still reuse 100% of Chat A Turn 1's KV-cached history (`ref_a[1].reused_tokens`)
        // and produce bit-exact tokens matching isolated `ref_a[1]`!
        let a_t2 = run_single_turn(
            &backend,
            Some(sid_a.clone()),
            SessionExecutionMode::Standard,
            ref_a[1].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            a_t2.reused_tokens, ref_a[1].reused_tokens,
            "force_cpu={force_cpu}: Chat A Turn 2 must reuse 100% of Chat A Turn 1 KV history (not clobbered by Chat B, title_gen, or unpinned request)"
        );
        assert_eq!(
            usize::try_from(a_t2.reused_tokens)?,
            a_t1.full_history_after_turn.len() - 1,
            "force_cpu={force_cpu}: Chat A Turn 2 reused_tokens must equal all KV-cached tokens from Turn 1"
        );
        assert_eq!(
            a_t2.generated_tokens, ref_a[1].generated_tokens,
            "force_cpu={force_cpu}: Chat A Turn 2 generated tokens must match isolated reference bit-for-bit"
        );

        // 6. Chat B Turn 2: must reuse 100% of Chat B Turn 1's KV history and match isolated `ref_b[1]`!
        let b_t2 = run_single_turn(
            &backend,
            Some(sid_b.clone()),
            SessionExecutionMode::Standard,
            ref_b[1].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            b_t2.reused_tokens, ref_b[1].reused_tokens,
            "force_cpu={force_cpu}: Chat B Turn 2 must reuse 100% of Chat B Turn 1 KV history"
        );
        assert_eq!(
            usize::try_from(b_t2.reused_tokens)?,
            b_t1.full_history_after_turn.len() - 1,
            "force_cpu={force_cpu}: Chat B Turn 2 reused_tokens must equal all KV-cached tokens from Turn 1"
        );
        assert_eq!(
            b_t2.generated_tokens, ref_b[1].generated_tokens,
            "force_cpu={force_cpu}: Chat B Turn 2 generated tokens must match isolated reference bit-for-bit"
        );

        // 7. Chat A Turn 3 & Chat B Turn 3
        let a_t3 = run_single_turn(
            &backend,
            Some(sid_a),
            SessionExecutionMode::Standard,
            ref_a[2].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            a_t3.reused_tokens, ref_a[2].reused_tokens,
            "force_cpu={force_cpu}: Chat A Turn 3 must reuse 100% of Chat A Turn 2 KV history"
        );
        assert_eq!(
            usize::try_from(a_t3.reused_tokens)?,
            a_t2.full_history_after_turn.len() - 1,
            "force_cpu={force_cpu}: Chat A Turn 3 reused_tokens must equal all KV-cached tokens from Turn 2"
        );
        assert_eq!(
            a_t3.generated_tokens, ref_a[2].generated_tokens,
            "force_cpu={force_cpu}: Chat A Turn 3 generated tokens must match isolated reference bit-for-bit"
        );

        let b_t3 = run_single_turn(
            &backend,
            Some(sid_b),
            SessionExecutionMode::Standard,
            ref_b[2].prompt_tokens.clone(),
            TEST_DECODE_TOKENS_PER_TURN,
        )
        .await?;
        assert_eq!(
            b_t3.reused_tokens, ref_b[2].reused_tokens,
            "force_cpu={force_cpu}: Chat B Turn 3 must reuse 100% of Chat B Turn 2 KV history"
        );
        assert_eq!(
            usize::try_from(b_t3.reused_tokens)?,
            b_t2.full_history_after_turn.len() - 1,
            "force_cpu={force_cpu}: Chat B Turn 3 reused_tokens must equal all KV-cached tokens from Turn 2"
        );
        assert_eq!(
            b_t3.generated_tokens, ref_b[2].generated_tokens,
            "force_cpu={force_cpu}: Chat B Turn 3 generated tokens must match isolated reference bit-for-bit"
        );
    }
    drop(lock_guard);
    Ok(())
}

/// Verifies that 3 concurrent chats submitted simultaneously under `Scheduling::RoundRobin`
/// with chunked prefill (`chunk_size = 4`) maintain complete prefill and decode isolation
/// across multiple turns and match single-chat isolated reference trajectories.
#[tokio::test]
async fn test_concurrent_round_robin_multi_chat_chunked_prefill_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    let Some(ref_a) = run_isolated_three_turn_reference(
        true,
        RR_CHAT_A_SESSION_ID,
        CHAT_A_TURN1_USER,
        CHAT_A_TURN2_USER,
        CHAT_A_TURN3_USER,
    )
    .await?
    else {
        drop(lock_guard);
        return Ok(());
    };
    let Some(ref_b) = run_isolated_three_turn_reference(
        true,
        RR_CHAT_B_SESSION_ID,
        CHAT_B_TURN1_USER,
        CHAT_B_TURN2_USER,
        CHAT_B_TURN3_USER,
    )
    .await?
    else {
        drop(lock_guard);
        return Ok(());
    };
    let Some(ref_c) = run_isolated_three_turn_reference(
        true,
        RR_CHAT_C_SESSION_ID,
        CHAT_C_TURN1_USER,
        CHAT_C_TURN2_USER,
        CHAT_A_TURN3_USER,
    )
    .await?
    else {
        drop(lock_guard);
        return Ok(());
    };

    let Some(engine) = create_engine(true)? else {
        drop(lock_guard);
        return Ok(());
    };
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: TEST_ROUND_ROBIN_QUANTUM,
        },
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, opts)?);

    // Submit Turn 1 and Turn 2 for all 3 chats concurrently
    for turn_idx in 0..2usize {
        let b_a = Arc::clone(&backend);
        let b_b = Arc::clone(&backend);
        let b_c = Arc::clone(&backend);

        let p_a = ref_a[turn_idx].prompt_tokens.clone();
        let p_b = ref_b[turn_idx].prompt_tokens.clone();
        let p_c = ref_c[turn_idx].prompt_tokens.clone();

        let (outcome_chat_a, outcome_chat_b, outcome_chat_c) = tokio::join!(
            async move {
                run_single_turn(
                    &b_a,
                    Some(SessionId::new(RR_CHAT_A_SESSION_ID)),
                    SessionExecutionMode::Standard,
                    p_a,
                    TEST_DECODE_TOKENS_PER_TURN,
                )
                .await
            },
            async move {
                run_single_turn(
                    &b_b,
                    Some(SessionId::new(RR_CHAT_B_SESSION_ID)),
                    SessionExecutionMode::Standard,
                    p_b,
                    TEST_DECODE_TOKENS_PER_TURN,
                )
                .await
            },
            async move {
                run_single_turn(
                    &b_c,
                    Some(SessionId::new(RR_CHAT_C_SESSION_ID)),
                    SessionExecutionMode::Standard,
                    p_c,
                    TEST_DECODE_TOKENS_PER_TURN,
                )
                .await
            }
        );

        let trace_a = outcome_chat_a?;
        let trace_b = outcome_chat_b?;
        let trace_c = outcome_chat_c?;

        assert_eq!(
            trace_a.generated_tokens, ref_a[turn_idx].generated_tokens,
            "Concurrent RoundRobin turn {turn_idx}: Chat A tokens must match isolated reference"
        );
        assert_eq!(
            trace_b.generated_tokens, ref_b[turn_idx].generated_tokens,
            "Concurrent RoundRobin turn {turn_idx}: Chat B tokens must match isolated reference"
        );
        assert_eq!(
            trace_c.generated_tokens, ref_c[turn_idx].generated_tokens,
            "Concurrent RoundRobin turn {turn_idx}: Chat C tokens must match isolated reference"
        );
        if turn_idx > 0 {
            assert_eq!(
                trace_a.reused_tokens, ref_a[turn_idx].reused_tokens,
                "Concurrent RoundRobin turn {turn_idx}: Chat A must reuse 100% of prior turn KV history"
            );
            assert_eq!(
                trace_b.reused_tokens, ref_b[turn_idx].reused_tokens,
                "Concurrent RoundRobin turn {turn_idx}: Chat B must reuse 100% of prior turn KV history"
            );
            assert_eq!(
                trace_c.reused_tokens, ref_c[turn_idx].reused_tokens,
                "Concurrent RoundRobin turn {turn_idx}: Chat C must reuse 100% of prior turn KV history"
            );
        }
    }

    drop(lock_guard);
    Ok(())
}

/// Regression test for Bug 1 & Bug 2:
/// Verifies that calling `SessionState::detach_device_state()` or `SessionState::fork_cow()`
/// while GPU KV/KDA state is dirty (`is_device_state_dirty() == true`) synchronizes the dirty
/// GPU state to host and clears `device_state_dirty` on the detached/forked session, so
/// re-attaching GPU resources (`ensure_gpu_state`) and decoding produces identical logits.
#[test]
fn test_session_detach_device_state_and_cow_fork_sync_dirty_gpu_state()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = create_engine(false)? else {
        return Ok(());
    };

    let prompt = SHARED_SYS_PREFIX;
    let mut uninterrupted_state = engine.create_session()?;
    uninterrupted_state.set_kv_precision(flm_common::KvPrecision::F32);
    let mut uninterrupted_logits = vec![0.0f32; engine.model.config.vocab_size];
    engine.prefill(
        prompt,
        &mut uninterrupted_state,
        None,
        &mut uninterrupted_logits,
    )?;
    assert!(
        uninterrupted_state.is_device_state_dirty(),
        "GPU prefill must mark session device_state_dirty = Dirty"
    );

    // 1. Fork via fork_cow while device_state_dirty is Dirty
    let mut forked_state = uninterrupted_state.fork_cow();
    assert!(
        !forked_state.is_device_state_dirty(),
        "Device-free CoW fork must have device_state_dirty == Clean"
    );
    assert!(
        forked_state.gpu_state.is_none(),
        "Device-free CoW fork must have gpu_state == None"
    );

    // 2. Detach device state directly on a second GPU session while Dirty
    let mut detached_state = engine.create_session()?;
    detached_state.set_kv_precision(flm_common::KvPrecision::F32);
    let mut detached_logits = vec![0.0f32; engine.model.config.vocab_size];
    engine.prefill(prompt, &mut detached_state, None, &mut detached_logits)?;
    assert!(detached_state.is_device_state_dirty());
    detached_state.detach_device_state();
    assert!(
        !detached_state.is_device_state_dirty(),
        "detach_device_state must sync dirty GPU buffers to host and mark session Clean"
    );

    // Re-attach GPU state on both `forked_state` and `detached_state` and decode one token
    let next_tok = CHAT_A_TURN1_USER[0];
    let _gpu_fork = forked_state.ensure_gpu_state(&engine.model)?;
    let _gpu_detached = detached_state.ensure_gpu_state(&engine.model)?;

    let mut logits_uninterrupted_next = vec![0.0f32; engine.model.config.vocab_size];
    let mut logits_forked_next = vec![0.0f32; engine.model.config.vocab_size];
    let mut logits_detached_next = vec![0.0f32; engine.model.config.vocab_size];

    flm_engine::decode::decode_step(
        &engine.model,
        next_tok,
        &mut uninterrupted_state,
        &mut logits_uninterrupted_next,
    )?;
    flm_engine::decode::decode_step(
        &engine.model,
        next_tok,
        &mut forked_state,
        &mut logits_forked_next,
    )?;
    flm_engine::decode::decode_step(
        &engine.model,
        next_tok,
        &mut detached_state,
        &mut logits_detached_next,
    )?;

    assert_eq!(
        logits_forked_next, logits_uninterrupted_next,
        "Forked session re-attached to GPU must produce bit-identical decode logits to uninterrupted GPU session"
    );
    assert_eq!(
        logits_detached_next, logits_uninterrupted_next,
        "Detached+re-attached GPU session must produce bit-identical decode logits to uninterrupted GPU session"
    );

    Ok(())
}

/// Verifies multi-turn chat message ordering, compound Assistant `ToolCall` + `ToolResult` + `Text`
/// splitting, and prefix stability across `format_messages_to_prompt_with_tools`.
#[test]
fn test_multi_turn_chat_message_ordering_and_compound_tool_splitting_in_prompt_rendering()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = create_engine(true)? else {
        return Ok(());
    };

    let sys_msg = Message {
        id: MessageId::new("sys"),
        role: Role::System,
        content: vec![ContentPart::Text("SYSTEM_ANCHOR_0".to_owned())],
        meta: MessageMeta::default(),
    };
    let u1_msg = Message::user("USER_TURN_1_MARKER");
    // Compound Assistant message containing [Reasoning, ToolCall, ToolResult, Reasoning, Text]
    // as produced by a multi-step ReAct turn in ConversationTree:
    let a1_compound_msg = Message {
        id: MessageId::new("a1_compound"),
        role: Role::Assistant,
        content: vec![
            ContentPart::Reasoning("THINK_TURN_1_STEP_0".to_owned()),
            ContentPart::ToolCall {
                id: flm_agent::types::ToolCallId::new("call_1"),
                name: "file_read".to_owned(),
                arguments: r#"{"path":"ALPHA_TOOL_ARG_1"}"#.to_owned(),
            },
            ContentPart::ToolResult {
                id: flm_agent::types::ToolCallId::new("call_1"),
                output: "TOOL_OUTPUT_1_MARKER".to_owned(),
                is_error: false,
            },
            ContentPart::Reasoning("THINK_TURN_1_FINAL".to_owned()),
            ContentPart::Text("ASSISTANT_TURN_1_FINAL_MARKER".to_owned()),
        ],
        meta: MessageMeta::default(),
    };
    let u2_msg = Message::user("USER_TURN_2_MARKER");
    let a2_ans_msg = Message {
        id: MessageId::new("a2_ans"),
        role: Role::Assistant,
        content: vec![ContentPart::Text(
            "ASSISTANT_TURN_2_FINAL_MARKER".to_owned(),
        )],
        meta: MessageMeta::default(),
    };
    let u3_msg = Message::user("USER_TURN_3_MARKER");

    let turn2_messages = vec![
        sys_msg.clone(),
        u1_msg.clone(),
        a1_compound_msg.clone(),
        u2_msg.clone(),
    ];
    let turn3_messages = vec![sys_msg, u1_msg, a1_compound_msg, u2_msg, a2_ans_msg, u3_msg];

    let model_type = engine
        .model
        .config
        .model_type
        .as_deref()
        .unwrap_or(DEFAULT_TEST_MODEL_TYPE);

    let rendered_t2 =
        format_messages_to_prompt_with_tools(model_type, &turn2_messages, &[], None, false)?;
    let rendered_t3 =
        format_messages_to_prompt_with_tools(model_type, &turn3_messages, &[], None, false)?;

    // 1. Every turn marker and split tool-call/tool-result step must appear in strict chronological order in rendered_t3
    let ordered_markers = [
        "SYSTEM_ANCHOR_0",
        "USER_TURN_1_MARKER",
        "THINK_TURN_1_STEP_0",
        "ALPHA_TOOL_ARG_1",
        "TOOL_OUTPUT_1_MARKER",
        "THINK_TURN_1_FINAL",
        "ASSISTANT_TURN_1_FINAL_MARKER",
        "USER_TURN_2_MARKER",
        "ASSISTANT_TURN_2_FINAL_MARKER",
        "USER_TURN_3_MARKER",
    ];
    let mut prev_offset = 0usize;
    for marker in ordered_markers {
        let pos = rendered_t3
            .find(marker)
            .ok_or_else(|| format!("Missing marker '{marker}' in rendered multi-turn prompt"))?;
        assert!(
            pos >= prev_offset,
            "Marker '{marker}' at byte {pos} appeared out of order (expected >= {prev_offset})"
        );
        prev_offset = pos + marker.len();
    }

    // 2. Turn 2's rendered prompt (up to USER_TURN_2_MARKER) must be an exact byte prefix of Turn 3's rendered prompt
    let u2_end_in_t2 = rendered_t2
        .find("USER_TURN_2_MARKER")
        .ok_or("USER_TURN_2_MARKER must exist in Turn 2")?
        + "USER_TURN_2_MARKER".len();
    assert_eq!(
        &rendered_t2[..u2_end_in_t2],
        &rendered_t3[..u2_end_in_t2],
        "Turn 2 rendered prefix up to USER_TURN_2_MARKER must be byte-identical in Turn 3 for KV prefix cache reuse"
    );

    // 3. Tokenized Turn 2 prefix must be strictly shorter than Turn 3 token sequence
    let tokens_t2 = engine.tokenizer.encode(&rendered_t2, false)?;
    let tokens_t3 = engine.tokenizer.encode(&rendered_t3, false)?;
    assert!(
        tokens_t3.len() > tokens_t2.len(),
        "Turn 3 token sequence ({}) must be strictly longer than Turn 2 ({})",
        tokens_t3.len(),
        tokens_t2.len()
    );

    Ok(())
}

/// Verifies that cancelling a GPU prefill (such as speculative prefill while typing) on an active
/// hybrid KDA+MLA session rolls back the irreversible KDA recurrent state and logits to the exact
/// `reused_len` snapshot so the subsequent real Turn 2 produces bit-identical tokens to an
/// uncancelled reference session.
#[tokio::test]
async fn test_gpu_cancelled_prefill_rollback_preserves_kda_recurrent_state()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_MUTEX.lock().await;

    let Some(ref_traces) = run_isolated_three_turn_reference(
        false,
        "gpu-cancel-rollback-ref",
        CHAT_A_TURN1_USER,
        CHAT_A_TURN2_USER,
        CHAT_A_TURN3_USER,
    )
    .await?
    else {
        return Ok(());
    };

    let Some(engine) = create_engine(false)? else {
        return Ok(());
    };
    let mut opts = RuntimeOptions::default();
    opts.prefix_cache.lookup = PrefixLookup::ExactAndInferred;
    let backend = LocalBackend::from_engine(engine, opts)?;
    let sid = SessionId::new("gpu-cancel-rollback-live");

    // 1. Complete Turn 1 normally on GPU
    let mut p1 = SHARED_SYS_PREFIX.to_vec();
    p1.extend_from_slice(CHAT_A_TURN1_USER);
    let t1 = run_single_turn(
        &backend,
        Some(sid.clone()),
        SessionExecutionMode::Standard,
        p1,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;
    assert_eq!(t1.generated_tokens, ref_traces[0].generated_tokens);

    // 2a. Submit a speculative/divergent prefill extension on the same GPU session and cancel it
    //     immediately after submission so `abort_prefill_on_error` / `restore_cancelled_gpu_or_cpu_session`
    //     restores the pre-turn GPU state at `reused_len`.
    let mut cancelled_prompt = t1.full_history_after_turn.clone();
    cancelled_prompt.extend_from_slice(&[91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102]);
    let cancel_req = GenerateRequest {
        prompt_tokens: Some(cancelled_prompt.clone()),
        max_tokens: Some(TEST_DECODE_TOKENS_PER_TURN),
        greedy: true,
        session_id: Some(sid.clone()),
        mode: SessionExecutionMode::Standard,
        ..GenerateRequest::default()
    };
    let mut cancel_handle = backend.submit(cancel_req)?;
    cancel_handle.cancel();
    while let Some(ev) = cancel_handle.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }

    // 2b. Submit a divergent turn on the same GPU session, wait until `TokenEvent::Prefilled`
    //     is emitted (so prefill has completed and mutated GPU KDA state), and cancel mid-decode.
    //     `dispatch_sliced_turn` / `execute_generation_with_queue` must roll back using the
    //     pre-prefill `prior_gpu_meta` captured before `prepare_turn_cancellable` prefilled.
    let cancel_decode_req = GenerateRequest {
        prompt_tokens: Some(cancelled_prompt),
        max_tokens: Some(32),
        greedy: true,
        session_id: Some(sid.clone()),
        mode: SessionExecutionMode::Standard,
        ..GenerateRequest::default()
    };
    let mut cancel_decode_handle = backend.submit(cancel_decode_req)?;
    let mut saw_prefilled = false;
    while let Some(ev) = cancel_decode_handle.recv().await {
        if matches!(ev, TokenEvent::Prefilled { .. }) {
            saw_prefilled = true;
            cancel_decode_handle.cancel();
        }
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }
    assert!(
        saw_prefilled,
        "Mid-decode cancellation test must observe TokenEvent::Prefilled before cancelling"
    );

    // 3. Now execute the real Turn 2 and Turn 3 on the same GPU session and verify bit-identical
    //    token generation and prefix cache reuse compared to the uncancelled reference session.
    let mut p2 = t1.full_history_after_turn.clone();
    p2.extend_from_slice(CHAT_A_TURN2_USER);
    let t2 = run_single_turn(
        &backend,
        Some(sid.clone()),
        SessionExecutionMode::Standard,
        p2,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;
    assert!(
        t2.reused_tokens > 0,
        "Turn 2 after cancelled prefill must still reuse Turn 1 prefix tokens (got reused_tokens = {})",
        t2.reused_tokens
    );
    assert_eq!(
        t2.generated_tokens, ref_traces[1].generated_tokens,
        "Turn 2 generated tokens after cancelled GPU prefill must match uncancelled reference"
    );

    let mut p3 = t2.full_history_after_turn.clone();
    p3.extend_from_slice(CHAT_A_TURN3_USER);
    let t3 = run_single_turn(
        &backend,
        Some(sid),
        SessionExecutionMode::Standard,
        p3,
        TEST_DECODE_TOKENS_PER_TURN,
    )
    .await?;
    assert!(
        t3.reused_tokens > 0,
        "Turn 3 must reuse Turn 2 prefix tokens"
    );
    assert_eq!(
        t3.generated_tokens, ref_traces[2].generated_tokens,
        "Turn 3 generated tokens must match uncancelled reference"
    );

    Ok(())
}
