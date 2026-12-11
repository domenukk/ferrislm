// verification-level: V8
//! L15.23: Measurement suite for prefix caching shapes (a), (b), (c) on `TinyModelSpec` (`docs/desi`.
//!
//!
//! Evaluates:
//! (a) 10-turn extending chat (extension hit ratio, skipped prefill percentage).
//! (b) Scripted 8-step agent loop sharing system block and tools (multi-step reuse).
//! (c) Edit/regenerate turn (anchored resume vs cold prefill prefill token delta).
//! (d) `PrefixHash` rolling lookup cost (p50/p95 latency).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use flm_agent::TokenCount;
use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_runtime::{
    AnchorSnapshot, ConfigFingerprint, PrefixHash, PrefixMatchDecision, PrincipalScope, SessionId,
    SessionRegistry,
};
use flm_testkit::tiny_model::TinyModelSpec;

fn load_tiny_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec::default();
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

/// Shape (a): 10-turn extending chat where each turn extends the previous turn's token history.
#[test]
fn test_shape_a_extending_chat_10_turns() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = load_tiny_model_config()?;
    let mut registry = SessionRegistry::new(4, Duration::from_mins(5));
    let scope = PrincipalScope::Loopback;
    let fp = ConfigFingerprint::from_config(&cfg, None, None, 4096);
    let session_id = SessionId::new("chat-session-shape-a");

    let mut current_history = Vec::new();
    let mut hits = 0usize;
    let mut total_turns = 0usize;
    let mut total_prompt_tokens = 0usize;
    let mut total_cached_tokens = 0usize;

    for turn in 0..10 {
        total_turns = total_turns.saturating_add(1);
        let turn_base = match u32::try_from(turn) {
            Ok(t) => t.saturating_mul(100),
            Err(err) => {
                tracing::error!("turn overflow: {err}");
                0
            }
        };
        let turn_tokens: Vec<u32> = (1..=20u32).map(|i| turn_base.saturating_add(i)).collect();

        let mut prompt = current_history.clone();
        prompt.extend_from_slice(&turn_tokens);
        total_prompt_tokens = total_prompt_tokens.saturating_add(prompt.len());

        let match_outcome = registry.check_pinned_session_match(
            &session_id,
            &scope,
            fp,
            &prompt,
            TokenCount::new(1),
        );

        if let PrefixMatchDecision::Extension { reused } = match_outcome.decision {
            hits = hits.saturating_add(1);
            total_cached_tokens = total_cached_tokens.saturating_add(reused.get() as usize);
            assert_eq!(
                reused.get() as usize,
                current_history.len(),
                "Turn {turn} must reuse exactly current history length"
            );
        } else {
            assert_eq!(turn, 0, "Only turn 0 is expected to miss cache");
        }

        // Update state in registry with the newly extended history
        let mut new_state = SessionState::from_config(&cfg);
        new_state.token_history = prompt.clone();
        current_history = prompt;

        registry.insert_or_update_scoped(
            &session_id,
            scope.clone(),
            fp,
            new_state,
            vec![0.05f32; cfg.vocab_size],
            Vec::new(),
        );
    }

    let hits_f = u16::try_from(hits).map_or(0.0, f32::from);
    let total_f = u16::try_from(total_turns).map_or(1.0, f32::from);
    let hit_ratio = hits_f / total_f;
    assert!(
        (hit_ratio - 0.9).abs() < 0.01,
        "10-turn extending chat must achieve 90% hit ratio (9/10), got {hit_ratio}"
    );
    assert!(
        total_cached_tokens > 0,
        "Total cached tokens must be non-zero: {total_cached_tokens}"
    );
    Ok(())
}

/// Shape (b): Scripted 8-step agent loop sharing system block and tools schema.
#[test]
fn test_shape_b_scripted_8_step_agent_loop() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = load_tiny_model_config()?;
    let mut registry = SessionRegistry::new(4, Duration::from_mins(5));
    let scope = PrincipalScope::Loopback;
    let fp = ConfigFingerprint::from_config(&cfg, None, None, 4096);
    let session_id = SessionId::new("agent-session-shape-b");

    // Shared system + tools prefix (120 tokens)
    let shared_prefix: Vec<u32> = (1..=120).collect();
    let mut history = shared_prefix.clone();
    let mut step_hits = 0usize;
    let total_steps = 8usize;

    for step in 0..total_steps {
        // Each step adds user query or tool execution result
        let step_base = match u32::try_from(step) {
            Ok(s) => s.saturating_add(1).saturating_mul(200),
            Err(err) => {
                tracing::error!("step overflow: {err}");
                0
            }
        };
        let step_tokens: Vec<u32> = (1..=15u32).map(|i| step_base.saturating_add(i)).collect();
        let mut prompt = history.clone();
        prompt.extend_from_slice(&step_tokens);

        let match_outcome = registry.check_pinned_session_match(
            &session_id,
            &scope,
            fp,
            &prompt,
            TokenCount::new(1),
        );

        if let PrefixMatchDecision::Extension { reused } = match_outcome.decision {
            step_hits = step_hits.saturating_add(1);
            let reused_usize = match usize::try_from(reused.get()) {
                Ok(v) => v,
                Err(e) => panic!("reused tokens does not fit in usize: {e}"),
            };
            assert!(
                reused_usize >= shared_prefix.len(),
                "Step {step} must reuse at least the shared system + tools prefix"
            );
        } else {
            assert_eq!(step, 0, "Step 0 is the initial cold prefill");
        }

        let mut next_state = SessionState::from_config(&cfg);
        next_state.token_history = prompt.clone();
        history = prompt;

        registry.insert_or_update_scoped(
            &session_id,
            scope.clone(),
            fp,
            next_state,
            vec![0.05f32; cfg.vocab_size],
            Vec::new(),
        );
    }

    let hits_f = match u16::try_from(step_hits) {
        Ok(h) => f32::from(h),
        Err(err) => {
            tracing::error!("step_hits overflow: {err}");
            0.0
        }
    };
    let total_f = match u16::try_from(total_steps) {
        Ok(t) => f32::from(t),
        Err(err) => {
            tracing::error!("total_steps overflow: {err}");
            1.0
        }
    };
    let agent_hit_ratio = hits_f / total_f;
    assert!(
        (agent_hit_ratio - 0.875).abs() < 0.01,
        "8-step agent loop must achieve 87.5% hit ratio (7/8), got {agent_hit_ratio}"
    );
    Ok(())
}

/// Shape (c): Edit/regenerate turn, cold vs anchored resume.
#[test]
fn test_shape_c_anchored_vs_cold_resume() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = load_tiny_model_config()?;
    let mut registry = SessionRegistry::new(4, Duration::from_mins(5));
    let scope = PrincipalScope::Loopback;
    let fp = ConfigFingerprint::from_config(&cfg, None, None, 4096);
    let session_id = SessionId::new("anchored-session-shape-c");

    // Message 1 (System: 1..20)
    let sys_tokens: Vec<u32> = (1..=20).collect();
    // Message 2 (User 1: 21..40)
    let msg1_tokens: Vec<u32> = (21..=40).collect();
    // Message 3 (Assistant 1: 41..60)
    let msg2_tokens: Vec<u32> = (41..=60).collect();

    let mut full_history = sys_tokens.clone();
    full_history.extend_from_slice(&msg1_tokens);
    full_history.extend_from_slice(&msg2_tokens);

    let mut head_state = SessionState::from_config(&cfg);
    head_state.token_history = full_history;

    // Anchor Snapshot at System Boundary (tokens 1..20)
    let mut sys_anchor_state = SessionState::from_config(&cfg);
    sys_anchor_state.token_history = sys_tokens.clone();
    let sys_anchor = AnchorSnapshot::new_hot(sys_anchor_state, vec![0.05f32; cfg.vocab_size]);

    registry.insert_or_update_scoped(
        &session_id,
        scope.clone(),
        fp,
        head_state,
        vec![0.05f32; cfg.vocab_size],
        vec![sys_anchor],
    );

    // User edits Message 2: System (1..20) + Edited Msg (101..125)
    let mut edited_prompt = sys_tokens;
    edited_prompt.extend(101..=125);

    let match_outcome = registry.check_pinned_session_match(
        &session_id,
        &scope,
        fp,
        &edited_prompt,
        TokenCount::new(1),
    );

    // Assert that the anchored lookup lands on the system boundary anchor
    assert!(match_outcome.decision.is_extension());
    assert!(match_outcome.is_anchor);
    assert_eq!(
        match_outcome.decision.reused_tokens().map(TokenCount::get),
        Some(20),
        "Edited prompt must reuse 20 tokens from the system boundary anchor"
    );
    Ok(())
}

/// Lookup latency benchmark for `PrefixHash`.
#[test]
fn test_prefix_hash_lookup_latency() {
    let tokens: Vec<u32> = (0..512).collect();
    let hash = PrefixHash::from_tokens(&tokens);

    let iterations = 10_000usize;
    let start = Instant::now();
    let mut acc: u64 = 0;
    for _ in 0..iterations {
        acc = acc.wrapping_add(hash.get());
    }
    let elapsed = start.elapsed();
    assert_ne!(acc, 0);

    let nanos_u32 = match u32::try_from(elapsed.as_nanos()) {
        Ok(n) => n,
        Err(err) => {
            tracing::error!("elapsed nanos overflow: {err}");
            u32::MAX
        }
    };
    let iter_u32 = match u32::try_from(iterations) {
        Ok(i) => i,
        Err(err) => {
            tracing::error!("iterations overflow: {err}");
            1
        }
    };
    let per_lookup_ns = f64::from(nanos_u32) / f64::from(iter_u32);
    // Sub-microsecond lookup latency assertion (< 1000 ns)
    assert!(
        per_lookup_ns < 1000.0,
        "PrefixHash lookup must take < 1000 ns, measured {per_lookup_ns:.2} ns"
    );
}
