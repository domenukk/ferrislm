// verification-level: V5
//!
//!
//! test
//! Integration tests for `RoundRobin` scheduling, quantum time-slicing, and residency gating.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, PressurePolicyConfig, QuantumPolicy, ResidencyGate, RunPriority,
    RuntimeOptions, Scheduling, SessionId, StateTieringConfig, ThermalState, TokenEvent,
};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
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
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to create dummy test engine");
            None
        }
    }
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

#[test]
fn test_round_robin_quantum_policy() {
    let policy = QuantumPolicy::from_scheduling(Scheduling::RoundRobin { quantum_tokens: 4 });
    assert_eq!(policy.quantum_tokens(), 4);
    assert!(policy.is_time_sliced());

    let policy_min = QuantumPolicy::from_scheduling(Scheduling::RoundRobin { quantum_tokens: 0 });
    assert_eq!(policy_min.quantum_tokens(), 1);
    assert!(policy_min.is_time_sliced());
}

#[test]
fn test_residency_gate_slot_calculation() {
    let Some(engine) = require_test_engine() else {
        return;
    };

    let required = ResidencyGate::required_slots(&engine, 2);
    // 1 layer * 8 topk * 2 safety_margin = 16
    assert_eq!(required, 16);

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 4 },
        pressure_policy: PressurePolicyConfig {
            safety_margin: 2,
            ..PressurePolicyConfig::default()
        },
        max_sessions: Some(4),
        ..RuntimeOptions::default()
    };

    let can_interleave = ResidencyGate::can_interleave(&engine, &options, ThermalState::Nominal, 1);
    assert!(can_interleave);

    let at_limit = ResidencyGate::can_interleave(&engine, &options, ThermalState::Nominal, 4);
    assert!(!at_limit);

    let throttled = ResidencyGate::can_interleave(&engine, &options, ThermalState::Critical, 1);
    assert!(!throttled);
}

async fn collect_interleaved_tokens(
    handle1: &mut flm_runtime::GenerationHandle,
    handle2: &mut flm_runtime::GenerationHandle,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let mut tokens1 = 0;
    let mut tokens2 = 0;
    let mut finished1 = false;
    let mut finished2 = false;

    while !finished1 || !finished2 {
        tokio::select! {
            maybe_ev = handle1.recv(), if !finished1 => {
                match maybe_ev {
                    Some(TokenEvent::Delta { .. }) => tokens1 += 1,
                    Some(TokenEvent::Done { .. }) | None => finished1 = true,
                    Some(TokenEvent::Failed(err)) => return Err(err.to_string().into()),
                    _ => {}
                }
            }
            maybe_ev = handle2.recv(), if !finished2 => {
                match maybe_ev {
                    Some(TokenEvent::Delta { .. }) => tokens2 += 1,
                    Some(TokenEvent::Done { .. }) | None => finished2 = true,
                    Some(TokenEvent::Failed(err)) => return Err(err.to_string().into()),
                    _ => {}
                }
            }
        }
    }
    Ok((tokens1, tokens2))
}

#[tokio::test]
async fn test_round_robin_interleaved_progress() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        max_sessions: Some(4),
        state_tiering: StateTieringConfig {
            max_hot_sessions: 4,
            max_warm_sessions: 8,
            max_cold_sessions: 16,
            ..Default::default()
        },
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let req1 = GenerateRequest {
        prompt: Some("Hello world round robin stream one".to_owned()),
        max_tokens: Some(6),
        temperature: 0.0,
        session_id: Some(SessionId::new("session-rr-1")),
        ..GenerateRequest::default()
    };

    let req2 = GenerateRequest {
        prompt: Some("Testing concurrent stream number two".to_owned()),
        max_tokens: Some(6),
        temperature: 0.0,
        session_id: Some(SessionId::new("session-rr-2")),
        ..GenerateRequest::default()
    };

    let mut handle1 = backend.submit(req1)?;
    let mut handle2 = backend.submit(req2)?;

    let (tokens1, tokens2) = collect_interleaved_tokens(&mut handle1, &mut handle2).await?;

    assert_eq!(tokens1, 6);
    assert_eq!(tokens2, 6);

    let stats = backend.current_stats();
    assert_eq!(stats.queue_depth, 0);

    backend.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_round_robin_fairness_multiple_streams() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 3 },
        max_sessions: Some(3),
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let mut handles = Vec::new();
    for i in 0..3 {
        let b = Arc::clone(&backend);
        let h = tokio::spawn(async move {
            let req = GenerateRequest {
                prompt: Some(format!("Prompt for fair client {i}")),
                max_tokens: Some(9),
                temperature: 0.0,
                session_id: Some(SessionId::new(format!("fair-session-{i}"))),
                ..GenerateRequest::default()
            };
            let mut handle = b.submit(req).map_err(|e| e.to_string())?;
            let mut count = 0;
            while let Some(ev) = handle.recv().await {
                match ev {
                    TokenEvent::Delta { .. } => count += 1,
                    TokenEvent::Done { .. } => break,
                    TokenEvent::Failed(err) => return Err(err.to_string()),
                    _ => {}
                }
            }
            Ok::<usize, String>(count)
        });
        handles.push(h);
    }

    for h in handles {
        let count = match h.await {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => return Err(e.into()),
            Err(join_err) => return Err(join_err.into()),
        };
        assert_eq!(count, 9);
    }

    backend.shutdown();
    Ok(())
}

#[test]
fn test_deficit_round_robin_credit_weight_arithmetic() {
    let quantum = 4;
    let weights = [
        RunPriority::Interactive.weight(), // 4
        RunPriority::Background.weight(),  // 2
        RunPriority::Bulk.weight(),        // 1
    ];
    assert_eq!(weights, [4, 2, 1]);

    // 1 Interactive vs n Bulk tasks
    for n in 1..=8 {
        let n_f64 = f64::from(u32::try_from(n).unwrap_or(1));
        let total_weight = 4 + n;
        let total_weight_f64 = f64::from(u32::try_from(total_weight).unwrap_or(1));
        let interactive_share = 4.0 / total_weight_f64;
        let bound = 4.0 / (4.0 + n_f64);
        assert!((interactive_share - bound).abs() < 1e-9);

        // Verify credit allocation after 5 epochs
        let mut interactive_credits = 0;
        let mut bulk_credits = vec![0; n];
        for _epoch in 0..5 {
            interactive_credits += 4 * quantum;
            for b in &mut bulk_credits {
                *b += quantum;
            }
        }
        let total_credits: usize = interactive_credits + bulk_credits.iter().sum::<usize>();
        let interactive_credits_f64 =
            f64::from(u32::try_from(interactive_credits).expect("interactive_credits fits in u32"));
        let total_credits_f64 =
            f64::from(u32::try_from(total_credits).expect("total_credits fits in u32"));
        let empirical_credit_share = interactive_credits_f64 / total_credits_f64;
        assert!(
            (empirical_credit_share - bound).abs() < 1e-9,
            "DRR credit proportion must match fairness bound"
        );
    }
}

#[tokio::test]
async fn test_deficit_round_robin_fairness_bound() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let quantum = 2;
    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: quantum,
        },
        max_sessions: Some(4),
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let n_bulk = 2;
    let interactive_req = GenerateRequest {
        prompt: Some("Interactive foreground task prompt".to_owned()),
        max_tokens: Some(16),
        temperature: 0.0,
        session_id: Some(SessionId::new("fg-interactive-stream")),
        priority: RunPriority::Interactive,
        ..GenerateRequest::default()
    };

    let mut bulk_reqs = Vec::new();
    for i in 0..n_bulk {
        bulk_reqs.push(GenerateRequest {
            prompt: Some(format!("Background bulk task prompt {i}")),
            max_tokens: Some(16),
            temperature: 0.0,
            session_id: Some(SessionId::new(format!("bg-bulk-stream-{i}"))),
            priority: RunPriority::Bulk,
            ..GenerateRequest::default()
        });
    }

    let mut h_interactive = backend.submit(interactive_req)?;
    let mut h_bulks = Vec::new();
    for r in bulk_reqs {
        h_bulks.push(backend.submit(r)?);
    }

    let mut interactive_tokens = 0;
    let mut bulk_tokens = vec![0; n_bulk];
    let mut interactive_done = false;

    while !interactive_done {
        tokio::select! {
            ev = h_interactive.recv() => {
                match ev {
                    Some(TokenEvent::Delta { .. }) => interactive_tokens += 1,
                    Some(TokenEvent::Done { .. }) | None => interactive_done = true,
                    Some(TokenEvent::Failed(err)) => return Err(err.to_string().into()),
                    _ => {}
                }
            }
            Some(ev) = async {
                for (idx, h) in h_bulks.iter_mut().enumerate() {
                    match tokio::time::timeout(Duration::from_millis(1), h.recv()).await {
                        Ok(Some(e)) => return Some((idx, e)),
                        Ok(None) => {}
                        Err(err) => {
                            tracing::trace!("timeout expired: {err}");
                        }
                    }
                }
                None
            } => {
                let (idx, e) = ev;
                if let (TokenEvent::Delta { .. }, Some(c)) = (e, bulk_tokens.get_mut(idx)) {
                    *c += 1;
                }
            }
        }
    }

    let total_bulk: usize = bulk_tokens.iter().sum();
    let total_tokens = interactive_tokens + total_bulk;
    assert!(total_tokens > 0);

    let n_bulk_f = f64::from(u32::try_from(n_bulk).expect("n_bulk fits in u32"));
    let interactive_f =
        f64::from(u32::try_from(interactive_tokens).expect("interactive_tokens fits in u32"));
    let total_f = f64::from(u32::try_from(total_tokens).expect("total_tokens fits in u32"));

    let theoretical_bound = 4.0 / (4.0 + n_bulk_f);
    let empirical_share = interactive_f / total_f;

    tracing::info!(
        interactive_tokens,
        total_bulk,
        empirical_share,
        theoretical_bound,
        "Deficit Round-Robin fairness bound result"
    );

    assert!(
        empirical_share >= theoretical_bound - 0.05,
        "Empirical share {empirical_share} should satisfy theoretical bound {theoretical_bound}"
    );

    backend.shutdown();
    Ok(())
}
