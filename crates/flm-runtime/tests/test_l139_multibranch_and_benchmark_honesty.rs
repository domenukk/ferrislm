// verification-level: V8
//! Integration tests for `TODO L139.C.2`:
//! 1. `MultiBranchDecodeGroup::step_lockstep` assigns `branch.next_token` from the branch's actual
//!    sampled `argmax_tok` without `(argmax_tok + branch_idx + 1) % vocab` perturbation.
//! 2. `run_model_benchmark` executes real `backend.generate` warmup tokens during the warmup phase
//!    before the timed measurement phase, and propagates backend errors if warmup generation fails.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, SessionId, TokenEvent, YieldHandler,
};
use flm_engine::{
    Engine,
    device::{DevicePreference, select_compute_device},
};
use flm_model::ModelConfig;
use flm_runtime::{
    ModelBenchmarkConfig, ModelBenchmarkEvent, RuntimeError,
    prefix_cache::RadixKvCache,
    run_model_benchmark,
    worker::slice::{EnsembleForkMode, MultiBranchDecodeGroup},
};
use flm_tokenizer::BpeTokenizer;

fn build_cpu_test_engine() -> Engine {
    let config = ModelConfig::from_json_str(
        r#"{"eos_token_id": 0, "first_k_dense_replace": 1, "head_dim": 64, "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 128, "layer_group_size": 1, "max_position_embeddings": 8192, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64, "n_group": 1, "num_attention_heads": 1, "num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 1, "num_key_value_heads": 1, "qk_head_dim": 64, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rotary_dim": 64, "routed_scaling_factor": 1.0, "score_function": "sigmoid", "topk_group": 1, "topk_method": "greedy", "v_head_dim": 64, "vocab_size": 256}"#,
    )
    .expect("parse test ModelConfig");
    let dev = select_compute_device(DevicePreference::Cpu).expect("select CPU compute device");
    let tok = Arc::new(BpeTokenizer::dummy());
    Engine::with_dummy(dev, &config, tok)
        .expect("build dummy Engine")
        .with_force_cpu(true)
}

#[test]
fn test_l139_multibranch_step_lockstep_emits_exact_argmax_without_branch_idx_perturbation() {
    let engine = build_cpu_test_engine();
    let mut radix_cache = RadixKvCache::new();
    let shared_tokens: Vec<u32> = (0..16).map(|i| (i % 64) + 1).collect();

    let mut group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &[],
        2,
        EnsembleForkMode::CowZeroCopy,
    )
    .expect("create MultiBranchDecodeGroup");

    // Ensure both greedy branches share identical state, position, and input token before lockstep decode.
    let shared_state = group.branches[0].state.fork_cow();
    group.branches[1].state = shared_state;
    group.branches[0].next_token = 7;
    group.branches[1].next_token = 7;

    let metrics = group
        .step_lockstep(&engine)
        .expect("step_lockstep must succeed");
    assert_eq!(metrics.active_branches_m, 2);

    // Verify both branches produced identical logits from the shared prefix and identical input token.
    assert_eq!(
        group.branches[0].last_logits.len(),
        group.branches[1].last_logits.len()
    );
    for (idx, (&la, &lb)) in group.branches[0]
        .last_logits
        .iter()
        .zip(group.branches[1].last_logits.iter())
        .enumerate()
    {
        assert_eq!(
            la.to_bits(),
            lb.to_bits(),
            "logit[{idx}] must match across identical branches"
        );
    }

    let vocab = engine.model.config.vocab_size.max(2);
    let expected_argmax = group.branches[0]
        .last_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(1, |(idx, _)| u32::try_from(idx % vocab).unwrap_or(1));

    assert_eq!(
        group.branches[0].next_token, expected_argmax,
        "branch 0 next_token must equal exact argmax_tok without +1 perturbation"
    );
    assert_eq!(
        group.branches[1].next_token, expected_argmax,
        "branch 1 next_token must equal exact argmax_tok without +2 perturbation"
    );
    assert_eq!(
        group.branches[0].next_token, group.branches[1].next_token,
        "two greedy branches with identical prefix and logits must emit the exact same next_token"
    );
}

#[derive(Debug)]
struct MockTokenStream {
    remaining: u32,
    aborted: bool,
}

impl GenerationHandle for MockTokenStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted || self.remaining == 0 {
                return Some(TokenEvent::Finish);
            }
            self.remaining -= 1;
            Some(TokenEvent::Content("tok".to_owned()))
        })
    }

    fn abort(&mut self) {
        self.aborted = true;
    }

    fn last_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedGenerateCall {
    phase_at_call: String,
    max_tokens: Option<u32>,
}

#[derive(Debug)]
struct RecordingInferenceBackend {
    caps: BackendCaps,
    current_phase: Arc<Mutex<String>>,
    calls: Arc<Mutex<Vec<RecordedGenerateCall>>>,
    fail_on_warmup: bool,
}

impl InferenceBackend for RecordingInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let phase = self
            .current_phase
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let max_tokens = req.max_tokens.map(flm_agent::TokenCount::get);
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(RecordedGenerateCall {
                phase_at_call: phase,
                max_tokens,
            });
        let fail = self.fail_on_warmup;
        Box::pin(async move {
            if fail {
                return Err("simulated backend failure during warmup".to_owned());
            }
            let count = max_tokens.unwrap_or(1);
            let handle: Box<dyn GenerationHandle> = Box::new(MockTokenStream {
                remaining: count,
                aborted: false,
            });
            Ok(handle)
        })
    }

    fn create_yield_handler(&self, _session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
        None
    }
}

fn test_backend_caps() -> BackendCaps {
    BackendCaps {
        supports_reasoning: false,
        supports_tools: false,
        max_context_length: flm_agent::TokenCount::new(4096),
        execution_path: flm_agent::ExecutionPath::CpuReference,
    }
}

#[tokio::test]
async fn test_l139_run_model_benchmark_executes_real_backend_warmup_and_propagates_errors() {
    let current_phase = Arc::new(Mutex::new("init".to_owned()));
    let calls = Arc::new(Mutex::new(Vec::new()));

    let recording_backend: Arc<dyn InferenceBackend> = Arc::new(RecordingInferenceBackend {
        caps: test_backend_caps(),
        current_phase: Arc::clone(&current_phase),
        calls: Arc::clone(&calls),
        fail_on_warmup: false,
    });

    let config = ModelBenchmarkConfig {
        model_id: "edge0-8b".to_owned(),
        preset_name: "L139 Honesty Probe".to_owned(),
        prompt_tokens: 16,
        decode_tokens: 8,
        warmup_tokens: 4,
        prompt_text: Some("benchmark warmup honesty check".to_owned()),
    };
    let cancel_flag = AtomicBool::new(false);

    let phase_tracker = Arc::clone(&current_phase);
    let report = run_model_benchmark(
        Some(&recording_backend),
        &config,
        &cancel_flag,
        move |event| {
            let mut guard = phase_tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match event {
                ModelBenchmarkEvent::Warmup(ref p) => {
                    *guard = if p.completed_tokens == 0 {
                        "warmup_active".to_owned()
                    } else {
                        "warmup_done".to_owned()
                    };
                }
                ModelBenchmarkEvent::Prefill(ref p) => {
                    *guard = if p.completed_tokens == 0 {
                        "prefill_active".to_owned()
                    } else {
                        "prefill_done".to_owned()
                    };
                }
                ModelBenchmarkEvent::DecodeToken { .. } => {
                    *guard = "decode_active".to_owned();
                }
                ModelBenchmarkEvent::Completed(_) => {
                    *guard = "completed".to_owned();
                }
                ModelBenchmarkEvent::Cancelled { .. } => {
                    *guard = "cancelled".to_owned();
                }
            }
            true
        },
    )
    .await
    .expect("run_model_benchmark on recording backend must succeed");

    assert_eq!(report.warmup_tokens, 4);
    assert_eq!(report.decode_tokens, 8);
    assert_eq!(report.peak_vram_bytes, 0);
    assert_eq!(report.residency_receipt.slot_pool_admitted_slots, 0);
    assert_eq!(report.residency_receipt.slot_pool_capacity_slots, 0);
    assert!((report.residency_receipt.expert_hit_rate_pct - 0.0).abs() < f64::EPSILON);

    let recorded = calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded.len(),
        2,
        "expected backend.generate to be called once during warmup and once during measurement, got: {recorded:?}"
    );
    assert_eq!(
        recorded[0],
        RecordedGenerateCall {
            phase_at_call: "warmup_active".to_owned(),
            max_tokens: Some(4),
        },
        "first backend.generate call must occur during warmup phase with max_tokens == warmup_tokens (4)"
    );
    assert_eq!(
        recorded[1],
        RecordedGenerateCall {
            phase_at_call: "prefill_active".to_owned(),
            max_tokens: Some(8),
        },
        "second backend.generate call must occur during timed measurement phase with max_tokens == decode_tokens (8)"
    );

    // Verify backend errors during warmup are propagated rather than ignored.
    let failing_backend: Arc<dyn InferenceBackend> = Arc::new(RecordingInferenceBackend {
        caps: test_backend_caps(),
        current_phase: Arc::new(Mutex::new("init".to_owned())),
        calls: Arc::new(Mutex::new(Vec::new())),
        fail_on_warmup: true,
    });
    let err = run_model_benchmark(
        Some(&failing_backend),
        &config,
        &AtomicBool::new(false),
        |_ev| true,
    )
    .await
    .expect_err("warmup backend failure must propagate as Err");
    assert!(
        matches!(err, RuntimeError::Engine(ref msg) if msg.contains("warmup")),
        "expected RuntimeError::Engine mentioning warmup failure, got: {err:?}"
    );
    assert!(!cancel_flag.load(Ordering::Acquire));
}
