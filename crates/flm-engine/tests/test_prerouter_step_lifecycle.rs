// verification-level: V5
//! Acceptance tests for `L76.E.2`: Model-Agnostic Step-Scoped Coprocessor Lifecycle & Readahead.
//!
//! Verifies:
//! 1. Hardcoded wall-clock oracle deadline expiry is eliminated; step-scoped tickets (`deadline: None`)
//!    survive a 1,500 ms 35B/70B token decode step without expiring.
//! 2. During prompt prefill (`OraclePhase::PrefillPaused`), speculative ticket submission is deferred
//!    until `resume_for_decode` so multi-second prefills never trigger overdue ticket warnings.
//! 3. Harvesting predictions via `take_prediction` immediately invokes `store.advise_expert(layer, expert, Advice::WillNeed)`
//!    kernel readahead and achieves >= 80% prerouter hit rate across 35B decode steps.
//! 4. `SessionState::submit_oracle_features` submits coprocessor tickets with step-scoped lifecycles (`deadline: None`)
//!    and `PrerouterOracle::reset` aborts pending in-flight coprocessor tickets at decode step boundaries.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_common::{DType, Shape};
use flm_engine::{
    SessionState,
    oracle::{OraclePhase, PrerouterOracle, PrerouterRoutingConfig},
};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_ops::graph::PrerouterWeights;
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use gpu_compute::{ComputeDevice, vulkan::Context};
use graph_device::{Deadline, GraphError, OracleTier, PreparedGraph, Ticket};

const DECODE_STEP_DURATION_MS: u64 = 1_500;
const START_CONSUMER_LAYER: usize = 7;
const END_CONSUMER_LAYER: usize = 23;
const MIN_PREROUTER_HIT_RATE: f64 = 0.80;
const NUM_TEST_EXPERTS: usize = 8;
const INTERMEDIATE_DIM: usize = 64;
const HIDDEN_DIM: usize = 64;

const TEST_NUM_LAYERS: usize = 3;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_OWNER_LAYER: usize = 0;
const TEST_CONSUMER_LAYER: usize = 1;
const TEST_HIDDEN_FILL: f32 = 0.5;
const TEST_WEIGHT_PRIMARY: f32 = 0.85;
const TEST_WEIGHT_SECONDARY: f32 = 0.65;
const TEST_TICKET_ID: u64 = 1;
const TEST_NUM_SLOTS: usize = 32;

fn build_test_expert_store(dir: &std::path::Path) -> Arc<ExpertStore> {
    let path = dir.join("test_experts.safetensors");
    let words_per_row = HIDDEN_DIM.div_euclid(8);
    let groups_per_row = 1usize;
    let mut declared = Vec::new();

    for layer in START_CONSUMER_LAYER..END_CONSUMER_LAYER {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.weight"),
                    DType::U32,
                    Shape::from([NUM_TEST_EXPERTS, INTERMEDIATE_DIM, words_per_row]),
                )
                .expect("declare weight"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.scales"),
                    DType::BF16,
                    Shape::from([NUM_TEST_EXPERTS, INTERMEDIATE_DIM, groups_per_row]),
                )
                .expect("declare scales"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.biases"),
                    DType::BF16,
                    Shape::from([NUM_TEST_EXPERTS, INTERMEDIATE_DIM, groups_per_row]),
                )
                .expect("declare biases"),
            );
        }
    }

    let mut writer = AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new())
        .expect("create safetensors writer");
    let w_bytes = vec![0u8; NUM_TEST_EXPERTS * INTERMEDIATE_DIM * words_per_row * 4];
    let sb_bytes = vec![0u8; NUM_TEST_EXPERTS * INTERMEDIATE_DIM * groups_per_row * 2];
    for layer in START_CONSUMER_LAYER..END_CONSUMER_LAYER {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
            writer
                .write_tensor(&format!("{stem}.weight"), &w_bytes)
                .expect("write weight");
            writer
                .write_tensor(&format!("{stem}.scales"), &sb_bytes)
                .expect("write scales");
            writer
                .write_tensor(&format!("{stem}.biases"), &sb_bytes)
                .expect("write biases");
        }
    }
    writer.finish().expect("finish safetensors");

    Arc::new(ExpertStore::open(&path).expect("open ExpertStore"))
}

#[test]
fn test_step_scoped_coprocessor_tickets_survive_1500ms_decode_step_and_prefill_pause() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store = build_test_expert_store(temp_dir.path());

    let weights = Arc::new(PrerouterWeights::conformance());
    let routing_config = PrerouterRoutingConfig {
        num_experts: weights.num_experts,
        top_k: 2,
        n_group: 2,
        topk_group: 1,
        routed_scaling: 1.0,
        is_softmax_routing: false,
    };

    let mut oracle = PrerouterOracle::cpu_scalar(Some(weights))
        .expect("construct cpu_scalar PrerouterOracle")
        .with_readahead_store(Arc::clone(&store));
    oracle.set_routing_config(routing_config);

    // 1. Prompt prefill phase: pause_for_prefill defers ticket submission so multi-second prefills never expire tickets
    oracle.pause_for_prefill();
    assert_eq!(oracle.phase(), OraclePhase::PrefillPaused);
    let features = [1.25_f32, -0.75, 0.5, 2.0];
    let prefill_ticket = oracle
        .submit_features(START_CONSUMER_LAYER, &features, None)
        .expect("submit_features during prefill must not error");
    assert!(
        prefill_ticket.is_none(),
        "tickets must not be queued while OraclePhase::PrefillPaused is active"
    );
    assert!(oracle.is_empty());

    // 2. Transition to decode step: resume_for_decode enables step-scoped (deadline: None) tickets
    oracle.resume_for_decode();
    assert_eq!(oracle.phase(), OraclePhase::DecodeStepScoped);

    for layer in START_CONSUMER_LAYER..END_CONSUMER_LAYER {
        let ticket = oracle
            .submit_features(layer, &features, None)
            .expect("submit step-scoped ticket");
        assert!(
            ticket.is_some(),
            "decode step must issue ticket for layer {layer}"
        );
    }

    // Simulate a 1,500 ms 35B/70B token decode step (which previously exceeded 50 ms / 5,000 ms deadlines)
    std::thread::sleep(Duration::from_millis(DECODE_STEP_DURATION_MS));

    let mut hits = 0usize;
    let total_layers = END_CONSUMER_LAYER - START_CONSUMER_LAYER;
    for layer in START_CONSUMER_LAYER..END_CONSUMER_LAYER {
        if let Some(predicted) = oracle.take_prediction(layer) {
            assert_eq!(predicted.len(), routing_config.selected_experts());
            hits += 1;
        }
    }

    let hits_f = f64::from(u32::try_from(hits).unwrap_or(0));
    let total_layers_f = f64::from(u32::try_from(total_layers).unwrap_or(1));
    let hit_rate = hits_f / total_layers_f;
    assert!(
        hit_rate >= MIN_PREROUTER_HIT_RATE,
        "35B decode step must achieve >= 80% prerouter hit rate without ticket expiry (got {:.1}%)",
        hit_rate * 100.0
    );

    // 3. Verify store.advise_expert(layer, expert, Advice::WillNeed) was called for every harvested prediction
    let expected_advised = total_layers * routing_config.selected_experts();
    assert_eq!(
        oracle.readahead_advised_count(),
        expected_advised,
        "take_prediction must call store.advise_expert(..., Advice::WillNeed) for every predicted expert"
    );

    // 4. Step boundary reset clears step state cleanly
    oracle.reset();
    assert!(oracle.is_empty());
}

/// Mock prepared graph that records submitted `Deadline` parameters and aborts on reset.
#[derive(Debug, Default)]
struct RecordingGraph {
    submitted_deadlines: Mutex<Vec<Option<Deadline>>>,
    aborted_tickets: Mutex<Vec<Ticket>>,
}

impl PreparedGraph for RecordingGraph {
    fn submit(&self, _input: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        let mut guard =
            self.submitted_deadlines
                .lock()
                .map_err(|err| GraphError::ExecutionFailed {
                    reason: format!("mutex poisoned: {err}"),
                })?;
        guard.push(deadline);
        drop(guard);
        Ticket::from_raw(TEST_TICKET_ID).ok_or_else(|| GraphError::ExecutionFailed {
            reason: "invalid zero ticket id".to_owned(),
        })
    }

    fn is_ready(&self, _ticket: Ticket) -> Result<bool, GraphError> {
        Ok(true)
    }

    fn try_take(&self, _ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        let mut logits = vec![0.0f32; NUM_EXPERTS];
        if let Some(slot) = logits.get_mut(TEST_CONSUMER_LAYER) {
            *slot = TEST_WEIGHT_PRIMARY;
        }
        Ok(Some(logits))
    }

    fn try_take_into(&self, _ticket: Ticket, out: &mut [f32]) -> Result<bool, GraphError> {
        out.fill(0.0);
        if let Some(slot) = out.get_mut(TEST_CONSUMER_LAYER) {
            *slot = TEST_WEIGHT_PRIMARY;
        }
        Ok(true)
    }

    fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
        let mut guard = self
            .aborted_tickets
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("mutex poisoned: {err}"),
            })?;
        guard.push(ticket);
        drop(guard);
        Ok(())
    }
}

fn create_context() -> Arc<dyn ComputeDevice> {
    let ctx = Context::new().expect("create Vulkan context");
    Arc::new(ctx)
}

fn test_config() -> ModelConfig {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json = spec.config_json_string();
    ModelConfig::from_json_str(&json).expect("valid tiny model config")
}

#[test]
fn test_step_scoped_coprocessor_submission_has_no_deadline_and_resets_cleanly() {
    let ctx = create_context();
    let config = test_config();
    let mut model = Model::zeros(Arc::clone(&ctx), &config);

    let feat_dim = config.hidden_size + 2 * config.num_experts;
    let mut weights = vec![0.0f32; config.num_experts * feat_dim];
    for col in 0..config.hidden_size {
        if let Some(w) = weights.get_mut(TEST_CONSUMER_LAYER * feat_dim + col) {
            *w = TEST_WEIGHT_PRIMARY;
        }
        if let Some(w) = weights.get_mut((TEST_CONSUMER_LAYER + 1) * feat_dim + col) {
            *w = TEST_WEIGHT_SECONDARY;
        }
    }
    let linear_init = Linear::new(feat_dim, config.num_experts, weights, None);
    let fc1 = Linear::zeros(feat_dim, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, config.num_experts, false);
    let head = PrerouterHead::new(
        TEST_OWNER_LAYER,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    );
    if let Some(layer) = model.layers.get_mut(TEST_OWNER_LAYER) {
        layer.prerouter = Some(head);
    }

    let recording = Arc::new(RecordingGraph::default());
    let graph_dyn: Arc<dyn PreparedGraph> = recording.clone();
    let oracle = PrerouterOracle::new(graph_dyn, OracleTier::Tier4CpuScalarReference);

    let stream_options = StreamOptions {
        slots: TEST_NUM_SLOTS,
        ..StreamOptions::default()
    };
    let slot_pool = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options).expect("slot pool");
    let slot_pool_arc: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(TEST_NUM_SLOTS);

    let mut state = SessionState::from_config(&config)
        .with_oracle(oracle)
        .with_slot_pool(slot_pool_arc)
        .with_residency(residency);
    state.token_history.push(1);
    state.step = 1;
    state.model_state.last_hidden = vec![TEST_HIDDEN_FILL; config.hidden_size];

    // Submit features during decode step -> must pass `deadline: None`
    state
        .submit_oracle_features(&model)
        .expect("submit_oracle_features succeeds");

    {
        let submitted = recording
            .submitted_deadlines
            .lock()
            .expect("lock submitted_deadlines");
        assert_eq!(
            submitted.len(),
            1,
            "Exactly one owner layer should submit features to the oracle"
        );
        assert_eq!(
            submitted[0], None,
            "Decode step oracle submissions must be step-scoped (deadline: None)"
        );
        drop(submitted);
    }

    // Harvest prediction via trigger_prerouter_prefetch_all
    let prefetched_count = state
        .trigger_prerouter_prefetch_all()
        .expect("trigger_prerouter_prefetch_all succeeds");
    assert!(
        prefetched_count >= 1,
        "Expected at least 1 consumer layer prefetch from oracle prediction"
    );

    // Submit a new in-flight ticket and verify step-boundary reset aborts it cleanly
    if let Some(oracle_mut) = state.oracle_mut() {
        let dummy_feats = vec![TEST_HIDDEN_FILL; PREROUTER_FEAT_DIM];
        let ticket = oracle_mut
            .submit_features(TEST_CONSUMER_LAYER, &dummy_feats, None)
            .expect("submit_features succeeds");
        assert!(ticket.is_some());
        oracle_mut.reset();
        assert!(
            oracle_mut.is_empty(),
            "Oracle must have zero active predictions after step-boundary reset()"
        );
    }

    let aborted = recording
        .aborted_tickets
        .lock()
        .expect("lock aborted_tickets");
    let has_aborted = !aborted.is_empty();
    drop(aborted);
    assert!(
        has_aborted,
        "Step-boundary oracle.reset() must abort pending in-flight coprocessor tickets"
    );
}
