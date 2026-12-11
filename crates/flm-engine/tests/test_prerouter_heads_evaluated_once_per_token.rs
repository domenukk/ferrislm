// verification-level: V7
//! Acceptance test for `L100.A.3`: the per-layer prerouter heads are evaluated exactly once per
//! token boundary by the GPU decode state machine (heads run on the CPU head path).
//!
//! Counting fixture: on this path every `PrerouterHead::forward` (`prerouter_step.rs`,
//! `stage_layer_prerouter`) is followed by exactly one
//! `PrerouterOracle::submit_and_stage_prediction`, which submits the head's feature vector to the
//! attached `PreparedGraph` exactly once. `PreparedGraph::submit` invocations therefore count head
//! evaluations 1:1. Before `L100.A.3` one token boundary evaluated the heads three times
//! (`stage_prerouter`, `submit_oracle_features`, and `submit_oracle_features` again in the next
//! token's `init`).
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use fast_rands::Rand;
use flm_engine::{
    SessionState, decode_step, oracle::PrerouterOracle, prerouter_device::PrerouterStagedStep,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};
use graph_device::{Deadline, GraphError, OracleTier, PreparedGraph, Ticket};

/// Layers of the fixture: layer 0 is dense, layers `1..` are MoE (`TinyModelSpec`).
const TEST_NUM_LAYERS: usize = 4;
/// Seed for the model weights and the prerouter head weights.
const TEST_SEED: u64 = 0x5EED_A003;
/// Tokens decoded in sequence; the first one starts at decode step 0 without prefill.
const TEST_TOKENS: [u32; 4] = [17, 42, 5, 99];
/// MLP hidden width of the tiny prerouter heads.
const TEST_PREROUTER_HIDDEN_DIM: usize = 16;
/// Amplitude of the seeded head weights.
const HEAD_WEIGHT_SCALE: f32 = 0.05;
/// Divisor mapping the low 16 bits of a PRNG word to `[0, 1)`.
const PRNG_WORD_RANGE: f32 = 65_536.0;
/// Offset centring `[0, 1)` weights on zero.
const HEAD_WEIGHT_CENTER: f32 = 0.5;
/// Fill value for a synthetic final hidden state.
const TEST_HIDDEN_FILL: f32 = 0.25;
/// Token pushed into the history of a synthetic step.
const TEST_HISTORY_TOKEN: u32 = 1;
/// Step number of the synthetic boundary.
const TEST_BOUNDARY_STEP: usize = 1;

/// `PreparedGraph` that counts `submit` calls and never resolves a ticket, so the CPU-staged
/// predictions stay authoritative.
#[derive(Debug, Default)]
struct CountingGraph {
    submits: AtomicU64,
}

impl CountingGraph {
    fn submits(&self) -> u64 {
        self.submits.load(Ordering::SeqCst)
    }
}

impl PreparedGraph for CountingGraph {
    fn submit(&self, _inputs: &[f32], _deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        let ordinal = self.submits.fetch_add(1, Ordering::SeqCst) + 1;
        Ticket::from_raw(ordinal).ok_or_else(|| GraphError::ExecutionFailed {
            reason: "zero ticket id".to_owned(),
        })
    }

    fn try_take(&self, _ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        Ok(None)
    }

    fn is_ready(&self, _ticket: Ticket) -> Result<bool, GraphError> {
        Ok(false)
    }

    fn abort(&self, _ticket: Ticket) -> Result<(), GraphError> {
        Ok(())
    }
}

fn seeded_weights(rng: &mut fast_rands::RomuDuoJrRand, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let [lo, hi, ..] = rng.next().to_le_bytes();
            let unit = f32::from(u16::from_le_bytes([lo, hi])) / PRNG_WORD_RANGE;
            (unit - HEAD_WEIGHT_CENTER) * HEAD_WEIGHT_SCALE
        })
        .collect()
}

fn seeded_head(
    owner_layer: usize,
    config: &ModelConfig,
    rng: &mut fast_rands::RomuDuoJrRand,
) -> PrerouterHead {
    let num_experts = config.num_experts;
    let feat_dim = config.hidden_size + 2 * num_experts;
    let linear_init = Linear::new(
        feat_dim,
        num_experts,
        seeded_weights(rng, num_experts * feat_dim),
        None,
    );
    let fc1 = Linear::new(
        feat_dim,
        TEST_PREROUTER_HIDDEN_DIM,
        seeded_weights(rng, TEST_PREROUTER_HIDDEN_DIM * feat_dim),
        None,
    );
    let fc2 = Linear::new(
        TEST_PREROUTER_HIDDEN_DIM,
        num_experts,
        seeded_weights(rng, num_experts * TEST_PREROUTER_HIDDEN_DIM),
        None,
    );
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

/// Seeded tiny model with one prerouter head on every MoE layer that has a consumer layer.
/// Returns the model and the number of owner heads.
fn build_model_with_heads(
    ctx: Arc<dyn ComputeDevice>,
) -> Result<(ModelConfig, Model, u64), Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(ctx, &config, TEST_SEED);
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(TEST_SEED);
    let last_owner = config.num_hidden_layers - 1;
    let mut heads = 0u64;
    for owner in 0..last_owner {
        let head = seeded_head(owner, &config, &mut rng);
        let Some(layer) = model.layers.get_mut(owner) else {
            continue;
        };
        if matches!(layer.mlp, MlpModule::Moe(_)) {
            layer.prerouter = Some(head);
            heads += 1;
        }
    }
    Ok((config, model, heads))
}

fn counting_oracle() -> (Arc<CountingGraph>, PrerouterOracle) {
    let graph = Arc::new(CountingGraph::default());
    let graph_dyn: Arc<dyn PreparedGraph> = Arc::<CountingGraph>::clone(&graph);
    let oracle = PrerouterOracle::new(graph_dyn, OracleTier::Tier4CpuScalarReference);
    (graph, oracle)
}

#[test]
fn test_prerouter_heads_evaluated_once_per_token_boundary() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let (config, model, heads) = build_model_with_heads(Arc::clone(&ctx))?;
    assert!(heads > 0, "fixture must own at least one prerouter head");

    let pool = VulkanSlotPool::from_options(ctx.as_ref(), &StreamOptions::default())?;
    let num_slots = pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(pool);
    let (graph, oracle) = counting_oracle();
    let mut state = SessionState::from_config(&config)
        .with_oracle(oracle)
        .with_slot_pool(slot_pool)
        .with_residency(ResidencyManager::new(num_slots));
    assert_eq!(state.prerouter_staged_step, PrerouterStagedStep::Unstaged);

    let mut logits = vec![0.0f32; config.vocab_size];
    let mut submits_before = graph.submits();
    for (i, &token) in TEST_TOKENS.iter().enumerate() {
        decode_step(&model, token, &mut state, &mut logits)?;
        let submits_after = graph.submits();
        let evaluated = submits_after - submits_before;
        submits_before = submits_after;

        // The first token starts at decode step 0, which no boundary staged: its token start
        // evaluates the heads for step 0 and its boundary evaluates them for step 1. Every later
        // token is covered by the previous boundary and evaluates the heads exactly once.
        let expected = if i == 0 { 2 * heads } else { heads };
        assert_eq!(
            evaluated, expected,
            "decode step {i}: expected {expected} head evaluations for {heads} owner heads, got {evaluated}"
        );
        assert_eq!(
            state.prerouter_staged_step,
            PrerouterStagedStep::Staged(state.step),
            "token boundary must record the step it staged the heads for"
        );
        assert!(
            state.prerouter_staged_for_current_step(),
            "next token start must see the boundary staging for step {}",
            state.step
        );
    }

    let steps = u64::try_from(TEST_TOKENS.len()).expect("token count fits u64");
    assert_eq!(
        graph.submits(),
        heads * (steps + 1),
        "one head evaluation per step generation 0..={steps}"
    );
    Ok(())
}

#[test]
fn test_boundary_guard_skips_token_start_submission_for_same_step()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let (config, model, heads) = build_model_with_heads(ctx)?;
    let (graph, oracle) = counting_oracle();
    let mut state = SessionState::from_config(&config).with_oracle(oracle);
    state.token_history.push(TEST_HISTORY_TOKEN);
    state.step = TEST_BOUNDARY_STEP;
    state.model_state.last_hidden = vec![TEST_HIDDEN_FILL; config.hidden_size];

    state.stage_prerouter_at_token_boundary(&model);
    assert_eq!(
        graph.submits(),
        heads,
        "boundary evaluates every owner head once"
    );
    assert_eq!(
        state.prerouter_staged_step,
        PrerouterStagedStep::Staged(TEST_BOUNDARY_STEP)
    );

    state.submit_oracle_features_at_token_start(&model)?;
    assert_eq!(
        graph.submits(),
        heads,
        "token start of the same step must not evaluate the heads again"
    );

    state.step = TEST_BOUNDARY_STEP + 1;
    assert!(!state.prerouter_staged_for_current_step());
    state.submit_oracle_features_at_token_start(&model)?;
    assert_eq!(
        graph.submits(),
        2 * heads,
        "a step no boundary staged evaluates the heads at token start"
    );

    state.reset();
    assert_eq!(
        state.prerouter_staged_step,
        PrerouterStagedStep::Unstaged,
        "reset must clear the boundary guard"
    );
    Ok(())
}
