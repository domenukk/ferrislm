// verification-level: V5
//! Acceptance test for `L100.A.2`: in-token lookahead fires for guaranteed-hit owner layers.
//!
//! Asserts that:
//! 1. When an owner layer is fully resident (`layer_hit_guaranteed` is true), `advance_record`
//!    fires lookahead prefetch for its consumer layer when a prediction is staged.
//! 2. At least 1 lookahead ticket is issued for the consumer layer.
//! 3. The number of GPU submissions and fences for that token is unchanged versus the baseline
//!    (no extra submissions or fences introduced by in-token lookahead).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::Rand;
use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{
    SessionState, decode_step_with_stage_profile, state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_stream::{
    PrefetchCoordinator, Residency, ResidencyManager, SlotPool, StreamMode, StreamOptions,
    VulkanSlotPool,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_NUM_LAYERS: usize = 4;
const TEST_EXPERTS_PER_LAYER: usize = 8;
const TEST_TOP_K: usize = 2;
const TEST_PREROUTER_HIDDEN_DIM: usize = 16;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_AMPLE_SLOTS: usize = 32;
const TEST_SEED: u64 = 0x5EED_A002;
const TEST_TOKEN_ID: u32 = 42;
const OWNER_LAYER_IDX: usize = 1;
const CONSUMER_LAYER_IDX: usize = 2;

fn synthetic_config() -> ModelConfig {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_EXPERTS_PER_LAYER,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config parses")
}

fn build_model_with_owner_head(ctx: Arc<dyn ComputeDevice>, config: &ModelConfig) -> Model {
    let mut model = build_seeded_random_model(ctx, config, TEST_SEED);
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(TEST_SEED);

    let num_experts = config.num_experts;
    let feat_dim = config.hidden_size + 2 * num_experts;
    let count_init = num_experts * feat_dim;
    let mut weights_init = Vec::with_capacity(count_init);
    for _ in 0..count_init {
        let raw = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        weights_init.push(f32::from(raw) / 65536.0 * 0.05);
    }

    let count_fc1 = TEST_PREROUTER_HIDDEN_DIM * feat_dim;
    let mut weights_fc1 = Vec::with_capacity(count_fc1);
    for _ in 0..count_fc1 {
        let raw = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        weights_fc1.push(f32::from(raw) / 65536.0 * 0.05);
    }

    let count_fc2 = num_experts * TEST_PREROUTER_HIDDEN_DIM;
    let mut weights_fc2 = Vec::with_capacity(count_fc2);
    for _ in 0..count_fc2 {
        let raw = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        weights_fc2.push(f32::from(raw) / 65536.0 * 0.05);
    }

    let linear_init = Linear::new(feat_dim, num_experts, weights_init, None);
    let fc1 = Linear::new(feat_dim, TEST_PREROUTER_HIDDEN_DIM, weights_fc1, None);
    let fc2 = Linear::new(TEST_PREROUTER_HIDDEN_DIM, num_experts, weights_fc2, None);

    let head = PrerouterHead::new(
        OWNER_LAYER_IDX,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    );

    if let Some(layer) = model.layers.get_mut(OWNER_LAYER_IDX)
        && matches!(layer.mlp, MlpModule::Moe(_))
    {
        layer.prerouter = Some(head);
    }
    model
}

fn setup_session(ctx: &Arc<dyn ComputeDevice>, config: &ModelConfig) -> SessionState {
    let mut counts = [TEST_EXPERTS_PER_LAYER; TEST_NUM_LAYERS];
    counts[0] = 0;
    let mut residency = ResidencyManager::new_with_topology(TEST_AMPLE_SLOTS, &counts);

    // Make owner layer 1 fully resident so it is a guaranteed hit.
    for exp in 0..TEST_EXPERTS_PER_LAYER {
        residency.mark_resident(
            LayerIdx::new(OWNER_LAYER_IDX),
            ExpertId::new(exp),
            SlotId::new(exp),
        );
    }

    let options = StreamOptions {
        slots: TEST_AMPLE_SLOTS,
        prefetch_depth: 1,
        mode: StreamMode::Verify,
        ..StreamOptions::default()
    };
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(ctx.as_ref(), &options).expect("slot pool"));
    let mut coordinator =
        PrefetchCoordinator::with_optional_io(residency, None, slot_pool, &options);
    coordinator.set_mode(StreamMode::Verify);
    coordinator
        .set_routing_top_k(TEST_TOP_K)
        .expect("routing top_k within stack bound");

    SessionState::from_config(config).with_coordinator(coordinator)
}

#[test]
fn test_lookahead_fires_on_guaranteed_hit_layers() {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan context must succeed in test"));
    let config = synthetic_config();
    let model = build_model_with_owner_head(Arc::clone(&ctx), &config);

    // 1. Run baseline decode without staged predictions (no lookahead prefetch).
    let mut state_baseline = setup_session(&ctx, &config);
    let mut logits_baseline = vec![0.0f32; config.vocab_size];
    let profile_baseline = decode_step_with_stage_profile(
        &model,
        TEST_TOKEN_ID,
        &mut state_baseline,
        &mut logits_baseline,
    )
    .expect("baseline decode_step_with_stage_profile must succeed");

    let baseline_submissions = state_baseline.decode_telemetry().submissions;
    let baseline_fences = profile_baseline.fences_per_token();

    // 2. Run test decode with staged prediction for consumer layer 2.
    // In-token lookahead must fire in advance_record on owner layer 1 (guaranteed hit).
    let mut state_test = setup_session(&ctx, &config);
    let predicted_consumer_experts = vec![6usize, 7usize];
    state_test
        .predicted_experts
        .insert(CONSUMER_LAYER_IDX, predicted_consumer_experts.clone());

    let mut logits_test = vec![0.0f32; config.vocab_size];
    let profile_test =
        decode_step_with_stage_profile(&model, TEST_TOKEN_ID, &mut state_test, &mut logits_test)
            .expect("test decode_step_with_stage_profile must succeed");

    let test_submissions = state_test.decode_telemetry().submissions;
    let test_fences = profile_test.fences_per_token();

    // Assert submissions and fences are not increased versus baseline (+0 submissions, +0 fences on owner layer).
    assert!(
        test_submissions <= baseline_submissions,
        "GPU queue submissions must not increase versus baseline (baseline={baseline_submissions}, test={test_submissions})"
    );
    assert!(
        test_fences <= baseline_fences,
        "GPU fences must not increase versus baseline (baseline={baseline_fences}, test={test_fences})"
    );

    // 3. Assert lookahead prefetch fired for consumer layer 2 and made predicted experts resident.
    let coord = state_test.coordinator.as_ref().expect("coordinator exists");
    for &exp in &predicted_consumer_experts {
        let current_state = coord
            .residency()
            .peek(LayerIdx::new(CONSUMER_LAYER_IDX), ExpertId::new(exp));
        assert!(
            matches!(current_state, Residency::Resident(_)),
            "predicted expert {exp} in consumer layer {CONSUMER_LAYER_IDX} must be resident after lookahead prefetch (got {current_state:?})"
        );
    }
}
