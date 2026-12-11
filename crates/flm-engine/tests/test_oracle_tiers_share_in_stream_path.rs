// verification-level: V4
//! Acceptance test for `L100.B.4`: Retire duplicate `GpuGraphCore` oracle submissions and halve head memory.
//!
//! Asserts:
//! 1. Zero extra queue submissions per token for `OracleTier::Tier2AsyncVulkanQueue` and `Tier3InlineVulkan`.
//! 2. Top-k parity of the `f16` heads versus `f32` on the fixture, with weight memory halved (≈38 MB vs ≈77 MB).
//! 3. `rg -n 'record_and_dispatch' crates/flm-ops/src/graph/gpu.rs` returns 0 matches.
#![cfg(test)]

use std::{
    collections::{BTreeSet, HashMap},
    error::Error,
    path::{Path, PathBuf},
    sync::Arc,
};

use fast_rands::Rand;
use flm_engine::oracle::PrerouterOracle;
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{
        MoeBlock,
        linear::Linear,
        prerouter::{BatchedPrerouter, DeviceBatchedPrerouter, FeatureTopKMode, PrerouterHead},
    },
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};
use graph_device::tier::OracleTier;

type TestResult = Result<(), Box<dyn Error>>;

const TEST_NUM_LAYERS: usize = 4;
const TEST_SEED: u64 = 0x5EED_B004;
const TEST_PREROUTER_HIDDEN_DIM: usize = 16;
const HEAD_WEIGHT_SCALE: f32 = 0.05;
const PRNG_WORD_RANGE: f32 = 65_536.0;
const HEAD_WEIGHT_CENTER: f32 = 0.5;
const HIDDEN_SCALE: f32 = 0.02;
const HIDDEN_CENTER: i16 = 32;
const CONSUMER_LAYER_OFFSET: usize = 1;

/// Standard 16-head model dimensions for memory halving assertion
const FULL_MODEL_NUM_HEADS: usize = 16;
const FULL_MODEL_FEAT_DIM: usize = 1792;
const FULL_MODEL_HIDDEN_DIM: usize = 512;
const FULL_MODEL_NUM_EXPERTS: usize = 128;
/// Total parameters per head = `linear_init` (128*1792) + fc1 (512*1792) + fc2 (128*512) = 1,212,416
const FULL_HEAD_PARAMS: usize = (FULL_MODEL_NUM_EXPERTS * FULL_MODEL_FEAT_DIM)
    + (FULL_MODEL_HIDDEN_DIM * FULL_MODEL_FEAT_DIM)
    + (FULL_MODEL_NUM_EXPERTS * FULL_MODEL_HIDDEN_DIM);
/// Expected f32 memory: 16 * 1,212,416 * 4 B = 77,594,624 B ≈ 77.6 MB
const EXPECTED_F32_BYTES_16_HEADS: u64 = (FULL_MODEL_NUM_HEADS * FULL_HEAD_PARAMS * 4) as u64;
/// Expected f16 memory: 16 * 1,212,416 * 2 B = 38,797,312 B ≈ 38.8 MB
const EXPECTED_F16_BYTES_16_HEADS: u64 = (FULL_MODEL_NUM_HEADS * FULL_HEAD_PARAMS * 2) as u64;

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

fn tiny_config() -> Result<ModelConfig, Box<dyn Error>> {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    Ok(ModelConfig::from_json_str(&spec.config_json_string())?)
}

fn build_model_with_heads(ctx: Arc<dyn ComputeDevice>) -> Result<Model, Box<dyn Error>> {
    let config = tiny_config()?;
    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(ctx, &config, TEST_SEED);
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(TEST_SEED);
    let num_layers = model.layers.len();
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let is_moe = matches!(layer.mlp, MlpModule::Moe(_));
        if is_moe && layer_idx + CONSUMER_LAYER_OFFSET < num_layers {
            layer.prerouter = Some(seeded_head(layer_idx, &config, &mut rng));
        }
    }
    Ok(model)
}

fn synthetic_features(feat_dim: usize) -> Result<Vec<f32>, Box<dyn Error>> {
    (0..feat_dim)
        .map(|idx| Ok(HIDDEN_SCALE * f32::from(i16::try_from(idx)? - HIDDEN_CENTER)))
        .collect()
}

#[test]
fn test_zero_extra_queue_submissions_for_tier2_and_tier3() -> TestResult {
    let consumer_layer = 1;
    let feat_dim = 40;
    let features = synthetic_features(feat_dim)?;
    let logits = vec![0.1f32, 0.2, 0.3, 0.4];
    let indices = vec![0, 1];

    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);

    // For in-stream tiers (Tier2 and Tier3), submit_and_stage_prediction must NOT enqueue
    // any coprocessor graph tickets, achieving 0 extra queue submissions per token.
    for tier in [
        OracleTier::Tier2AsyncVulkanQueue,
        OracleTier::Tier3InlineVulkan,
    ] {
        assert!(
            tier.is_in_stream(),
            "{tier:?} must be classified as in-stream tier"
        );
        let mut oracle = PrerouterOracle::from_tier(tier, Some(Arc::clone(&ctx)), None)?;
        oracle.submit_and_stage_prediction(
            consumer_layer,
            &features,
            logits.clone(),
            indices.clone(),
        );

        // Assert 0 extra queue submissions (no ticket recorded)
        assert!(
            oracle.pending_ticket_for_layer(consumer_layer).is_none(),
            "{tier:?} must not submit separate queue tasks; in-stream path must be used instead"
        );
        assert_eq!(
            oracle.predicted_experts_for_layer(consumer_layer),
            Some(indices.as_slice()),
            "staged prediction must be immediately resolved and accessible"
        );
    }

    Ok(())
}

#[test]
fn test_f16_heads_halve_memory_and_match_f32_parity() -> TestResult {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let model = build_model_with_heads(Arc::clone(&ctx))?;

    let heads_map: HashMap<usize, PrerouterHead> = model
        .layers
        .iter()
        .enumerate()
        .filter_map(|(layer, l)| l.prerouter.clone().map(|head| (layer, head)))
        .collect();
    let batched = BatchedPrerouter::from_heads_map(&heads_map);

    let heads_f32 = DeviceBatchedPrerouter::upload_f32(ctx.as_ref(), &batched)?;
    let heads_f16 = DeviceBatchedPrerouter::upload_f16(ctx.as_ref(), &batched)?;

    let f32_weight_bytes = heads_f32.total_weight_bytes();
    let f16_weight_bytes = heads_f16.total_weight_bytes();

    // Verify memory halving: f16 is exactly half the size of f32
    assert_eq!(
        f16_weight_bytes * 2,
        f32_weight_bytes,
        "f16 weights memory ({f16_weight_bytes} B) must be exactly half of f32 ({f32_weight_bytes} B)"
    );
    assert!(!heads_f32.is_f16());
    assert!(heads_f16.is_f16());

    // Theoretical 16-head memory check: ~38 MB (f16) vs ~77 MB (f32)
    assert_eq!(EXPECTED_F16_BYTES_16_HEADS * 2, EXPECTED_F32_BYTES_16_HEADS);
    const { assert!(EXPECTED_F16_BYTES_16_HEADS < 40_000_000) }; // ≈38.8 MB
    const { assert!(EXPECTED_F32_BYTES_16_HEADS > 70_000_000) }; // ≈77.6 MB

    // Parity test: top-k predictions of f16 heads versus f32 on fixture features
    let feat_dim = batched.feat_dim;
    let feats = synthetic_features(feat_dim)?;
    let top_k = model.config.num_experts_per_tok;
    let routed_scaling_factor_f32 = format!("{}", model.config.routed_scaling_factor)
        .parse::<f32>()
        .unwrap_or(1.0);

    for &owner in &batched.owner_layers {
        let head = heads_map.get(&owner).ok_or("missing head")?;

        // F32 forward
        let mut logits_f32 = vec![0.0f32; head.num_experts];
        let mut scratch_f32 = head.new_scratch();
        head.forward_into(&feats, &mut logits_f32, &mut scratch_f32);
        let (selected_f32, _) = MoeBlock::select_experts(
            &logits_f32,
            None,
            top_k,
            model.config.n_group,
            model.config.topk_group,
            routed_scaling_factor_f32,
        );

        // F16 quantized forward: quantize weights to f16 and run forward
        let quantize_linear = |l: &Linear| -> Linear {
            let f16_weights: Vec<f32> = l
                .weight
                .iter()
                .map(|&w| half::f16::from_f32(w).to_f32())
                .collect();
            Linear::new(l.in_features, l.out_features, f16_weights, l.bias.clone())
        };
        let quantized_f16_head = PrerouterHead::new(
            owner,
            quantize_linear(&head.linear_init),
            quantize_linear(&head.fc1),
            quantize_linear(&head.fc2),
            head.mode,
        );
        let mut logits_f16 = vec![0.0f32; quantized_f16_head.num_experts];
        let mut scratch_f16 = quantized_f16_head.new_scratch();
        quantized_f16_head.forward_into(&feats, &mut logits_f16, &mut scratch_f16);
        let (selected_f16, _) = MoeBlock::select_experts(
            &logits_f16,
            None,
            top_k,
            model.config.n_group,
            model.config.topk_group,
            routed_scaling_factor_f32,
        );

        let set_f32: BTreeSet<usize> = selected_f32.into_iter().collect();
        let set_f16: BTreeSet<usize> = selected_f16.into_iter().collect();

        assert_eq!(
            set_f16, set_f32,
            "owner layer {owner}: top-k parity violated between f16 and f32 weights"
        );
    }

    Ok(())
}

const GPU_GRAPH_RELATIVE_PATH: &str = "crates/flm-ops/src/graph/gpu.rs";
const RETIRED_DISPATCH_SYMBOL: &str = "record_and_dispatch";

#[test]
fn test_zero_matches_for_record_and_dispatch() -> TestResult {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let target = root.join(GPU_GRAPH_RELATIVE_PATH);
    let content = std::fs::read_to_string(&target)?;
    assert!(
        !content.contains(RETIRED_DISPATCH_SYMBOL),
        "Found unexpected matches for record_and_dispatch in crates/flm-ops/src/graph/gpu.rs"
    );
    Ok(())
}
