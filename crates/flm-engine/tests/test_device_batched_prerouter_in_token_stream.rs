// verification-level: V5
//! `L100.B.1` acceptance: the device-resident batched prerouter, recorded into a caller-owned
//! command stream on a software Vulkan device, predicts exactly the expert sets the host path
//! derives from `BatchedPrerouter::forward` + `MoeBlock::select_experts` on the same features.
//!
//! The stage records into the stream it is handed and never submits on its own, so a token's
//! submission/fence count is unchanged by construction: this test performs the single
//! `submit_and_wait` itself. No `PrerouterHead::forward*` call is involved on the device path;
//! the host forward below is the reference oracle only.
#![cfg(test)]

use std::{collections::BTreeSet, error::Error, sync::Arc};

use fast_rands::Rand;
use flm_engine::{
    oracle::PrerouterOracle,
    prerouter_device::{DevicePrerouterStage, DevicePrerouterUnsupported},
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{
        MoeBlock,
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_ops::{KernelRegistry, kernels::ExpertHistorySlot};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, TypedBuffer, stream::CommandStream, vulkan::Context};

type TestResult = Result<(), Box<dyn Error>>;

/// Layers of the fixture: layer 0 is dense, layers `1..` are MoE (`TinyModelSpec`).
const TEST_NUM_LAYERS: usize = 4;
/// Seed for the model weights and the prerouter head weights.
const TEST_SEED: u64 = 0x5EED_B001;
/// MLP hidden width of the tiny prerouter heads.
const TEST_PREROUTER_HIDDEN_DIM: usize = 64;
/// Amplitude of the seeded head weights.
const HEAD_WEIGHT_SCALE: f32 = 0.05;
/// Divisor mapping the low 16 bits of a PRNG word to `[0, 1)`.
const PRNG_WORD_RANGE: f32 = 65_536.0;
/// Offset centring `[0, 1)` weights on zero.
const HEAD_WEIGHT_CENTER: f32 = 0.5;
/// Amplitude of the synthetic final hidden state.
const HIDDEN_SCALE: f32 = 0.02;
/// Offset centring the synthetic hidden state on zero.
const HIDDEN_CENTER: i16 = 32;
/// Stride spreading the synthetic routed sets over the experts.
const EXPERT_STRIDE: usize = 7;
/// Consumer layer of a head is the layer after its owner.
const CONSUMER_LAYER_OFFSET: usize = 1;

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

/// Seeded tiny model with one prerouter head on every MoE layer that has a consumer layer.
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

fn synthetic_hidden(hidden_size: usize) -> Result<Vec<f32>, Box<dyn Error>> {
    (0..hidden_size)
        .map(|idx| Ok(HIDDEN_SCALE * f32::from(i16::try_from(idx)? - HIDDEN_CENTER)))
        .collect()
}

/// Deterministic routed set of `layer` for `slot`: `((layer·top_k + k)·STRIDE + slot) mod E`.
fn routed_set(
    layer: usize,
    slot: ExpertHistorySlot,
    top_k: usize,
    num_experts: usize,
) -> Result<Vec<u32>, Box<dyn Error>> {
    (0..top_k)
        .map(|rank| {
            let expert = ((layer * top_k + rank) * EXPERT_STRIDE + slot.index()) % num_experts;
            Ok(u32::try_from(expert)?)
        })
        .collect()
}

fn as_usize(ids: &[u32]) -> Result<Vec<usize>, Box<dyn Error>> {
    ids.iter().map(|&id| Ok(usize::try_from(id)?)).collect()
}

/// Host reference: stacked features → packed `f16` MLP (`prerouter_f16_cpu`) → grouped sigmoid selection.
fn host_predictions(
    model: &Model,
    hidden: &[f32],
    stage: &DevicePrerouterStage,
) -> Result<Vec<BTreeSet<usize>>, Box<dyn Error>> {
    let routing = stage.routing();
    let mut out = Vec::with_capacity(stage.owner_layers().len());
    for &owner in stage.owner_layers() {
        let head = model.layers[owner]
            .prerouter
            .as_ref()
            .ok_or("missing prerouter head for owner")?;
        let cur = as_usize(&routed_set(
            owner,
            ExpertHistorySlot::Current,
            routing.top_k,
            routing.num_experts,
        )?)?;
        let prev = as_usize(&routed_set(
            owner,
            ExpertHistorySlot::Previous,
            routing.top_k,
            routing.num_experts,
        )?)?;
        let feats = PrerouterHead::build_features_with_experts(
            hidden,
            routing.num_experts,
            Some(&cur),
            Some(&prev),
        );
        let mut row = vec![0.0f32; head.num_experts];
        let mut ref_in = flm_ops::kernels::prerouter::PrerouterCpuInputs {
            in_feats: &feats,
            w_init: &head.linear_init.weight,
            w_fc1: &head.fc1.weight,
            w_fc2: &head.fc2.weight,
            feat_dim: head.feat_dim,
            hidden_dim: head.hidden_dim,
            num_experts: head.num_experts,
            out_logits: &mut row,
        };
        flm_ops::kernels::prerouter::prerouter_f16_cpu(&mut ref_in);
        let (indices, _weights) = MoeBlock::select_experts(
            &row,
            None,
            routing.top_k,
            routing.n_group,
            routing.topk_group,
            routing.routed_scaling,
        );
        out.push(indices.into_iter().collect());
    }
    Ok(out)
}

#[test]
fn test_device_batched_prerouter_predictions_match_host_selection() -> TestResult {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let model = build_model_with_heads(Arc::clone(&ctx))?;
    let kernels = KernelRegistry::new(Arc::clone(&ctx))?;
    let stage = DevicePrerouterStage::new(&ctx, &model, &kernels)?;
    let routing = *stage.routing();
    assert!(
        !stage.owner_layers().is_empty(),
        "fixture must own at least one prerouter head"
    );

    for &owner in stage.owner_layers() {
        for slot in [ExpertHistorySlot::Current, ExpertHistorySlot::Previous] {
            let ids = routed_set(owner, slot, routing.top_k, routing.num_experts)?;
            stage.write_expert_history(slot, owner, &ids)?;
        }
    }
    let hidden = synthetic_hidden(model.config.hidden_size)?;
    let hidden_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &hidden)?;

    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    stage.record(&mut cmd, &kernels, &hidden_buf)?;
    cmd.submit_and_wait()?;

    let device = stage.read_predictions()?;
    assert_eq!(
        u64::try_from(device.len() * size_of::<u32>())?,
        stage.prediction_bytes(),
        "prediction block must be num_heads × top_k × 4 B"
    );
    let expected = host_predictions(&model, &hidden, &stage)?;
    assert_eq!(expected.len(), stage.owner_layers().len());
    for ((owner, device_row), expected_set) in stage
        .owner_layers()
        .iter()
        .zip(device.chunks_exact(routing.top_k))
        .zip(&expected)
    {
        let device_set: BTreeSet<usize> = as_usize(device_row)?.into_iter().collect();
        assert_eq!(
            &device_set, expected_set,
            "owner layer {owner}: device prediction differs from host selection"
        );
    }

    let mut oracle = PrerouterOracle::cpu_scalar(None)?;
    stage.stage_predictions(&mut oracle, &device)?;
    for (owner, expected_set) in stage.owner_layers().iter().zip(&expected) {
        let staged = oracle
            .take_prediction(owner + CONSUMER_LAYER_OFFSET)
            .ok_or("staged prediction missing for consumer layer")?;
        let staged_set: BTreeSet<usize> = staged.iter().copied().collect();
        assert_eq!(
            &staged_set, expected_set,
            "owner layer {owner}: staged set differs"
        );
    }
    Ok(())
}

#[test]
fn test_device_batched_prerouter_reports_models_without_heads() -> TestResult {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let config = tiny_config()?;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED,
    );
    let outcome = DevicePrerouterStage::probe(&model, ctx.as_ref());
    assert_eq!(outcome, Err(DevicePrerouterUnsupported::NoHeads));
    Ok(())
}
