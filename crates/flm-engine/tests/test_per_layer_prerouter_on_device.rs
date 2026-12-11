// verification-level: V5
//! Acceptance test for `L100.B.3`: Per-layer prerouter head on device for non-guaranteed layers.
//!
//! Asserts:
//! 1. Per-layer D2H bytes ≤ 96 B (was 6,192 B) when read back together with routing indices.
//! 2. Identical predictions versus the CPU reference head.
//! 3. `rg -n 'capture_gpu_layer_m_in' crates/flm-engine/src` returns 0 matches.
#![cfg(test)]

use std::{
    collections::BTreeSet,
    error::Error,
    mem::size_of,
    path::{Path, PathBuf},
    sync::Arc,
};

use fast_rands::Rand;
use flm_engine::prerouter_device::DevicePrerouterStage;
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

const TEST_NUM_LAYERS: usize = 4;
const TEST_SEED: u64 = 0x5EED_B003;
const TEST_PREROUTER_HIDDEN_DIM: usize = 64;
const HEAD_WEIGHT_SCALE: f32 = 0.05;
const PRNG_WORD_RANGE: f32 = 65_536.0;
const HEAD_WEIGHT_CENTER: f32 = 0.5;
const HIDDEN_SCALE: f32 = 0.02;
const HIDDEN_CENTER: i16 = 32;
const EXPERT_STRIDE: usize = 7;
const CONSUMER_LAYER_OFFSET: usize = 1;
const MAX_ALLOWED_D2H_BYTES: usize = 96;
const OLD_UNOPTIMIZED_D2H_BYTES: usize = 6_192;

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

fn synthetic_m_in(hidden_size: usize) -> Result<Vec<f32>, Box<dyn Error>> {
    (0..hidden_size)
        .map(|idx| Ok(HIDDEN_SCALE * f32::from(i16::try_from(idx)? - HIDDEN_CENTER)))
        .collect()
}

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

#[test]
fn test_per_layer_prerouter_d2h_bytes_and_predictions_match_cpu_head() -> TestResult {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let model = build_model_with_heads(Arc::clone(&ctx))?;
    let kernels = KernelRegistry::new(Arc::clone(&ctx))?;
    let stage = DevicePrerouterStage::new(&ctx, &model, &kernels)?;
    let routing = *stage.routing();

    assert!(
        !stage.owner_layers().is_empty(),
        "fixture must own at least one prerouter head"
    );

    // Initialize previous-token history so the features match the CPU head calculation
    for &owner in stage.owner_layers() {
        let prev_ids = routed_set(
            owner,
            ExpertHistorySlot::Previous,
            routing.top_k,
            routing.num_experts,
        )?;
        stage.write_expert_history(ExpertHistorySlot::Previous, owner, &prev_ids)?;
    }

    let m_in_data = synthetic_m_in(model.config.hidden_size)?;
    let m_in_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &m_in_data)?;

    let top_k = routing.top_k;
    let combined_stride = top_k * 2;
    let combined_d2h_bytes = combined_stride * size_of::<u32>();

    // Assert that the combined readback satisfies the ≤ 96 B requirement
    assert!(
        combined_d2h_bytes <= MAX_ALLOWED_D2H_BYTES,
        "D2H readback bytes {combined_d2h_bytes} exceeds limit of {MAX_ALLOWED_D2H_BYTES} B (was {OLD_UNOPTIMIZED_D2H_BYTES} B)"
    );

    for &owner in stage.owner_layers() {
        let cur_ids = routed_set(
            owner,
            ExpertHistorySlot::Current,
            top_k,
            routing.num_experts,
        )?;
        let prev_ids = routed_set(
            owner,
            ExpertHistorySlot::Previous,
            top_k,
            routing.num_experts,
        )?;

        // Router indices buffer containing routed top-k at 0..top_k and prediction slot at top_k..2*top_k
        let mut router_indices_init = vec![0u32; combined_stride];
        router_indices_init[..top_k].copy_from_slice(&cur_ids);
        let router_indices_buf =
            TypedBuffer::<u32>::storage_from(ctx.as_ref(), &router_indices_init)?;

        let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
        let prediction_byte_offset = u64::try_from(top_k * size_of::<u32>())?;
        stage.record_single_head(
            &mut cmd,
            &kernels,
            owner,
            &m_in_buf,
            &router_indices_buf,
            (&router_indices_buf, prediction_byte_offset),
        )?;
        cmd.submit_and_wait()?;

        // Read back the combined buffer (both routing and prediction together in single D2H transfer)
        let readback = router_indices_buf.read()?;
        assert_eq!(readback.len(), combined_stride);
        let readback_bytes = readback.len() * size_of::<u32>();
        assert!(
            readback_bytes <= MAX_ALLOWED_D2H_BYTES,
            "readback bytes {readback_bytes} must be <= {MAX_ALLOWED_D2H_BYTES}"
        );

        let device_predicted = &readback[top_k..2 * top_k];
        let device_set: BTreeSet<usize> = as_usize(device_predicted)?.into_iter().collect();

        // Exact CPU head forward reference on the same m_in and history
        let head = model.layers[owner]
            .prerouter
            .as_ref()
            .ok_or("missing prerouter head for owner layer")?;
        let cur_usize = as_usize(&cur_ids)?;
        let prev_usize = as_usize(&prev_ids)?;
        let feats = head.build_head_features(&m_in_data, Some(&cur_usize), Some(&prev_usize));
        let mut logits = vec![0.0f32; head.num_experts];
        let mut ref_in = flm_ops::kernels::prerouter::PrerouterCpuInputs {
            in_feats: &feats,
            w_init: &head.linear_init.weight,
            w_fc1: &head.fc1.weight,
            w_fc2: &head.fc2.weight,
            feat_dim: head.feat_dim,
            hidden_dim: head.hidden_dim,
            num_experts: head.num_experts,
            out_logits: &mut logits,
        };
        flm_ops::kernels::prerouter::prerouter_f16_cpu(&mut ref_in);

        let (expected_indices, _) = MoeBlock::select_experts(
            &logits,
            None,
            routing.top_k,
            routing.n_group,
            routing.topk_group,
            routing.routed_scaling,
        );
        let expected_set: BTreeSet<usize> = expected_indices.into_iter().collect();

        assert_eq!(
            device_set, expected_set,
            "owner layer {owner}: device single-head prediction does not match CPU reference"
        );
    }

    Ok(())
}

const ENGINE_SRC_RELATIVE_DIR: &str = "crates/flm-engine/src";
const RETIRED_CAPTURE_SYMBOL: &str = "capture_gpu_layer_m_in";

fn dir_contains_symbol(dir: &Path, symbol: &str) -> Result<bool, Box<dyn Error>> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if dir_contains_symbol(&path, symbol)? {
                return Ok(true);
            }
        } else if let Some(ext) = path.extension()
            && ext == "rs"
        {
            let content = std::fs::read_to_string(&path)?;
            if content.contains(symbol) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[test]
fn test_zero_matches_for_capture_gpu_layer_m_in() -> TestResult {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let target_dir = root.join(ENGINE_SRC_RELATIVE_DIR);
    let found = dir_contains_symbol(&target_dir, RETIRED_CAPTURE_SYMBOL)?;
    assert!(
        !found,
        "Found unexpected matches for capture_gpu_layer_m_in in crates/flm-engine/src"
    );
    Ok(())
}
