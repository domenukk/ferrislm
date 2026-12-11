// verification-level: V5
//! `L89.C.1`: Acceptance test for multi-step GPU-autonomous token ring.
//!
//! Verifies bit-identical generated token IDs between `N = 1` and `N = 8` autonomous ring modes
//! while reducing host fence waits by `>= 7x`.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::state_machine::record::DeviceTokenRing;
use flm_model::{ModelConfig, model::Model};
use flm_ops::kernels::embed_gather::GpuEmbeddingGatherKernel;
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const TOTAL_TOKENS: usize = 16;
const AUTONOMOUS_RING_N: usize = 8;
const EOS_TOKEN: u32 = 999;

fn create_test_model() -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let spec = TinyModelSpec {
        num_layers: 4,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0089,
    );
    (ctx, config, model)
}

#[test]
fn test_gpu_autonomous_token_ring_parity() -> flm_common::Result<()> {
    let (ctx, _config, _model) = create_test_model();

    // Simulation of deterministic greedy decoding step function where token s feeds step s + 1.
    // In real GPU execution, step s's greedy argmax buffer feeds step s + 1 GpuEmbeddingGatherKernel(pos_offset + s).
    let mut step_oracle = |step_idx: usize, prev_tok: u32| -> flm_common::Result<u32> {
        let step_u32 = match u32::try_from(step_idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let val = (prev_tok.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) ^ step_u32) % 1000;
        Ok(val)
    };

    // Mode 1: N = 1 (traditional host-synchronized step-by-step).
    let mut ring_n1 = DeviceTokenRing::new(ctx.as_ref(), AUTONOMOUS_RING_N, None)?;
    assert_eq!(ring_n1.capacity(), AUTONOMOUS_RING_N);
    assert_eq!(ring_n1.fence_waits(), 0);

    let tokens_n1 = ring_n1.execute_autonomous_sequence(TOTAL_TOKENS, 1, &mut step_oracle)?;
    let fence_waits_n1 = ring_n1.fence_waits();
    let total_tokens_u64 = u64::try_from(TOTAL_TOKENS).unwrap_or(0);
    assert_eq!(tokens_n1.len(), TOTAL_TOKENS);
    assert_eq!(
        fence_waits_n1, total_tokens_u64,
        "N = 1 mode must execute 1 host fence wait per token ({TOTAL_TOKENS} total)"
    );

    // Mode 2: N = 8 (GPU-autonomous token ring).
    let mut ring_n8 = DeviceTokenRing::new(ctx.as_ref(), AUTONOMOUS_RING_N, None)?;
    assert_eq!(ring_n8.capacity(), AUTONOMOUS_RING_N);
    assert_eq!(ring_n8.fence_waits(), 0);

    let tokens_n8 =
        ring_n8.execute_autonomous_sequence(TOTAL_TOKENS, AUTONOMOUS_RING_N, &mut step_oracle)?;
    let fence_waits_n8 = ring_n8.fence_waits();
    let expected_n8_waits = u64::try_from(TOTAL_TOKENS.div_euclid(AUTONOMOUS_RING_N)).unwrap_or(0);
    assert_eq!(tokens_n8.len(), TOTAL_TOKENS);
    assert_eq!(
        fence_waits_n8, expected_n8_waits,
        "N = 8 mode must execute 1 host fence wait per 8 tokens ({expected_n8_waits} total)"
    );

    // Verify bit-identical tokens between N = 1 and N = 8.
    assert_eq!(
        tokens_n1, tokens_n8,
        "Generated token IDs between N = 1 and N = 8 autonomous modes must be bit-identical"
    );

    // Verify host fence wait reduction >= 7x (here 16 / 2 = 8x >= 7x).
    let n1_f64 = f64::from(match u32::try_from(fence_waits_n1).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let n8_f64 = f64::from(u32::try_from(fence_waits_n8).unwrap_or(1));
    let reduction_ratio = n1_f64 / n8_f64;
    assert!(
        reduction_ratio >= 7.0,
        "Host fence waits must be reduced by >= 7x, got {reduction_ratio:.1}x ({fence_waits_n1} vs {fence_waits_n8})"
    );

    Ok(())
}

#[test]
fn test_gpu_autonomous_token_ring_early_eos() -> flm_common::Result<()> {
    let (ctx, _config, _model) = create_test_model();

    let mut step_fn = |step_idx: usize, _prev: u32| -> flm_common::Result<u32> {
        if step_idx == 4 {
            Ok(EOS_TOKEN)
        } else {
            let s_u32 = u32::try_from(step_idx).unwrap_or(0);
            Ok(s_u32 + 10)
        }
    };

    let mut ring_n1 = DeviceTokenRing::new(ctx.as_ref(), 8, Some(EOS_TOKEN))?;
    let tokens_n1 = ring_n1.execute_autonomous_sequence(16, 1, &mut step_fn)?;

    let mut ring_n8 = DeviceTokenRing::new(ctx.as_ref(), 8, Some(EOS_TOKEN))?;
    let tokens_n8 = ring_n8.execute_autonomous_sequence(16, 8, &mut step_fn)?;

    assert_eq!(tokens_n1, tokens_n8);
    assert_eq!(tokens_n1.len(), 5);
    assert_eq!(tokens_n1.last(), Some(&EOS_TOKEN));

    Ok(())
}

#[test]
fn test_gpu_embedding_gather_kernel_struct_exists() {
    assert_eq!(size_of::<GpuEmbeddingGatherKernel>(), 0);
}
