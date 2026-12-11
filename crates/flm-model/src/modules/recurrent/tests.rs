//! Unit tests verifying CPU vs. Vulkan/WGPU GPU numerical parity across multi-step sequences for
//! [`Mamba2SsdState::step_token_gpu`], [`Rwkv7State::step_token_gpu`], and [`RecurrentLayerState::step_token_gpu`] (`L172.D.1`).

use fast_rands::RomuDuoJrRand;
use flm_common::Result;
use flm_testkit::{gpu::serial_guard, tolerance::max_abs_diff};

use super::{
    Mamba2LayerWeights, Mamba2SsdState, RecurrentLayerState, Rwkv7ConfigFields, Rwkv7LayerWeights,
    Rwkv7State, build_recurrent_state_from_config_json,
};
use crate::modules::{
    kda::KdaRecurrentState,
    vision_transformer::tests::{for_each_test_registry, seeded_vec},
};

const RECURRENT_PARITY_TOL: f32 = 1.0e-4;
const SEED_MAMBA2_PARITY: u64 = 0x3A3B_A200_7701;
const SEED_RWKV7_PARITY: u64 = 0x20B7_57A7_8802;
const SEED_TRAIT_PARITY: u64 = 0x4DA0_72A1_9903;
const SEED_WIDE_KDA_PARITY: u64 = 0x51C0_DE00_AA04;

fn build_mamba2_weights(
    rng: &mut RomuDuoJrRand,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    conv_kernel: usize,
) -> Mamba2LayerWeights {
    let d_inner = num_heads * head_dim;
    let in_rows = 2 * d_inner + 2 * num_heads * d_state + num_heads;
    Mamba2LayerWeights {
        num_heads,
        head_dim,
        d_state,
        conv_kernel,
        in_proj: seeded_vec(rng, in_rows * d_inner, 0.25),
        conv1d: seeded_vec(rng, d_inner * conv_kernel, 0.3),
        dt_proj: seeded_vec(rng, num_heads * d_inner, 0.2),
        dt_bias: seeded_vec(rng, num_heads, 0.4),
        a_log: seeded_vec(rng, num_heads, 0.3),
        d_skip: seeded_vec(rng, num_heads, 0.15),
        out_proj: seeded_vec(rng, d_inner * d_inner, 0.25),
    }
}

fn build_rwkv7_weights(
    rng: &mut RomuDuoJrRand,
    num_heads: usize,
    head_dim: usize,
    cm_intermediate: usize,
) -> Rwkv7LayerWeights {
    let c = num_heads * head_dim;
    Rwkv7LayerWeights {
        num_heads,
        head_dim,
        cm_intermediate,
        time_decay: seeded_vec(rng, c, 0.4)
            .into_iter()
            .map(|v| -0.6 + v)
            .collect(),
        time_first: seeded_vec(rng, c, 0.2),
        time_mix: seeded_vec(rng, c, 0.25)
            .into_iter()
            .map(|v| 0.5 + v)
            .collect(),
        r_proj: seeded_vec(rng, c * c, 0.25),
        k_proj: seeded_vec(rng, c * c, 0.25),
        v_proj: seeded_vec(rng, c * c, 0.25),
        o_proj: seeded_vec(rng, c * c, 0.25),
        channel_mix_k: seeded_vec(rng, c, 0.25)
            .into_iter()
            .map(|v| 0.5 + v)
            .collect(),
        cm_key_proj: seeded_vec(rng, cm_intermediate * c, 0.3),
        cm_value_proj: seeded_vec(rng, c * cm_intermediate, 0.3),
        cm_receptance_proj: Some(seeded_vec(rng, c * c, 0.25)),
    }
}

#[test]
fn test_mamba2_ssd_step_token_gpu_matches_cpu_multi_step() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_MAMBA2_PARITY);
    let (h, p, n, k, steps) = (4, 8, 16, 5, 6);
    let d_inner = h * p;
    let weights = build_mamba2_weights(&mut rng, h, p, n, k);
    let mut tokens = Vec::with_capacity(steps);
    for _step in 0..steps {
        tokens.push(seeded_vec(&mut rng, d_inner, 0.85));
    }

    let mut cpu_weighted = Mamba2SsdState::from_layer_weights(weights.clone());
    let mut cpu_seeded = Mamba2SsdState::with_conv_kernel(h, p, n, k);
    let mut cpu_weighted_outs = Vec::with_capacity(steps * d_inner);
    let mut cpu_seeded_outs = Vec::with_capacity(steps * d_inner);
    for tok in &tokens {
        let mut ow = vec![0.0_f32; d_inner];
        let mut os = vec![0.0_f32; d_inner];
        cpu_weighted.step_token(tok, &mut ow)?;
        cpu_seeded.step_token(tok, &mut os)?;
        cpu_weighted_outs.extend_from_slice(&ow);
        cpu_seeded_outs.extend_from_slice(&os);
    }

    for_each_test_registry(|dev_name, registry| {
        let mut gpu_weighted = Mamba2SsdState::from_layer_weights(weights.clone());
        let mut gpu_seeded = Mamba2SsdState::with_conv_kernel(h, p, n, k);
        let mut gpu_weighted_outs = Vec::with_capacity(steps * d_inner);
        let mut gpu_seeded_outs = Vec::with_capacity(steps * d_inner);
        for tok in &tokens {
            let mut ow = vec![0.0_f32; d_inner];
            let mut os = vec![0.0_f32; d_inner];
            gpu_weighted.step_token_gpu(registry, tok, &mut ow)?;
            gpu_seeded.step_token_gpu(registry, tok, &mut os)?;
            gpu_weighted_outs.extend_from_slice(&ow);
            gpu_seeded_outs.extend_from_slice(&os);
        }
        let snap_before_sync = gpu_weighted.snapshot_bytes();
        gpu_weighted.sync_from_device()?;
        assert_eq!(snap_before_sync.len(), gpu_weighted.state_bytes());

        let diff_w = max_abs_diff(&cpu_weighted_outs, &gpu_weighted_outs);
        let diff_s = max_abs_diff(&cpu_seeded_outs, &gpu_seeded_outs);
        let diff_state = max_abs_diff(&cpu_weighted.ssm_state, &gpu_weighted.ssm_state);
        assert!(
            diff_w < RECURRENT_PARITY_TOL,
            "[{dev_name}] Mamba2 weighted output diff {diff_w} >= {RECURRENT_PARITY_TOL}",
        );
        assert!(
            diff_s < RECURRENT_PARITY_TOL,
            "[{dev_name}] Mamba2 seeded output diff {diff_s} >= {RECURRENT_PARITY_TOL}",
        );
        assert!(
            diff_state < RECURRENT_PARITY_TOL,
            "[{dev_name}] Mamba2 final SSM state diff {diff_state} >= {RECURRENT_PARITY_TOL}",
        );
        Ok(())
    })
}

#[test]
fn test_rwkv7_step_token_gpu_matches_cpu_multi_step() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_RWKV7_PARITY);
    let (h, d, inter, steps) = (3, 8, 32, 6);
    let channels = h * d;
    let weights = build_rwkv7_weights(&mut rng, h, d, inter);
    let mut tokens = Vec::with_capacity(steps);
    for _step in 0..steps {
        tokens.push(seeded_vec(&mut rng, channels, 0.85));
    }

    let mut cpu_weighted = Rwkv7State::from_layer_weights(weights.clone());
    let mut cpu_seeded = Rwkv7State::new(h, d);
    let mut cpu_weighted_outs = Vec::with_capacity(steps * channels);
    let mut cpu_seeded_outs = Vec::with_capacity(steps * channels);
    for tok in &tokens {
        let mut ow = vec![0.0_f32; channels];
        let mut os = vec![0.0_f32; channels];
        cpu_weighted.step_token(tok, &mut ow)?;
        cpu_seeded.step_token(tok, &mut os)?;
        cpu_weighted_outs.extend_from_slice(&ow);
        cpu_seeded_outs.extend_from_slice(&os);
    }

    for_each_test_registry(|dev_name, registry| {
        let mut gpu_weighted = Rwkv7State::from_layer_weights(weights.clone());
        let mut gpu_seeded = Rwkv7State::new(h, d);
        let mut gpu_weighted_outs = Vec::with_capacity(steps * channels);
        let mut gpu_seeded_outs = Vec::with_capacity(steps * channels);
        for tok in &tokens {
            let mut ow = vec![0.0_f32; channels];
            let mut os = vec![0.0_f32; channels];
            gpu_weighted.step_token_gpu(registry, tok, &mut ow)?;
            gpu_seeded.step_token_gpu(registry, tok, &mut os)?;
            gpu_weighted_outs.extend_from_slice(&ow);
            gpu_seeded_outs.extend_from_slice(&os);
        }
        let snap_before_sync = gpu_weighted.snapshot_bytes();
        gpu_weighted.sync_from_device()?;
        assert_eq!(snap_before_sync.len(), gpu_weighted.state_bytes());

        let diff_w = max_abs_diff(&cpu_weighted_outs, &gpu_weighted_outs);
        let diff_s = max_abs_diff(&cpu_seeded_outs, &gpu_seeded_outs);
        let diff_state = max_abs_diff(&cpu_weighted.wkv_state, &gpu_weighted.wkv_state);
        assert!(
            diff_w < RECURRENT_PARITY_TOL,
            "[{dev_name}] RWKV7 weighted output diff {diff_w} >= {RECURRENT_PARITY_TOL}",
        );
        assert!(
            diff_s < RECURRENT_PARITY_TOL,
            "[{dev_name}] RWKV7 seeded output diff {diff_s} >= {RECURRENT_PARITY_TOL}",
        );
        assert!(
            diff_state < RECURRENT_PARITY_TOL,
            "[{dev_name}] RWKV7 final WKV state diff {diff_state} >= {RECURRENT_PARITY_TOL}",
        );
        Ok(())
    })
}

#[test]
fn test_recurrent_trait_step_chunk_gpu_and_snapshot_restore_parity() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_TRAIT_PARITY);
    let (h, d, seq_len) = (2, 8, 5);
    let dim = h * d;
    let x_chunk = seeded_vec(&mut rng, seq_len * dim, 0.75);

    let mut host_kda: Box<dyn RecurrentLayerState> = Box::new(KdaRecurrentState::with_dim(h, d));
    let mut host_out = vec![0.0_f32; seq_len * dim];
    host_kda.step_chunk(&x_chunk, seq_len, &mut host_out)?;

    let mut rng_wide = RomuDuoJrRand::with_seed(SEED_WIDE_KDA_PARITY);
    let (wide_h, wide_d, wide_seq) = (2, 160, 3);
    let wide_dim = wide_h * wide_d;
    let wide_x = seeded_vec(&mut rng_wide, wide_seq * wide_dim, 0.65);
    let mut host_wide = KdaRecurrentState::with_dim(wide_h, wide_d);
    let mut host_wide_out = vec![0.0_f32; wide_seq * wide_dim];
    host_wide.step_chunk(&wide_x, wide_seq, &mut host_wide_out)?;

    let cfg = Rwkv7ConfigFields::from_json_str(
        r#"{"model_type":"rwkv7","hidden_size":16,"num_attention_heads":2}"#,
    )?;
    let built = build_recurrent_state_from_config_json(None, &cfg)?;
    assert_eq!(built.family_name(), "rwkv7");

    for_each_test_registry(|dev_name, registry| {
        let mut device_kda: Box<dyn RecurrentLayerState> =
            Box::new(KdaRecurrentState::with_dim(h, d));
        let mut device_out = vec![0.0_f32; seq_len * dim];
        device_kda.step_chunk_gpu(registry, &x_chunk, seq_len, &mut device_out)?;
        let diff = max_abs_diff(&host_out, &device_out);
        assert!(
            diff < RECURRENT_PARITY_TOL,
            "[{dev_name}] KdaRecurrentState step_chunk_gpu diff {diff} >= {RECURRENT_PARITY_TOL}",
        );

        let mut dev_wide = KdaRecurrentState::with_dim(wide_h, wide_d);
        let mut dev_wide_out = vec![0.0_f32; wide_seq * wide_dim];
        dev_wide.step_chunk_gpu(registry, &wide_x, wide_seq, &mut dev_wide_out)?;
        let wide_diff = max_abs_diff(&host_wide_out, &dev_wide_out);
        assert!(
            wide_diff < RECURRENT_PARITY_TOL,
            "[{dev_name}] KdaRecurrentState wide head_dim=160 diff {wide_diff} >= {RECURRENT_PARITY_TOL}",
        );

        let mut rwkv = Rwkv7State::new(h, d);
        let mut step0 = vec![0.0_f32; dim];
        rwkv.step_token_gpu(registry, &x_chunk[..dim], &mut step0)?;
        let snap = rwkv.snapshot_bytes();
        let mut step1_a = vec![0.0_f32; dim];
        rwkv.step_token_gpu(registry, &x_chunk[dim..2 * dim], &mut step1_a)?;
        rwkv.restore_bytes(&snap)?;
        let mut step1_b = vec![0.0_f32; dim];
        rwkv.step_token_gpu(registry, &x_chunk[dim..2 * dim], &mut step1_b)?;
        assert!(max_abs_diff(&step1_a, &step1_b) < RECURRENT_PARITY_TOL);
        Ok(())
    })
}
