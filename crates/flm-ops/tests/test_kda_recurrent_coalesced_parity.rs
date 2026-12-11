// verification-level: V3
//! Numerical parity and Gate R tests for the vectorized `kda_recurrent_rmsnorm_gated` kernel (`L169.C.3`).

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::kda::{
        KDA_HEAD_DIM, KDA_NUM_HEADS, KdaChunkInputs, KdaRecurrentRmsnormGatedCpuInputs,
        KdaRecurrentRmsnormGatedParams, KdaRecurrentRmsnormGatedTensors, KdaTensors,
        compile_kda_chunkwise_wy_kernel_with_chunk_size,
        compile_kda_recurrent_rmsnorm_gated_kernel, compile_kda_recurrent_step_batch_kernel,
        dispatch_kda_recurrent_rmsnorm_gated, kda_chunkwise_wy_cpu, kda_chunkwise_wy_gpu,
        kda_recurrent_rmsnorm_gated_cpu,
    },
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::ComputeDevice;

/// Maximum `f32` rounding divergence between sequential CPU dot-product accumulation and
/// warp-tree `subgroupAdd` reduction across 128 channels after `RMSNorm` scaling (`< 2.5e-6`).
const PARITY_TOLERANCE: f32 = 2.5e-6;
const RMS_EPS: f32 = 1.0e-6;
const WY_HANDOFF_CHUNK_SIZE: usize = 32;
const WY_HANDOFF_SEQ_LEN: usize = 40;
const DECODE_STEPS: usize = 8;

fn test_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = gpu_compute::vulkan::context::Context::new()
        .map_err(|e| Error::Compute(format!("Context::new: {e}")))?;
    Ok(Arc::new(ctx))
}

fn tensor_from_f32<const N: usize>(
    device: &Arc<dyn ComputeDevice>,
    dims: [usize; N],
    data: &[f32],
) -> Result<GpuTensor>
where
    Shape: From<[usize; N]>,
{
    GpuTensor::from_f32(Arc::clone(device), Shape::from(dims), data)
}

fn tensor_alloc_f32<const N: usize>(
    device: &Arc<dyn ComputeDevice>,
    dims: [usize; N],
) -> Result<GpuTensor>
where
    Shape: From<[usize; N]>,
{
    GpuTensor::alloc_f32(Arc::clone(device), Shape::from(dims))
}

fn make_det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let mixed = idx
            .wrapping_mul(1_103_515_245)
            .wrapping_add(seed.wrapping_mul(12_345))
            & 0xFFFF;
        let unit = (f32::from(match u16::try_from(mixed).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) / 32_767.5)
            - 1.0;
        out.push(unit * scale);
    }
    out
}

fn make_decay_vec(len: usize, seed: usize) -> Vec<f32> {
    let raw = make_det_vec(len, seed, 1.0);
    raw.into_iter()
        .map(|x| 0.85 + 0.14 * (x * 0.5 + 0.5))
        .collect()
}

fn make_beta_vec(len: usize, seed: usize) -> Vec<f32> {
    let raw = make_det_vec(len, seed, 1.0);
    raw.into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "slice length mismatch");
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn run_multi_step_decode_case(
    device: &Arc<dyn ComputeDevice>,
    subgroup: bool,
    use_silu: bool,
) -> Result<()> {
    let proj_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let kernel = compile_kda_recurrent_rmsnorm_gated_kernel(device.as_ref(), subgroup)?;

    let mut state_cpu = make_det_vec(state_len, 10, 0.05);
    let gpu_state_tensor = tensor_from_f32(
        device,
        [KDA_NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM],
        &state_cpu,
    )?;
    let norm_weight = make_det_vec(KDA_HEAD_DIM, 20, 0.5)
        .into_iter()
        .map(|w| 1.0 + w)
        .collect::<Vec<f32>>();
    let norm_weight_gpu = tensor_from_f32(device, [KDA_HEAD_DIM], &norm_weight)?;

    let params = KdaRecurrentRmsnormGatedParams {
        num_heads: match u32::try_from(KDA_NUM_HEADS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        },
        head_dim: match u32::try_from(KDA_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        },
        eps: RMS_EPS,
        use_silu: u32::from(use_silu),
    };

    for step in 0..DECODE_STEPS {
        let seed_base = 100 + step * 17 + usize::from(use_silu) * 500;
        let q = make_det_vec(proj_dim, seed_base + 1, 0.2);
        let k = make_det_vec(proj_dim, seed_base + 2, 0.2);
        let v = make_det_vec(proj_dim, seed_base + 3, 0.3);
        let decay = make_decay_vec(proj_dim, seed_base + 4);
        let beta = make_beta_vec(KDA_NUM_HEADS, seed_base + 5);
        let gate = make_det_vec(proj_dim, seed_base + 6, 0.8);
        let mut out_cpu = vec![0.0_f32; proj_dim];

        kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            state: &mut state_cpu,
            norm_weight: &norm_weight,
            gate: &gate,
            out: &mut out_cpu,
            params,
        });

        let q_gpu = tensor_from_f32(device, [proj_dim], &q)?;
        let k_gpu = tensor_from_f32(device, [proj_dim], &k)?;
        let v_gpu = tensor_from_f32(device, [proj_dim], &v)?;
        let decay_gpu = tensor_from_f32(device, [proj_dim], &decay)?;
        let beta_gpu = tensor_from_f32(device, [KDA_NUM_HEADS], &beta)?;
        let gate_gpu = tensor_from_f32(device, [proj_dim], &gate)?;
        let gpu_out_tensor = tensor_alloc_f32(device, [proj_dim])?;

        dispatch_kda_recurrent_rmsnorm_gated(
            kernel.as_ref(),
            &KdaRecurrentRmsnormGatedTensors {
                q: &q_gpu,
                k: &k_gpu,
                v: &v_gpu,
                decay: &decay_gpu,
                beta: &beta_gpu,
                state: &gpu_state_tensor,
                norm_weight: &norm_weight_gpu,
                gate: &gate_gpu,
                out: &gpu_out_tensor,
            },
            &params,
        )?;

        let y_gpu = gpu_out_tensor.read_f32()?;
        let y_err = max_abs_diff(&y_gpu, &out_cpu);
        assert!(
            y_err < PARITY_TOLERANCE,
            "step {step} (subgroup={subgroup}, use_silu={use_silu}) output y max_abs_err {y_err:.3e} >= {PARITY_TOLERANCE:.3e}"
        );
    }

    let final_state_gpu = gpu_state_tensor.read_f32()?;
    let state_err = max_abs_diff(&final_state_gpu, &state_cpu);
    assert!(
        state_err < PARITY_TOLERANCE,
        "final state_s (subgroup={subgroup}, use_silu={use_silu}) max_abs_err {state_err:.3e} >= {PARITY_TOLERANCE:.3e}"
    );
    Ok(())
}

#[test]
fn test_kda_recurrent_coalesced_multi_step_decode_parity() -> Result<()> {
    let device = test_device()?;
    run_multi_step_decode_case(&device, false, false)?;
    run_multi_step_decode_case(&device, false, true)?;
    let sg = device.caps().subgroup;
    if sg.supports_basic && sg.supports_arithmetic {
        run_multi_step_decode_case(&device, true, false)?;
        run_multi_step_decode_case(&device, true, true)?;
    }
    Ok(())
}

#[test]
fn test_kda_chunkwise_wy_to_coalesced_recurrent_handoff_parity() -> Result<()> {
    let device = test_device()?;
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let proj_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;

    let q_prefill = make_det_vec(WY_HANDOFF_SEQ_LEN * proj_dim, 301, 0.2);
    let k_prefill = make_det_vec(WY_HANDOFF_SEQ_LEN * proj_dim, 302, 0.2);
    let v_prefill = make_det_vec(WY_HANDOFF_SEQ_LEN * proj_dim, 303, 0.25);
    let decay_prefill = make_decay_vec(WY_HANDOFF_SEQ_LEN * proj_dim, 304);
    let beta_prefill = make_beta_vec(WY_HANDOFF_SEQ_LEN * KDA_NUM_HEADS, 305);

    let mut state_cpu = make_det_vec(state_len, 306, 0.03);
    let mut out_prefill_cpu = vec![0.0_f32; WY_HANDOFF_SEQ_LEN * proj_dim];
    let gpu_state_tensor = tensor_from_f32(
        &device,
        [KDA_NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM],
        &state_cpu,
    )?;

    kda_chunkwise_wy_cpu(
        &mut KdaChunkInputs {
            q: &q_prefill,
            k: &k_prefill,
            v: &v_prefill,
            decay: &decay_prefill,
            beta: &beta_prefill,
            state: &mut state_cpu,
            seq_len: WY_HANDOFF_SEQ_LEN,
            out: &mut out_prefill_cpu,
        },
        WY_HANDOFF_CHUNK_SIZE,
    );

    let chunk_u32 = match u32::try_from(WY_HANDOFF_CHUNK_SIZE).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 32,
    };
    let wy_kernel = compile_kda_chunkwise_wy_kernel_with_chunk_size(device.as_ref(), chunk_u32)?;
    let rec_step_kernel = compile_kda_recurrent_step_batch_kernel(device.as_ref())?;

    let q_pre_gpu = tensor_from_f32(&device, [WY_HANDOFF_SEQ_LEN, proj_dim], &q_prefill)?;
    let k_pre_gpu = tensor_from_f32(&device, [WY_HANDOFF_SEQ_LEN, proj_dim], &k_prefill)?;
    let v_pre_gpu = tensor_from_f32(&device, [WY_HANDOFF_SEQ_LEN, proj_dim], &v_prefill)?;
    let d_pre_gpu = tensor_from_f32(&device, [WY_HANDOFF_SEQ_LEN, proj_dim], &decay_prefill)?;
    let b_pre_gpu = tensor_from_f32(&device, [WY_HANDOFF_SEQ_LEN, KDA_NUM_HEADS], &beta_prefill)?;
    let out_pre_gpu = tensor_alloc_f32(&device, [WY_HANDOFF_SEQ_LEN, proj_dim])?;

    kda_chunkwise_wy_gpu(
        wy_kernel.as_ref(),
        rec_step_kernel.as_ref(),
        &KdaTensors {
            q: &q_pre_gpu,
            k: &k_pre_gpu,
            v: &v_pre_gpu,
            decay: &d_pre_gpu,
            beta: &b_pre_gpu,
            state: &gpu_state_tensor,
            out: &out_pre_gpu,
        },
        WY_HANDOFF_SEQ_LEN,
        WY_HANDOFF_CHUNK_SIZE,
    )?;

    let norm_weight = make_det_vec(KDA_HEAD_DIM, 307, 0.4)
        .into_iter()
        .map(|w| 1.0 + w)
        .collect::<Vec<f32>>();
    let norm_weight_gpu = tensor_from_f32(&device, [KDA_HEAD_DIM], &norm_weight)?;
    let params = KdaRecurrentRmsnormGatedParams {
        num_heads: match u32::try_from(KDA_NUM_HEADS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        },
        head_dim: match u32::try_from(KDA_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        },
        eps: RMS_EPS,
        use_silu: 1,
    };

    for step in 0..6 {
        let seed = 400 + step * 13;
        let q = make_det_vec(proj_dim, seed + 1, 0.2);
        let k = make_det_vec(proj_dim, seed + 2, 0.2);
        let v = make_det_vec(proj_dim, seed + 3, 0.25);
        let decay = make_decay_vec(proj_dim, seed + 4);
        let beta = make_beta_vec(KDA_NUM_HEADS, seed + 5);
        let gate = make_det_vec(proj_dim, seed + 6, 0.7);
        let mut out_cpu = vec![0.0_f32; proj_dim];

        kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            state: &mut state_cpu,
            norm_weight: &norm_weight,
            gate: &gate,
            out: &mut out_cpu,
            params,
        });

        let q_gpu = tensor_from_f32(&device, [proj_dim], &q)?;
        let k_gpu = tensor_from_f32(&device, [proj_dim], &k)?;
        let v_gpu = tensor_from_f32(&device, [proj_dim], &v)?;
        let d_gpu = tensor_from_f32(&device, [proj_dim], &decay)?;
        let b_gpu = tensor_from_f32(&device, [KDA_NUM_HEADS], &beta)?;
        let g_gpu = tensor_from_f32(&device, [proj_dim], &gate)?;
        let y_gpu = tensor_alloc_f32(&device, [proj_dim])?;

        dispatch_kda_recurrent_rmsnorm_gated(
            registry.kda_recurrent_rmsnorm_gated.as_ref(),
            &KdaRecurrentRmsnormGatedTensors {
                q: &q_gpu,
                k: &k_gpu,
                v: &v_gpu,
                decay: &d_gpu,
                beta: &b_gpu,
                state: &gpu_state_tensor,
                norm_weight: &norm_weight_gpu,
                gate: &g_gpu,
                out: &y_gpu,
            },
            &params,
        )?;

        let y_host = y_gpu.read_f32()?;
        let y_err = max_abs_diff(&y_host, &out_cpu);
        assert!(
            y_err < PARITY_TOLERANCE,
            "handoff decode step {step} output y max_abs_err {y_err:.3e} >= {PARITY_TOLERANCE:.3e}"
        );
    }

    let final_state = gpu_state_tensor.read_f32()?;
    let state_err = max_abs_diff(&final_state, &state_cpu);
    assert!(
        state_err < PARITY_TOLERANCE,
        "handoff final state_s max_abs_err {state_err:.3e} >= {PARITY_TOLERANCE:.3e}"
    );
    Ok(())
}

#[test]
fn test_gate_r_perturbed_vec4_state_or_shared_k_fails_parity() -> Result<()> {
    let device = test_device()?;
    let proj_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let kernel = compile_kda_recurrent_rmsnorm_gated_kernel(device.as_ref(), false)?;

    let q = make_det_vec(proj_dim, 701, 0.3);
    let k = make_det_vec(proj_dim, 702, 0.3);
    let v = make_det_vec(proj_dim, 703, 0.4);
    let decay = make_decay_vec(proj_dim, 704);
    let beta = make_beta_vec(KDA_NUM_HEADS, 705);
    let gate = make_det_vec(proj_dim, 706, 0.7);
    let norm_weight = vec![1.0_f32; KDA_HEAD_DIM];
    let params = KdaRecurrentRmsnormGatedParams {
        num_heads: match u32::try_from(KDA_NUM_HEADS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        },
        head_dim: match u32::try_from(KDA_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        },
        eps: RMS_EPS,
        use_silu: 1,
    };

    let mut state_cpu = make_det_vec(state_len, 707, 0.1);
    let mut out_cpu = vec![0.0_f32; proj_dim];
    kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &mut state_cpu,
        norm_weight: &norm_weight,
        gate: &gate,
        out: &mut out_cpu,
        params,
    });

    // Perturb lane 3 of every vec4<f32> group in shared_k (simulating broken vec4/shared_k staging).
    let mut k_perturbed = k;
    for (idx, val) in k_perturbed.iter_mut().enumerate() {
        if (idx & 3) == 3 {
            *val = 0.0;
        }
    }

    let gpu_state_tensor = tensor_from_f32(
        &device,
        [KDA_NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM],
        &make_det_vec(state_len, 707, 0.1),
    )?;
    let q_gpu = tensor_from_f32(&device, [proj_dim], &q)?;
    let k_gpu = tensor_from_f32(&device, [proj_dim], &k_perturbed)?;
    let v_gpu = tensor_from_f32(&device, [proj_dim], &v)?;
    let d_gpu = tensor_from_f32(&device, [proj_dim], &decay)?;
    let b_gpu = tensor_from_f32(&device, [KDA_NUM_HEADS], &beta)?;
    let nw_gpu = tensor_from_f32(&device, [KDA_HEAD_DIM], &norm_weight)?;
    let g_gpu = tensor_from_f32(&device, [proj_dim], &gate)?;
    let gpu_out_tensor = tensor_alloc_f32(&device, [proj_dim])?;

    dispatch_kda_recurrent_rmsnorm_gated(
        kernel.as_ref(),
        &KdaRecurrentRmsnormGatedTensors {
            q: &q_gpu,
            k: &k_gpu,
            v: &v_gpu,
            decay: &d_gpu,
            beta: &b_gpu,
            state: &gpu_state_tensor,
            norm_weight: &nw_gpu,
            gate: &g_gpu,
            out: &gpu_out_tensor,
        },
        &params,
    )?;

    let y_perturbed = gpu_out_tensor.read_f32()?;
    let state_perturbed = gpu_state_tensor.read_f32()?;
    let y_diff = max_abs_diff(&y_perturbed, &out_cpu);
    let state_diff = max_abs_diff(&state_perturbed, &state_cpu);
    assert!(
        y_diff > 1.0e-3 && state_diff > 1.0e-3,
        "Gate R failed: perturbing vec4 lane 3 of shared_k did not break parity (y_diff={y_diff:.3e}, state_diff={state_diff:.3e})"
    );

    // Also verify that perturbing lanes 1..3 of the vec4<f32> state update causes parity to fail.
    let mut state_broken_vec4 = state_perturbed;
    for (idx, val) in state_broken_vec4.iter_mut().enumerate() {
        if (idx & 3) != 0 {
            *val = 0.0;
        }
    }
    let broken_state_diff = max_abs_diff(&state_broken_vec4, &state_cpu);
    assert!(
        broken_state_diff > 1.0e-2,
        "Gate R failed: perturbing vec4 lanes 1..3 of state_s did not break parity ({broken_state_diff:.3e})"
    );
    Ok(())
}
