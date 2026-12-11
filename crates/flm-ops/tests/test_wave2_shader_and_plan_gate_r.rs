// verification-level: V5
//! Gate R regression tests for Wave 2 `flm-ops` shader and `MatmulPlan` defects:
//! 1. `gqa_prefill` wrong multi-row `gate_offset` & `gqa_prefill_chunk` (`gqa_attend_tiled`)
//!    ignoring `GQA_OUTPUT_GATE_FLAG`.
//! 2. `gqa_qkv_prep` `head_dim = 512` `sh_head[256]` OOB and unwritten rotary tail (`pairs >= 128`).
//! 3. `mla_decode_dsa` injecting `dot_total = 0.0` into online softmax on sentinel/OOB `selected_positions`.
//! 4. `dispatch_matmul_plan` silently dropping `proj_bias` on `Affine8` (`m > 1`), `Mxfp4`, and `Fp8E4m3`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Result, Shape, WeightScheme};
use flm_ops::{
    CpuDevice, GpuTensor, KernelRegistry,
    kernels::{
        attention_gqa::{
            GQA_OUTPUT_GATE_FLAG, GqaParams, compile_gqa_qkv_prep_indirect_kernel,
            get_or_compile_gqa_prefill_chunk_kernel,
        },
        dispatch_kernel_sync,
        gemm::GemmTensors,
        mla::{
            MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
            MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM, MLA_V_HEAD_DIM, MlaParams,
        },
    },
};
use gpu_compute::{ComputeDevice, Dispatch, layout::ShaderType, vulkan::Context};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct PrepPushParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    k_cache_offset: u32,
    v_cache_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
    pad: u32,
}

fn vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = Context::new().map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    Ok(Arc::new(ctx))
}

#[test]
fn test_gate_r_gqa_prefill_and_chunk_output_gate_offset() -> Result<()> {
    let device = vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let chunk_kernel = get_or_compile_gqa_prefill_chunk_kernel(&device, DType::F32)?;

    let seq_len = 2usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;
    let q_elems = seq_len * num_heads * head_dim;

    // Queries [0..q_elems] = 1.0; gates [q_elems..2*q_elems]: row 0 = -50.0 (sigmoid ~ 0.0), row 1 = 0.0 (sigmoid = 0.5).
    let mut in_q_host = vec![1.0_f32; q_elems * 2];
    let row_q_stride = num_heads * head_dim;
    in_q_host[q_elems..q_elems + row_q_stride].fill(-50.0);
    in_q_host[q_elems + row_q_stride..q_elems * 2].fill(0.0);

    let k_host = vec![0.0_f32; seq_len * num_kv_heads * head_dim];
    let v_host = vec![4.0_f32; seq_len * num_kv_heads * head_dim];

    let in_q = GpuTensor::from_f32(Arc::clone(&device), Shape::from([q_elems * 2]), &in_q_host)?;
    let in_k = GpuTensor::from_f32(Arc::clone(&device), Shape::from([k_host.len()]), &k_host)?;
    let in_v = GpuTensor::from_f32(Arc::clone(&device), Shape::from([v_host.len()]), &v_host)?;
    let out_prefill = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([q_elems]))?;
    let out_chunk = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([q_elems]))?;

    let params = GqaParams {
        seq_len: 2,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,
        scale: 0.125,
        softcap: 0.0,
        sliding_window: GQA_OUTPUT_GATE_FLAG,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        registry.gqa_prefill.as_ref(),
        Dispatch::xy(2, 2),
        &[&in_q, &in_k, &in_v, &out_prefill],
        &params,
    )?;
    dispatch_kernel_sync(
        device.as_ref(),
        chunk_kernel.as_ref(),
        Dispatch::xy(2, 2),
        &[&in_q, &in_k, &in_v, &out_chunk],
        &params,
    )?;

    let prefill_vals = out_prefill.read_f32()?;
    let chunk_vals = out_chunk.read_f32()?;
    for (label, vals) in [
        ("gqa_prefill", &prefill_vals),
        ("gqa_prefill_chunk", &chunk_vals),
    ] {
        for &v0 in vals.get(..row_q_stride).expect("row 0 slice") {
            assert!(
                v0.abs() < 1e-4,
                "{label} row 0 must apply gate=-50.0 -> 0.0, got {v0}"
            );
        }
        for &v1 in vals.get(row_q_stride..).expect("row 1 slice") {
            assert!(
                (v1 - 2.0).abs() < 1e-4,
                "{label} row 1 must apply gate=0.0 -> 2.0, got {v1}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_gate_r_gqa_qkv_prep_head_dim_512_full_rotary() -> Result<()> {
    let vk_dev = vulkan_device()?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    let vk_kernel = compile_gqa_qkv_prep_indirect_kernel(vk_dev.as_ref())?;
    let cpu_kernel = compile_gqa_qkv_prep_indirect_kernel(cpu_dev.as_ref())?;

    let head_dim = 512usize;
    let half_rotary = head_dim.div_euclid(2);
    let q_init: Vec<f32> = (0..head_dim)
        .map(|i| 0.25 + f32::from(u16::try_from(i).expect("dim fits u16")) * 0.005)
        .collect();
    let k_init: Vec<f32> = (0..head_dim)
        .map(|i| -0.3 + f32::from(u16::try_from(i).expect("dim fits u16")) * 0.004)
        .collect();
    let v_init = vec![0.75_f32; head_dim];
    let norm_w = vec![1.0_f32; head_dim];
    let inv_freq: Vec<f32> = (0..half_rotary)
        .map(|i| 0.05 + f32::from(u16::try_from(i).expect("pair fits u16")) * 0.002)
        .collect();
    let step_words = [3_u32, 4_u32];
    let cache_words = head_dim * 8;
    let params = PrepPushParams {
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: 512,
        rotary_dim: 512,
        pos: 0,
        k_cache_offset: 0,
        v_cache_offset: 512 * 4,
        flags: 1 | 2 | 4, // Q norm + K norm + NeoX
        q_eps: 1e-6,
        k_eps: 1e-6,
        attn_scaling: 1.0,
        pad: 0,
    };

    let run_on = |dev: &Arc<dyn ComputeDevice>,
                  kernel: &dyn gpu_compute::ComputeKernel|
     -> Result<Vec<f32>> {
        let q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([head_dim]), &q_init)?;
        let k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([head_dim]), &k_init)?;
        let v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([head_dim]), &v_init)?;
        let qw = GpuTensor::from_f32(Arc::clone(dev), Shape::from([head_dim]), &norm_w)?;
        let kw = GpuTensor::from_f32(Arc::clone(dev), Shape::from([head_dim]), &norm_w)?;
        let freq = GpuTensor::from_f32(Arc::clone(dev), Shape::from([half_rotary]), &inv_freq)?;
        let kv = GpuTensor::from_u32(
            Arc::clone(dev),
            Shape::from([cache_words]),
            &vec![0_u32; cache_words],
        )?;
        let step = GpuTensor::from_u32(Arc::clone(dev), Shape::from([2]), &step_words)?;
        dispatch_kernel_sync(
            dev.as_ref(),
            kernel,
            Dispatch::x(3),
            &[&q, &k, &v, &qw, &kw, &freq, &kv, &step],
            &params,
        )?;
        q.read_f32()
    };

    let vk_q = run_on(&vk_dev, vk_kernel.as_ref())?;
    let cpu_q = run_on(&cpu_dev, cpu_kernel.as_ref())?;
    for i in 0..head_dim {
        let diff = (vk_q[i] - cpu_q[i]).abs();
        assert!(
            diff < 1e-4,
            "gqa_qkv_prep head_dim=512 mismatch at dim {i}: vk={} vs cpu={} (diff={diff})",
            vk_q[i],
            cpu_q[i]
        );
    }
    Ok(())
}

#[test]
fn test_gate_r_mla_dsa_sentinel_positions_do_not_corrupt_softmax() -> Result<()> {
    let device = vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    // 1 active head; 4 selected slots where only slot 0 points to t=0 and slots 1..4 are OOB sentinels.
    // Give t=0 a strongly negative attention logit (-6.4) so injecting dot_total=0.0 on invalid slots
    // swamps exp(-6.4) with 3 * exp(0.0) and destroys the output!
    let mut q_host = vec![0.0_f32; MLA_NUM_HEADS * MLA_QK_HEAD_DIM];
    q_host[MLA_QK_NOPE_DIM..MLA_QK_HEAD_DIM].fill(-1.0);

    let mut kv_cache_host = vec![0.0_f32; 2 * MLA_LATENT_CACHE_DIM];
    kv_cache_host[..MLA_KV_LORA_RANK].fill(2.0);
    kv_cache_host[MLA_KV_LORA_RANK..MLA_LATENT_CACHE_DIM].fill(1.0);

    let mut kv_b_host = vec![0.0_f32; MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE * MLA_KV_LORA_RANK];
    let v_row0_start = MLA_QK_NOPE_DIM * MLA_KV_LORA_RANK;
    let inv_rank = 1.0_f32 / 512.0_f32;
    kv_b_host[v_row0_start..v_row0_start + MLA_KV_LORA_RANK].fill(inv_rank);

    let selected = [0_u32, u32::MAX, u32::MAX, u32::MAX];

    let in_q = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([MLA_NUM_HEADS, MLA_QK_HEAD_DIM]),
        &q_host,
    )?;
    let kv_cache = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([2, MLA_LATENT_CACHE_DIM]),
        &kv_cache_host,
    )?;
    let kv_b_proj = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK]),
        &kv_b_host,
    )?;
    let selected_positions = GpuTensor::from_u32(Arc::clone(&device), Shape::from([4]), &selected)?;
    let out_attn = GpuTensor::alloc_f32(
        Arc::clone(&device),
        Shape::from([MLA_NUM_HEADS, MLA_V_HEAD_DIM]),
    )?;

    let mla_params = MlaParams {
        seq_len: 4,
        num_heads: 1,
        scale: 0.1,
    };
    dispatch_kernel_sync(
        device.as_ref(),
        registry.mla_decode_dsa.as_ref(),
        Dispatch::x(1),
        &[&in_q, &kv_cache, &kv_b_proj, &out_attn, &selected_positions],
        &mla_params,
    )?;

    let out = out_attn.read_f32()?;
    assert!(
        (out[0] - 2.0).abs() < 1e-4,
        "sentinel DSA positions must not inject dot_total=0.0 into softmax (expected 2.0, got {})",
        out[0]
    );
    Ok(())
}

#[test]
fn test_gate_r_matmul_plan_preserves_proj_bias_on_affine8_mxfp4_fp8() -> Result<()> {
    let device = vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    let (m, n, k) = (2usize, 16usize, 64usize);
    let k_div_4 = k.div_euclid(4);
    let k_div_8 = k.div_euclid(8);
    let a = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([m, k]),
        &vec![0.0_f32; m * k],
    )?;
    let w_affine8 = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([n, k_div_4]),
        &vec![0_u32; n * k_div_4],
    )?;
    let w_mxfp4 = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([n, k_div_8]),
        &vec![0_u32; n * k_div_8],
    )?;
    let scales_f32 =
        GpuTensor::from_f32(Arc::clone(&device), Shape::from([n, 1]), &vec![1.0_f32; n])?;
    let biases_f32 =
        GpuTensor::from_f32(Arc::clone(&device), Shape::from([n, 1]), &vec![0.0_f32; n])?;
    let scales_mxfp4 = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([n]),
        &vec![0x7F7F_7F7F_u32; n],
    )?;
    let proj_bias = GpuTensor::from_f32(Arc::clone(&device), Shape::from([n]), &vec![42.0_f32; n])?;
    let out_c = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([m, n]))?;

    for (scheme, w_q, scales) in [
        (WeightScheme::Affine8 { group: 64 }, &w_affine8, &scales_f32),
        (WeightScheme::Mxfp4, &w_mxfp4, &scales_mxfp4),
        (WeightScheme::Fp8E4m3 { block: 64 }, &w_affine8, &scales_f32),
    ] {
        out_c.write_f32(&vec![0.0_f32; m * n])?;
        let tensors = GemmTensors {
            a: &a,
            w_q,
            scales,
            biases: &biases_f32,
            out_c: &out_c,
            proj_bias: Some(&proj_bias),
        };
        registry.dispatch_matmul_plan(&tensors, m, n, k, scheme)?;
        let vals = out_c.read_f32()?;
        for (idx, &v) in vals.iter().enumerate() {
            assert!(
                (v - 42.0).abs() < 1e-4,
                "{scheme:?} m={m} dropped proj_bias at index {idx}: expected 42.0, got {v}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_gate_r_affine8_group_32_and_128_vulkan_parity() -> Result<()> {
    let device = vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let (n, k) = (8usize, 128usize);

    let weights: Vec<f32> = (0..(n * k))
        .map(|i| ((f32::from(u16::try_from(i).expect("idx")) * 0.11) - 3.0).sin() * 2.5)
        .collect();
    let proj_bias_host: Vec<f32> = (0..n)
        .map(|r| f32::from(u8::try_from(r).expect("r")) * 0.25 - 0.5)
        .collect();
    let proj_bias_gpu =
        GpuTensor::from_f32(Arc::clone(&device), Shape::from([n]), &proj_bias_host)?;

    for group in [32usize, 128usize] {
        let qmat = flm_quant::quantize_affine8(
            &weights,
            n,
            k,
            group,
            flm_quant::Estimator::RoundToNearest,
        )?;
        let groups_per_row = k.checked_div(group).expect("group > 0");
        let w_gpu = GpuTensor::from_u32(Arc::clone(&device), Shape::from([n, k >> 2]), &qmat.w_q)?;
        let s_gpu = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([n, groups_per_row]),
            &qmat.scales,
        )?;
        let b_gpu = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([n, groups_per_row]),
            &qmat.biases,
        )?;

        for m in [1usize, 2usize] {
            let a_host: Vec<f32> = (0..(m * k))
                .map(|i| ((f32::from(u16::try_from(i).expect("idx")) * 0.07) + 0.3).cos())
                .collect();
            let a_gpu = GpuTensor::from_f32(Arc::clone(&device), Shape::from([m, k]), &a_host)?;
            let out_gpu = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([m, n]))?;
            let tensors = GemmTensors {
                a: &a_gpu,
                w_q: &w_gpu,
                scales: &s_gpu,
                biases: &b_gpu,
                out_c: &out_gpu,
                proj_bias: Some(&proj_bias_gpu),
            };
            registry.dispatch_matmul_plan(&tensors, m, n, k, WeightScheme::Affine8 { group })?;
            let actual = out_gpu.read_f32()?;

            let mut expected = vec![0.0_f32; m * n];
            let shape = flm_quant::QuantizedShape::new(n, k, group);
            for r in 0..m {
                flm_quant::qmv_affine8(
                    &qmat.w_q,
                    &qmat.scales,
                    &qmat.biases,
                    &a_host[r * k..(r + 1) * k],
                    shape,
                    &mut expected[r * n..(r + 1) * n],
                )?;
                for c in 0..n {
                    expected[r * n + c] += proj_bias_host[c];
                }
            }

            for (idx, (&act, &exp)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (act - exp).abs() < 5e-3,
                    "Affine8 group={group} m={m} mismatch at {idx}: actual={act}, expected={exp}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_gate_r_coop_matrix_rejects_bad_subgroup_size_and_op_matrix_rejects_cpu_noop() {
    // 1. CoopMatrixQmmProvider must reject unsupported subgroup_size = 1 (CpuDevice with coop flag forced true)
    let mut bad_caps = flm_ops::device::cpu::CPU_DEVICE_CAPS;
    bad_caps.supports_cooperative_matrix = true;
    bad_caps.subgroup.subgroup_size = 8;
    let bad_sg_dev = CpuDevice::with_caps(bad_caps);
    assert!(
        !flm_ops::CoopMatrixQmmProvider::is_hardware_supported(&bad_sg_dev),
        "CoopMatrixQmmProvider must reject subgroup_size = 8"
    );

    // 2. op_matrix test_op_case must NOT silently return Ok(()) on CpuDevice for ID_QUANTIZE_Q8_1
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_reg = KernelRegistry::new(Arc::clone(&cpu_dev)).expect("cpu registry");
    let q8_case = flm_ops::op_matrix::OP_CASES
        .iter()
        .find(|c| c.kernel_id == flm_ops::kernels::q8_1::ID_QUANTIZE_Q8_1)
        .expect("ID_QUANTIZE_Q8_1 in OP_CASES");
    assert!(
        flm_ops::op_matrix::test_op_case(q8_case, &cpu_reg, cpu_dev.as_ref()).is_err(),
        "test_op_case(ID_QUANTIZE_Q8_1) on CpuDevice must fail loudly, not no-op Ok(())"
    );
}
