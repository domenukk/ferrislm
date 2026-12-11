//! Real device execution and CPU-reference parity harness for [`crate::op_matrix::test_op_case`].
//!
//! Every [`crate::op_matrix::OpCase`] in [`crate::op_matrix::OP_CASES`]:
//! 1. Resolves and compiles its concrete [`ComputeKernel`] pipeline on `registry.device` (no
//!    wildcard fallback, no `CpuDevice` stand-in when `registry.device` is a GPU).
//! 2. Dispatches real GPU execution on `registry` and verifies numerical parity against the CPU
//!    reference implementation within `case.tolerance`.

#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use flm_common::{Error, Result, Shape};
use flm_quant::Estimator;
use gpu_compute::{ComputeDevice, Dispatch, kernel::ComputeKernel, layout::ShaderType};

use crate::{
    CpuDevice, GpuTensor,
    kernels::{
        affine8::{
            ID_DEQUANT_AFFINE8, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS, ID_QUANTIZE_AFFINE8,
            dequant_affine8_cpu, dequant_affine8_gpu, qmv_affine8_cpu, qmv_affine8_gpu,
            quantize_affine8_cpu, quantize_affine8_gpu,
        },
        dispatch_kernel_sync,
        elementwise::{
            ElementwiseParams, HIDDEN_CLIP_MAX, ID_ADD, ID_CLIP_NAN_GUARD,
            ID_CLIP_NAN_GUARD_INPLACE, ID_GELU_ERF, ID_GELU_TANH, ID_SILU, ID_SWIGLU, add_cpu,
            add_inplace_gpu, clip_nan_guard_cpu, clip_nan_guard_gpu, clip_nan_guard_inplace_gpu,
            gelu_erf_cpu, gelu_erf_gpu, gelu_tanh_cpu, gelu_tanh_gpu, silu_cpu, silu_gpu,
            swiglu_cpu, swiglu_gpu,
        },
        embed_gather::{
            EmbedGatherCpuInputs, ID_EMBED_GATHER_4BIT, embed_gather_4bit_cpu,
            embed_gather_4bit_gpu,
        },
        gemm::{GemmCpuInputs, GemmTensors, ID_GEMM, ID_GEMM_BIAS, gemm_cpu, gemm_gpu},
        gemm_f32::{GemmF32Spec, GemmLayout, ID_GEMM_F32, gemm_f32_cpu, gemm_f32_gpu},
        gemv_lora::{
            GemvLoraParams, ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, ID_LORA_DOWN_BATCH,
            ID_QMV_LORA_EPILOGUE, ID_RMSNORM_QMV_LORA_EPILOGUE, LoraDownBatchParams,
            QmvLoraEpilogueParams, gemv_lora_a_cpu, gemv_lora_a_sync, gemv_lora_b_add_cpu,
            gemv_lora_b_add_sync, lora_down_batch_cpu,
        },
        kda::{ID_GATE_HEAD, gate_head_cpu},
        norm::{
            ID_FUSED_ADD_RMS_NORM, ID_LAYERNORM, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA,
            ID_RMSNORM_INPLACE, add_rmsnorm_cpu, add_rmsnorm_gpu, layernorm_cpu, layernorm_gpu,
            rmsnorm_cpu, rmsnorm_gated_cpu, rmsnorm_gated_gpu, rmsnorm_gemma_cpu,
            rmsnorm_gemma_gpu, rmsnorm_gpu, rmsnorm_inplace_cpu, rmsnorm_inplace_gpu,
        },
        q8_1::{ID_QUANTIZE_Q8_1, Q8_1_BLOCK_ELEMS, run_quantize_q8_1_gpu},
        qgemm::{
            DequantParams, GatherQmvParams, ID_DEQUANT_4BIT, ID_EMBED_LOOKUP_4BIT,
            ID_GATHER_QMV_4BIT, ID_MMQ, ID_MMQ_BIAS, ID_QMV_4BIT, ID_QMV_4BIT_BIAS, ID_RMSNORM_QMV,
            ID_SWIGLU_DOWN_PROJ, MmqBlockFormat, QmvTensors, RmsnormQmvParams,
            SwigluDownProjParams, mmq_gpu, qmv_bias_gpu, qmv_gpu,
        },
        quantize::{ID_QUANTIZE_AFFINE4, quantize_affine4_cpu, quantize_affine4_gpu},
        sampling::{
            ID_GATHER_QMM_SMALL_M, ID_QMM_SMALL_M, gather_qmm_small_m_gpu, qmm_small_m_gpu,
        },
    },
    op_matrix::{OpCase, verify_parity_slice},
    registry::KernelRegistry,
};

mod moe_vision;
mod sequence;
use moe_vision::eval_moe_vision_and_sampling;
use sequence::eval_sequence_attention;

pub(super) const NORM_EPS: f32 = 1e-5;
const TEST_CLIP_POS: f32 = 1525.5;
const TEST_CLIP_NEG: f32 = -1840.25;
const TEST_CLIP_FIRES: u32 = 3;

pub(super) fn cpu_ref_registry() -> Result<&'static KernelRegistry> {
    static CPU_REG: OnceLock<KernelRegistry> = OnceLock::new();
    if let Some(reg) = CPU_REG.get() {
        return Ok(reg);
    }
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let reg = KernelRegistry::new(dev)?;
    match CPU_REG.set(reg) {
        Ok(()) => {}
        Err(_existing) => tracing::debug!("CPU reference registry initialized concurrently"),
    }
    CPU_REG
        .get()
        .ok_or_else(|| Error::Compute("CPU reference registry init failed".to_owned()))
}

pub(super) fn synth_f32(len: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|idx| {
            let step = f32::from(((idx * 7 + 3) % 29).to_le_bytes()[0]);
            (step - 14.0) * scale + bias
        })
        .collect()
}

fn synth_w_q(words: usize) -> Vec<u32> {
    (0..words)
        .map(|idx| {
            let [b0, b1, b2, b3, ..] = (idx as u64).to_le_bytes();
            let idx_u32 = u32::from_le_bytes([b0, b1, b2, b3]);
            0x3579_BDF1_u32.wrapping_add(idx_u32.wrapping_mul(0x0102_0304))
        })
        .collect()
}

pub(super) fn dual_f32_out<P: ShaderType>(
    case: &OpCase,
    (gpu_kernel, gpu_dev, cpu_kernel): (
        &dyn ComputeKernel,
        &Arc<dyn ComputeDevice>,
        &dyn ComputeKernel,
    ),
    grid: Dispatch,
    inputs: &[&[f32]],
    u32_inputs: &[(usize, &[u32])],
    out_len: usize,
    params: &P,
) -> Result<()> {
    let run_one = |dev: &Arc<dyn ComputeDevice>, kernel: &dyn ComputeKernel| -> Result<Vec<f32>> {
        let mut tensors: Vec<GpuTensor> = Vec::with_capacity(inputs.len() + u32_inputs.len() + 1);
        let mut f_iter = inputs.iter();
        let total_slots = inputs.len() + u32_inputs.len();
        for slot in 0..total_slots {
            if let Some((_, u_slice)) = u32_inputs.iter().find(|(pos, _)| *pos == slot) {
                tensors.push(GpuTensor::from_u32(
                    Arc::clone(dev),
                    Shape::from([u_slice.len()]),
                    u_slice,
                )?);
            } else if let Some(f_slice) = f_iter.next() {
                tensors.push(GpuTensor::from_f32(
                    Arc::clone(dev),
                    Shape::from([f_slice.len()]),
                    f_slice,
                )?);
            }
        }
        let zeros = vec![0.0_f32; out_len];
        let out = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_len]), &zeros)?;
        tensors.push(out);
        let mut refs: Vec<&dyn gpu_compute::Binding> = Vec::with_capacity(tensors.len());
        for tensor in &tensors {
            let binding_ref: &dyn gpu_compute::Binding = tensor;
            refs.push(binding_ref);
        }
        dispatch_kernel_sync(dev.as_ref(), kernel, grid, &refs, params)?;
        tensors
            .last()
            .ok_or_else(|| Error::Compute("missing output tensor".to_owned()))?
            .read_f32()
    };
    let cpu_reg = cpu_ref_registry()?;
    let gpu_out = run_one(gpu_dev, gpu_kernel)?;
    let cpu_out = run_one(&cpu_reg.device, cpu_kernel)?;
    verify_parity_slice(case.variant, &gpu_out, &cpu_out, case.tolerance)
}

fn eval_elementwise_and_norm(
    case: &OpCase,
    registry: &KernelRegistry,
    input: &[f32],
) -> Result<bool> {
    let dev = &registry.device;
    let num_elems = input.len();
    let rhs_vec = synth_f32(num_elems, 0.04, 0.5);
    let weight_vec = synth_f32(num_elems, 0.03, 1.0);
    let id = case.kernel_id;

    if id == ID_ADD {
        let mut cpu_out = vec![0.0_f32; num_elems];
        add_cpu(input, &rhs_vec, &mut cpu_out);
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), &rhs_vec)?;
        add_inplace_gpu(registry.add.as_ref(), &gpu_a, &gpu_b)?;
        verify_parity_slice(case.variant, &gpu_b.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_SILU || id == ID_GELU_ERF || id == ID_GELU_TANH {
        if id == ID_GELU_ERF || id == ID_GELU_TANH {
            registry.try_get_lazy_pipeline(id)?;
        }
        let cpu_out: Vec<f32> = input
            .iter()
            .map(|&val| {
                if id == ID_SILU {
                    silu_cpu(val)
                } else if id == ID_GELU_ERF {
                    gelu_erf_cpu(val)
                } else {
                    gelu_tanh_cpu(val)
                }
            })
            .collect();
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
        if id == ID_SILU {
            silu_gpu(registry.silu.as_ref(), &gpu_x, &gpu_y)?;
        } else if id == ID_GELU_ERF {
            gelu_erf_gpu(registry.gelu_erf.as_ref(), &gpu_x, &gpu_y)?;
        } else {
            gelu_tanh_gpu(registry.gelu_tanh.as_ref(), &gpu_x, &gpu_y)?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_SWIGLU {
        let mut cpu_out = vec![0.0_f32; num_elems];
        swiglu_cpu(input, &rhs_vec, &mut cpu_out);
        let gpu_gate = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_up = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), &rhs_vec)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
        swiglu_gpu(registry.swiglu.as_ref(), &gpu_gate, &gpu_up, &gpu_y)?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_CLIP_NAN_GUARD || id == ID_CLIP_NAN_GUARD_INPLACE {
        let mut test_in = input.to_vec();
        if num_elems >= 4 {
            let idx_pos = num_elems.div_euclid(3);
            let idx_neg = (num_elems * 2).div_euclid(3);
            if let Some(slot) = test_in.get_mut(0) {
                *slot = f32::NAN;
            }
            if let Some(slot) = test_in.get_mut(idx_pos) {
                *slot = TEST_CLIP_POS;
            }
            if let Some(slot) = test_in.get_mut(idx_neg) {
                *slot = TEST_CLIP_NEG;
            }
        }
        let mut cpu_out = test_in.clone();
        clip_nan_guard_cpu(&mut cpu_out, HIDDEN_CLIP_MAX);
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), &test_in)?;
        let gpu_ctr = GpuTensor::from_u32(Arc::clone(dev), Shape::from([1]), &[0_u32])?;
        let gpu_out = if id == ID_CLIP_NAN_GUARD_INPLACE {
            clip_nan_guard_inplace_gpu(
                registry.clip_nan_guard_inplace.as_ref(),
                &gpu_x,
                &gpu_ctr,
                HIDDEN_CLIP_MAX,
            )?;
            gpu_x.read_f32()?
        } else {
            let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
            clip_nan_guard_gpu(
                registry.clip_nan_guard.as_ref(),
                &gpu_x,
                &gpu_y,
                &gpu_ctr,
                HIDDEN_CLIP_MAX,
            )?;
            gpu_y.read_f32()?
        };
        if num_elems >= 4 && gpu_ctr.read_u32()?.first().copied() != Some(TEST_CLIP_FIRES) {
            return Err(Error::Compute(format!(
                "{}: clip fire counter mismatch",
                case.variant
            )));
        }
        verify_parity_slice(case.variant, &gpu_out, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    eval_norms(case, registry, input, &rhs_vec, &weight_vec)
}

fn eval_norms(
    case: &OpCase,
    registry: &KernelRegistry,
    input: &[f32],
    rhs_vec: &[f32],
    weight_vec: &[f32],
) -> Result<bool> {
    let dev = &registry.device;
    let num_elems = input.len();
    let id = case.kernel_id;
    if id == ID_RMSNORM || id == ID_RMSNORM_INPLACE || id == ID_RMSNORM_GEMMA {
        let mut cpu_out = input.to_vec();
        if id == ID_RMSNORM_GEMMA {
            rmsnorm_gemma_cpu(input, weight_vec, NORM_EPS, &mut cpu_out);
        } else if id == ID_RMSNORM_INPLACE {
            rmsnorm_inplace_cpu(&mut cpu_out, weight_vec, NORM_EPS);
        } else {
            rmsnorm_cpu(input, weight_vec, NORM_EPS, &mut cpu_out);
        }
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), weight_vec)?;
        let gpu_out = if id == ID_RMSNORM_INPLACE {
            rmsnorm_inplace_gpu(registry.rmsnorm_inplace.as_ref(), &gpu_x, &gpu_w, NORM_EPS)?;
            gpu_x.read_f32()?
        } else {
            let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
            if id == ID_RMSNORM_GEMMA {
                rmsnorm_gemma_gpu(
                    registry.rmsnorm_gemma.as_ref(),
                    &gpu_x,
                    &gpu_w,
                    &gpu_y,
                    NORM_EPS,
                )?;
            } else {
                rmsnorm_gpu(registry.rmsnorm.as_ref(), &gpu_x, &gpu_w, &gpu_y, NORM_EPS)?;
            }
            gpu_y.read_f32()?
        };
        verify_parity_slice(case.variant, &gpu_out, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_FUSED_ADD_RMS_NORM {
        let mut res_cpu = rhs_vec.to_vec();
        let mut out_cpu = vec![0.0_f32; num_elems];
        add_rmsnorm_cpu(
            &mut res_cpu,
            input,
            None,
            weight_vec,
            NORM_EPS,
            &mut out_cpu,
        );
        let gpu_res = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), rhs_vec)?;
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), weight_vec)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
        add_rmsnorm_gpu(
            registry.fused_add_rms_norm.as_ref(),
            &gpu_res,
            &gpu_x,
            None,
            &gpu_w,
            &gpu_y,
            NORM_EPS,
        )?;
        verify_parity_slice(case.variant, &gpu_res.read_f32()?, &res_cpu, case.tolerance)?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &out_cpu, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_RMSNORM_GATED {
        let mut cpu_out = vec![0.0_f32; num_elems];
        rmsnorm_gated_cpu(input, weight_vec, rhs_vec, NORM_EPS, &mut cpu_out);
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), weight_vec)?;
        let gpu_g = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), rhs_vec)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
        rmsnorm_gated_gpu(
            registry.rmsnorm_gated.as_ref(),
            &gpu_x,
            &gpu_w,
            &gpu_g,
            &gpu_y,
            NORM_EPS,
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_LAYERNORM {
        let mut cpu_out = vec![0.0_f32; num_elems];
        layernorm_cpu(input, weight_vec, rhs_vec, NORM_EPS, &mut cpu_out);
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), input)?;
        let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), weight_vec)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([num_elems]), rhs_vec)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_elems]))?;
        layernorm_gpu(
            registry.layernorm.as_ref(),
            &gpu_x,
            &gpu_w,
            &gpu_b,
            &gpu_y,
            NORM_EPS,
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_GATE_HEAD {
        let gate = synth_f32(4, 0.4, 0.1);
        let base = synth_f32(128, 0.1, 0.25);
        let mut cpu_out = base.clone();
        gate_head_cpu(&gate, &mut cpu_out, 32);
        let gpu_g = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4]), &gate)?;
        let gpu_y = GpuTensor::from_f32(Arc::clone(dev), Shape::from([128]), &base)?;
        let params = ElementwiseParams {
            num_elements: 128,
            alpha: 32.0,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.gate_head.as_ref(),
            Dispatch::x(1),
            &[&gpu_g, &gpu_y],
            &params,
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    Ok(false)
}

fn eval_quant_and_lora(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let cpu_reg = cpu_ref_registry()?;
    let id = case.kernel_id;
    let (out_dim, in_dim) = (16usize, 64usize);
    let act_x = synth_f32(in_dim, 0.05, 0.02);
    let w_q = synth_w_q(out_dim * 8);
    let scales = synth_f32(out_dim, 0.01, 0.05);
    let biases = synth_f32(out_dim, 0.01, -0.03);
    let pbias = synth_f32(out_dim, 0.03, 0.2);

    if id == ID_QMV_4BIT || id == ID_QMV_4BIT_BIAS {
        let mut cpu_out = vec![0.0_f32; out_dim];
        gemm_cpu(&mut GemmCpuInputs {
            a: &act_x,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: (id == ID_QMV_4BIT_BIAS).then_some(pbias.as_slice()),
            m: 1,
            n: out_dim,
            k: in_dim,
            out_c: &mut cpu_out,
        })?;
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), &act_x)?;
        let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([out_dim, 8]), &w_q)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &scales)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &biases)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim]))?;
        let qmv_t = QmvTensors {
            x: &gpu_x,
            w_q: &gpu_w,
            scales: &gpu_s,
            biases: &gpu_b,
            out: &gpu_y,
        };
        if id == ID_QMV_4BIT_BIAS {
            let proj_bias_gpu =
                GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim]), &pbias)?;
            qmv_bias_gpu(
                registry.qmv_4bit_bias.as_ref(),
                &qmv_t,
                &proj_bias_gpu,
                out_dim,
                in_dim,
            )?;
        } else {
            qmv_gpu(registry.qmv_4bit.as_ref(), &qmv_t, out_dim, in_dim)?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_GATHER_QMV_4BIT {
        let params = GatherQmvParams {
            out_features: 16,
            in_features: 64,
            top_k: 2,
            num_experts: 2,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: 0,
            window_slot_count: 2,
            overflow_slot_idx: 2,
        };
        let w2 = synth_w_q(2 * out_dim * 8);
        let s2 = synth_f32(2 * out_dim, 0.01, 0.04);
        let b2 = synth_f32(2 * out_dim, 0.01, -0.02);
        dual_f32_out(
            case,
            (
                registry.gather_qmv_4bit.as_ref(),
                dev,
                cpu_reg.gather_qmv_4bit.as_ref(),
            ),
            Dispatch::xy(16, 2),
            &[&act_x, &s2, &b2],
            &[(1, &[0_u32, 1_u32]), (2, &w2)],
            32,
            &params,
        )?;
        return Ok(true);
    }
    if id == ID_DEQUANT_4BIT {
        let params = DequantParams {
            total_elements: 1024,
            in_features: 64,
        };
        dual_f32_out(
            case,
            (
                registry.dequant_4bit.as_ref(),
                dev,
                cpu_reg.dequant_4bit.as_ref(),
            ),
            Dispatch::x(4),
            &[&scales, &biases],
            &[(0, &w_q)],
            1024,
            &params,
        )?;
        return Ok(true);
    }
    if id == ID_DEQUANT_AFFINE8
        || id == ID_QMV_AFFINE8
        || id == ID_QMV_AFFINE8_BIAS
        || id == ID_QUANTIZE_AFFINE8
    {
        return eval_affine8_case(
            case,
            registry,
            (out_dim, in_dim),
            (&act_x, &scales, &biases, &pbias),
        );
    }
    eval_embed_and_fused_qmv(case, registry)
}

fn eval_affine8_case(
    case: &OpCase,
    registry: &KernelRegistry,
    (out_dim, in_dim): (usize, usize),
    (act_x, scales, biases, pbias): (&[f32], &[f32], &[f32], &[f32]),
) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    let w8 = synth_w_q(out_dim * 16);
    if id == ID_QUANTIZE_AFFINE8 {
        let mat = synth_f32(out_dim * in_dim, 0.08, 0.01);
        let cpu_q = quantize_affine8_cpu(&mat, out_dim, in_dim, Estimator::RoundToNearest)?;
        let gpu_in = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, in_dim]), &mat)?;
        let gpu_w = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([out_dim, 16]))?;
        let gpu_s = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim, 1]))?;
        let gpu_b = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim, 1]))?;
        quantize_affine8_gpu(
            registry.quantize_affine8.as_ref(),
            &gpu_in,
            &gpu_w,
            &gpu_s,
            &gpu_b,
            (out_dim, in_dim),
            Estimator::RoundToNearest,
        )?;
        let (scales_host, biases_host, words_host) =
            (gpu_s.read_f32()?, gpu_b.read_f32()?, gpu_w.read_u32()?);
        verify_parity_slice(case.variant, &scales_host, &cpu_q.scales, case.tolerance)?;
        verify_parity_slice(case.variant, &biases_host, &cpu_q.biases, case.tolerance)?;
        let (mut gpu_deq, mut cpu_deq) = (
            vec![0.0_f32; out_dim * in_dim],
            vec![0.0_f32; out_dim * in_dim],
        );
        dequant_affine8_cpu(
            &words_host,
            &scales_host,
            &biases_host,
            &mut gpu_deq,
            out_dim,
            in_dim,
        )?;
        dequant_affine8_cpu(
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            &mut cpu_deq,
            out_dim,
            in_dim,
        )?;
        verify_parity_slice(case.variant, &gpu_deq, &cpu_deq, case.tolerance)?;
        return Ok(true);
    }
    let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([out_dim, 16]), &w8)?;
    let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), scales)?;
    let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), biases)?;
    if id == ID_DEQUANT_AFFINE8 {
        let mut cpu_out = vec![0.0_f32; out_dim * in_dim];
        dequant_affine8_cpu(&w8, scales, biases, &mut cpu_out, out_dim, in_dim)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim, in_dim]))?;
        dequant_affine8_gpu(
            registry.dequant_affine8.as_ref(),
            &gpu_w,
            &gpu_s,
            &gpu_b,
            &gpu_y,
            out_dim,
            in_dim,
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
    } else {
        let mut cpu_out = vec![0.0_f32; out_dim];
        qmv_affine8_cpu(act_x, &w8, scales, biases, &mut cpu_out, out_dim, in_dim)?;
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), act_x)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim]))?;
        let proj_bias_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim]), pbias)?;
        let bias_opt = if id == ID_QMV_AFFINE8_BIAS {
            for (dst, &b_val) in cpu_out.iter_mut().zip(pbias) {
                *dst += b_val;
            }
            Some(&proj_bias_gpu)
        } else {
            None
        };
        let kern = if id == ID_QMV_AFFINE8_BIAS {
            registry.qmv_affine8_bias.as_ref()
        } else {
            registry.qmv_affine8.as_ref()
        };
        qmv_affine8_gpu(
            kern,
            &gpu_x,
            (&gpu_w, &gpu_s, &gpu_b),
            &gpu_y,
            bias_opt,
            (out_dim, in_dim),
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
    }
    Ok(true)
}

fn eval_embed_and_fused_qmv(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let cpu_reg = cpu_ref_registry()?;
    let id = case.kernel_id;
    let (out_dim, in_dim) = (16usize, 64usize);
    let act_x = synth_f32(in_dim, 0.05, 0.02);
    let w_q = synth_w_q(out_dim * 8);
    let scales = synth_f32(out_dim, 0.01, 0.05);
    let biases = synth_f32(out_dim, 0.01, -0.03);
    if id == ID_QUANTIZE_AFFINE4 {
        let mat = synth_f32(out_dim * in_dim, 0.08, 0.01);
        let cpu_q = quantize_affine4_cpu(&mat, out_dim, in_dim, Estimator::RoundToNearest)?;
        let gpu_in = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, in_dim]), &mat)?;
        let gpu_w = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([out_dim, 8]))?;
        let gpu_s = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim, 1]))?;
        let gpu_b = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim, 1]))?;
        quantize_affine4_gpu(
            registry.quantize_affine4.as_ref(),
            &gpu_in,
            &gpu_w,
            &gpu_s,
            &gpu_b,
            (out_dim, in_dim),
            Estimator::RoundToNearest,
        )?;
        let (scales_host, biases_host, words_host) =
            (gpu_s.read_f32()?, gpu_b.read_f32()?, gpu_w.read_u32()?);
        verify_parity_slice(case.variant, &scales_host, &cpu_q.scales, case.tolerance)?;
        verify_parity_slice(case.variant, &biases_host, &cpu_q.biases, case.tolerance)?;
        let gpu_deq = flm_quant::dequant(
            &words_host,
            &scales_host,
            &biases_host,
            out_dim,
            in_dim,
            flm_quant::GROUP_SIZE,
        )?;
        let cpu_deq = flm_quant::dequant(
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            out_dim,
            in_dim,
            flm_quant::GROUP_SIZE,
        )?;
        verify_parity_slice(case.variant, &gpu_deq, &cpu_deq, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_EMBED_LOOKUP_4BIT {
        let params = DequantParams {
            total_elements: 1,
            in_features: 128,
        };
        let w_emb = synth_w_q(4 * 16);
        let s_emb = synth_f32(4 * 2, 0.01, 0.05);
        let b_emb = synth_f32(4 * 2, 0.01, -0.02);
        dual_f32_out(
            case,
            (
                registry.embed_lookup_4bit.as_ref(),
                dev,
                cpu_reg.embed_lookup_4bit.as_ref(),
            ),
            Dispatch::x(1),
            &[&s_emb, &b_emb],
            &[(0, &w_emb)],
            128,
            &params,
        )?;
        return Ok(true);
    }
    if id == ID_EMBED_GATHER_4BIT {
        let w_emb = synth_w_q(4 * 16);
        let s_emb = synth_f32(4 * 2, 0.01, 0.05);
        let b_emb = synth_f32(4 * 2, 0.01, -0.02);
        let s_bf16: Vec<u16> = s_emb
            .iter()
            .map(|&val| half::bf16::from_f32(val).to_bits())
            .collect();
        let b_bf16: Vec<u16> = b_emb
            .iter()
            .map(|&val| half::bf16::from_f32(val).to_bits())
            .collect();
        let s_exact: Vec<f32> = s_bf16
            .iter()
            .map(|&bits| f32::from(half::bf16::from_bits(bits)))
            .collect();
        let b_exact: Vec<f32> = b_bf16
            .iter()
            .map(|&bits| f32::from(half::bf16::from_bits(bits)))
            .collect();
        let toks = [1_u32, 2_u32];
        let mut cpu_out = vec![0.0_f32; 256];
        embed_gather_4bit_cpu(&mut EmbedGatherCpuInputs {
            tokens: &toks,
            positions: None,
            w_q: &w_emb,
            scales: &s_exact,
            biases: &b_exact,
            vocab_size: 4,
            hidden_dim: 128,
            out: &mut cpu_out,
        })?;
        let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([4, 16]), &w_emb)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 2]), &s_exact)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 2]), &b_exact)?;
        let gpu_t = GpuTensor::from_u32(Arc::clone(dev), Shape::from([2]), &toks)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([2, 128]))?;
        embed_gather_4bit_gpu(
            registry.embed_gather_4bit.as_ref(),
            &gpu_t,
            None,
            (&gpu_w, &gpu_s, &gpu_b),
            &gpu_y,
            (2, 128, 4),
        )?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_RMSNORM_QMV {
        let norm_w = synth_f32(in_dim, 0.03, 1.0);
        let params = RmsnormQmvParams {
            out_features: 16,
            in_features: 64,
            eps: NORM_EPS,
        };
        dual_f32_out(
            case,
            (
                registry.rmsnorm_qmv.as_ref(),
                dev,
                cpu_reg.rmsnorm_qmv.as_ref(),
            ),
            Dispatch::x(16),
            &[&act_x, &norm_w, &scales, &biases],
            &[(2, &w_q)],
            16,
            &params,
        )?;
        return Ok(true);
    }
    if id == ID_SWIGLU_DOWN_PROJ {
        let up_vec = synth_f32(in_dim, 0.04, 0.2);
        let params = SwigluDownProjParams {
            out_features: 16,
            in_features: 64,
            num_experts: 1,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: 0,
            window_slot_count: 1,
            overflow_slot_idx: 1,
            swiglu_limit: 0.0,
            reserved_align: 0,
        };
        dual_f32_out(
            case,
            (
                registry.swiglu_down_proj.as_ref(),
                dev,
                cpu_reg.swiglu_down_proj.as_ref(),
            ),
            Dispatch::x(16),
            &[&act_x, &up_vec, &scales, &biases],
            &[(2, &[0_u32]), (3, &w_q)],
            16,
            &params,
        )?;
        return Ok(true);
    }
    eval_gemm_and_mmq(case, registry)
}

fn eval_gemm_and_mmq(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    let (out_dim, in_dim) = (16usize, 64usize);
    let act_x = synth_f32(in_dim, 0.05, 0.02);
    let w_q = synth_w_q(out_dim * 8);
    let scales = synth_f32(out_dim, 0.01, 0.05);
    let biases = synth_f32(out_dim, 0.01, -0.03);
    let pbias = synth_f32(out_dim, 0.03, 0.2);
    if id == ID_GEMM
        || id == ID_GEMM_BIAS
        || id == ID_MMQ
        || id == ID_MMQ_BIAS
        || id == ID_QMM_SMALL_M
    {
        let rows_m = 8usize;
        let act_mat = synth_f32(rows_m * in_dim, 0.05, 0.01);
        let with_bias = id == ID_GEMM_BIAS || id == ID_MMQ_BIAS;
        let mut cpu_out = vec![0.0_f32; rows_m * out_dim];
        let mut gemm_in = GemmCpuInputs {
            a: &act_mat,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: with_bias.then_some(pbias.as_slice()),
            m: rows_m,
            n: out_dim,
            k: in_dim,
            out_c: &mut cpu_out,
        };
        if id == ID_MMQ || id == ID_MMQ_BIAS {
            crate::registry::mmq_cpu(&mut gemm_in, MmqBlockFormat::Affine4)?;
        } else {
            gemm_cpu(&mut gemm_in)?;
        }
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rows_m, in_dim]), &act_mat)?;
        let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([out_dim, 8]), &w_q)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &scales)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &biases)?;
        let proj_bias_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim]), &pbias)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([rows_m, out_dim]))?;
        let gemm_t = GemmTensors {
            a: &gpu_a,
            w_q: &gpu_w,
            scales: &gpu_s,
            biases: &gpu_b,
            out_c: &gpu_y,
            proj_bias: with_bias.then_some(&proj_bias_gpu),
        };
        if id == ID_MMQ || id == ID_MMQ_BIAS {
            registry.try_get_lazy_pipeline(id)?;
            registry.try_get_lazy_pipeline(ID_QUANTIZE_Q8_1)?;
            let kern = if with_bias {
                registry.mmq_4bit_bias.as_ref()
            } else {
                registry.mmq_4bit.as_ref()
            };
            mmq_gpu(
                kern,
                registry.quantize_q8_1.as_ref(),
                &gemm_t,
                rows_m,
                out_dim,
                in_dim,
                MmqBlockFormat::Affine4,
            )?;
        } else if id == ID_QMM_SMALL_M {
            let kern = registry.qmm_small_m_variant(8, 64)?;
            qmm_small_m_gpu(
                kern.as_ref(),
                &gpu_a,
                (&gpu_w, &gpu_s, &gpu_b),
                &gpu_y,
                (8, 16, 64),
            )?;
        } else {
            let kern = if with_bias {
                registry.gemm_4bit_bias.as_ref()
            } else {
                registry.gemm_4bit.as_ref()
            };
            gemm_gpu(kern, &gemm_t, rows_m, out_dim, in_dim)?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_GATHER_QMM_SMALL_M {
        if dev.as_any().is::<CpuDevice>() {
            return Err(Error::Compute(
                "gather_qmm_small_m OpCase requires a real GPU device, not CpuDevice".to_owned(),
            ));
        }
        let kern = registry.gather_qmm_small_m_variant(8, 64)?;
        let act_mat = synth_f32(2 * in_dim, 0.05, 0.01);
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([2, in_dim]), &act_mat)?;
        let gpu_slots = GpuTensor::from_u32(Arc::clone(dev), Shape::from([1]), &[0_u32])?;
        let gpu_mask = GpuTensor::from_u32(Arc::clone(dev), Shape::from([1]), &[0b11_u32])?;
        let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([out_dim, 8]), &w_q)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &scales)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &biases)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([2, out_dim]))?;
        gather_qmm_small_m_gpu(
            kern.as_ref(),
            &gpu_a,
            (&gpu_slots, &gpu_mask),
            (&gpu_w, &gpu_s, &gpu_b),
            &gpu_y,
            (2, 16, 64, 1),
        )?;
        let mut cpu_out = vec![0.0_f32; 2 * out_dim];
        gemm_cpu(&mut GemmCpuInputs {
            a: &act_mat,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            m: 2,
            n: out_dim,
            k: in_dim,
            out_c: &mut cpu_out,
        })?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_QUANTIZE_Q8_1 {
        if dev.as_any().is::<CpuDevice>() {
            return Err(Error::Compute(
                "quantize_q8_1 OpCase requires a real GPU device, not CpuDevice".to_owned(),
            ));
        }
        registry.try_get_lazy_pipeline(ID_QUANTIZE_Q8_1)?;
        let (_raw, unpacked) = run_quantize_q8_1_gpu(dev, &act_x)?;
        let cpu_blocks = flm_quant::quantize_vec_q8_1(&act_x);
        let (mut gpu_deq, mut cpu_deq) = (vec![0.0_f32; in_dim], vec![0.0_f32; in_dim]);
        for (b_idx, (g_blk, c_blk)) in unpacked.iter().zip(cpu_blocks.iter()).enumerate() {
            for j_idx in 0..Q8_1_BLOCK_ELEMS {
                if let (Some(&gqv), Some(&cqv), Some(gd), Some(cd)) = (
                    g_blk.qs.get(j_idx),
                    c_blk.qs.get(j_idx),
                    gpu_deq.get_mut(b_idx * Q8_1_BLOCK_ELEMS + j_idx),
                    cpu_deq.get_mut(b_idx * Q8_1_BLOCK_ELEMS + j_idx),
                ) {
                    *gd = f32::from(gqv) * g_blk.d;
                    *cd = f32::from(cqv) * c_blk.d_f32();
                }
            }
        }
        verify_parity_slice(case.variant, &gpu_deq, &cpu_deq, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_GEMM_F32 {
        let (rows_m, cols_n, depth_k) = (4usize, 8usize, 16usize);
        let mat_a = synth_f32(rows_m * depth_k, 0.05, 0.02);
        let mat_b = synth_f32(cols_n * depth_k, 0.04, -0.01);
        let spec = GemmF32Spec::new(rows_m, cols_n, depth_k, GemmLayout::NT);
        let mut cpu_out = vec![0.0_f32; rows_m * cols_n];
        gemm_f32_cpu(&mat_a, &mat_b, &mut cpu_out, spec)?;
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rows_m, depth_k]), &mat_a)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([cols_n, depth_k]), &mat_b)?;
        let gpu_c = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([rows_m, cols_n]))?;
        gemm_f32_gpu(registry.gemm_f32.as_ref(), &gpu_a, &gpu_b, &gpu_c, spec)?;
        verify_parity_slice(case.variant, &gpu_c.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    eval_lora_cases(case, registry)
}

fn eval_lora_cases(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    let (out_dim, in_dim) = (16usize, 64usize);
    let act_x = synth_f32(in_dim, 0.05, 0.02);
    let w_q = synth_w_q(out_dim * 8);
    let scales = synth_f32(out_dim, 0.01, 0.05);
    let biases = synth_f32(out_dim, 0.01, -0.03);
    let pbias = synth_f32(out_dim, 0.03, 0.2);
    if id == ID_GEMV_LORA_A || id == ID_GEMV_LORA_B_ADD {
        let rank = 16usize;
        let lora_a = synth_f32(rank * in_dim, 0.03, 0.01);
        let lora_b = synth_f32(out_dim * rank, 0.03, -0.01);
        if id == ID_GEMV_LORA_A {
            let mut cpu_h = vec![0.0_f32; rank];
            gemv_lora_a_cpu(&act_x, &lora_a, rank, in_dim, &mut cpu_h);
            let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), &act_x)?;
            let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rank, in_dim]), &lora_a)?;
            let gpu_h = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([rank]))?;
            gemv_lora_a_sync(
                dev.as_ref(),
                registry.gemv_lora_a.as_ref(),
                &gpu_x,
                &gpu_a,
                &gpu_h,
                64,
                16,
            )?;
            verify_parity_slice(case.variant, &gpu_h.read_f32()?, &cpu_h, case.tolerance)?;
        } else {
            let hidden = synth_f32(rank, 0.05, 0.1);
            let mut cpu_y = pbias.clone();
            gemv_lora_b_add_cpu(&hidden, &lora_b, rank, out_dim, 0.5, &mut cpu_y);
            let gpu_h = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rank]), &hidden)?;
            let gpu_b =
                GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, rank]), &lora_b)?;
            let gpu_y = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim]), &pbias)?;
            let lparams = GemvLoraParams {
                in_features: 64,
                out_features: 16,
                rank: 16,
                scale: 0.5,
            };
            gemv_lora_b_add_sync(
                dev.as_ref(),
                registry.gemv_lora_b_add.as_ref(),
                &gpu_h,
                &gpu_b,
                &gpu_y,
                &lparams,
            )?;
            verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_y, case.tolerance)?;
        }
        return Ok(true);
    }
    if id == ID_LORA_DOWN_BATCH {
        let rank = 16usize;
        let lora_a = synth_f32(2 * rank * in_dim, 0.03, 0.01);
        let mut cpu_h = vec![0.0_f32; 2 * rank];
        lora_down_batch_cpu(&act_x, &lora_a, in_dim, 2 * rank, &mut cpu_h);
        let params = LoraDownBatchParams {
            in_features: 64,
            total_rank_rows: 32,
            pad0: 0,
            pad1: 0,
        };
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), &act_x)?;
        let gpu_a =
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([2 * rank * in_dim]), &lora_a)?;
        let gpu_h = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([2 * rank]))?;
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.lora_down_batch.as_ref(),
            Dispatch::x(32),
            &[&gpu_x, &gpu_a, &gpu_h],
            &params,
        )?;
        verify_parity_slice(case.variant, &gpu_h.read_f32()?, &cpu_h, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_QMV_LORA_EPILOGUE || id == ID_RMSNORM_QMV_LORA_EPILOGUE {
        let rank = 16usize;
        let hidden = synth_f32(rank, 0.05, 0.02);
        let lora_b = synth_f32(out_dim * rank, 0.03, -0.01);
        let norm_w = synth_f32(in_dim, 0.02, 1.0);
        let mut cpu_out = vec![0.0_f32; out_dim];
        let spec = crate::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            lora_z: &hidden,
            lora_b: &lora_b,
            lora_scale: 0.5,
            lora_offset: 0,
            out_features: out_dim,
            in_features: in_dim,
            rank,
            group_size: 64,
        };
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), &act_x)?;
        let gpu_w = GpuTensor::from_u32(Arc::clone(dev), Shape::from([out_dim, 8]), &w_q)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &scales)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, 1]), &biases)?;
        let gpu_z = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rank]), &hidden)?;
        let lora_up_gpu =
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim, rank]), &lora_b)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_dim]))?;
        if id == ID_QMV_LORA_EPILOGUE {
            crate::kernels::gemv_lora::qmv_4bit_lora_epilogue_cpu(&act_x, &spec, &mut cpu_out);
            let zero_bias =
                GpuTensor::from_f32(Arc::clone(dev), Shape::from([out_dim]), &[0.0_f32; 16])?;
            let params = QmvLoraEpilogueParams {
                out_features: 16,
                in_features: 64,
                lora_scale: 0.5,
                lora_offset: 0,
            };
            dispatch_kernel_sync(
                dev.as_ref(),
                registry.qmv_lora_epilogue.as_ref(),
                Dispatch::x(16),
                &[
                    &gpu_x,
                    &gpu_w,
                    &gpu_s,
                    &gpu_b,
                    &gpu_y,
                    &zero_bias,
                    &gpu_z,
                    &lora_up_gpu,
                ],
                &params,
            )?;
        } else {
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
            struct RmsLoraPush {
                out_features: u32,
                in_features: u32,
                eps: f32,
                lora_scale: f32,
                lora_offset: u32,
            }
            let kern = registry.try_get_lazy_pipeline(ID_RMSNORM_QMV_LORA_EPILOGUE)?;
            crate::kernels::gemv_lora::rmsnorm_qmv_4bit_lora_epilogue_cpu(
                &act_x,
                &norm_w,
                NORM_EPS,
                &spec,
                &mut cpu_out,
            );
            let norm_w_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([in_dim]), &norm_w)?;
            let params = RmsLoraPush {
                out_features: 16,
                in_features: 64,
                eps: NORM_EPS,
                lora_scale: 0.5,
                lora_offset: 0,
            };
            dispatch_kernel_sync(
                dev.as_ref(),
                kern.as_ref(),
                Dispatch::x(16),
                &[
                    &gpu_x,
                    &norm_w_gpu,
                    &gpu_w,
                    &gpu_s,
                    &gpu_b,
                    &gpu_y,
                    &gpu_z,
                    &lora_up_gpu,
                ],
                &params,
            )?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    Ok(false)
}

/// Evaluates `case` on `registry` (`device`) against the exact CPU reference implementation.
///
/// # Errors
/// Returns [`Error::Compute`] if `registry` is disabled or bound to a different device, or if
/// GPU execution diverges from the CPU reference beyond `case.tolerance`.
pub(crate) fn eval_op_case(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
) -> Result<()> {
    if !core::ptr::addr_eq(registry.device.as_ref(), device) {
        return Err(Error::Compute(format!(
            "{}: registry device (`{}`) does not match target device (`{}`)",
            case.variant,
            registry.device.name(),
            device.name()
        )));
    }
    let input = synth_f32(case.size.max(4), 0.05, 0.01);
    if eval_elementwise_and_norm(case, registry, &input)? {
        return Ok(());
    }
    if eval_quant_and_lora(case, registry)? {
        return Ok(());
    }
    if eval_moe_vision_and_sampling(case, registry)? {
        return Ok(());
    }
    eval_sequence_attention(case, registry)
}
