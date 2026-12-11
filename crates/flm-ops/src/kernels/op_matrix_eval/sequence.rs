//! Sequence attention (`GQA`, `MLA`, `KDA`, `ShortConv1d`, `KvCacheWrite`) `OpCase` evaluators.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use gpu_compute::Dispatch;

use super::{NORM_EPS, synth_f32};
use crate::{
    CpuDevice, GpuTensor,
    kernels::{
        attention_gqa::{
            GqaParams, ID_GQA_DECODE, ID_GQA_PREFILL, gqa_decode_cpu, gqa_prefill_cpu,
        },
        conv::{
            ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL, short_conv1d_decode_cpu,
            short_conv1d_decode_gpu, short_conv1d_prefill_cpu, short_conv1d_prefill_gpu,
        },
        dispatch_kernel_sync,
        kda::{
            ID_KDA_CHUNK, ID_KDA_CHUNKWISE_WY, ID_KDA_GATING, ID_KDA_NORM_QK,
            ID_KDA_PROLOGUE_FUSED, ID_KDA_RECURRENT, ID_KDA_RECURRENT_RMSNORM_GATED,
            ID_KDA_RECURRENT_STEP_KERNEL, KDA_HEAD_DIM, KDA_NUM_HEADS, KdaChunkInputs,
            KdaGatingCpuInputs, KdaGatingParams, KdaNormQkParams, KdaPrologueFusedCpuInputs,
            KdaPrologueFusedParams, KdaPrologueFusedTensors, KdaRecurrentRmsnormGatedCpuInputs,
            KdaRecurrentRmsnormGatedParams, KdaRecurrentRmsnormGatedTensors, KdaTensors,
            kda_chunk_cpu, kda_chunk_gpu, kda_chunkwise_wy_cpu, kda_chunkwise_wy_gpu,
            kda_gating_cpu, kda_norm_qk_cpu, kda_prologue_fused_cpu, kda_prologue_fused_gpu,
            kda_recurrent_cpu, kda_recurrent_gpu, kda_recurrent_rmsnorm_gated_cpu,
            kda_recurrent_rmsnorm_gated_gpu, kda_recurrent_step_batch_gpu,
        },
        kv_precision::{ID_KV_CACHE_WRITE_F32, KvCacheWriteF32Params},
        mla::{
            ID_MLA_ABSORB_Q, ID_MLA_DECODE, ID_MLA_DECODE_DSA, ID_MLA_DECODE_REDUCE,
            ID_MLA_DECODE_SPLITK, ID_MLA_PREFILL, MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK,
            MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM, MlaParams,
            mla_decode_cpu, mla_decode_gpu, mla_decode_splitk_cpu, mla_decode_splitk_gpu,
            mla_prefill_cpu, mla_prefill_gpu, preproject_mla_q_absorbed_cpu,
        },
    },
    op_matrix::{OpCase, verify_parity_slice},
    registry::KernelRegistry,
};

pub(super) fn eval_sequence_attention(case: &OpCase, registry: &KernelRegistry) -> Result<()> {
    let dev = &registry.device;
    let id = case.kernel_id;

    if id == ID_GQA_DECODE || id == ID_GQA_PREFILL {
        let (seq_len, heads, kv_heads, dim) = (3usize, 2usize, 1usize, 64usize);
        let q_rows = if id == ID_GQA_PREFILL { seq_len } else { 1 };
        let q_host = synth_f32(q_rows * heads * dim, 0.05, 0.02);
        let k_host = synth_f32(seq_len * kv_heads * dim, 0.05, -0.01);
        let v_host = synth_f32(seq_len * kv_heads * dim, 0.06, 0.15);
        let params = GqaParams {
            seq_len: 3,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 64,
            scale: 0.125,
            softcap: 0.0,
            sliding_window: 0,
        };
        let mut cpu_out = vec![0.0_f32; q_rows * heads * dim];
        if id == ID_GQA_PREFILL {
            gqa_prefill_cpu(&q_host, &k_host, &v_host, &params, &mut cpu_out)?;
        } else {
            gqa_decode_cpu(&q_host, &k_host, &v_host, &params, &mut cpu_out)?;
        }
        let gpu_q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([q_host.len()]), &q_host)?;
        let gpu_k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([k_host.len()]), &k_host)?;
        let gpu_v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([v_host.len()]), &v_host)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([cpu_out.len()]))?;
        let (kern, grid) = if id == ID_GQA_PREFILL {
            (registry.gqa_prefill.as_ref(), Dispatch::xy(2, 3))
        } else {
            (registry.gqa_decode.as_ref(), Dispatch::x(2))
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            kern,
            grid,
            &[&gpu_q, &gpu_k, &gpu_v, &gpu_y],
            &params,
        )?;
        return verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance);
    }
    if id == ID_KV_CACHE_WRITE_F32 {
        let kern = registry.kv_cache_write_f32_kernel()?;
        let first_src = synth_f32(64, 0.05, 0.2);
        let second_src = synth_f32(64, 0.04, -0.3);
        let first_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([64]), &first_src)?;
        let second_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([64]), &second_src)?;
        let gpu_d = GpuTensor::from_f32(Arc::clone(dev), Shape::from([128]), &[0.0_f32; 128])?;
        let params = KvCacheWriteF32Params {
            num_elements: 64,
            dst_offset_a: 0,
            dst_offset_b: 64,
            write_second: 1,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            kern.as_ref(),
            Dispatch::x(1),
            &[&first_gpu, &second_gpu, &gpu_d],
            &params,
        )?;
        let mut expected = first_src;
        expected.extend_from_slice(&second_src);
        return verify_parity_slice(case.variant, &gpu_d.read_f32()?, &expected, case.tolerance);
    }
    if id == ID_SHORT_CONV1D_DECODE || id == ID_SHORT_CONV1D_PREFILL {
        let channels = 64usize;
        let seq = if id == ID_SHORT_CONV1D_PREFILL {
            3usize
        } else {
            1usize
        };
        let vec_x = synth_f32(seq * channels, 0.05, 0.1);
        let weight = synth_f32(channels * 4, 0.04, 0.05);
        let state_in = synth_f32(channels * 3, 0.02, -0.02);
        let (mut st_cpu, mut cpu_out) = (state_in.clone(), vec![0.0_f32; seq * channels]);
        if id == ID_SHORT_CONV1D_PREFILL {
            short_conv1d_prefill_cpu(&vec_x, &weight, &mut st_cpu, seq, channels, &mut cpu_out);
        } else {
            short_conv1d_decode_cpu(&vec_x, &weight, &mut st_cpu, &mut cpu_out);
        }
        let gpu_x = if seq > 1 {
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, channels]), &vec_x)?
        } else {
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([channels]), &vec_x)?
        };
        let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([channels, 4]), &weight)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([channels, 3]), &state_in)?;
        let gpu_y = if seq > 1 {
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([seq, channels]))?
        } else {
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([channels]))?
        };
        if id == ID_SHORT_CONV1D_PREFILL {
            short_conv1d_prefill_gpu(
                registry.short_conv1d_prefill.as_ref(),
                &gpu_x,
                &gpu_w,
                &gpu_s,
                &gpu_y,
                seq,
                channels,
            )?;
        } else {
            short_conv1d_decode_gpu(
                registry.short_conv1d_decode.as_ref(),
                &gpu_x,
                &gpu_w,
                &gpu_s,
                &gpu_y,
            )?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return verify_parity_slice(case.variant, &gpu_s.read_f32()?, &st_cpu, case.tolerance);
    }
    eval_mla_cases(case, registry)
}

fn eval_mla_cases(case: &OpCase, registry: &KernelRegistry) -> Result<()> {
    let dev = &registry.device;
    let id = case.kernel_id;
    if id == ID_MLA_DECODE
        || id == ID_MLA_DECODE_DSA
        || id == ID_MLA_ABSORB_Q
        || id == ID_MLA_DECODE_SPLITK
        || id == ID_MLA_DECODE_REDUCE
        || id == ID_MLA_PREFILL
    {
        let seq = 2usize;
        let q_all = synth_f32(seq * MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0.03, 0.01);
        let kv_host = synth_f32(seq * MLA_LATENT_CACHE_DIM, 0.03, 0.02);
        let kv_b = synth_f32(
            MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE * MLA_KV_LORA_RANK,
            0.01,
            0.002,
        );
        let q_one = q_all
            .get(..MLA_NUM_HEADS * MLA_QK_HEAD_DIM)
            .ok_or_else(|| Error::Compute("q_one slice".to_owned()))?;
        if id == ID_MLA_ABSORB_Q {
            if dev.as_any().is::<CpuDevice>() {
                return Err(Error::Compute(
                    "mla_absorb_q OpCase requires a real GPU device, not CpuDevice".to_owned(),
                ));
            }
            let mut cpu_abs = vec![0.0_f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
            preproject_mla_q_absorbed_cpu(q_one, &kv_b, &mut cpu_abs);
            let gpu_q = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([MLA_NUM_HEADS, MLA_QK_HEAD_DIM]),
                q_one,
            )?;
            let gpu_kv = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([seq, MLA_LATENT_CACHE_DIM]),
                &kv_host,
            )?;
            let gpu_b = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK]),
                &kv_b,
            )?;
            let gpu_y = GpuTensor::alloc_f32(
                Arc::clone(dev),
                Shape::from([MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM]),
            )?;
            let params = MlaParams {
                seq_len: 2,
                num_heads: 16,
                scale: 1.0 / (192.0_f32).sqrt(),
            };
            dispatch_kernel_sync(
                dev.as_ref(),
                registry.mla_absorb_q.as_ref(),
                Dispatch::x(16),
                &[&gpu_q, &gpu_kv, &gpu_b, &gpu_y],
                &params,
            )?;
            return verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_abs, case.tolerance);
        }
        if id == ID_MLA_PREFILL {
            let mut cpu_out = vec![0.0_f32; seq * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
            mla_prefill_cpu(&q_all, &kv_host, &kv_b, seq, &mut cpu_out);
            let gpu_q = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([seq, MLA_NUM_HEADS, MLA_QK_HEAD_DIM]),
                &q_all,
            )?;
            let gpu_kv = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([seq, MLA_LATENT_CACHE_DIM]),
                &kv_host,
            )?;
            let gpu_b = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK]),
                &kv_b,
            )?;
            let gpu_y = GpuTensor::alloc_f32(
                Arc::clone(dev),
                Shape::from([seq, MLA_NUM_HEADS, MLA_V_HEAD_DIM]),
            )?;
            mla_prefill_gpu(
                registry.mla_prefill.as_ref(),
                &gpu_q,
                &gpu_kv,
                &gpu_b,
                &gpu_y,
                seq,
            )?;
            return verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance);
        }
        let mut cpu_out = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        mla_decode_cpu(q_one, &kv_host, &kv_b, seq, &mut cpu_out);
        let gpu_q = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([MLA_NUM_HEADS, MLA_QK_HEAD_DIM]),
            q_one,
        )?;
        let gpu_kv = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([seq, MLA_LATENT_CACHE_DIM]),
            &kv_host,
        )?;
        let gpu_b = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK]),
            &kv_b,
        )?;
        let gpu_y = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([MLA_NUM_HEADS, MLA_V_HEAD_DIM]),
        )?;
        if id == ID_MLA_DECODE_SPLITK || id == ID_MLA_DECODE_REDUCE {
            if dev.as_any().is::<CpuDevice>() {
                return Err(Error::Compute(
                    "mla_decode_splitk/reduce OpCase requires a real GPU device, not CpuDevice"
                        .to_owned(),
                ));
            }
            let mut cpu_sk = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
            mla_decode_splitk_cpu(q_one, &kv_host, &kv_b, seq, &mut cpu_sk);
            let mut q_abs_host = vec![0.0_f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
            preproject_mla_q_absorbed_cpu(q_one, &kv_b, &mut q_abs_host);
            let gpu_q_abs = GpuTensor::from_f32(
                Arc::clone(dev),
                Shape::from([MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM]),
                &q_abs_host,
            )?;
            mla_decode_splitk_gpu(
                registry.mla_decode_splitk.as_ref(),
                registry.mla_decode_reduce.as_ref(),
                &gpu_q_abs,
                &gpu_kv,
                &gpu_b,
                &gpu_y,
                seq,
            )?;
            return verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_sk, case.tolerance);
        }
        if id == ID_MLA_DECODE_DSA {
            if dev.as_any().is::<CpuDevice>() {
                return Err(Error::Compute(
                    "mla_decode_dsa OpCase requires a real GPU device, not CpuDevice".to_owned(),
                ));
            }
            let sel = GpuTensor::from_u32(Arc::clone(dev), Shape::from([2]), &[0_u32, 1_u32])?;
            let params = MlaParams {
                seq_len: 2,
                num_heads: 16,
                scale: 1.0 / (192.0_f32).sqrt(),
            };
            dispatch_kernel_sync(
                dev.as_ref(),
                registry.mla_decode_dsa.as_ref(),
                Dispatch::x(16),
                &[&gpu_q, &gpu_kv, &gpu_b, &gpu_y, &sel],
                &params,
            )?;
        } else {
            mla_decode_gpu(
                registry.mla_decode.as_ref(),
                &gpu_q,
                &gpu_kv,
                &gpu_b,
                &gpu_y,
                seq,
            )?;
        }
        return verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance);
    }
    eval_kda_cases(case, registry)
}

fn eval_kda_cases(case: &OpCase, registry: &KernelRegistry) -> Result<()> {
    let dev = &registry.device;
    let id = case.kernel_id;
    let proj = KDA_NUM_HEADS * KDA_HEAD_DIM;

    if id == ID_KDA_NORM_QK {
        let mut q_vec = synth_f32(proj, 0.05, 0.1);
        let mut k_vec = synth_f32(proj, 0.04, -0.1);
        let gpu_q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &q_vec)?;
        let gpu_k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &k_vec)?;
        kda_norm_qk_cpu(
            &mut q_vec,
            &mut k_vec,
            KDA_NUM_HEADS,
            KDA_HEAD_DIM,
            1.0,
            NORM_EPS,
        );
        let params = KdaNormQkParams {
            num_heads: 16,
            head_dim: 128,
            scale: 1.0,
            eps: NORM_EPS,
            use_rms_norm: 0,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.kda_norm_qk.as_ref(),
            Dispatch::x(16),
            &[&gpu_q, &gpu_k],
            &params,
        )?;
        verify_parity_slice(case.variant, &gpu_q.read_f32()?, &q_vec, case.tolerance)?;
        return verify_parity_slice(case.variant, &gpu_k.read_f32()?, &k_vec, case.tolerance);
    }
    if id == ID_KDA_GATING {
        let f_raw = synth_f32(proj, 0.05, 0.0);
        let b_raw = synth_f32(KDA_NUM_HEADS, 0.1, 0.0);
        let a_log = synth_f32(KDA_NUM_HEADS, 0.05, -1.0);
        let dt_bias = synth_f32(proj, 0.02, 0.05);
        let (mut dec_cpu, mut beta_cpu) = (vec![0.0_f32; proj], vec![0.0_f32; KDA_NUM_HEADS]);
        kda_gating_cpu(&mut KdaGatingCpuInputs {
            f_raw: &f_raw,
            b_raw: &b_raw,
            a_log: &a_log,
            dt_bias: &dt_bias,
            decay: &mut dec_cpu,
            beta: &mut beta_cpu,
            num_heads: KDA_NUM_HEADS,
            head_dim: KDA_HEAD_DIM,
            lower_bound: -5.0,
            use_softplus: false,
        });
        let gpu_f = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &f_raw)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]), &b_raw)?;
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]), &a_log)?;
        let gpu_dt = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &dt_bias)?;
        let gpu_dec = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([proj]))?;
        let gpu_beta = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]))?;
        let params = KdaGatingParams {
            num_heads: 16,
            head_dim: 128,
            lower_bound: -5.0,
            use_softplus: 0,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.kda_gating.as_ref(),
            Dispatch::x(16),
            &[&gpu_f, &gpu_b, &gpu_a, &gpu_dt, &gpu_dec, &gpu_beta],
            &params,
        )?;
        verify_parity_slice(case.variant, &gpu_dec.read_f32()?, &dec_cpu, case.tolerance)?;
        return verify_parity_slice(
            case.variant,
            &gpu_beta.read_f32()?,
            &beta_cpu,
            case.tolerance,
        );
    }
    if id == ID_KDA_PROLOGUE_FUSED {
        let mut q_vec = synth_f32(proj, 0.05, 0.1);
        let mut k_vec = synth_f32(proj, 0.04, -0.05);
        let mut v_vec = synth_f32(proj, 0.05, 0.2);
        let q_weight = synth_f32(proj * 4, 0.03, 0.05);
        let k_weight = synth_f32(proj * 4, 0.03, 0.04);
        let v_weight = synth_f32(proj * 4, 0.03, 0.03);
        let (mut q_state, mut k_state, mut v_state) = (
            synth_f32(proj * 3, 0.02, 0.0),
            synth_f32(proj * 3, 0.02, 0.0),
            synth_f32(proj * 3, 0.02, 0.0),
        );
        let f_raw = synth_f32(proj, 0.05, 0.0);
        let b_raw = synth_f32(KDA_NUM_HEADS, 0.1, 0.0);
        let a_log = synth_f32(KDA_NUM_HEADS, 0.05, -1.0);
        let dt_bias = synth_f32(proj, 0.02, 0.05);
        let params = KdaPrologueFusedParams {
            num_heads: 16,
            head_dim: 128,
            scale: 1.0,
            eps: NORM_EPS,
            lower_bound: -5.0,
            use_rms_norm: 1,
            use_softplus: 1,
        };
        let gpu_q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &q_vec)?;
        let q_tap_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 4]), &q_weight)?;
        let q_ring_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 3]), &q_state)?;
        let gpu_k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &k_vec)?;
        let k_tap_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 4]), &k_weight)?;
        let k_ring_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 3]), &k_state)?;
        let gpu_v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &v_vec)?;
        let v_tap_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 4]), &v_weight)?;
        let v_ring_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj * 3]), &v_state)?;
        let gpu_f = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &f_raw)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]), &b_raw)?;
        let gpu_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]), &a_log)?;
        let gpu_dt = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &dt_bias)?;
        let gpu_dec = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([proj]))?;
        let gpu_beta = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]))?;
        kda_prologue_fused_gpu(
            registry.kda_prologue_fused.as_ref(),
            &KdaPrologueFusedTensors {
                q_inout: &gpu_q,
                q_weight: &q_tap_gpu,
                q_state: &q_ring_gpu,
                k_inout: &gpu_k,
                k_weight: &k_tap_gpu,
                k_state: &k_ring_gpu,
                v_inout: &gpu_v,
                v_weight: &v_tap_gpu,
                v_state: &v_ring_gpu,
                f_raw: &gpu_f,
                b_raw: &gpu_b,
                a_log: &gpu_a,
                dt_bias: &gpu_dt,
                decay: &gpu_dec,
                beta: &gpu_beta,
            },
            &params,
        )?;
        let (mut dec_cpu, mut beta_cpu) = (vec![0.0_f32; proj], vec![0.0_f32; KDA_NUM_HEADS]);
        kda_prologue_fused_cpu(&mut KdaPrologueFusedCpuInputs {
            q_inout: &mut q_vec,
            q_weight: &q_weight,
            q_state: &mut q_state,
            k_inout: &mut k_vec,
            k_weight: &k_weight,
            k_state: &mut k_state,
            v_inout: &mut v_vec,
            v_weight: &v_weight,
            v_state: &mut v_state,
            f_raw: &f_raw,
            b_raw: &b_raw,
            a_log: &a_log,
            dt_bias: &dt_bias,
            decay: &mut dec_cpu,
            beta: &mut beta_cpu,
            params,
        });
        for (actual, expected) in [
            (gpu_q.read_f32()?, &q_vec),
            (gpu_k.read_f32()?, &k_vec),
            (gpu_v.read_f32()?, &v_vec),
            (q_ring_gpu.read_f32()?, &q_state),
            (k_ring_gpu.read_f32()?, &k_state),
            (v_ring_gpu.read_f32()?, &v_state),
            (gpu_dec.read_f32()?, &dec_cpu),
            (gpu_beta.read_f32()?, &beta_cpu),
        ] {
            verify_parity_slice(case.variant, &actual, expected, case.tolerance)?;
        }
        return Ok(());
    }
    eval_kda_recurrence_cases(case, registry)
}

fn eval_kda_recurrence_cases(case: &OpCase, registry: &KernelRegistry) -> Result<()> {
    let dev = &registry.device;
    let id = case.kernel_id;
    let proj = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    if id == ID_KDA_RECURRENT_RMSNORM_GATED {
        let q_vec = synth_f32(proj, 0.05, 0.02);
        let k_vec = synth_f32(proj, 0.05, -0.02);
        let v_vec = synth_f32(proj, 0.05, 0.15);
        let dec = vec![0.9_f32; proj];
        let beta = vec![0.5_f32; KDA_NUM_HEADS];
        let mut st_cpu = vec![0.01_f32; state_len];
        let norm_w = synth_f32(KDA_HEAD_DIM, 0.02, 1.0);
        let gate = synth_f32(proj, 0.1, 0.2);
        let params = KdaRecurrentRmsnormGatedParams {
            num_heads: 16,
            head_dim: 128,
            eps: NORM_EPS,
            use_silu: 1,
        };
        let gpu_q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &q_vec)?;
        let gpu_k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &k_vec)?;
        let gpu_v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &v_vec)?;
        let gpu_d = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &dec)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_NUM_HEADS]), &beta)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([state_len]), &st_cpu)?;
        let gpu_nw = GpuTensor::from_f32(Arc::clone(dev), Shape::from([KDA_HEAD_DIM]), &norm_w)?;
        let gpu_g = GpuTensor::from_f32(Arc::clone(dev), Shape::from([proj]), &gate)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([proj]))?;
        kda_recurrent_rmsnorm_gated_gpu(
            registry.kda_recurrent_rmsnorm_gated.as_ref(),
            &KdaRecurrentRmsnormGatedTensors {
                q: &gpu_q,
                k: &gpu_k,
                v: &gpu_v,
                decay: &gpu_d,
                beta: &gpu_b,
                state: &gpu_s,
                norm_weight: &gpu_nw,
                gate: &gpu_g,
                out: &gpu_y,
            },
            &params,
        )?;
        let mut cpu_out = vec![0.0_f32; proj];
        kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
            q: &q_vec,
            k: &k_vec,
            v: &v_vec,
            decay: &dec,
            beta: &beta,
            state: &mut st_cpu,
            norm_weight: &norm_w,
            gate: &gate,
            out: &mut cpu_out,
            params,
        });
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return verify_parity_slice(case.variant, &gpu_s.read_f32()?, &st_cpu, case.tolerance);
    }
    if id == ID_KDA_RECURRENT
        || id == ID_KDA_CHUNK
        || id == ID_KDA_CHUNKWISE_WY
        || id == ID_KDA_RECURRENT_STEP_KERNEL
    {
        let seq = if id == ID_KDA_CHUNK || id == ID_KDA_CHUNKWISE_WY {
            8usize
        } else {
            1usize
        };
        let q_vec = synth_f32(seq * proj, 0.04, 0.02);
        let k_vec = synth_f32(seq * proj, 0.04, -0.01);
        let v_vec = synth_f32(seq * proj, 0.05, 0.15);
        let dec = vec![0.92_f32; seq * proj];
        let beta = vec![0.45_f32; seq * KDA_NUM_HEADS];
        let mut st_cpu = vec![0.01_f32; state_len];
        let mut cpu_out = vec![0.0_f32; seq * proj];

        let gpu_q = GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, proj]), &q_vec)?;
        let gpu_k = GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, proj]), &k_vec)?;
        let gpu_v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, proj]), &v_vec)?;
        let gpu_d = GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, proj]), &dec)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([seq, KDA_NUM_HEADS]), &beta)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([state_len]), &st_cpu)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([seq, proj]))?;
        let kda_t = KdaTensors {
            q: &gpu_q,
            k: &gpu_k,
            v: &gpu_v,
            decay: &gpu_d,
            beta: &gpu_b,
            state: &gpu_s,
            out: &gpu_y,
        };
        if id == ID_KDA_RECURRENT {
            kda_recurrent_cpu(
                &q_vec,
                &k_vec,
                &v_vec,
                &dec,
                &beta,
                &mut st_cpu,
                &mut cpu_out,
            );
            kda_recurrent_gpu(registry.kda_recurrent.as_ref(), &kda_t)?;
        } else if id == ID_KDA_RECURRENT_STEP_KERNEL {
            if dev.as_any().is::<CpuDevice>() {
                return Err(Error::Compute(
                    "kda_recurrent_step_kernel OpCase requires a real GPU device, not CpuDevice"
                        .to_owned(),
                ));
            }
            let rec_step = registry.kda_recurrent_step_batch_kernel()?;
            kda_recurrent_cpu(
                &q_vec,
                &k_vec,
                &v_vec,
                &dec,
                &beta,
                &mut st_cpu,
                &mut cpu_out,
            );
            kda_recurrent_step_batch_gpu(rec_step, &kda_t, 0)?;
        } else if id == ID_KDA_CHUNKWISE_WY {
            if dev.as_any().is::<CpuDevice>() {
                return Err(Error::Compute(
                    "kda_chunkwise_wy OpCase requires a real GPU device, not CpuDevice".to_owned(),
                ));
            }
            let wy_kern = registry.kda_chunkwise_wy_kernel()?;
            let rec_step = registry.kda_recurrent_step_batch_kernel()?;
            let mut cin = KdaChunkInputs {
                q: &q_vec,
                k: &k_vec,
                v: &v_vec,
                decay: &dec,
                beta: &beta,
                state: &mut st_cpu,
                seq_len: seq,
                out: &mut cpu_out,
            };
            kda_chunkwise_wy_cpu(&mut cin, 8);
            kda_chunkwise_wy_gpu(wy_kern, rec_step, &kda_t, seq, 8)?;
        } else {
            let mut cin = KdaChunkInputs {
                q: &q_vec,
                k: &k_vec,
                v: &v_vec,
                decay: &dec,
                beta: &beta,
                state: &mut st_cpu,
                seq_len: seq,
                out: &mut cpu_out,
            };
            kda_chunk_cpu(&mut cin);
            kda_chunk_gpu(registry.kda_chunk.as_ref(), &kda_t, seq)?;
        }
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return verify_parity_slice(case.variant, &gpu_s.read_f32()?, &st_cpu, case.tolerance);
    }

    Err(Error::Compute(format!(
        "unwired OpCase kernel_id `{}` ({}) — add real GPU parity dispatch to op_matrix_eval",
        case.kernel_id, case.variant
    )))
}
