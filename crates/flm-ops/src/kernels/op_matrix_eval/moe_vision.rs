//! Multimodal, RoPE, MoE routing, and sampling `OpCase` evaluators.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{Error, Result, Shape, TokenId};
use gpu_compute::Dispatch;

use super::{cpu_ref_registry, dual_f32_out, synth_f32};
use crate::{
    CpuDevice, GpuTensor,
    kernels::{
        dispatch_kernel_sync,
        image_patchify::{
            ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
            ImagePatchifyParams,
        },
        moe::{
            ID_MOE_COMBINE, ID_MOE_ROUTER, ID_SORT_BY_EXPERT, ID_UNSORT, NUM_EXPERTS, TOPK,
            TOPK_GROUP, moe_combine_cpu, moe_combine_gpu, router_sigmoid_group_cpu,
            router_sigmoid_group_gpu, sort_by_expert_cpu, sort_by_expert_gpu, unsort_cpu,
            unsort_gpu,
        },
        mrope_positions::{
            ID_MROPE_POSITIONS, MropeSegment, mrope_positions_flat_cpu, mrope_positions_gpu,
        },
        pixel_unshuffle::{
            ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN, PixelUnshuffleReduce, pixel_unshuffle_cpu,
            pixel_unshuffle_gpu,
        },
        prerouter::{ID_PREROUTER, PrerouterParams},
        rope::{
            ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX,
            MROPE_DEFAULT_SECTION, mrope_interleaved_cpu, mrope_interleaved_gpu, mrope_neox_cpu,
            mrope_neox_gpu, rope_interleaved_cpu, rope_interleaved_gpu, rope_neox_cpu,
            rope_neox_gpu,
        },
        router::{
            FusedRouterParams, ID_FUSED_MOE_ROUTER, ID_MOE_TOPK_RADIX_SELECT,
            ID_ROUTER_GEMV_LOGITS, ID_ROUTER_TOPK_GROUP_SELECT, ID_SOFTMAX_TOPK,
            RouterSingleDispatchCpuInputs, RouterSingleDispatchTensors, router_single_dispatch_cpu,
            router_single_dispatch_gpu, router_softmax_topk_cpu, router_softmax_topk_gpu,
            router_split_dispatch_gpu,
        },
        sampling::{
            ArgmaxParams, ID_ARGMAX, ID_ARGMAX_MASKED, ID_REPETITION_PENALTY,
            ID_ROUTER_RESOLVE_SLOTS, ID_SAMPLE_REDUCE, ID_STOCHASTIC_SAMPLE, LM_HEAD_TOPK_PER_WG,
            RouterResolveParams, SampleReduceParams, StochasticSampleParams, argmax_cpu,
            argmax_gpu, argmax_masked_cpu, repetition_penalty_cpu, repetition_penalty_gpu,
        },
        scatter_rows::{ID_SCATTER_ROWS, scatter_rows_cpu, scatter_rows_gpu},
        stft_mel::{
            ID_STFT_MEL, MelScale, STFT_MEL_N_FFT, StftMelParams, create_mel_filterbank,
            stft_mel_cpu,
        },
    },
    op_matrix::{OpCase, verify_parity_slice},
    registry::KernelRegistry,
};

pub(super) fn eval_moe_vision_and_sampling(
    case: &OpCase,
    registry: &KernelRegistry,
) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;

    if id == ID_IMAGE_PATCHIFY_BICUBIC
        || id == ID_IMAGE_PATCHIFY_BILINEAR
        || id == ID_IMAGE_PATCHIFY_VIDEO_BICUBIC
    {
        let frames = if id == ID_IMAGE_PATCHIFY_VIDEO_BICUBIC {
            2usize
        } else {
            1usize
        };
        let params = ImagePatchifyParams::new_2d(28, 28, 28, 28, 1.0 / 255.0, [0.5; 3], [0.5; 3]);
        let pixels: Vec<u8> = (0u32..(28 * 28 * 3))
            .map(|idx| ((idx * 13 + 7) % 251).to_le_bytes()[0])
            .collect();
        let words: Vec<u32> = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        let cpu_reg = cpu_ref_registry()?;
        let (gpu_k, cpu_k) = if id == ID_IMAGE_PATCHIFY_BILINEAR {
            (
                registry.image_patchify_bilinear.as_ref(),
                cpu_reg.image_patchify_bilinear.as_ref(),
            )
        } else if id == ID_IMAGE_PATCHIFY_VIDEO_BICUBIC {
            (
                registry.image_patchify_video_bicubic.as_ref(),
                cpu_reg.image_patchify_video_bicubic.as_ref(),
            )
        } else {
            (
                registry.image_patchify_bicubic.as_ref(),
                cpu_reg.image_patchify_bicubic.as_ref(),
            )
        };
        dual_f32_out(
            case,
            (gpu_k, dev, cpu_k),
            Dispatch::x(4),
            &[],
            &[(0, &words)],
            28 * 28 * 3 * frames,
            &params,
        )?;
        return Ok(true);
    }
    if id == ID_PIXEL_UNSHUFFLE || id == ID_PIXEL_UNSHUFFLE_MEAN {
        let reduce = if id == ID_PIXEL_UNSHUFFLE_MEAN {
            PixelUnshuffleReduce::Mean
        } else {
            PixelUnshuffleReduce::None
        };
        let in_x = synth_f32(4 * 16, 0.05, 0.1);
        let out_dim = if reduce == PixelUnshuffleReduce::Mean {
            16
        } else {
            64
        };
        let mut cpu_out = vec![0.0_f32; out_dim];
        pixel_unshuffle_cpu(&in_x, &mut cpu_out, 4, 16, 2, reduce)?;
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 16]), &in_x)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([1, out_dim]))?;
        let kern = if id == ID_PIXEL_UNSHUFFLE_MEAN {
            registry.pixel_unshuffle_mean.as_ref()
        } else {
            registry.pixel_unshuffle.as_ref()
        };
        pixel_unshuffle_gpu(kern, &gpu_x, &gpu_y, 4, 16, 2, reduce)?;
        verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_SCATTER_ROWS {
        let src = synth_f32(2 * 32, 0.05, 0.2);
        let base = synth_f32(4 * 32, 0.02, -0.1);
        let pos = [1_u32, 3_u32];
        let mut cpu_out = base.clone();
        scatter_rows_cpu(&src, &pos, &mut cpu_out, 2, 32)?;
        let gpu_s = GpuTensor::from_f32(Arc::clone(dev), Shape::from([2, 32]), &src)?;
        let gpu_p = GpuTensor::from_u32(Arc::clone(dev), Shape::from([2]), &pos)?;
        let gpu_d = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 32]), &base)?;
        scatter_rows_gpu(
            registry.scatter_rows.as_ref(),
            &gpu_s,
            &gpu_p,
            &gpu_d,
            2,
            32,
        )?;
        verify_parity_slice(case.variant, &gpu_d.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_STFT_MEL {
        let pcm = synth_f32(800, 0.03, 0.01);
        let n_fft =
            usize::try_from(STFT_MEL_N_FFT).map_err(|err| Error::Compute(err.to_string()))?;
        let filterbank = create_mel_filterbank(16_000, n_fft, 80, 0.0, 8_000.0, MelScale::Slaney);
        let params = StftMelParams {
            num_samples: 800,
            num_frames: 3,
            n_fft: 512,
            n_freqs: 257,
            hop_length: 160,
            window_size: 400,
            n_mels: 80,
            pad: 0,
        };
        let mut cpu_out = vec![0.0_f32; 3 * 80];
        stft_mel_cpu(&pcm, &filterbank, &params, &mut cpu_out)?;
        let cpu_reg = cpu_ref_registry()?;
        dual_f32_out(
            case,
            (registry.stft_mel.as_ref(), dev, cpu_reg.stft_mel.as_ref()),
            Dispatch::x(3),
            &[&pcm, &filterbank],
            &[],
            3 * 80,
            &params,
        )?;
        return Ok(true);
    }
    eval_rope_and_mrope(case, registry)
}

fn eval_rope_and_mrope(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    if id == ID_ROPE_INTERLEAVED || id == ID_ROPE_NEOX {
        let vec_x = synth_f32(2 * 128, 0.05, 0.1);
        let mut cpu_out = vec_x.clone();
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([1, 2, 128]), &vec_x)?;
        if id == ID_ROPE_INTERLEAVED {
            rope_interleaved_cpu(&mut cpu_out, 1, 2, 128, 3);
            rope_interleaved_gpu(registry.rope_interleaved.as_ref(), &gpu_x, 1, 2, 128, 3)?;
        } else {
            rope_neox_cpu(&mut cpu_out, 1, 2, 128, 3);
            rope_neox_gpu(registry.rope_neox.as_ref(), &gpu_x, 1, 2, 128, 3)?;
        }
        verify_parity_slice(case.variant, &gpu_x.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_MROPE_INTERLEAVED || id == ID_MROPE_NEOX {
        let head_dim = 128usize;
        let vec_x = synth_f32(2 * head_dim, 0.05, 0.1);
        let pos_arr = [[2_u32, 3_u32, 4_u32]];
        let pos_flat = [2_u32, 3_u32, 4_u32];
        let mut cpu_out = vec_x.clone();
        if id == ID_MROPE_INTERLEAVED {
            mrope_interleaved_cpu(
                &mut cpu_out,
                1,
                2,
                head_dim,
                &pos_arr,
                MROPE_DEFAULT_SECTION,
            );
        } else {
            mrope_neox_cpu(
                &mut cpu_out,
                1,
                2,
                head_dim,
                &pos_arr,
                MROPE_DEFAULT_SECTION,
            );
        }
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([1, 2, head_dim]), &vec_x)?;
        let gpu_p = GpuTensor::from_u32(Arc::clone(dev), Shape::from([1, 3]), &pos_flat)?;
        if id == ID_MROPE_INTERLEAVED {
            mrope_interleaved_gpu(
                registry.mrope_interleaved.as_ref(),
                &gpu_x,
                &gpu_p,
                1,
                2,
                head_dim,
                MROPE_DEFAULT_SECTION,
            )?;
        } else {
            mrope_neox_gpu(
                registry.mrope_neox.as_ref(),
                &gpu_x,
                &gpu_p,
                1,
                2,
                head_dim,
                MROPE_DEFAULT_SECTION,
            )?;
        }
        verify_parity_slice(case.variant, &gpu_x.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_MROPE_POSITIONS {
        let segs = [
            MropeSegment::text(0, 2, 0),
            MropeSegment {
                token_start: 2,
                token_count: 4,
                base_pos: 2,
                kind: 1,
                grid_t: 1,
                grid_h: 2,
                grid_w: 2,
                pad: 0,
            },
        ];
        let mut cpu_pos = vec![0_u32; 18];
        mrope_positions_flat_cpu(&segs, 6, &mut cpu_pos)?;
        let seg_words: &[u32] = bytemuck::cast_slice(&segs);
        let gpu_s =
            GpuTensor::from_u32(Arc::clone(dev), Shape::from([seg_words.len()]), seg_words)?;
        let gpu_y = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([6, 3]))?;
        mrope_positions_gpu(registry.mrope_positions.as_ref(), &gpu_s, &gpu_y, 6, 2)?;
        if gpu_y.read_u32()? != cpu_pos {
            return Err(Error::Compute(
                "mrope_positions GPU/CPU mismatch".to_owned(),
            ));
        }
        return Ok(true);
    }
    eval_moe_and_sampling_tail(case, registry)
}

fn verify_router_indices(variant: &str, actual: &[u32], expected: &[u32]) -> Result<()> {
    if actual != expected {
        return Err(Error::Compute(format!(
            "{variant}: router out_indices mismatch (actual={actual:?}, expected={expected:?})"
        )));
    }
    Ok(())
}

fn eval_moe_and_sampling_tail(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;

    if id == ID_MOE_ROUTER {
        let logits = synth_f32(NUM_EXPERTS, 0.15, 0.0);
        let ebias = synth_f32(NUM_EXPERTS, 0.01, 0.0);
        let (mut cpu_idx, mut cpu_w) = ([0_u32; TOPK], [0.0_f32; TOPK]);
        router_sigmoid_group_cpu(&logits, &ebias, 2.5, TOPK_GROUP, &mut cpu_idx, &mut cpu_w);
        let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([NUM_EXPERTS]), &logits)?;
        let gpu_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([NUM_EXPERTS]), &ebias)?;
        let gpu_i = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([TOPK]))?;
        let gpu_w = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TOPK]))?;
        router_sigmoid_group_gpu(
            registry.moe_router.as_ref(),
            &gpu_l,
            &gpu_b,
            &gpu_i,
            &gpu_w,
            2.5,
            TOPK_GROUP,
        )?;
        verify_router_indices(case.variant, &gpu_i.read_u32()?, &cpu_idx)?;
        verify_parity_slice(case.variant, &gpu_w.read_f32()?, &cpu_w, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_FUSED_MOE_ROUTER || id == ID_ROUTER_GEMV_LOGITS || id == ID_ROUTER_TOPK_GROUP_SELECT
    {
        let hdim = 64usize;
        let vec_x = synth_f32(hdim, 0.05, 0.02);
        let gw_host = synth_f32(NUM_EXPERTS * hdim, 0.03, 0.0);
        let eb_host = synth_f32(NUM_EXPERTS, 0.01, 0.0);
        let params = FusedRouterParams {
            hidden_dim: 64,
            routed_scaling: 2.5,
            topk_group: 4,
            router_denom_eps: 1e-20,
            slot_base: 0,
            num_experts: 128,
            is_softmax: 0,
            top_k: 8,
        };
        let (mut cpu_idx, mut cpu_w) = ([0_u32; TOPK], [0.0_f32; TOPK]);
        router_single_dispatch_cpu(&mut RouterSingleDispatchCpuInputs {
            x: &vec_x,
            gate_weight: &gw_host,
            expert_bias: &eb_host,
            hidden_dim: hdim,
            routed_scaling: 2.5,
            topk_group: 4,
            out_indices: &mut cpu_idx,
            out_weights: &mut cpu_w,
        });
        let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([hdim]), &vec_x)?;
        let gpu_gw =
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([NUM_EXPERTS, hdim]), &gw_host)?;
        let gpu_eb = GpuTensor::from_f32(Arc::clone(dev), Shape::from([NUM_EXPERTS]), &eb_host)?;
        let gpu_i = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([TOPK]))?;
        let gpu_wt = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TOPK]))?;
        let single_t = RouterSingleDispatchTensors {
            x: &gpu_x,
            gate_weight: &gpu_gw,
            expert_bias: &gpu_eb,
            out_indices: &gpu_i,
            out_weights: &gpu_wt,
        };
        if id == ID_FUSED_MOE_ROUTER {
            router_single_dispatch_gpu(
                registry.fused_moe_router.as_ref(),
                &single_t,
                hdim,
                2.5,
                4,
            )?;
        } else {
            let gpu_l = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([NUM_EXPERTS]))?;
            router_split_dispatch_gpu(
                registry.router_gemv_logits.as_ref(),
                registry.router_topk_group_select.as_ref(),
                &single_t,
                &gpu_l,
                &params,
            )?;
        }
        verify_router_indices(case.variant, &gpu_i.read_u32()?, &cpu_idx)?;
        verify_parity_slice(case.variant, &gpu_wt.read_f32()?, &cpu_w, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_SOFTMAX_TOPK {
        let logits = synth_f32(64, 0.2, 0.0);
        let (mut cpu_idx, mut cpu_w) = (vec![0_u32; 8], vec![0.0_f32; 8]);
        router_softmax_topk_cpu(&logits, 8, true, &mut cpu_idx, &mut cpu_w);
        let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([64]), &logits)?;
        let gpu_i = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([8]))?;
        let gpu_w = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([8]))?;
        router_softmax_topk_gpu(
            registry.softmax_topk.as_ref(),
            &gpu_l,
            &gpu_i,
            &gpu_w,
            8,
            true,
        )?;
        verify_router_indices(case.variant, &gpu_i.read_u32()?, &cpu_idx)?;
        verify_parity_slice(case.variant, &gpu_w.read_f32()?, &cpu_w, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_MOE_TOPK_RADIX_SELECT {
        registry.try_get_lazy_pipeline(ID_MOE_TOPK_RADIX_SELECT)?;
        let logits = synth_f32(256, 0.15, 0.0);
        let (mut cpu_idx, mut cpu_w) = (vec![0_u32; 8], vec![0.0_f32; 8]);
        router_softmax_topk_cpu(&logits, 8, true, &mut cpu_idx, &mut cpu_w);
        let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([256]), &logits)?;
        let gpu_i = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([8]))?;
        let gpu_w = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([8]))?;
        registry.moe_topk_radix_select(&gpu_l, &gpu_i, &gpu_w, 8, true)?;
        verify_router_indices(case.variant, &gpu_i.read_u32()?, &cpu_idx)?;
        verify_parity_slice(case.variant, &gpu_w.read_f32()?, &cpu_w, case.tolerance)?;
        return Ok(true);
    }
    eval_moe_combine_and_prerouter(case, registry)
}

fn eval_moe_combine_and_prerouter(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    if id == ID_SORT_BY_EXPERT || id == ID_UNSORT || id == ID_MOE_COMBINE {
        let vec_x = synth_f32(4 * 32, 0.05, 0.2);
        let order = [2_u32, 0, 3, 1];
        if id == ID_SORT_BY_EXPERT {
            let mut cpu_out = vec![0.0_f32; 128];
            sort_by_expert_cpu(&vec_x, &order, 32, &mut cpu_out);
            let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 32]), &vec_x)?;
            let gpu_o = GpuTensor::from_u32(Arc::clone(dev), Shape::from([4]), &order)?;
            let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([4, 32]))?;
            sort_by_expert_gpu(
                registry.sort_by_expert.as_ref(),
                &gpu_x,
                &gpu_o,
                &gpu_y,
                4,
                32,
            )?;
            verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        } else if id == ID_UNSORT {
            let mut cpu_out = vec![0.0_f32; 128];
            unsort_cpu(&vec_x, &order, 32, &mut cpu_out);
            let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 32]), &vec_x)?;
            let gpu_o = GpuTensor::from_u32(Arc::clone(dev), Shape::from([4]), &order)?;
            let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([4, 32]))?;
            unsort_gpu(registry.unsort.as_ref(), &gpu_x, &gpu_o, &gpu_y, 4, 32)?;
            verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        } else {
            let weights = [0.6_f32, 0.4, 0.7, 0.3];
            let mut cpu_out = vec![0.0_f32; 64];
            moe_combine_cpu(&vec_x, &weights, 2, 2, 32, &mut cpu_out);
            let gpu_x = GpuTensor::from_f32(Arc::clone(dev), Shape::from([4, 32]), &vec_x)?;
            let gpu_w = GpuTensor::from_f32(Arc::clone(dev), Shape::from([2, 2]), &weights)?;
            let gpu_y = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([2, 32]))?;
            moe_combine_gpu(
                registry.moe_combine.as_ref(),
                &gpu_x,
                &gpu_w,
                &gpu_y,
                2,
                2,
                32,
            )?;
            verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)?;
        }
        return Ok(true);
    }
    if id == ID_PREROUTER {
        let feat = synth_f32(16, 0.05, 0.1);
        let w_init = synth_f32(128 * 16, 0.02, 0.005);
        let w_fc1 = synth_f32(32 * 16, 0.03, 0.01);
        let w_fc2 = synth_f32(128 * 32, 0.03, -0.01);
        let params = PrerouterParams {
            feat_dim: 16,
            hidden_dim: 32,
            num_experts: 128,
            topk: 8,
        };
        let cpu_reg = cpu_ref_registry()?;
        dual_f32_out(
            case,
            (registry.prerouter.as_ref(), dev, cpu_reg.prerouter.as_ref()),
            Dispatch::x(1),
            &[&feat, &w_init, &w_fc1, &w_fc2],
            &[],
            128,
            &params,
        )?;
        return Ok(true);
    }
    eval_sampling_cases(case, registry)
}

fn eval_sampling_cases(case: &OpCase, registry: &KernelRegistry) -> Result<bool> {
    let dev = &registry.device;
    let id = case.kernel_id;
    if id == ID_ARGMAX || id == ID_ARGMAX_MASKED {
        let mut logits = synth_f32(256, 0.1, 0.0);
        if let Some(slot) = logits.get_mut(73) {
            *slot = 99.0;
        }
        if id == ID_ARGMAX {
            let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([256]), &logits)?;
            let gpu_o = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([1]))?;
            let expected = argmax_cpu(&logits)?;
            argmax_gpu(registry.argmax.as_ref(), &gpu_l, &gpu_o, None)?;
            if gpu_o.read_u32()?.first().copied() != Some(expected.get()) {
                return Err(Error::Compute("argmax mismatch".to_owned()));
            }
        } else {
            let mut mask = [u32::MAX; 8];
            mask[2] &= !(1_u32 << 9);
            if let Some(slot) = logits.get_mut(41) {
                *slot = 88.0;
            }
            let gpu_l2 = GpuTensor::from_f32(Arc::clone(dev), Shape::from([256]), &logits)?;
            let gpu_m = GpuTensor::from_u32(Arc::clone(dev), Shape::from([8]), &mask)?;
            let gpu_o = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([1]))?;
            let expected = argmax_masked_cpu(&logits, &mask)?;
            let params = ArgmaxParams { size: 256 };
            dispatch_kernel_sync(
                dev.as_ref(),
                registry.argmax_masked.as_ref(),
                Dispatch::x(1),
                &[&gpu_l2, &gpu_o, &gpu_m],
                &params,
            )?;
            if gpu_o.read_u32()?.first().copied() != Some(expected.get()) {
                return Err(Error::Compute("argmax_masked mismatch".to_owned()));
            }
        }
        return Ok(true);
    }
    if id == ID_REPETITION_PENALTY {
        let logits = synth_f32(128, 0.2, 0.5);
        let hist = [TokenId::new(3), TokenId::new(17), TokenId::new(42)];
        let mut cpu_out = logits.clone();
        repetition_penalty_cpu(&mut cpu_out, &hist, 1.25);
        let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([128]), &logits)?;
        let gpu_h = GpuTensor::from_u32(Arc::clone(dev), Shape::from([3]), &[3_u32, 17, 42])?;
        repetition_penalty_gpu(registry.repetition_penalty.as_ref(), &gpu_l, &gpu_h, 1.25)?;
        verify_parity_slice(case.variant, &gpu_l.read_f32()?, &cpu_out, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_SAMPLE_REDUCE {
        let n_cand = LM_HEAD_TOPK_PER_WG;
        let mut vals = synth_f32(n_cand, 0.2, 0.0);
        if let Some(slot) = vals.get_mut(2) {
            *slot = 42.0;
        }
        let ids: Vec<u32> = (0..n_cand)
            .map(|idx| {
                let [b0, b1, b2, b3, ..] = (idx as u64).to_le_bytes();
                u32::from_le_bytes([b0, b1, b2, b3]) + 10
            })
            .collect();
        let gpu_v = GpuTensor::from_f32(Arc::clone(dev), Shape::from([n_cand]), &vals)?;
        let gpu_i = GpuTensor::from_u32(Arc::clone(dev), Shape::from([n_cand]), &ids)?;
        let gpu_r = GpuTensor::from_u32(Arc::clone(dev), Shape::from([16]), &[0_u32; 16])?;
        let gpu_s = GpuTensor::from_u32(Arc::clone(dev), Shape::from([16]), &[0_u32; 16])?;
        let params = SampleReduceParams {
            num_candidates: u32::try_from(n_cand).map_err(|err| Error::Compute(err.to_string()))?,
            temperature: 0.0,
            random_u: 0.25,
            ring_slot: 0,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.sample_reduce.as_ref(),
            Dispatch::x(1),
            &[&gpu_v, &gpu_i, &gpu_r, &gpu_s],
            &params,
        )?;
        if gpu_r.read_u32()?.first().copied() != Some(12) {
            return Err(Error::Compute(
                "sample_reduce greedy token mismatch".to_owned(),
            ));
        }
        return Ok(true);
    }
    if id == ID_ROUTER_RESOLVE_SLOTS {
        let raw_ids = [0_u32, 2, 1, 3];
        let lut = [2_u32, 0x8000_0000, 5, 1];
        let w_init = [0.25_f32; 4];
        let cpu_reg = cpu_ref_registry()?;
        let params = RouterResolveParams {
            layer_idx: 0,
            top_k: 4,
            lut_stride: 4,
            slots_per_chunk: 0,
        };
        let run_res = |target_dev: &Arc<dyn gpu_compute::ComputeDevice>,
                       kern: &dyn gpu_compute::ComputeKernel|
         -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
            let gi = GpuTensor::from_u32(Arc::clone(target_dev), Shape::from([4]), &raw_ids)?;
            let gl = GpuTensor::from_u32(Arc::clone(target_dev), Shape::from([4]), &lut)?;
            let gs = GpuTensor::from_u32(Arc::clone(target_dev), Shape::from([4]), &[0_u32; 4])?;
            let gm = GpuTensor::from_u32(Arc::clone(target_dev), Shape::from([4]), &[0_u32; 4])?;
            let gw = GpuTensor::from_f32(Arc::clone(target_dev), Shape::from([4]), &w_init)?;
            dispatch_kernel_sync(
                target_dev.as_ref(),
                kern,
                Dispatch::x(1),
                &[&gi, &gl, &gs, &gm, &gw],
                &params,
            )?;
            Ok((gs.read_u32()?, gm.read_u32()?, gw.read_f32()?))
        };
        let (gpu_slots, gpu_miss, gpu_w) = run_res(dev, registry.router_resolve_slots.as_ref())?;
        let (cpu_slots, cpu_miss, cpu_w) =
            run_res(&cpu_reg.device, cpu_reg.router_resolve_slots.as_ref())?;
        if gpu_slots != cpu_slots || gpu_miss != cpu_miss {
            return Err(Error::Compute("router_resolve_slots mismatch".to_owned()));
        }
        verify_parity_slice(case.variant, &gpu_w, &cpu_w, case.tolerance)?;
        return Ok(true);
    }
    if id == ID_STOCHASTIC_SAMPLE {
        if dev.as_any().is::<CpuDevice>() {
            return Err(Error::Compute(
                "stochastic_sample OpCase requires a real GPU device, not CpuDevice".to_owned(),
            ));
        }
        let mut logits = vec![-50.0_f32; 64];
        if let Some(slot) = logits.get_mut(19) {
            *slot = 50.0;
        }
        let gpu_l = GpuTensor::from_f32(Arc::clone(dev), Shape::from([64]), &logits)?;
        let params = StochasticSampleParams {
            size: 64,
            temperature: 0.5,
            top_k: 8,
            top_p: 0.95,
            seed_lo: 12345,
            seed_hi: 67890,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            registry.stochastic_sample.as_ref(),
            Dispatch::x(1),
            &[&gpu_l],
            &params,
        )?;
        let perturbed = gpu_l.read_f32()?;
        if argmax_cpu(&perturbed)? != TokenId::new(19) {
            return Err(Error::Compute(
                "stochastic_sample peaked logit mismatch".to_owned(),
            ));
        }
        return Ok(true);
    }
    Ok(false)
}
