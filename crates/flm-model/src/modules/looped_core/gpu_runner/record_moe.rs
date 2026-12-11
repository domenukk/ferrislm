//! MoE expert bank dispatch helpers (resident & streamed `NVFP4`, K-quant, and exact `F32`)
//! plus shared linear/timestamp helpers for [`super::record`] (`Track L200`).

use flm_common::{Error, Result, WeightScheme, sampling::f64_to_f32_lossy};
use flm_ops::kernels::{
    inkling::{
        InklingKernelSet, InklingMoeNvfp4Bindings, InklingMoeNvfp4Dims, InklingSconvBindings,
        record_inkling_f32_gemv, record_inkling_moe_combine, record_inkling_moe_nvfp4,
        record_inkling_sconv_step, record_inkling_situ_act,
    },
    moe_kquant::{MoeKquantDispatchDims, record_gather_qmv_kquant_windowed},
    qmv_kquant::record_qmv_kquant_bindings,
    strata::record_strata_bf16_gemv_bindings,
};
use flm_safetensors::GgufTensorType;
use gpu_compute::{Binding, CommandStream, buffer::BindingSlice};

use super::{
    InklingGpuRunner,
    expert_cache::ExpertSlotPool,
    kv_state::{GpuConvSlot, GpuStepScratch, to_u32, to_u64},
    weights::{
        GpuExpertBank, GpuExpertStorage, GpuLinearWeight, GpuPhysicalLayer, QuantKernelCache,
        gguf_to_kquant_scheme,
    },
};
use crate::modules::looped_core::kv_f32::{
    ONE_F32, ONE_F64, ONE_USIZE, ZERO_F32, ZERO_USIZE, checked_mul, shape_err,
};

const BYTES_PER_F32_U64: u64 = 4;
const STATIC_CONV_MULT: usize = 1;
const DYNAMIC_CONV_MULT: usize = 2;

pub(super) const TS_SUFFIX_START: &str = "_s";
pub(super) const TS_SUFFIX_END: &str = "_e";
pub(super) const TS_STEM_ATTN_PROJ: &str = "attn_proj";
pub(super) const TS_STEM_NOPE_ATTN: &str = "nope_attn";
pub(super) const TS_STEM_ATTN_OUT: &str = "attn_out";
pub(super) const TS_STEM_MOE_NVFP4: &str = "moe_nvfp4";
pub(super) const TS_STEM_MOE_KQ: &str = "moe_kq";
pub(super) const TS_STEM_LM_HEAD: &str = "lm_head";
pub(super) const TS_ATTN_PROJ_START: &str = "attn_proj_s";
pub(super) const TS_ATTN_PROJ_END: &str = "attn_proj_e";
pub(super) const TS_NOPE_ATTN_START: &str = "nope_attn_s";
pub(super) const TS_NOPE_ATTN_END: &str = "nope_attn_e";
pub(super) const TS_ATTN_OUT_START: &str = "attn_out_s";
pub(super) const TS_ATTN_OUT_END: &str = "attn_out_e";
pub(super) const TS_MOE_NVFP4_START: &str = "moe_nvfp4_s";
pub(super) const TS_MOE_NVFP4_END: &str = "moe_nvfp4_e";
pub(super) const TS_MOE_KQ_START: &str = "moe_kq_s";
pub(super) const TS_MOE_KQ_END: &str = "moe_kq_e";
pub(super) const TS_LM_HEAD_START: &str = "lm_head_s";
pub(super) const TS_LM_HEAD_END: &str = "lm_head_e";

pub(super) fn copy_vec(
    stream: &mut CommandStream,
    src: &dyn Binding,
    src_elem_off: usize,
    dst: &dyn Binding,
    dst_elem_off: usize,
    elems: usize,
) -> Result<()> {
    let sb = to_u64(src_elem_off, "copy src_off")?.saturating_mul(BYTES_PER_F32_U64);
    let db = to_u64(dst_elem_off, "copy dst_off")?.saturating_mul(BYTES_PER_F32_U64);
    let sz = to_u64(elems, "copy len")?.saturating_mul(BYTES_PER_F32_U64);
    stream
        .copy_buffer_offsets(src, sb, dst, db, sz)
        .map_err(|err| Error::Compute(format!("GPU copy_buffer_offsets failed: {err}")))
}

pub(super) fn maybe_ts(stream: &mut CommandStream, enabled: bool, label: &str) {
    if enabled && let Err(err) = stream.timestamp(label) {
        tracing::trace!(label, error = %err, "GPU timestamp query skipped");
    }
}

pub(super) fn conv_inv_scale(n_conv: usize, has_dynamic: bool) -> Result<f32> {
    let mult = if has_dynamic {
        DYNAMIC_CONV_MULT
    } else {
        STATIC_CONV_MULT
    };
    let denom = to_u32(
        checked_mul(mult, n_conv, "conv scale")?.saturating_add(ONE_USIZE),
        "conv denom",
    )?;
    Ok(f64_to_f32_lossy(ONE_F64 / f64::from(denom).sqrt(), ONE_F32))
}

pub(super) fn inv_sqrt(n: usize) -> Result<f32> {
    let nu = to_u32(n, "inv_sqrt dim")?;
    Ok(f64_to_f32_lossy(ONE_F64 / f64::from(nu).sqrt(), ONE_F32))
}

pub(super) fn record_linear(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    qk: &QuantKernelCache,
    weight: &GpuLinearWeight,
    input: &dyn Binding,
    output: &dyn Binding,
) -> Result<()> {
    match weight {
        GpuLinearWeight::Kquant {
            dtype,
            scheme,
            words,
            out_features,
            in_features,
        } => {
            let kernel = qk.qmv(*dtype)?;
            record_qmv_kquant_bindings(
                stream,
                kernel,
                (input, words, output, None),
                *scheme,
                (*out_features, *in_features),
            )
        }
        GpuLinearWeight::Bf16 {
            words,
            out_features,
            in_features,
        } => {
            let kernel = qk.bf16()?;
            record_strata_bf16_gemv_bindings(
                stream,
                kernel,
                (input, words, output),
                (ONE_USIZE, *out_features, *in_features),
                ONE_F32,
            )
        }
        GpuLinearWeight::F32 {
            weights,
            out_features,
            in_features,
        } => record_inkling_f32_gemv(
            stream,
            ks.f32_gemv.as_ref(),
            (input, weights, output),
            (*out_features, *in_features),
            (ZERO_USIZE, ZERO_USIZE),
            ONE_F32,
        ),
    }
}

fn dispatch_nvfp4_banks(
    stream: &mut CommandStream,
    ks: &InklingKernelSet,
    banks: &[GpuExpertBank],
    scales: &dyn Binding,
    (in_x, indices, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (out_f, in_f, top_k, total_experts, stride_words): (usize, usize, usize, usize, usize),
    (situ_caps, per_slot_input): (Option<(f32, f32)>, bool),
) -> Result<()> {
    let is_situ = situ_caps.is_some();
    let (gcap, ucap) = match situ_caps {
        Some(caps) => caps,
        None => (ZERO_F32, ZERO_F32),
    };
    let kernel = if is_situ {
        ks.moe_nvfp4_situ_down.as_ref()
    } else {
        ks.moe_nvfp4.as_ref()
    };
    let multi = banks.len() > ONE_USIZE;
    for bank in banks {
        record_inkling_moe_nvfp4(
            stream,
            kernel,
            &InklingMoeNvfp4Bindings {
                in_x,
                expert_indices: indices,
                w_nvfp4: &bank.buffer,
                expert_scales: scales,
                out_y,
            },
            &InklingMoeNvfp4Dims {
                out_features: out_f,
                in_features: in_f,
                top_k,
                num_experts: total_experts,
                expert_stride_words: stride_words,
                bank: multi.then_some((bank.bank_base, bank.bank_count)),
                is_situ_down: is_situ,
                per_slot_input,
                gate_softcap: gcap,
                up_softcap: ucap,
            },
        )?;
    }
    Ok(())
}

fn dispatch_kquant_banks(
    stream: &mut CommandStream,
    qk: &QuantKernelCache,
    (dtype, scheme): (GgufTensorType, WeightScheme),
    banks: &[GpuExpertBank],
    (in_x, indices, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (out_f, in_f, top_k, total_experts, stride_words): (usize, usize, usize, usize, usize),
    per_slot_input: bool,
) -> Result<()> {
    let kernel = qk.moe_gather(dtype)?;
    let dims = MoeKquantDispatchDims {
        out_features: out_f,
        in_features: in_f,
        slots: top_k,
        num_experts: total_experts,
        expert_stride_words: stride_words,
    };
    let multi = banks.len() > ONE_USIZE;
    for bank in banks {
        record_gather_qmv_kquant_windowed(
            stream,
            kernel,
            (in_x, indices, &bank.buffer, out_y),
            scheme,
            dims,
            multi.then_some((bank.bank_base, bank.bank_count)),
            per_slot_input,
        )?;
    }
    Ok(())
}

pub(super) fn record_resident_moe(
    runner: &InklingGpuRunner,
    stream: &mut CommandStream,
    scratch: &GpuStepScratch,
    layer: &GpuPhysicalLayer,
    host_indices_opt: Option<&[u32]>,
    prof: bool,
) -> Result<&'static str> {
    let cfg = runner.config();
    let ks = &runner.kernels;
    let qk = &runner.quant_kernels;
    let top_k = cfg.num_experts_per_tok;
    let inter = cfg.intermediate_size;
    let gcap = match cfg.mlp_gate_softcap {
        Some(v) => v,
        None => ZERO_F32,
    };
    let ucap = match cfg.mlp_up_softcap {
        Some(v) => v,
        None => ZERO_F32,
    };
    let is_nvfp4_gu = matches!(layer.gate_up_exps, GpuExpertStorage::ResidentNvfp4 { .. });
    let is_nvfp4_dn = matches!(layer.down_exps, GpuExpertStorage::ResidentNvfp4 { .. });

    maybe_ts(
        stream,
        prof,
        if is_nvfp4_gu {
            TS_MOE_NVFP4_START
        } else {
            TS_MOE_KQ_START
        },
    );
    match &layer.gate_up_exps {
        GpuExpertStorage::ResidentNvfp4 {
            banks,
            scales,
            num_experts,
            expert_stride_words,
            out_features,
            in_features,
        } => dispatch_nvfp4_banks(
            stream,
            ks,
            banks,
            scales,
            (
                &scratch.ffn_normed,
                &scratch.router_indices,
                &scratch.gate_up_out,
            ),
            (
                *out_features,
                *in_features,
                top_k,
                *num_experts,
                *expert_stride_words,
            ),
            (None, false),
        )?,
        GpuExpertStorage::ResidentKquant {
            dtype,
            scheme,
            banks,
            num_experts,
            expert_stride_words,
            out_features,
            in_features,
        } => dispatch_kquant_banks(
            stream,
            qk,
            (*dtype, *scheme),
            banks,
            (
                &scratch.ffn_normed,
                &scratch.router_indices,
                &scratch.gate_up_out,
            ),
            (
                *out_features,
                *in_features,
                top_k,
                *num_experts,
                *expert_stride_words,
            ),
            false,
        )?,
        GpuExpertStorage::ResidentF32 {
            experts,
            out_features,
            in_features,
        } => {
            let idxs = host_indices_opt.ok_or_else(|| {
                Error::Compute("ResidentF32 experts require host router indices".to_owned())
            })?;
            for (k, &exp) in idxs.iter().enumerate() {
                let w = experts
                    .get(exp as usize)
                    .ok_or_else(|| shape_err("ResidentF32 gate_up expert OOB".to_owned()))?;
                record_inkling_f32_gemv(
                    stream,
                    ks.f32_gemv.as_ref(),
                    (&scratch.ffn_normed, w, &scratch.gate_up_out),
                    (*out_features, *in_features),
                    (ZERO_USIZE, k * (*out_features)),
                    ONE_F32,
                )?;
            }
        }
        GpuExpertStorage::Streamed(_) => {
            return Err(Error::Compute(
                "unexpected Streamed storage in resident gate_up path".to_owned(),
            ));
        }
    }
    if is_nvfp4_dn != is_nvfp4_gu {
        maybe_ts(
            stream,
            prof,
            if is_nvfp4_gu {
                TS_MOE_NVFP4_END
            } else {
                TS_MOE_KQ_END
            },
        );
        maybe_ts(
            stream,
            prof,
            if is_nvfp4_dn {
                TS_MOE_NVFP4_START
            } else {
                TS_MOE_KQ_START
            },
        );
    }
    record_resident_down(
        (ks, qk),
        stream,
        scratch,
        &layer.down_exps,
        host_indices_opt,
        (top_k, inter, gcap, ucap),
    )?;
    Ok(if is_nvfp4_dn {
        TS_MOE_NVFP4_END
    } else {
        TS_MOE_KQ_END
    })
}

fn record_resident_down(
    (ks, qk): (&InklingKernelSet, &QuantKernelCache),
    stream: &mut CommandStream,
    scratch: &GpuStepScratch,
    down_exps: &GpuExpertStorage,
    host_indices_opt: Option<&[u32]>,
    (top_k, inter, gcap, ucap): (usize, usize, f32, f32),
) -> Result<()> {
    match down_exps {
        GpuExpertStorage::ResidentNvfp4 {
            banks,
            scales,
            num_experts,
            expert_stride_words,
            out_features,
            in_features,
        } => dispatch_nvfp4_banks(
            stream,
            ks,
            banks,
            scales,
            (
                &scratch.gate_up_out,
                &scratch.router_indices,
                &scratch.expert_outs,
            ),
            (
                *out_features,
                *in_features,
                top_k,
                *num_experts,
                *expert_stride_words,
            ),
            (Some((gcap, ucap)), false),
        )?,
        GpuExpertStorage::ResidentKquant {
            dtype,
            scheme,
            banks,
            num_experts,
            expert_stride_words,
            out_features,
            in_features,
        } => {
            record_inkling_situ_act(
                stream,
                ks.situ_act.as_ref(),
                (&scratch.gate_up_out, &scratch.situ_act),
                (top_k, inter),
                (gcap, ucap),
            )?;
            dispatch_kquant_banks(
                stream,
                qk,
                (*dtype, *scheme),
                banks,
                (
                    &scratch.situ_act,
                    &scratch.router_indices,
                    &scratch.expert_outs,
                ),
                (
                    *out_features,
                    *in_features,
                    top_k,
                    *num_experts,
                    *expert_stride_words,
                ),
                true,
            )?;
        }
        GpuExpertStorage::ResidentF32 {
            experts,
            out_features,
            in_features,
        } => {
            record_inkling_situ_act(
                stream,
                ks.situ_act.as_ref(),
                (&scratch.gate_up_out, &scratch.situ_act),
                (top_k, inter),
                (gcap, ucap),
            )?;
            let idxs = host_indices_opt.ok_or_else(|| {
                Error::Compute("ResidentF32 experts require host router indices".to_owned())
            })?;
            for (k, &exp) in idxs.iter().enumerate() {
                let w = experts
                    .get(exp as usize)
                    .ok_or_else(|| shape_err("ResidentF32 down expert OOB".to_owned()))?;
                record_inkling_f32_gemv(
                    stream,
                    ks.f32_gemv.as_ref(),
                    (&scratch.situ_act, w, &scratch.expert_outs),
                    (*out_features, *in_features),
                    (k * (*in_features), k * (*out_features)),
                    ONE_F32,
                )?;
            }
        }
        GpuExpertStorage::Streamed(_) => {
            return Err(Error::Compute(
                "unexpected Streamed storage in resident down path".to_owned(),
            ));
        }
    }
    Ok(())
}

pub(super) fn record_streamed_pool_proj(
    stream: &mut CommandStream,
    (ks, qk): (&InklingKernelSet, &QuantKernelCache),
    (pool, dtype): (&ExpertSlotPool, GgufTensorType),
    (in_x, slot_indices_buf, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    host_slot_ids: &[u32],
    (out_f, in_f, top_k): (usize, usize, usize),
    (situ_caps, per_slot_input): (Option<(f32, f32)>, bool),
) -> Result<()> {
    if dtype == GgufTensorType::Nvfp4 {
        return dispatch_nvfp4_banks(
            stream,
            ks,
            &pool.banks,
            &pool.scales,
            (in_x, slot_indices_buf, out_y),
            (out_f, in_f, top_k, pool.capacity, pool.stride_words),
            (situ_caps, per_slot_input),
        );
    }
    if let Some(scheme) = gguf_to_kquant_scheme(dtype) {
        return dispatch_kquant_banks(
            stream,
            qk,
            (dtype, scheme),
            &pool.banks,
            (in_x, slot_indices_buf, out_y),
            (out_f, in_f, top_k, pool.capacity, pool.stride_words),
            per_slot_input,
        );
    }
    for (k, &slot_u32) in host_slot_ids.iter().enumerate() {
        let slot = slot_u32 as usize;
        let bank = pool
            .banks
            .iter()
            .find(|b| slot >= b.bank_base && slot < b.bank_base + b.bank_count)
            .ok_or_else(|| shape_err("streamed f32 slot bank missing".to_owned()))?;
        let local = slot - bank.bank_base;
        let slice = BindingSlice::elements(&bank.buffer, local * pool.stride_words, out_f * in_f)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let in_off = if per_slot_input { k * in_f } else { ZERO_USIZE };
        record_inkling_f32_gemv(
            stream,
            ks.f32_gemv.as_ref(),
            (in_x, &slice, out_y),
            (out_f, in_f),
            (in_off, k * out_f),
            ONE_F32,
        )?;
    }
    Ok(())
}

pub(super) fn record_moe_tail(
    runner: &InklingGpuRunner,
    stream: &mut CommandStream,
    scratch: &GpuStepScratch,
    layer: &GpuPhysicalLayer,
    conv_slot: &mut GpuConvSlot,
    moe_end_ts: Option<&str>,
) -> Result<()> {
    let cfg = runner.config();
    let ks = &runner.kernels;
    let h = cfg.hidden_size;
    let n_conv = cfg.sconv_kernel_size;
    let post_scale = conv_inv_scale(n_conv, false)?;
    record_inkling_moe_combine(
        stream,
        ks.moe_combine.as_ref(),
        (
            &scratch.expert_outs,
            &scratch.router_weights,
            &scratch.moe_raw,
        ),
        (h, cfg.num_experts_per_tok),
    )?;
    let ws = conv_slot.ffn_post.write_slot;
    record_inkling_sconv_step(
        stream,
        ks.sconv_step.as_ref(),
        &InklingSconvBindings {
            cur: &scratch.moe_raw,
            static_weight: &layer.ffn_post_conv,
            dyn_taps: &scratch.dummy_f32,
            residual: &scratch.after_attn,
            out: &scratch.cur,
            ring: &conv_slot.ffn_post.buffer,
        },
        (h, n_conv, ws),
        ZERO_USIZE,
        true,
        post_scale,
    )?;
    conv_slot.ffn_post.advance();
    if let Some(label) = moe_end_ts {
        maybe_ts(stream, true, label);
    }
    Ok(())
}
