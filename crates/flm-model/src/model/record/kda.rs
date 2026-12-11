//! KDA attention recording: scratch layout, bindings and dispatch for one layer.

use gpu_compute::{Binding, TypedBuffer};

use super::{
    arena::ScratchArena,
    params::BlockIo,
    recorder::GraphRecorder,
    types::{KdaConvBindings, ScratchRegion},
};
use crate::{
    model::graph_weights::KdaWeights,
    modules::kda::{
        ConvChannelBindings, KdaAttention, KdaConvChannels, KdaGateBindings, KdaOutNormBindings,
        KdaProjBindings, KdaRawBindings, KdaRecordBindings, KdaRecordKernels, KdaSsmBindings,
    },
};

/// Per-layer scratch slices of one KDA decode step, carved from the recorder's arena.
struct KdaScratch {
    in_proj_out: Option<TypedBuffer<u32>>,
    q_raw: TypedBuffer<u32>,
    k_raw: TypedBuffer<u32>,
    v_raw: TypedBuffer<u32>,
    f_raw: TypedBuffer<u32>,
    b_raw: TypedBuffer<u32>,
    g_raw: TypedBuffer<u32>,
    q_conv: TypedBuffer<u32>,
    k_conv: TypedBuffer<u32>,
    v_conv: TypedBuffer<u32>,
    decay: TypedBuffer<u32>,
    beta: TypedBuffer<u32>,
    ssm_out: TypedBuffer<u32>,
    norm_out: TypedBuffer<u32>,
}

const KDA_PROLOGUE_FUSED_BINDINGS: u32 = 15;
const KDA_FUSED_DECODE_BINDINGS: u32 = 12;
const KDA_RECURRENT_RMSNORM_GATED_BINDINGS: u32 = 9;
const KDA_FUSED_DECODE_WG_SIZE: u32 = 256;

/// Resolved KDA decode fusion plan shared by [`KdaScratch::alloc`] and `can_fuse_attention_inplace`.
#[derive(Debug, Clone, Copy)]
pub(super) struct KdaFusionPlan {
    pub(super) use_fused_prologue: bool,
    pub(super) can_fused_decode_step: bool,
    pub(super) can_fuse_in_proj: bool,
}

/// Evaluates whether KDA input projections can fuse into one non-aliasing concatenated QMV dispatch.
pub(super) fn kda_fusion_plan(
    device: &dyn gpu_compute::ComputeDevice,
    align_words: usize,
    kda: &KdaAttention,
    weights: &KdaWeights,
) -> KdaFusionPlan {
    let proj = kda.proj_dim;
    let heads = kda.num_heads;
    let caps = device.caps();
    let max_bindings = caps.max_bindings_per_dispatch;
    let use_fused_recurrent = kda.head_dim == flm_ops::kernels::kda::KDA_WORKGROUP_SIZE as usize
        && max_bindings >= KDA_RECURRENT_RMSNORM_GATED_BINDINGS;
    let use_fused_prologue = use_fused_recurrent && max_bindings >= KDA_PROLOGUE_FUSED_BINDINGS;
    let can_fused_decode_step = use_fused_recurrent
        && caps.kind_hint != gpu_compute::DeviceKindHint::Cpu
        && !(kda.is_qwen && crate::modules::kda::decode_fused::is_diag_no_qwen_fused_active())
        && proj == heads.saturating_mul(kda.head_dim)
        && caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.max_workgroup_invocations >= KDA_FUSED_DECODE_WG_SIZE
        && max_bindings >= KDA_FUSED_DECODE_BINDINGS;
    let compact_f = weights.in_proj_compact_f;
    let aliased = super::arena::device_supports_aliased_storage_bindings(device);
    // `kda_decode_fused` reads `in_proj_out` as one RO binding (0 aliasing), and the unfused
    // conv/gating path writes distinct conv/decay/beta buffers (0 aliasing). Only the in-place
    // `kda_prologue_fused` fallback mixes RW (q/k/v) and RO (f/b) on `in_proj_out`.
    let aliasing_safe = aliased || can_fused_decode_step || !use_fused_prologue;
    let can_fuse_in_proj = weights.in_proj.is_some()
        && !kda.has_active_lora()
        && weights.q_lora.is_none()
        && weights.k_lora.is_none()
        && weights.v_lora.is_none()
        && weights.f_lora.is_none()
        && weights.b_lora.is_none()
        && weights.g_lora.is_none()
        && kda.q_proj.out_features == proj
        && kda.k_proj.out_features == proj
        && kda.v_proj.out_features == proj
        && (kda.f_proj.out_features == proj || (kda.is_qwen && kda.f_proj.out_features == heads))
        && kda.g_proj.out_features == proj
        && kda.b_proj.out_features == heads
        && aliasing_safe
        && proj.is_multiple_of(align_words)
        && (!compact_f || can_fused_decode_step);
    KdaFusionPlan {
        use_fused_prologue,
        can_fused_decode_step,
        can_fuse_in_proj,
    }
}

impl KdaScratch {
    fn alloc(
        arena: &mut ScratchArena<'_>,
        kda: &KdaAttention,
        weights: &KdaWeights,
    ) -> flm_common::Result<Self> {
        let proj = kda.proj_dim;
        let heads = kda.num_heads;
        let compact_f = weights.in_proj_compact_f;
        let plan = kda_fusion_plan(arena.device(), arena.align_words, kda, weights);
        if plan.can_fuse_in_proj {
            let total_in = if compact_f {
                proj.saturating_mul(4)
                    .saturating_add(heads.saturating_mul(2))
            } else {
                proj.saturating_mul(5).saturating_add(heads)
            };
            let in_proj_buf = arena.alloc(ScratchRegion::ConcatProjOut, total_in)?;
            let sub = |start: usize, end: usize| {
                crate::modules::ComputeResultExt::compute(in_proj_buf.sub_view(start..end))
            };
            let q_part = sub(0, proj)?;
            let k_part = sub(proj, proj * 2)?;
            let v_part = sub(proj * 2, proj * 3)?;
            let (f_raw, g_raw, b_raw) = if compact_f {
                let g = sub(proj * 3, proj * 4)?;
                let f = sub(proj * 4, proj * 4 + heads)?;
                let b = if heads.is_multiple_of(arena.align_words) {
                    sub(proj * 4 + heads, total_in)?
                } else {
                    // `kda_decode_fused` reads `[q; k; v; g; f; b]` directly from `in_proj_out`
                    // at offset 0 and never binds `b_raw`.
                    sub(0, heads)?
                };
                (f, g, b)
            } else {
                let f = sub(proj * 3, proj * 4)?;
                let g = sub(proj * 4, proj * 5)?;
                let b = sub(proj * 5, total_in)?;
                (f, g, b)
            };
            let (q_raw, k_raw, v_raw, q_conv, k_conv, v_conv) =
                if plan.use_fused_prologue || plan.can_fused_decode_step {
                    (
                        q_part.clone(),
                        k_part.clone(),
                        v_part.clone(),
                        q_part,
                        k_part,
                        v_part,
                    )
                } else {
                    (
                        q_part,
                        k_part,
                        v_part,
                        arena.alloc(ScratchRegion::KdaQueryConv, proj)?,
                        arena.alloc(ScratchRegion::KdaKeyConv, proj)?,
                        arena.alloc(ScratchRegion::KdaValueConv, proj)?,
                    )
                };
            return Ok(Self {
                in_proj_out: Some(in_proj_buf),
                q_raw,
                k_raw,
                v_raw,
                f_raw,
                b_raw,
                g_raw,
                q_conv,
                k_conv,
                v_conv,
                decay: arena.alloc(ScratchRegion::KdaDecay, proj)?,
                beta: arena.alloc(ScratchRegion::KdaBeta, heads)?,
                ssm_out: arena.alloc(ScratchRegion::KdaSsmOut, proj)?,
                norm_out: arena.alloc(ScratchRegion::KdaNormOut, proj)?,
            });
        }
        let can_pack_lora_in_proj_out = !plan.can_fuse_in_proj
            && plan.can_fused_decode_step
            && !kda.is_qwen
            && kda.q_proj.out_features == proj
            && kda.k_proj.out_features == proj
            && kda.v_proj.out_features == proj
            && kda.f_proj.out_features == proj
            && kda.g_proj.out_features == proj
            && kda.b_proj.out_features == heads
            && proj.is_multiple_of(arena.align_words);
        if can_pack_lora_in_proj_out {
            let total_in = proj.saturating_mul(5).saturating_add(heads);
            let in_proj_buf = arena.alloc(ScratchRegion::ConcatProjOut, total_in)?;
            let q_raw = crate::modules::ComputeResultExt::compute(in_proj_buf.sub_view(0..proj))?;
            let k_raw =
                crate::modules::ComputeResultExt::compute(in_proj_buf.sub_view(proj..proj * 2))?;
            let v_raw = crate::modules::ComputeResultExt::compute(
                in_proj_buf.sub_view(proj * 2..proj * 3),
            )?;
            let f_raw = crate::modules::ComputeResultExt::compute(
                in_proj_buf.sub_view(proj * 3..proj * 4),
            )?;
            let g_raw = crate::modules::ComputeResultExt::compute(
                in_proj_buf.sub_view(proj * 4..proj * 5),
            )?;
            let b_raw = crate::modules::ComputeResultExt::compute(
                in_proj_buf.sub_view(proj * 5..total_in),
            )?;
            return Ok(Self {
                in_proj_out: Some(in_proj_buf),
                q_raw,
                k_raw,
                v_raw,
                f_raw,
                g_raw,
                b_raw,
                q_conv: arena.alloc(ScratchRegion::KdaQueryConv, proj)?,
                k_conv: arena.alloc(ScratchRegion::KdaKeyConv, proj)?,
                v_conv: arena.alloc(ScratchRegion::KdaValueConv, proj)?,
                decay: arena.alloc(ScratchRegion::KdaDecay, proj)?,
                beta: arena.alloc(ScratchRegion::KdaBeta, heads)?,
                ssm_out: arena.alloc(ScratchRegion::KdaSsmOut, proj)?,
                norm_out: arena.alloc(ScratchRegion::KdaNormOut, proj)?,
            });
        }
        Ok(Self {
            in_proj_out: None,
            q_raw: arena.alloc(ScratchRegion::KdaQueryRaw, proj)?,
            k_raw: arena.alloc(ScratchRegion::KdaKeyRaw, proj)?,
            v_raw: arena.alloc(ScratchRegion::KdaValueRaw, proj)?,
            f_raw: arena.alloc(ScratchRegion::KdaForgetRaw, proj)?,
            b_raw: arena.alloc(ScratchRegion::KdaBetaRaw, heads)?,
            g_raw: arena.alloc(ScratchRegion::KdaGateRaw, proj)?,
            q_conv: arena.alloc(ScratchRegion::KdaQueryConv, proj)?,
            k_conv: arena.alloc(ScratchRegion::KdaKeyConv, proj)?,
            v_conv: arena.alloc(ScratchRegion::KdaValueConv, proj)?,
            decay: arena.alloc(ScratchRegion::KdaDecay, proj)?,
            beta: arena.alloc(ScratchRegion::KdaBeta, heads)?,
            ssm_out: arena.alloc(ScratchRegion::KdaSsmOut, proj)?,
            norm_out: arena.alloc(ScratchRegion::KdaNormOut, proj)?,
        })
    }
}

fn build_kda_bindings<'a>(
    scratch: &'a KdaScratch,
    weights: &'a KdaWeights,
    conv: &KdaConvBindings<'a>,
    io: &BlockIo<'a>,
    lora_scratch: Option<&'a dyn Binding>,
) -> KdaRecordBindings<'a> {
    KdaRecordBindings {
        in_x: io.in_x,
        out_y: io.out_y,
        proj: KdaProjBindings {
            q: weights.q.with_lora(weights.q_lora.as_ref()),
            k: weights.k.with_lora(weights.k_lora.as_ref()),
            v: weights.v.with_lora(weights.v_lora.as_ref()),
            f: weights.f.with_lora(weights.f_lora.as_ref()),
            b: weights.b.with_lora(weights.b_lora.as_ref()),
            g: weights.g.with_lora(weights.g_lora.as_ref()),
            o: weights.o.with_lora(weights.o_lora.as_ref()),
        },
        raw: KdaRawBindings {
            q: &scratch.q_raw,
            k: &scratch.k_raw,
            v: &scratch.v_raw,
            f: &scratch.f_raw,
            b: &scratch.b_raw,
            g: &scratch.g_raw,
        },
        conv: KdaConvChannels {
            q: ConvChannelBindings {
                weight: &weights.q_conv,
                state: conv.q,
                out: &scratch.q_conv,
            },
            k: ConvChannelBindings {
                weight: &weights.k_conv,
                state: conv.k,
                out: &scratch.k_conv,
            },
            v: ConvChannelBindings {
                weight: &weights.v_conv,
                state: conv.v,
                out: &scratch.v_conv,
            },
        },
        gate: KdaGateBindings {
            decay: &scratch.decay,
            beta: &scratch.beta,
            dt_bias: &weights.dt_bias,
            a_log: &weights.a_log,
        },
        ssm: KdaSsmBindings {
            state: conv.ssm,
            out: &scratch.ssm_out,
        },
        out_norm: KdaOutNormBindings {
            weight: &weights.o_norm,
            out: &scratch.norm_out,
        },
        lora_scratch,
    }
}

impl GraphRecorder<'_, '_> {
    pub(super) fn record_kda_with_norm(
        &mut self,
        kda: &KdaAttention,
        weights: &KdaWeights,
        conv: &KdaConvBindings<'_>,
        io: &BlockIo<'_>,
        norm_prologue: Option<(&dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        let scratch = KdaScratch::alloc(&mut self.scratch, kda, weights)?;
        let max_kda_lora_rank = [
            kda.q_lora.as_ref().map(|d| d.rank),
            kda.k_lora.as_ref().map(|d| d.rank),
            kda.v_lora.as_ref().map(|d| d.rank),
            kda.f_lora.as_ref().map(|d| d.rank),
            kda.b_lora.as_ref().map(|d| d.rank),
            kda.g_lora.as_ref().map(|d| d.rank),
            kda.o_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(crate::constants::LORA_RANK);
        let lora_scratch =
            self.alloc_lora_scratch_with_rank(kda.has_active_lora(), max_kda_lora_rank)?;
        let lora_scratch_binding = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
        let kernels = KdaRecordKernels::from(self.params.kernels);
        let bindings = build_kda_bindings(&scratch, weights, conv, io, lora_scratch_binding);
        let packed_in_proj_out = scratch.in_proj_out.as_ref().map(|b| -> &dyn Binding { b });
        let fused_in_proj = scratch
            .in_proj_out
            .as_ref()
            .zip(weights.in_proj.as_ref())
            .map(
                |(out, w)| -> (crate::modules::ProjBindings<'_>, &dyn Binding) {
                    (crate::modules::ProjBindings::base(w.into()), out)
                },
            );
        kda.record_with_fused_in_proj_and_norm_packed(
            self.cmd,
            &kernels,
            &bindings,
            (fused_in_proj, packed_in_proj_out),
            norm_prologue,
            accumulate_out,
        )
    }
}
