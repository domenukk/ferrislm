//! Custom `RoPE` frequency-table dispatch and low-rank gated norm helpers for MLA recording.

use flm_common::{DType, RopeStyle};
use flm_ops::kernels::rope::{RopeLayout, RopeParams};
use gpu_compute::{CommandStream, Dispatch};

use super::{
    DIM_QK_ROPE_HEAD, MlaDims, MlaLayerFusion, MlaRecordBindings, MlaRecordKernels, NormParams,
    dim_u32, rope_theta_f32,
};
use crate::modules::{
    ComputeResultExt, ProjDispatch, gqa::rope_cache::rope_table_kernel, mla::MlaAttention,
};

const ERR_KV_NORMED_SCRATCH_MISSING: &str =
    "MLA kv_a_layernorm low-rank gate requires non-aliasing kv_normed scratch buffer";

/// Record MLA `q_a_layernorm` + `kv_a_layernorm` (plain or low-rank gated) followed by `q_b_proj`.
pub(super) fn record_mla_norms_and_qb(
    mla: &MlaAttention,
    cmd: &mut CommandStream,
    kernels: &MlaRecordKernels<'_>,
    bindings: &MlaRecordBindings<'_>,
    dims: MlaDims,
    fusion: MlaLayerFusion<'_>,
) -> flm_common::Result<()> {
    mla.q_a_layernorm.record_maybe_gated(
        cmd,
        kernels.rmsnorm,
        bindings.scratch.q_a,
        bindings.norms.q_a,
        fusion.q_a_gate,
        bindings.scratch.q_normed,
    )?;

    if fusion.kv_a_gate.is_some() || mla.kv_a_layernorm.has_lowrank_gate() {
        let kv_normed = fusion
            .kv_normed
            .ok_or_else(|| flm_common::Error::Config(ERR_KV_NORMED_SCRATCH_MISSING.to_owned()))?;
        mla.kv_a_layernorm.record_maybe_gated(
            cmd,
            kernels.rmsnorm,
            bindings.scratch.kv_a,
            bindings.norms.kv_a,
            fusion.kv_a_gate,
            kv_normed,
        )?;
        let copy_bytes = u64::from(dims.kv_rank).saturating_mul(size_of::<f32>() as u64);
        cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
            .compute()?;
        cmd.copy_buffer_offsets(kv_normed, 0, bindings.scratch.kv_a, 0, copy_bytes)
            .compute()?;
        cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
            .compute()?;
    } else {
        let kv_norm = NormParams {
            hidden_dim: dims.kv_rank,
            eps: mla.kv_a_layernorm.eps,
        };
        cmd.dispatch_with(
            kernels.rmsnorm_inplace,
            Dispatch::x(1),
            &[bindings.scratch.kv_a, bindings.norms.kv_a],
            bytemuck::bytes_of(&kv_norm),
        )
        .compute()?;
    }

    cmd.barrier_compute().compute()?;
    ProjDispatch {
        proj: bindings.proj.q_b,
        lora: mla.q_b_lora.as_ref(),
        input: bindings.scratch.q_normed,
        output: bindings.scratch.q_full,
        in_features: dims.q_rank,
        out_features: dims.q_full,
    }
    .record_fused_proj(cmd, &kernels.fused_lora_kernels(), bindings.lora_scratch)
}

/// Record MLA `RoPE` on `kv_a` (trailing `qk_rope_head_dim`) and `q_full`, honoring custom
/// frequency tables (`YaRN` / `Linear` / `Llama3`) when configured.
pub(super) fn record_mla_rope(
    mla: &MlaAttention,
    cmd: &mut CommandStream,
    kernels: &MlaRecordKernels<'_>,
    bindings: &MlaRecordBindings<'_>,
    dims: MlaDims,
    pos_u32: u32,
) -> flm_common::Result<()> {
    let theta_f32 = rope_theta_f32(mla.rope_theta);
    let rope_dim_u32 = dim_u32(mla.qk_rope_head_dim, DIM_QK_ROPE_HEAD)?;

    if mla.uses_custom_rope_table() {
        let layout = match mla.rope_style() {
            RopeStyle::Interleaved => RopeLayout::Interleaved,
            RopeStyle::Neox => RopeLayout::NeoX,
        };
        let kernel = rope_table_kernel(cmd.device(), DType::F32, layout)?;
        let inv_freq_buf = mla
            .device_inv_freqs()
            .buffer_for(cmd.device(), mla.rope_inv_freqs())?;
        let attn_scale = mla.rope_attention_scaling();

        let k_rope = RopeParams::table(
            (1, 1, dims.latent),
            pos_u32,
            rope_dim_u32,
            (theta_f32, attn_scale),
        );
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::x(1),
            &[bindings.scratch.kv_a, &inv_freq_buf],
            bytemuck::bytes_of(&k_rope),
        )
        .compute()?;

        let q_rope = RopeParams::table(
            (1, dims.num_heads, dims.qk_head_dim),
            pos_u32,
            rope_dim_u32,
            (theta_f32, attn_scale),
        );
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::new(1, dims.num_heads, 1),
            &[bindings.scratch.q_full, &inv_freq_buf],
            bytemuck::bytes_of(&q_rope),
        )
        .compute()?;
    } else {
        let mut k_rope = RopeParams::linear(1, 1, dims.latent, pos_u32, theta_f32);
        k_rope.mrope_section_0 = rope_dim_u32;
        cmd.dispatch_with(
            kernels.rope,
            Dispatch::x(1),
            &[bindings.scratch.kv_a],
            bytemuck::bytes_of(&k_rope),
        )
        .compute()?;

        let mut q_rope =
            RopeParams::linear(1, dims.num_heads, dims.qk_head_dim, pos_u32, theta_f32);
        q_rope.mrope_section_0 = rope_dim_u32;
        cmd.dispatch_with(
            kernels.rope,
            Dispatch::new(1, dims.num_heads, 1),
            &[bindings.scratch.q_full],
            bytemuck::bytes_of(&q_rope),
        )
        .compute()?;
    }

    cmd.barrier_compute().compute()
}
