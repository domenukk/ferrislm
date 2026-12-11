//! Multi-Head Latent Attention (`MLA`) decode kernels.
//!
//! Evaluates 1 query token against compressed latent KV cache `[seq_len, 576]` (512 latent + 64
//! rope).

mod compile_and_q4;
mod splitk;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
pub use compile_and_q4::{
    MlaCustomKernels, MlaDecodeDsaArgs, MlaQ4Kernels, compile_mla_decode_dsa_indirect_for_dims,
    compile_mla_decode_dsa_kernel, compile_mla_decode_indirect_kernels, compile_mla_decode_kernel,
    compile_mla_kernels_for_dims, compile_mla_q4_kernels, device_supports_mla_q4,
    get_or_compile_mla_q4_kernels, mla_decode_dsa_cpu, mla_decode_dsa_gpu,
    mla_q4_decode_dispatches, mla_q4_dsa_dispatches, mla_q4_splitk_dispatches,
    mla_q4_total_dispatches, record_mla_q4_decode_dispatch, record_mla_q4_dsa_dispatch,
    record_mla_q4_splitk_dispatch, reset_mla_q4_telemetry,
};
use flm_common::{Error, Result};
use gpu_compute::{
    ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};
pub use splitk::{
    ID_MLA_ABSORB_Q, ID_MLA_DECODE_REDUCE, ID_MLA_DECODE_SPLITK, MLA_SPLITK_MAX_SPLITS,
    MLA_SPLITK_TOKENS_PER_SPLIT, MlaReduceParams, MlaSplitKParams, compile_mla_absorb_q_kernel,
    compile_mla_decode_reduce_indirect_kernel, compile_mla_decode_splitk_fp8_bf16_kernel,
    compile_mla_decode_splitk_kernels, mla_decode_splitk_cpu, mla_decode_splitk_gpu,
    mla_decode_splitk_preprojected_cpu, mla_splitk_num_splits, preproject_mla_q_absorbed_cpu,
    record_mla_decode_splitk,
};

pub use super::mla_prefill_absorbed::{
    ID_KV_B_PROJ, ID_MLA_PREFILL_ABSORBED, ID_MLA_PREFILL_EXPANDED,
    MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS, MlaPrefillAbsorbedBindings, MlaPrefillAbsorbedKernels,
    MlaPrefillAbsorbedParams, compile_mla_prefill_absorbed_kernels,
    compile_mla_prefill_absorbed_kernels_for_spec, kv_b_proj_expand_cpu, kv_b_proj_expand_spec_cpu,
    mla_prefill_absorbed_gpu, mla_prefill_expanded_with_past_cpu,
    mla_prefill_expanded_with_past_spec_cpu, mla_prefill_from_expanded_cpu,
    mla_prefill_from_expanded_spec_cpu, record_mla_prefill_absorbed,
};
use crate::tensor::GpuTensor;

/// Kernel identifier for MLA decode attention.
pub const ID_MLA_DECODE: KernelId = KernelId::new("mla_decode");
/// Entry point of `mla_decode_kernel` in `mla.tmpl.wgsl`.
pub const MLA_DECODE_ENTRY: &str = "mla_decode_kernel";
/// Kernel identifier for 4-bit quantized-`kv_b_proj` MLA decode attention.
pub const ID_MLA_DECODE_Q4: KernelId = KernelId::new("mla_decode_q4");
/// Kernel identifier for indexed DSA sparse MLA decode attention (`@binding(4) selected_positions`, `L158.C.2`).
pub const ID_MLA_DECODE_DSA: KernelId = KernelId::new("mla_decode_dsa");
/// Kernel identifier for 4-bit quantized-`kv_b_proj` indexed DSA sparse MLA decode attention.
pub const ID_MLA_DECODE_DSA_Q4: KernelId = KernelId::new("mla_decode_dsa_q4");
/// Entry point of `mla_decode_dsa_kernel` in `mla.tmpl.wgsl` (`L158.C.2`).
pub const MLA_DECODE_DSA_ENTRY: &str = "mla_decode_dsa_kernel";
/// Kernel identifier for MLA prefill attention.
pub const ID_MLA_PREFILL: KernelId = KernelId::new("mla_prefill");
/// Kernel identifier for 4-bit quantized-`kv_b_proj` query absorption (`mla_absorb_q_q4`).
pub const ID_MLA_ABSORB_Q_Q4: KernelId = KernelId::new("mla_absorb_q_q4");
/// Kernel identifier for 4-bit quantized-`kv_b_proj` Split-K reduction (`mla_decode_reduce_q4`).
pub const ID_MLA_DECODE_REDUCE_Q4: KernelId = KernelId::new("mla_decode_reduce_q4");
/// Kernel identifier for the split-precision MLA decode Split-K kernel (`fp8` latent, `bf16`
/// rope; `KvPrecision::MlaLatentFp8RopeBf16`, `L103.G.1`).
pub const ID_MLA_DECODE_SPLITK_FP8_BF16: KernelId = KernelId::new("mla_decode_splitk_fp8_bf16");
/// Entry point of `mla_decode_splitk_fp8_bf16.tmpl.wgsl`.
pub const MLA_DECODE_SPLITK_FP8_BF16_ENTRY: &str = "mla_decode_splitk_fp8_latent_bf16_rope_main";

/// Number of `MLA` attention heads.
pub const MLA_NUM_HEADS: usize = 16;
/// Total QK head dimension (128 non-rotary + 64 rotary).
pub const MLA_QK_HEAD_DIM: usize = 192;
pub(in crate::kernels) const MLA_QK_HEAD_DIM_F32: f32 = 192.0;
/// Non-rotary QK head dimension.
pub const MLA_QK_NOPE_DIM: usize = 128;
/// Rotary QK head dimension.
pub const MLA_QK_ROPE_DIM: usize = 64;
/// Value head dimension.
pub const MLA_V_HEAD_DIM: usize = 128;
/// Compressed KV `LoRA` rank.
pub const MLA_KV_LORA_RANK: usize = 512;
/// Stride of each token in the compressed KV cache (512 latent + 64 rope).
pub const MLA_LATENT_CACHE_DIM: usize = 576;

/// `@workgroup_size` of `mla.wgsl` (`mla_decode_kernel`, `mla_prefill_kernel`): one workgroup
/// per head, lanes striding over the latent rank (`ELEMENTS_PER_THREAD` is derived from it in
/// the shader).
///
/// The registry compiles the template with this value; hosts dispatch `num_heads` (decode) or
/// `num_heads x seq_len` (prefill) workgroups, so no host-side grid math depends on it.
pub const MLA_WORKGROUP_SIZE: u32 = 128;

/// Stride per head in the expanded `kv_b_proj` matrix (256 = 128 `qk_nope` + 128 v).
pub const MLA_HEAD_PROJ_STRIDE: usize = 256;
/// Offset to the V projection slice within each head's 256-row projection block.
pub const MLA_V_PROJ_OFFSET: usize = 128;
/// Expanded `kv_b_proj` row count (`MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE = 4096`).
const MLA_KV_B_PROJ_ROWS: usize = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
/// Small epsilon added to softmax denominator to prevent division by zero.
pub const MLA_SOFTMAX_EPSILON: f32 = 1e-20;
/// Initial minimum negative float value for max score tracking.
pub const MLA_INITIAL_MAX_SCORE: f32 = -1e30;

const LABEL_SEQ_LEN: &str = "seq_len";
const LABEL_NUM_HEADS: &str = "num_heads";

/// Push constant parameters for `MLA` decode.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MlaParams {
    /// Number of tokens in sequence history.
    pub seq_len: u32,
    /// Number of attention heads (16).
    pub num_heads: u32,
    /// Softmax attention scaling (1.0 / sqrt(192)).
    pub scale: f32,
}

/// Exact CPU reference for `MLA` decode attention (`q: [16, 192]`, `kv_cache: [seq_len, 576]`,
/// `kv_b_proj: [4096, 512]`, `out: [16, 128]`).
///
/// # Panics
/// Panics if input/output slice lengths do not match expected shapes.
pub fn mla_decode_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    assert_eq!(q.len(), MLA_NUM_HEADS * MLA_QK_HEAD_DIM);
    assert!(kv_cache.len() >= seq_len * MLA_LATENT_CACHE_DIM);
    assert_eq!(kv_b_proj.len(), MLA_KV_B_PROJ_ROWS * MLA_KV_LORA_RANK);
    assert_eq!(out.len(), MLA_NUM_HEADS * MLA_V_HEAD_DIM);
    let scale = MLA_QK_HEAD_DIM_F32.powf(-0.5);
    let mut scores = vec![0.0f32; seq_len];
    for h in 0..MLA_NUM_HEADS {
        let q_base = h * MLA_QK_HEAD_DIM;
        let unrotated_q = q.get(q_base..q_base + MLA_QK_NOPE_DIM).unwrap_or(&[]);
        let pe_q = q
            .get(q_base + MLA_QK_NOPE_DIM..q_base + MLA_QK_HEAD_DIM)
            .unwrap_or(&[]);
        let k_proj_base = h * MLA_HEAD_PROJ_STRIDE;
        let v_proj_base = k_proj_base + MLA_V_PROJ_OFFSET;
        let mut qc = [0.0f32; MLA_KV_LORA_RANK];
        for (i, &uq) in unrotated_q.iter().enumerate() {
            let row = kv_b_proj
                .get((k_proj_base + i) * MLA_KV_LORA_RANK..(k_proj_base + i + 1) * MLA_KV_LORA_RANK)
                .unwrap_or(&[]);
            for (qc_val, &w) in qc.iter_mut().zip(row) {
                *qc_val += uq * w;
            }
        }
        let mut max_score = MLA_INITIAL_MAX_SCORE;
        for (t, s_slot) in scores.iter_mut().enumerate() {
            let row = kv_cache
                .get(t * MLA_LATENT_CACHE_DIM..(t + 1) * MLA_LATENT_CACHE_DIM)
                .unwrap_or(&[]);
            let c_t = row.get(..MLA_KV_LORA_RANK).unwrap_or(&[]);
            let k_pe_t = row
                .get(MLA_KV_LORA_RANK..MLA_LATENT_CACHE_DIM)
                .unwrap_or(&[]);
            let dot_c: f32 = qc.iter().zip(c_t).map(|(&a, &b)| a * b).sum();
            let dot_pe: f32 = pe_q.iter().zip(k_pe_t).map(|(&a, &b)| a * b).sum();
            let s = (dot_c + dot_pe) * scale;
            *s_slot = s;
            max_score = max_score.max(s);
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv_sum_exp = 1.0 / (sum_exp + MLA_SOFTMAX_EPSILON);
        let mut c_weighted = [0.0f32; MLA_KV_LORA_RANK];
        for (t, &exp_s) in scores.iter().enumerate() {
            let w = exp_s * inv_sum_exp;
            let c_t = kv_cache
                .get(t * MLA_LATENT_CACHE_DIM..t * MLA_LATENT_CACHE_DIM + MLA_KV_LORA_RANK)
                .unwrap_or(&[]);
            for (cw, &ct) in c_weighted.iter_mut().zip(c_t) {
                *cw += w * ct;
            }
        }
        for i in 0..MLA_V_HEAD_DIM {
            let v_row = kv_b_proj
                .get((v_proj_base + i) * MLA_KV_LORA_RANK..(v_proj_base + i + 1) * MLA_KV_LORA_RANK)
                .unwrap_or(&[]);
            let val: f32 = v_row.iter().zip(&c_weighted).map(|(&w, &cw)| w * cw).sum();
            if let Some(target) = out.get_mut(h * MLA_V_HEAD_DIM + i) {
                *target = val;
            }
        }
    }
}

/// Exact CPU reference for standard expanded `MLA` decode attention (`docs/design/numerics_and_quant.md` §6.9.1).
///
/// # Panics
/// Panics if input/output slice lengths do not match expected shapes.
pub fn mla_decode_standard_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    assert_eq!(q.len(), MLA_NUM_HEADS * MLA_QK_HEAD_DIM);
    assert!(kv_cache.len() >= seq_len * MLA_LATENT_CACHE_DIM);
    assert_eq!(kv_b_proj.len(), MLA_KV_B_PROJ_ROWS * MLA_KV_LORA_RANK);
    assert_eq!(out.len(), MLA_NUM_HEADS * MLA_V_HEAD_DIM);
    if seq_len == 0 {
        out.fill(0.0);
        return;
    }
    mla_prefill_expanded_with_past_cpu(q, kv_cache, kv_b_proj, seq_len - 1, 1, out);
}

/// Dispatch MLA decode evaluation using the specified formulation (Absorbed vs Standard).
pub fn mla_decode_with_form_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
    form: flm_common::MlaForm,
) {
    match form {
        flm_common::MlaForm::Absorbed => mla_decode_cpu(q, kv_cache, kv_b_proj, seq_len, out),
        flm_common::MlaForm::Standard => {
            mla_decode_standard_cpu(q, kv_cache, kv_b_proj, seq_len, out);
        }
    }
}

/// Exact CPU reference for multi-token causal `MLA` prefill attention.
///
/// # Panics
/// Panics if input/output slice lengths do not match expected shapes.
pub fn mla_prefill_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    let q_tok_stride = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let out_tok_stride = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    assert_eq!(q.len(), seq_len * q_tok_stride);
    assert!(kv_cache.len() >= seq_len * MLA_LATENT_CACHE_DIM);
    assert_eq!(kv_b_proj.len(), MLA_KV_B_PROJ_ROWS * MLA_KV_LORA_RANK);
    assert_eq!(out.len(), seq_len * out_tok_stride);
    for cur_pos in 0..seq_len {
        if let (Some(q_token), Some(out_token), Some(causal_cache)) = (
            q.get(cur_pos * q_tok_stride..(cur_pos + 1) * q_tok_stride),
            out.get_mut(cur_pos * out_tok_stride..(cur_pos + 1) * out_tok_stride),
            kv_cache.get(..(cur_pos + 1) * MLA_LATENT_CACHE_DIM),
        ) {
            mla_decode_cpu(q_token, causal_cache, kv_b_proj, cur_pos + 1, out_token);
        }
    }
}

fn mla_dim_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|e| Error::Compute(format!("{label} overflow: {e}")))
}

fn mla_params_for_seq(seq_len: usize) -> Result<MlaParams> {
    Ok(MlaParams {
        seq_len: mla_dim_u32(seq_len, LABEL_SEQ_LEN)?,
        num_heads: mla_dim_u32(MLA_NUM_HEADS, LABEL_NUM_HEADS)?,
        scale: MLA_QK_HEAD_DIM_F32.powf(-0.5),
    })
}

pub(in crate::kernels) fn compile_wgsl_entry(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry_point: &'static str,
    wgsl: &str,
) -> Result<Arc<dyn ComputeKernel>> {
    let spec =
        crate::embedded_spirv::resolve_kernel_spec(device, id, entry_point, None, Some(wgsl));
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {entry_point} failed: {e}")))
}

pub(in crate::kernels) fn compile_wgsl_direct(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry_point: &'static str,
    wgsl: &str,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_wgsl_entry(device, id, entry_point, wgsl)
}

fn compile_resolved_tpl(
    device: &dyn ComputeDevice,
    id: KernelId,
    ep: &'static str,
    tpl: &wgsl_tmpl::Template,
) -> Result<Arc<dyn ComputeKernel>> {
    let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, ep, Some(tpl), None);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {ep} failed: {e}")))
}

fn device_supports_subgroup(device: &dyn ComputeDevice) -> bool {
    let sg = &device.caps().subgroup;
    sg.supports_basic && sg.supports_arithmetic && sg.subgroup_size > 0
}

/// Dispatch `MLA` single-token decode attention kernel on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if sequence parameters overflow `u32` or kernel dispatch fails.
pub fn mla_decode_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    kv_cache: &GpuTensor,
    kv_b_proj: &GpuTensor,
    out: &GpuTensor,
    seq_len: usize,
) -> Result<()> {
    let params = mla_params_for_seq(seq_len)?;
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        Dispatch::linear(params.num_heads),
        &[q, kv_cache, kv_b_proj, out],
        &params,
    )
}

/// Dispatch `MLA` multi-token prefill causal attention kernel on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if sequence parameters overflow `u32` or kernel dispatch fails.
pub fn mla_prefill_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    kv_cache: &GpuTensor,
    kv_b_proj: &GpuTensor,
    out: &GpuTensor,
    seq_len: usize,
) -> Result<()> {
    let params = mla_params_for_seq(seq_len)?;
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        Dispatch::new(params.num_heads, params.seq_len, 1),
        &[q, kv_cache, kv_b_proj, out],
        &params,
    )
}

#[cfg(test)]
mod tests {
    use flm_common::KvPrecision;

    use super::*;
    use crate::kernels::kv_precision::{MlaKvGeom, mla_decode_absorbed_kv_cpu};

    #[test]
    fn test_mla_decode_absorbed_kv_cpu_f32_and_bf16_parity() {
        let seq_len = 4;
        let geom = MlaKvGeom::standard();
        let q_absorbed: Vec<f32> = (0..(geom.num_heads * geom.qk_head_dim()))
            .map(|i| (f32::from(i.to_le_bytes()[0] % 29) - 14.0) * 0.025)
            .collect();
        let kv_cache: Vec<f32> = (0..(seq_len * geom.latent_cache_dim()))
            .map(|i| (f32::from(i.to_le_bytes()[0] % 31) - 15.0) * 0.03)
            .collect();
        let kv_b_proj: Vec<f32> = (0..(geom.num_heads * MLA_HEAD_PROJ_STRIDE * geom.kv_lora_rank))
            .map(|i| (f32::from(i.to_le_bytes()[0] % 23) - 11.0) * 0.015)
            .collect();
        let mut out_ref = vec![0.0f32; geom.num_heads * geom.v_head_dim];
        mla_decode_cpu(&q_absorbed, &kv_cache, &kv_b_proj, seq_len, &mut out_ref);

        for (prec, tol) in [(KvPrecision::F32, 1e-5_f32), (KvPrecision::Bf16, 5e-3_f32)] {
            let mut out = vec![0.0f32; geom.num_heads * geom.v_head_dim];
            mla_decode_absorbed_kv_cpu(
                &q_absorbed,
                &kv_cache,
                &kv_b_proj,
                seq_len,
                geom,
                prec,
                &mut out,
            );
            for (a, b) in out_ref.iter().zip(&out) {
                assert!(
                    (a - b).abs() <= tol,
                    "{prec:?} absorbed MLA decode diverged from reference: {a} vs {b}"
                );
            }
        }
    }
}
