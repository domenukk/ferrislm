//! Multi-token absorbed (`T < 170`) and expanded (`T >= 170`) MLA prefill GPU kernels and CPU
//! reference (`L110.B.1`).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use super::mla::{
    MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_NUM_HEADS, MLA_QK_HEAD_DIM_F32, MLA_QK_NOPE_DIM,
    MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MLA_WORKGROUP_SIZE, compile_wgsl_direct, compile_wgsl_entry,
};
use crate::tensor::GpuTensor;

/// Kernel identifier for absorbed multi-token MLA prefill (`1 < T < 170`, `L110.B.1`).
pub const ID_MLA_PREFILL_ABSORBED: KernelId = KernelId::new("mla_prefill_absorbed");
/// Kernel identifier for compact 4-bit `(w_q, packed_sb)` absorbed multi-token MLA prefill (`1 < T < 170`, `L180.A`).
pub const ID_MLA_PREFILL_ABSORBED_Q4: KernelId = KernelId::new("mla_prefill_absorbed_q4");
/// Kernel identifier for expanded latent KV up-projection (`T >= 170`, `L110.B.1`).
pub const ID_KV_B_PROJ: KernelId = KernelId::new("kv_b_proj");
/// Kernel identifier for expanded multi-token MLA prefill (`T >= 170`, `L110.B.1`).
pub const ID_MLA_PREFILL_EXPANDED: KernelId = KernelId::new("mla_prefill_expanded");

const MLA_PREFILL_ABSORBED_ENTRY: &str = "mla_prefill_absorbed_kernel";
const MLA_PREFILL_ABSORBED_Q4_ENTRY: &str = "mla_prefill_absorbed_q4_kernel";
const MLA_KV_B_PROJ_ENTRY: &str = "kv_b_proj_kernel";
const MLA_PREFILL_EXPANDED_ENTRY: &str = "mla_prefill_expanded_kernel";

/// Push constants for `mla_prefill_absorbed.tmpl.wgsl` (`L110.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MlaPrefillAbsorbedParams {
    /// Number of previously cached tokens before this prefill chunk.
    pub past_len: u32,
    /// Number of query tokens in this prefill chunk (`T`).
    pub num_tokens: u32,
    /// Number of attention heads (`16`).
    pub num_heads: u32,
    /// Attention softmax scaling (`1 / sqrt(192)`).
    pub scale: f32,
}

/// Compiled GPU kernel bundle for absorbed (`T < 170`) and expanded (`T >= 170`) MLA prefill (`L110.B.1`).
#[derive(Debug, Clone)]
pub struct MlaPrefillAbsorbedKernels {
    /// Absorbed multi-token prefill kernel (`ID_MLA_PREFILL_ABSORBED`).
    pub prefill_absorbed: std::sync::Arc<dyn ComputeKernel>,
    /// Latent KV expansion kernel (`ID_KV_B_PROJ`).
    pub kv_b_proj: std::sync::Arc<dyn ComputeKernel>,
    /// Expanded multi-token prefill kernel (`ID_MLA_PREFILL_EXPANDED`).
    pub prefill_expanded: std::sync::Arc<dyn ComputeKernel>,
}

const DEFAULT_MLA_SPEC: flm_common::MlaSpec = flm_common::MlaSpec {
    q_lora_rank: 1536,
    kv_lora_rank: MLA_KV_LORA_RANK,
    qk_nope_head_dim: MLA_QK_NOPE_DIM,
    qk_rope_head_dim: MLA_QK_ROPE_DIM,
    v_head_dim: MLA_V_HEAD_DIM,
    num_heads: flm_common::HeadCount(MLA_NUM_HEADS),
};

/// Compile `mla_prefill_absorbed.tmpl.wgsl` entry points for default 16-head MLA dimensions (`L110.B.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_mla_prefill_absorbed_kernels(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<MlaPrefillAbsorbedKernels> {
    compile_mla_prefill_absorbed_kernels_for_spec(device, &DEFAULT_MLA_SPEC)
}

/// Crossover sequence length above which expanded `kv_b_proj` + `mla_prefill_expanded` is used (`L110.B.1`).
pub const MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS: usize = 170;

/// Compile `mla_prefill_absorbed.tmpl.wgsl` entry points for an explicit [`flm_common::MlaSpec`] (`L110.B.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_mla_prefill_absorbed_kernels_for_spec(
    device: &dyn gpu_compute::ComputeDevice,
    spec: &flm_common::MlaSpec,
) -> Result<MlaPrefillAbsorbedKernels> {
    let qk_head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
    let latent_cache_dim = spec.kv_lora_rank + spec.qk_rope_head_dim;
    let strategy = crate::coop_matrix_qmm::select_mla_prefill_fast_strategy(
        device.caps(),
        MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS,
        qk_head_dim,
    );
    let use_subgroup = !device.as_any().is::<crate::CpuDevice>() && strategy.use_subgroup;
    let tpl = crate::shader::mla_prefill_absorbed::Params::builder()
        .scalar(crate::shader::mla_prefill_absorbed::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(match u32::try_from(spec.kv_lora_rank).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 512,
        })
        .latent_cache_dim(match u32::try_from(latent_cache_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 576,
        })
        .num_heads(match u32::try_from(spec.num_heads.0).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .qk_head_dim(match u32::try_from(qk_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 192,
        })
        .qk_nope_dim(match u32::try_from(spec.qk_nope_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .qk_rope_dim(match u32::try_from(spec.qk_rope_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 64,
        })
        .v_head_dim(match u32::try_from(spec.v_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .subgroup(use_subgroup)
        .build()
        .template();
    let wgsl = tpl
        .expand()
        .map_err(|e| Error::Compute(format!("expand mla_prefill_absorbed failed: {e}")))?;
    let compile_fn = if spec == &DEFAULT_MLA_SPEC {
        compile_wgsl_entry
    } else {
        compile_wgsl_direct
    };
    Ok(MlaPrefillAbsorbedKernels {
        prefill_absorbed: compile_fn(
            device,
            ID_MLA_PREFILL_ABSORBED,
            MLA_PREFILL_ABSORBED_ENTRY,
            &wgsl,
        )?,
        kv_b_proj: compile_fn(device, ID_KV_B_PROJ, MLA_KV_B_PROJ_ENTRY, &wgsl)?,
        prefill_expanded: compile_fn(
            device,
            ID_MLA_PREFILL_EXPANDED,
            MLA_PREFILL_EXPANDED_ENTRY,
            &wgsl,
        )?,
    })
}

/// Compile the compact 4-bit `(w_q, packed_sb)` absorbed multi-token MLA prefill kernel
/// (`ID_MLA_PREFILL_ABSORBED_Q4`) for default 16-head MLA dimensions (`L180.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_mla_prefill_absorbed_q4_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    compile_mla_prefill_absorbed_q4_kernel_for_spec(device, &DEFAULT_MLA_SPEC)
}

/// Compile the compact 4-bit `(w_q, packed_sb)` absorbed multi-token MLA prefill kernel
/// (`ID_MLA_PREFILL_ABSORBED_Q4`) for an explicit [`flm_common::MlaSpec`] (`L180.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_mla_prefill_absorbed_q4_kernel_for_spec(
    device: &dyn gpu_compute::ComputeDevice,
    spec: &flm_common::MlaSpec,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let qk_head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
    let latent_cache_dim = spec.kv_lora_rank + spec.qk_rope_head_dim;
    let strategy = crate::coop_matrix_qmm::select_mla_prefill_fast_strategy(
        device.caps(),
        MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS,
        qk_head_dim,
    );
    let use_subgroup = !device.as_any().is::<crate::CpuDevice>() && strategy.use_subgroup;
    let tpl = crate::shader::mla_prefill_absorbed::Params::builder()
        .scalar(crate::shader::mla_prefill_absorbed::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(match u32::try_from(spec.kv_lora_rank).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 512,
        })
        .latent_cache_dim(match u32::try_from(latent_cache_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 576,
        })
        .num_heads(match u32::try_from(spec.num_heads.0).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .qk_head_dim(match u32::try_from(qk_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 192,
        })
        .qk_nope_dim(match u32::try_from(spec.qk_nope_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .qk_rope_dim(match u32::try_from(spec.qk_rope_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 64,
        })
        .v_head_dim(match u32::try_from(spec.v_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .q4_kv_b(true)
        .subgroup(use_subgroup)
        .build()
        .template();
    let kernel_spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_MLA_PREFILL_ABSORBED_Q4,
        MLA_PREFILL_ABSORBED_Q4_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&kernel_spec)
        .map_err(|e| Error::Compute(format!("compile mla_prefill_absorbed_q4: {e}")))
}

/// Binding tuple `(q, kv_cache, kv_b_proj, out, expanded_kv)` for [`record_mla_prefill_absorbed`].
pub type MlaPrefillAbsorbedBindings<'a> = (
    &'a dyn gpu_compute::Binding,
    &'a dyn gpu_compute::Binding,
    &'a dyn gpu_compute::Binding,
    &'a dyn gpu_compute::Binding,
    Option<&'a dyn gpu_compute::Binding>,
);

/// Record absorbed (`T < 170`) or expanded (`T >= 170` when `expanded_kv` is provided) MLA prefill (`L110.B.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if parameter conversion or command recording fails.
pub fn record_mla_prefill_absorbed(
    rec: &mut dyn gpu_compute::CommandRecorder,
    kernels: &MlaPrefillAbsorbedKernels,
    bindings: MlaPrefillAbsorbedBindings<'_>,
    (past_len, num_tokens, num_heads, scale): (usize, usize, usize, f32),
) -> Result<()> {
    let (q, kv_cache, kv_b_proj, out, expanded_kv) = bindings;
    let params = MlaPrefillAbsorbedParams {
        past_len: u32::try_from(past_len)
            .map_err(|e| Error::Compute(format!("past_len overflow: {e}")))?,
        num_tokens: u32::try_from(num_tokens)
            .map_err(|e| Error::Compute(format!("num_tokens overflow: {e}")))?,
        num_heads: u32::try_from(num_heads)
            .map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        scale,
    };
    let total_seq = past_len.saturating_add(num_tokens);
    if let Some(exp_kv) =
        expanded_kv.filter(|_exp_buf| total_seq >= MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS)
    {
        let total_seq_u32 = u32::try_from(total_seq)
            .map_err(|e| Error::Compute(format!("total_seq overflow: {e}")))?;
        let head_proj_stride_u32 = u32::try_from(MLA_HEAD_PROJ_STRIDE)
            .map_err(|e| Error::Compute(format!("head_proj_stride overflow: {e}")))?;
        let total_expanded_dim = params.num_heads.saturating_mul(head_proj_stride_u32);
        let col_blocks = total_expanded_dim.div_ceil(MLA_WORKGROUP_SIZE);
        rec.dispatch_pushed(
            kernels.kv_b_proj.as_ref(),
            Dispatch::new(col_blocks, total_seq_u32, 1),
            &[q, kv_cache, kv_b_proj, exp_kv],
            &params,
        )
        .map_err(|e| Error::Compute(format!("kv_b_proj dispatch: {e}")))?;
        rec.barrier(
            gpu_compute::recorder::Stage::Compute,
            gpu_compute::recorder::Stage::Compute,
        )
        .map_err(|e| Error::Compute(format!("kv_b_proj barrier: {e}")))?;
        rec.dispatch_pushed(
            kernels.prefill_expanded.as_ref(),
            Dispatch::new(params.num_heads, params.num_tokens, 1),
            &[q, kv_cache, exp_kv, out],
            &params,
        )
        .map_err(|e| Error::Compute(format!("mla_prefill_expanded dispatch: {e}")))
    } else {
        rec.dispatch_pushed(
            kernels.prefill_absorbed.as_ref(),
            Dispatch::new(params.num_heads, params.num_tokens, 1),
            &[q, kv_cache, kv_b_proj, out],
            &params,
        )
        .map_err(|e| Error::Compute(format!("mla_prefill_absorbed dispatch: {e}")))
    }
}

/// Dispatch `mla_prefill_absorbed` (or `kv_b_proj` + `mla_prefill_expanded` when `past_len + num_tokens >= 170`)
/// synchronously on GPU (`L110.B.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if scratch allocation, command recording, or GPU submission fails.
pub fn mla_prefill_absorbed_gpu(
    kernels: &MlaPrefillAbsorbedKernels,
    q: &GpuTensor,
    kv_cache: &GpuTensor,
    kv_b_proj: &GpuTensor,
    out: &GpuTensor,
    past_len: usize,
    num_tokens: usize,
) -> Result<()> {
    let device = q.device();
    let total_seq = past_len.saturating_add(num_tokens);
    let expanded_kv = if total_seq >= MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS {
        Some(GpuTensor::alloc_f32(
            std::sync::Arc::clone(device),
            flm_common::Shape::new(&[total_seq, MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE])?,
        )?)
    } else {
        None
    };
    let mut rec = device
        .recorder()
        .map_err(|e| Error::Compute(format!("mla_prefill_absorbed_gpu recorder: {e}")))?;
    let exp_binding: Option<&dyn gpu_compute::Binding> = match expanded_kv.as_ref() {
        Some(t) => Some(t),
        None => None,
    };
    record_mla_prefill_absorbed(
        &mut *rec,
        kernels,
        (q, kv_cache, kv_b_proj, out, exp_binding),
        (
            past_len,
            num_tokens,
            MLA_NUM_HEADS,
            MLA_QK_HEAD_DIM_F32.powf(-0.5),
        ),
    )?;
    let mut sub = rec
        .submit()
        .map_err(|e| Error::Compute(format!("mla_prefill_absorbed_gpu submit: {e}")))?;
    sub.wait()
        .map_err(|e| Error::Compute(format!("mla_prefill_absorbed_gpu wait: {e}")))
}

/// Exact CPU reference for multi-token causal MLA prefill with `past_len` cached tokens
/// using the expanded `kv_b_proj` formulation (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `num_tokens` and `past_len + num_tokens`.
pub fn mla_prefill_expanded_with_past_cpu(
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    past_len: usize,
    num_tokens: usize,
    out: &mut [f32],
) {
    mla_prefill_expanded_with_past_spec_cpu(
        &DEFAULT_MLA_SPEC,
        q,
        kv_cache,
        kv_b_proj,
        past_len,
        num_tokens,
        out,
    );
}

/// Expand cached latent KV rows `kv_cache[0..total_seq, 0..kv_lora_rank]` through `kv_b_proj`
/// into `expanded_kv[0..total_seq, 0..total_expanded_dim]` for default 16-head MLA (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `total_seq` and `DEFAULT_MLA_SPEC`.
pub fn kv_b_proj_expand_cpu(
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    total_seq: usize,
    expanded_kv: &mut [f32],
) {
    kv_b_proj_expand_spec_cpu(
        &DEFAULT_MLA_SPEC,
        kv_cache,
        kv_b_proj,
        total_seq,
        expanded_kv,
    );
}

/// Expand cached latent KV rows `kv_cache[0..total_seq, 0..kv_lora_rank]` through `kv_b_proj`
/// into `expanded_kv[0..total_seq, 0..total_expanded_dim]` parameterized by [`flm_common::MlaSpec`] (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `spec` and `total_seq`.
pub fn kv_b_proj_expand_spec_cpu(
    spec: &flm_common::MlaSpec,
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    total_seq: usize,
    expanded_kv: &mut [f32],
) {
    let latent_cache_dim = spec.kv_lora_rank + spec.qk_rope_head_dim;
    let total_expanded_dim = spec.num_heads.0 * (spec.qk_nope_head_dim + spec.v_head_dim);
    let kv_lora_rank = spec.kv_lora_rank;
    assert_eq!(kv_cache.len(), total_seq * latent_cache_dim);
    assert_eq!(kv_b_proj.len(), total_expanded_dim * kv_lora_rank);
    assert_eq!(expanded_kv.len(), total_seq * total_expanded_dim);
    for pos in 0..total_seq {
        let lat_slice = kv_cache
            .get(pos * latent_cache_dim..pos * latent_cache_dim + kv_lora_rank)
            .map_or(&[][..], |s| s);
        let Some(exp_row) =
            expanded_kv.get_mut(pos * total_expanded_dim..(pos + 1) * total_expanded_dim)
        else {
            continue;
        };
        for (row, dst) in exp_row.iter_mut().enumerate() {
            let w_row = kv_b_proj
                .get(row * kv_lora_rank..(row + 1) * kv_lora_rank)
                .map_or(&[][..], |s| s);
            *dst = w_row.iter().zip(lat_slice).map(|(&w, &c)| w * c).sum();
        }
    }
}

/// Evaluate causal multi-token MLA prefill over pre-expanded `expanded_kv` and rotary `kv_cache`
/// for default 16-head MLA (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `num_tokens`, `past_len + num_tokens`, and `DEFAULT_MLA_SPEC`.
pub fn mla_prefill_from_expanded_cpu(
    q: &[f32],
    kv_cache: &[f32],
    expanded_kv: &[f32],
    past_len: usize,
    num_tokens: usize,
    out: &mut [f32],
) {
    mla_prefill_from_expanded_spec_cpu(
        &DEFAULT_MLA_SPEC,
        q,
        kv_cache,
        expanded_kv,
        past_len,
        num_tokens,
        out,
    );
}

/// Evaluate causal multi-token MLA prefill over pre-expanded `expanded_kv` and rotary `kv_cache`
/// parameterized by [`flm_common::MlaSpec`] (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `spec`, `num_tokens`, and `past_len + num_tokens`.
pub fn mla_prefill_from_expanded_spec_cpu(
    spec: &flm_common::MlaSpec,
    q: &[f32],
    kv_cache: &[f32],
    expanded_kv: &[f32],
    past_len: usize,
    num_tokens: usize,
    out: &mut [f32],
) {
    let (num_heads, nope_dim, rope_dim, v_head_dim, kv_lora_rank) = (
        spec.num_heads.0,
        spec.qk_nope_head_dim,
        spec.qk_rope_head_dim,
        spec.v_head_dim,
        spec.kv_lora_rank,
    );
    let qk_head_dim = nope_dim + rope_dim;
    let latent_cache_dim = kv_lora_rank + rope_dim;
    let head_proj_stride = nope_dim + v_head_dim;
    let total_expanded_dim = num_heads * head_proj_stride;
    let q_tok_stride = num_heads * qk_head_dim;
    let out_tok_stride = num_heads * v_head_dim;
    let total_seq = past_len + num_tokens;
    assert_eq!(q.len(), num_tokens * q_tok_stride);
    assert_eq!(kv_cache.len(), total_seq * latent_cache_dim);
    assert_eq!(expanded_kv.len(), total_seq * total_expanded_dim);
    assert_eq!(out.len(), num_tokens * out_tok_stride);
    let scale = 1.0f32
        / f32::from(match u16::try_from(qk_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 192,
        })
        .sqrt();
    for q_idx in 0..num_tokens {
        let causal_len = past_len + q_idx + 1;
        for h in 0..num_heads {
            let q_base = q_idx * q_tok_stride + h * qk_head_dim;
            let query_nope = q.get(q_base..q_base + nope_dim).map_or(&[][..], |s| s);
            let query_rotary = q
                .get(q_base + nope_dim..q_base + qk_head_dim)
                .map_or(&[][..], |s| s);
            let head_offset = h * head_proj_stride;
            let mut scores = vec![0.0f32; causal_len];
            let mut max_score = f32::NEG_INFINITY;
            for (pos, score_slot) in scores.iter_mut().enumerate() {
                let exp_base = pos * total_expanded_dim + head_offset;
                let key_nope = expanded_kv
                    .get(exp_base..exp_base + nope_dim)
                    .map_or(&[][..], |s| s);
                let key_rotary = kv_cache
                    .get(pos * latent_cache_dim + kv_lora_rank..(pos + 1) * latent_cache_dim)
                    .map_or(&[][..], |s| s);
                let nope_dot: f32 = query_nope.iter().zip(key_nope).map(|(&a, &b)| a * b).sum();
                let rope_dot: f32 = query_rotary
                    .iter()
                    .zip(key_rotary)
                    .map(|(&a, &b)| a * b)
                    .sum();
                let s = (nope_dot + rope_dot) * scale;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0f32 / (sum_exp + 1.0e-20);
            let out_start = q_idx * out_tok_stride + h * v_head_dim;
            let Some(out_head) = out.get_mut(out_start..out_start + v_head_dim) else {
                continue;
            };
            out_head.fill(0.0);
            for (pos, &prob_unnorm) in scores.iter().enumerate() {
                let prob = prob_unnorm * inv_sum;
                let v_start = pos * total_expanded_dim + head_offset + nope_dim;
                let v_slice = expanded_kv
                    .get(v_start..v_start + v_head_dim)
                    .map_or(&[][..], |s| s);
                for (dst, &vv) in out_head.iter_mut().zip(v_slice) {
                    *dst += prob * vv;
                }
            }
        }
    }
}

/// Exact CPU reference for multi-token causal MLA prefill parameterized by [`flm_common::MlaSpec`] (`L110.B.1`).
///
/// # Panics
/// Panics if slice lengths do not match `spec`, `num_tokens`, and `past_len + num_tokens`.
pub fn mla_prefill_expanded_with_past_spec_cpu(
    spec: &flm_common::MlaSpec,
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    past_len: usize,
    num_tokens: usize,
    out: &mut [f32],
) {
    let total_seq = past_len + num_tokens;
    let total_expanded_dim = spec.num_heads.0 * (spec.qk_nope_head_dim + spec.v_head_dim);
    let mut expanded_kv = vec![0.0f32; total_seq * total_expanded_dim];
    kv_b_proj_expand_spec_cpu(spec, kv_cache, kv_b_proj, total_seq, &mut expanded_kv);
    mla_prefill_from_expanded_spec_cpu(spec, q, kv_cache, &expanded_kv, past_len, num_tokens, out);
}
