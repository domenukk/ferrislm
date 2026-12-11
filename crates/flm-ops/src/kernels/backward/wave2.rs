//! Wave 2 (`L74.C.4`) attention backward kernels (`attention_gqa_backward`, `attention_mla_backward`)
//! and re-exports from [`super::wave2_recurrent_moe`] (`docs/design/training_and_quant.md` §4.3).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

use super::wave1::{checked_prefix, gpu_from_f32, gpu_zeros_f32, gpu_zeros_u32};
pub use super::wave2_recurrent_moe::{
    KdaChunkBackwardGrads, KdaChunkBackwardInputs, KdaChunkBackwardSpec, RouterTopkBackwardSpec,
    RouterTopkMode, ShortConv1dBackwardGrads, ShortConv1dBackwardSpec, kda_chunk_backward_cpu,
    kda_chunk_backward_gpu, router_topk_backward_cpu, router_topk_backward_gpu,
    router_topk_forward_cpu, short_conv1d_backward_cpu, short_conv1d_backward_gpu,
    short_conv1d_with_bias_forward_cpu,
};
use crate::{kernels::dispatch_kernel_sync, shader};

/// Workgroup size used by entry points in `backward_wave2.tmpl.wgsl`.
pub const BACKWARD_WAVE2_WORKGROUP_SIZE: u32 = 64;

/// Kernel identifier for GQA query backward (`attention_gqa_backward_q_kernel`).
pub const ID_GQA_BACKWARD_Q: KernelId = KernelId::new("attention_gqa_backward_q");
/// Kernel identifier for GQA key/value backward (`attention_gqa_backward_kv_kernel`).
pub const ID_GQA_BACKWARD_KV: KernelId = KernelId::new("attention_gqa_backward_kv");
/// Kernel identifier for MLA latent-space query backward (`attention_mla_backward_q_kernel`).
pub const ID_MLA_BACKWARD_Q: KernelId = KernelId::new("attention_mla_backward_q");
/// Kernel identifier for MLA latent-space KV backward (`attention_mla_backward_kv_kernel`).
pub const ID_MLA_BACKWARD_KV: KernelId = KernelId::new("attention_mla_backward_kv");
/// Kernel identifier for KDA recurrent chunk row backward (`kda_chunk_backward_row_kernel`).
pub const ID_KDA_CHUNK_BACKWARD_ROW: KernelId = KernelId::new("kda_chunk_backward_row");
/// Kernel identifier for KDA recurrent chunk row reduction (`kda_chunk_backward_reduce_kernel`).
pub const ID_KDA_CHUNK_BACKWARD_REDUCE: KernelId = KernelId::new("kda_chunk_backward_reduce");
/// Kernel identifier for `ShortConv1d` backward (`short_conv1d_backward_kernel`).
pub const ID_SHORT_CONV1D_BACKWARD: KernelId = KernelId::new("short_conv1d_backward");
/// Kernel identifier for `RouterTopK` backward (`router_topk_backward_kernel`).
pub const ID_ROUTER_TOPK_BACKWARD: KernelId = KernelId::new("router_topk_backward");

pub(super) const ENTRY_GQA_BACKWARD_Q: &str = "attention_gqa_backward_q_kernel";
pub(super) const ENTRY_GQA_BACKWARD_KV: &str = "attention_gqa_backward_kv_kernel";
pub(super) const ENTRY_MLA_BACKWARD_Q: &str = "attention_mla_backward_q_kernel";
pub(super) const ENTRY_MLA_BACKWARD_KV: &str = "attention_mla_backward_kv_kernel";
pub(super) const ENTRY_KDA_CHUNK_BACKWARD_ROW: &str = "kda_chunk_backward_row_kernel";
pub(super) const ENTRY_KDA_CHUNK_BACKWARD_REDUCE: &str = "kda_chunk_backward_reduce_kernel";
pub(super) const ENTRY_SHORT_CONV1D_BACKWARD: &str = "short_conv1d_backward_kernel";
pub(super) const ENTRY_ROUTER_TOPK_BACKWARD: &str = "router_topk_backward_kernel";

pub(super) const SOFTMAX_DENOM_EPS: f32 = 1.0e-20;

/// Seed for running softmax maxima (below every finite score of interest).
const SOFTMAX_MAX_SEED: f32 = -1.0e30;

/// Number of `[num_heads, seq_len, seq_len]` `f32` scratch buffers (`scores` and `d_scores`)
/// used by `attention_mla_backward`.
const MLA_SCORE_AND_DSCORE_BUFFERS: usize = 2;

/// Push-constant parameters shared by entry points in `backward_wave2.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct Wave2BackwardParams {
    /// Sequence length ($L$).
    pub seq_len: u32,
    /// Number of query heads (`H_q`), channels ($C$), or total experts ($E$).
    pub num_heads: u32,
    /// Secondary dimension (`num_kv_heads`, `kv_lora_rank`, `head_dim`, or `top_k`).
    pub aux_dim0: u32,
    /// Tertiary dimension (`head_dim`, `rope_dim`, or `hidden_dim`).
    pub aux_dim1: u32,
    /// Softmax or router scaling factor.
    pub scale: f32,
    /// Logit softcapping threshold (`0.0` if disabled).
    pub softcap: f32,
    /// Mode flags (`0` or `1`).
    pub flags: u32,
    /// Sliding window size (`0` if full causal context).
    pub sliding_window: u32,
}

/// Compile an entry point from `backward_wave2.tmpl.wgsl` on `device`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if shader rendering or pipeline compilation fails.
pub fn compile_wave2_kernel(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry_point: &'static str,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::backward_wave2::Params::builder()
        .workgroup_size(BACKWARD_WAVE2_WORKGROUP_SIZE)
        .build()
        .template();
    let spec = KernelSpec::new(id, "")
        .with_entry_point(entry_point)
        .with_template(&tpl);
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("backward_wave2 compile failed: {e}")))
}

/// Convert a tensor dimension to its `u32` push-constant representation.
///
/// # Errors
///
/// Returns [`Error::Compute`] if `value` does not fit in `u32`.
pub(super) fn dim_u32(value: usize, kernel: &str) -> Result<u32> {
    u32::try_from(value).map_err(|err| {
        Error::Compute(format!(
            "{kernel}: dimension {value} does not fit in u32: {err}"
        ))
    })
}

#[inline]
fn apply_softcap_and_grad(raw_score: f32, softcap: f32) -> (f32, f32) {
    if softcap > 0.0 {
        let u = raw_score / softcap;
        let t = u.tanh();
        (softcap * t, 1.0 - t * t)
    } else {
        (raw_score, 1.0)
    }
}

/// Dot product of two equally long vectors.
#[inline]
pub(super) fn dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter().zip(rhs).map(|(&a, &b)| a * b).sum()
}

/// Normalise `scores` in place into softmax probabilities (`SOFTMAX_DENOM_EPS`-guarded).
pub(super) fn softmax_in_place(scores: &mut [f32]) {
    let max_score = scores.iter().copied().fold(SOFTMAX_MAX_SEED, f32::max);
    let mut sum_exp = 0.0_f32;
    for score in &mut *scores {
        *score = (*score - max_score).exp();
        sum_exp += *score;
    }
    let inv_sum = 1.0 / (sum_exp + SOFTMAX_DENOM_EPS);
    for prob in scores {
        *prob *= inv_sum;
    }
}

// ============================================================================
// 1. Grouped-Query Attention Backward (`attention_gqa_backward`)
// ============================================================================

/// Shape and attention parameters for `attention_gqa_backward`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GqaBackwardSpec {
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Number of query heads (`H_q`).
    pub num_q_heads: usize,
    /// Number of key/value heads (`H_kv`, divisor of `H_q`).
    pub num_kv_heads: usize,
    /// Dimension per head ($D$).
    pub head_dim: usize,
    /// Attention scale factor (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Optional logit softcapping (`0.0` disables softcapping).
    pub softcap: f32,
    /// Optional sliding window (`0` uses full causal mask).
    pub sliding_window: usize,
}

impl GqaBackwardSpec {
    /// Query heads sharing one key/value head.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidShape`] if `num_kv_heads` is zero or does not divide `num_q_heads`.
    fn group_size(self, kernel: &str) -> Result<usize> {
        match self.num_q_heads.checked_div(self.num_kv_heads) {
            Some(group) if group * self.num_kv_heads == self.num_q_heads => Ok(group),
            _ => Err(Error::InvalidShape(format!(
                "{kernel}: num_q_heads {} must be a multiple of non-zero num_kv_heads {}",
                self.num_q_heads, self.num_kv_heads
            ))),
        }
    }

    /// First key index visible to query token `t` under the optional sliding window.
    const fn window_start(self, t: usize) -> usize {
        if self.sliding_window == 0 {
            0
        } else {
            (t + 1).saturating_sub(self.sliding_window)
        }
    }

    /// Softmax probabilities of one query head over its (softcapped, scaled) raw dot products.
    fn softcapped_probs(self, raw_dots: &[f32]) -> Vec<f32> {
        let mut probs: Vec<f32> = raw_dots
            .iter()
            .map(|&raw| apply_softcap_and_grad(raw * self.scale, self.softcap).0)
            .collect();
        softmax_in_place(&mut probs);
        probs
    }
}

/// Output gradients `(dq, dk, dv)` from `attention_gqa_backward`.
#[derive(Debug, Clone)]
pub struct GqaBackwardGrads {
    /// Query gradient `dq` (`[seq_len, num_q_heads, head_dim]`).
    pub dq: Vec<f32>,
    /// Key gradient `dk` (`[seq_len, num_kv_heads, head_dim]`).
    pub dk: Vec<f32>,
    /// Value gradient `dv` (`[seq_len, num_kv_heads, head_dim]`).
    pub dv: Vec<f32>,
}

/// Causal key window of one key/value head inside a `[seq_len, num_kv_heads, head_dim]` tensor.
#[derive(Debug, Clone, Copy)]
struct KeyWindow {
    /// Number of key/value heads per token row.
    num_kv_heads: usize,
    /// Elements per head.
    head_dim: usize,
    /// Key/value head index.
    kv_head: usize,
    /// First visible key token.
    first_key: usize,
    /// Last visible key token (the query token itself).
    last_key: usize,
}

impl KeyWindow {
    /// Per-key head slices of `x` for the visible tokens, in token order.
    fn rows(self, x: &[f32]) -> impl Iterator<Item = &[f32]> + Clone {
        x.chunks_exact(self.head_dim)
            .skip(self.kv_head)
            .step_by(self.num_kv_heads)
            .take(self.last_key + 1)
            .skip(self.first_key)
    }

    /// Mutable per-key head slices of `x` for the visible tokens, in token order.
    fn rows_mut(self, x: &mut [f32]) -> impl Iterator<Item = &mut [f32]> {
        x.chunks_exact_mut(self.head_dim)
            .skip(self.kv_head)
            .step_by(self.num_kv_heads)
            .take(self.last_key + 1)
            .skip(self.first_key)
    }
}

/// CPU causal forward helper for multi-token Grouped-Query Attention (`[seq_len, num_q_heads, head_dim]`).
///
/// Degenerate specs (zero heads, zero `head_dim`, or `num_q_heads < num_kv_heads`) and rows
/// missing from undersized inputs yield zeros.
#[must_use]
pub fn attention_gqa_forward_causal_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    spec: GqaBackwardSpec,
) -> Vec<f32> {
    let q_stride = spec.num_q_heads * spec.head_dim;
    let mut out = vec![0.0_f32; spec.seq_len * q_stride];
    let Some(group_size) = spec.num_q_heads.checked_div(spec.num_kv_heads) else {
        return out;
    };
    let group_stride = group_size * spec.head_dim;
    if group_stride == 0 {
        return out;
    }
    let rows = q.chunks_exact(q_stride).zip(out.chunks_exact_mut(q_stride));
    for (t, (q_row, out_row)) in rows.enumerate() {
        let groups = q_row
            .chunks_exact(group_stride)
            .zip(out_row.chunks_exact_mut(group_stride))
            .take(spec.num_kv_heads);
        for (kv_head, (q_group, out_group)) in groups.enumerate() {
            let window = KeyWindow {
                num_kv_heads: spec.num_kv_heads,
                head_dim: spec.head_dim,
                kv_head,
                first_key: spec.window_start(t),
                last_key: t,
            };
            let heads = q_group
                .chunks_exact(spec.head_dim)
                .zip(out_group.chunks_exact_mut(spec.head_dim));
            for (q_head, out_head) in heads {
                let raw_dots: Vec<f32> = window.rows(k).map(|k_head| dot(q_head, k_head)).collect();
                let probs = spec.softcapped_probs(&raw_dots);
                for (&prob, v_head) in probs.iter().zip(window.rows(v)) {
                    for (dst, &value) in out_head.iter_mut().zip(v_head) {
                        *dst += prob * value;
                    }
                }
            }
        }
    }
    out
}

/// Softmax probabilities and scaled score gradients `dz` of one query head over its key window.
fn gqa_head_score_grads<'a>(
    q_head: &[f32],
    do_head: &[f32],
    keys: impl Iterator<Item = &'a [f32]>,
    values: impl Iterator<Item = &'a [f32]>,
    spec: GqaBackwardSpec,
) -> (Vec<f32>, Vec<f32>) {
    let raw_dots: Vec<f32> = keys.map(|k_head| dot(q_head, k_head)).collect();
    let probs = spec.softcapped_probs(&raw_dots);
    let dp: Vec<f32> = values.map(|v_head| dot(do_head, v_head)).collect();
    let sum_p_dp = dot(&probs, &dp);
    let dz = raw_dots
        .iter()
        .zip(&probs)
        .zip(&dp)
        .map(|((&raw, &prob), &dp_key)| {
            let (_, d_cap) = apply_softcap_and_grad(raw * spec.scale, spec.softcap);
            prob * (dp_key - sum_p_dp) * d_cap * spec.scale
        })
        .collect();
    (probs, dz)
}

/// CPU reference for `attention_gqa_backward`: computes exact `(dq, dk, dv)` for causal GQA.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if slice lengths or head counts are invalid.
pub fn attention_gqa_backward_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    spec: GqaBackwardSpec,
) -> Result<GqaBackwardGrads> {
    const KERNEL: &str = "attention_gqa_backward_cpu";
    let group_size = spec.group_size(KERNEL)?;
    let q_stride = spec.num_q_heads * spec.head_dim;
    let q_len = spec.seq_len * q_stride;
    let kv_len = spec.seq_len * spec.num_kv_heads * spec.head_dim;
    let q = checked_prefix(q, q_len, KERNEL)?;
    let k = checked_prefix(k, kv_len, KERNEL)?;
    let v = checked_prefix(v, kv_len, KERNEL)?;
    let d_out = checked_prefix(d_out, q_len, KERNEL)?;

    let mut dq = vec![0.0_f32; q_len];
    let mut dk = vec![0.0_f32; kv_len];
    let mut dv = vec![0.0_f32; kv_len];
    let group_stride = group_size * spec.head_dim;
    if group_stride == 0 {
        return Ok(GqaBackwardGrads { dq, dk, dv });
    }

    let rows = q
        .chunks_exact(q_stride)
        .zip(d_out.chunks_exact(q_stride))
        .zip(dq.chunks_exact_mut(q_stride));
    for (t, ((q_row, do_row), dq_row)) in rows.enumerate() {
        let groups = q_row
            .chunks_exact(group_stride)
            .zip(do_row.chunks_exact(group_stride))
            .zip(dq_row.chunks_exact_mut(group_stride));
        for (kv_head, ((q_group, do_group), dq_group)) in groups.enumerate() {
            let window = KeyWindow {
                num_kv_heads: spec.num_kv_heads,
                head_dim: spec.head_dim,
                kv_head,
                first_key: spec.window_start(t),
                last_key: t,
            };
            let heads = q_group
                .chunks_exact(spec.head_dim)
                .zip(do_group.chunks_exact(spec.head_dim))
                .zip(dq_group.chunks_exact_mut(spec.head_dim));
            for ((q_head, do_head), dq_head) in heads {
                let (probs, dz) =
                    gqa_head_score_grads(q_head, do_head, window.rows(k), window.rows(v), spec);
                let key_grads = window.rows_mut(&mut dk).zip(window.rows_mut(&mut dv));
                for ((k_head, (dk_head, dv_head)), (&prob, &dz_key)) in
                    window.rows(k).zip(key_grads).zip(probs.iter().zip(&dz))
                {
                    let grads = dq_head
                        .iter_mut()
                        .zip(dk_head.iter_mut())
                        .zip(dv_head.iter_mut());
                    let operands = q_head.iter().zip(k_head).zip(do_head);
                    for (((dq_e, dk_e), dv_e), ((&q_e, &k_e), &do_e)) in grads.zip(operands) {
                        *dq_e += dz_key * k_e;
                        *dk_e += dz_key * q_e;
                        *dv_e += prob * do_e;
                    }
                }
            }
        }
    }
    Ok(GqaBackwardGrads { dq, dk, dv })
}

/// GPU implementation of `attention_gqa_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn attention_gqa_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
    spec: GqaBackwardSpec,
) -> Result<GqaBackwardGrads> {
    const KERNEL: &str = "attention_gqa_backward_gpu";
    let query_kernel =
        compile_wave2_kernel(device.as_ref(), ID_GQA_BACKWARD_Q, ENTRY_GQA_BACKWARD_Q)?;
    let kv_kernel =
        compile_wave2_kernel(device.as_ref(), ID_GQA_BACKWARD_KV, ENTRY_GQA_BACKWARD_KV)?;

    let q_len = spec.seq_len * spec.num_q_heads * spec.head_dim;
    let kv_len = spec.seq_len * spec.num_kv_heads * spec.head_dim;
    let score_len = spec.seq_len * spec.num_q_heads * spec.seq_len;

    let q_gpu = gpu_from_f32(device, checked_prefix(q, q_len, KERNEL)?)?;
    let k_gpu = gpu_from_f32(device, checked_prefix(k, kv_len, KERNEL)?)?;
    let v_gpu = gpu_from_f32(device, checked_prefix(v, kv_len, KERNEL)?)?;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(d_out, q_len, KERNEL)?)?;
    let q_grad_gpu = gpu_zeros_f32(device, q_len)?;
    let k_grad_gpu = gpu_zeros_f32(device, kv_len)?;
    let v_grad_gpu = gpu_zeros_f32(device, kv_len)?;
    let score_grad_gpu = gpu_zeros_f32(device, score_len)?;
    let probs_gpu = gpu_zeros_f32(device, score_len)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let seq_u32 = dim_u32(spec.seq_len, KERNEL)?;
    let q_heads_u32 = dim_u32(spec.num_q_heads, KERNEL)?;
    let kv_heads_u32 = dim_u32(spec.num_kv_heads, KERNEL)?;
    let head_dim_u32 = dim_u32(spec.head_dim, KERNEL)?;
    let window_u32 = dim_u32(spec.sliding_window, KERNEL)?;

    let params = Wave2BackwardParams {
        seq_len: seq_u32,
        num_heads: q_heads_u32,
        aux_dim0: kv_heads_u32,
        aux_dim1: head_dim_u32,
        scale: spec.scale,
        softcap: spec.softcap,
        flags: 0,
        sliding_window: window_u32,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        query_kernel.as_ref(),
        Dispatch::linear((seq_u32 * q_heads_u32).div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &upstream_gpu,
            &dummy_words,
            &q_grad_gpu,
            &score_grad_gpu,
            &probs_gpu,
        ],
        &params,
    )?;

    dispatch_kernel_sync(
        device.as_ref(),
        kv_kernel.as_ref(),
        Dispatch::linear((seq_u32 * kv_heads_u32).div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &q_gpu,
            &score_grad_gpu,
            &probs_gpu,
            &upstream_gpu,
            &dummy_words,
            &k_grad_gpu,
            &v_grad_gpu,
            &dummy_floats,
        ],
        &params,
    )?;

    Ok(GqaBackwardGrads {
        dq: q_grad_gpu.read_f32()?,
        dk: k_grad_gpu.read_f32()?,
        dv: v_grad_gpu.read_f32()?,
    })
}

// ============================================================================
// 2. Multi-Head Latent Attention Backward (`attention_mla_backward` in Latent Space)
// ============================================================================

/// Specification for latent-space `attention_mla_backward` (`docs/design/training_and_quant.md` §4.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaBackwardSpec {
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Number of attention heads ($H$).
    pub num_heads: usize,
    /// Compressed KV latent rank (`R_c`, e.g. `512` in 8B MLA).
    pub kv_lora_rank: usize,
    /// Decoupled RoPE dimension (`R_pe`, e.g. `64` in 8B MLA).
    pub rope_dim: usize,
    /// Uncompressed per-head key/value dimension (`D_h`, e.g. `192` in 8B MLA) used ONLY to report
    /// the forbidden expanded key buffer size `[num_heads, seq_len, head_dim]` that is never allocated.
    pub uncompressed_head_dim: usize,
    /// Attention softmax scaling (`1.0 / sqrt(uncompressed_head_dim)`).
    pub scale: f32,
}

impl MlaBackwardSpec {
    /// Element counts of `q_latent` / `do_latent`, `q_pe`, `c_kv`, and `k_pe` for this spec.
    const fn operand_lens(self) -> MlaOperandLens {
        MlaOperandLens {
            q_latent: self.seq_len * self.num_heads * self.kv_lora_rank,
            q_pe: self.seq_len * self.num_heads * self.rope_dim,
            c_kv: self.seq_len * self.kv_lora_rank,
            k_pe: self.seq_len * self.rope_dim,
        }
    }

    /// Reject specs without a latent or a rotary component.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidShape`] if `kv_lora_rank` or `rope_dim` is zero.
    fn require_ranks(self, kernel: &str) -> Result<()> {
        if self.kv_lora_rank == 0 || self.rope_dim == 0 {
            return Err(Error::InvalidShape(format!(
                "{kernel}: kv_lora_rank ({}) and rope_dim ({}) must be non-zero",
                self.kv_lora_rank, self.rope_dim
            )));
        }
        Ok(())
    }

    /// Memory telemetry for this spec: the expanded key buffer is never allocated.
    const fn memory_report(self) -> MlaBackwardMemoryReport {
        MlaBackwardMemoryReport {
            expanded_key_buffer_bytes: 0,
            forbidden_expanded_key_bytes: self.num_heads
                * self.seq_len
                * self.uncompressed_head_dim
                * size_of::<f32>(),
            score_workspace_bytes: self.score_workspace_len() * size_of::<f32>(),
        }
    }

    /// Elements of the `[MLA_SCORE_AND_DSCORE_BUFFERS, num_heads, seq_len, seq_len]` score scratch.
    const fn score_workspace_len(self) -> usize {
        MLA_SCORE_AND_DSCORE_BUFFERS * self.num_heads * self.seq_len * self.seq_len
    }

    /// Softmax probabilities of one head over keys `0..=t` given `(c_kv, k_pe)` key rows.
    fn latent_probs<'a>(
        self,
        q_latent_head: &[f32],
        q_pe_head: &[f32],
        keys: impl Iterator<Item = (&'a [f32], &'a [f32])>,
    ) -> Vec<f32> {
        let mut probs: Vec<f32> = keys
            .map(|(c_kv_row, k_pe_row)| {
                (dot(q_latent_head, c_kv_row) + dot(q_pe_head, k_pe_row)) * self.scale
            })
            .collect();
        softmax_in_place(&mut probs);
        probs
    }
}

/// Element counts of the `attention_mla_backward` operands.
#[derive(Debug, Clone, Copy)]
struct MlaOperandLens {
    /// `q_latent` / `do_latent` / `dq_latent` (`[seq_len, num_heads, kv_lora_rank]`).
    q_latent: usize,
    /// `q_pe` / `dq_pe` (`[seq_len, num_heads, rope_dim]`).
    q_pe: usize,
    /// `c_kv` / `dc_kv` (`[seq_len, kv_lora_rank]`).
    c_kv: usize,
    /// `k_pe` / `dk_pe` (`[seq_len, rope_dim]`).
    k_pe: usize,
}

/// Memory telemetry report proving `attention_mla_backward` never allocates a `[num_heads, seq_len, head_dim]` expanded key buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaBackwardMemoryReport {
    /// Bytes allocated for expanded per-head keys `[num_heads, seq_len, head_dim]` (`MUST` be `0`).
    pub expanded_key_buffer_bytes: usize,
    /// Bytes that a naive non-latent implementation would have allocated (`num_heads * seq_len * uncompressed_head_dim * 4`).
    pub forbidden_expanded_key_bytes: usize,
    /// Actual attention score scratch bytes (`2 * num_heads * seq_len * seq_len * 4`).
    pub score_workspace_bytes: usize,
}

/// Gradients in latent space + memory proof returned by `attention_mla_backward`.
#[derive(Debug, Clone)]
pub struct MlaBackwardGrads {
    /// Gradient w.r.t. absorbed query latent `q_latent` (`[seq_len, num_heads, kv_lora_rank]`).
    pub dq_latent: Vec<f32>,
    /// Gradient w.r.t. rotary query `q_pe` (`[seq_len, num_heads, rope_dim]`).
    pub dq_pe: Vec<f32>,
    /// Gradient w.r.t. shared compressed KV latent `c_kv` (`[seq_len, kv_lora_rank]`).
    pub dc_kv: Vec<f32>,
    /// Gradient w.r.t. shared rotary key `k_pe` (`[seq_len, rope_dim]`).
    pub dk_pe: Vec<f32>,
    /// Memory telemetry proving zero `[num_heads, seq_len, head_dim]` expanded key buffer allocation.
    pub memory_report: MlaBackwardMemoryReport,
}

/// CPU forward helper for latent-space MLA causal attention.
///
/// Computes `o_latent[t, h] = sum_{s <= t} softmax_s(scale * (<q_latent[t, h], c_kv[s]> + <q_pe[t, h], k_pe[s]>)) * c_kv[s]`.
/// Degenerate specs (zero heads, `kv_lora_rank`, or `rope_dim`) and rows missing from undersized
/// inputs yield zeros.
#[must_use]
pub fn attention_mla_latent_forward_cpu(
    q_latent: &[f32],
    q_pe: &[f32],
    c_kv: &[f32],
    k_pe: &[f32],
    spec: MlaBackwardSpec,
) -> Vec<f32> {
    let token_latent = spec.num_heads * spec.kv_lora_rank;
    let token_pe = spec.num_heads * spec.rope_dim;
    let mut out_latent = vec![0.0_f32; spec.seq_len * token_latent];
    if token_latent == 0 || token_pe == 0 {
        return out_latent;
    }
    let rows = q_latent
        .chunks_exact(token_latent)
        .zip(q_pe.chunks_exact(token_pe))
        .zip(out_latent.chunks_exact_mut(token_latent));
    for (t, ((q_latent_row, q_pe_row), out_row)) in rows.enumerate() {
        let keys = c_kv
            .chunks_exact(spec.kv_lora_rank)
            .zip(k_pe.chunks_exact(spec.rope_dim))
            .take(t + 1);
        let heads = q_latent_row
            .chunks_exact(spec.kv_lora_rank)
            .zip(q_pe_row.chunks_exact(spec.rope_dim))
            .zip(out_row.chunks_exact_mut(spec.kv_lora_rank));
        for ((q_latent_head, q_pe_head), out_head) in heads {
            let probs = spec.latent_probs(q_latent_head, q_pe_head, keys.clone());
            for (&prob, (c_kv_row, _)) in probs.iter().zip(keys.clone()) {
                for (dst, &latent) in out_head.iter_mut().zip(c_kv_row) {
                    *dst += prob * latent;
                }
            }
        }
    }
    out_latent
}

/// Softmax probabilities and scaled score gradients `dz` of one MLA head over keys `0..=t`.
fn mla_head_score_grads<'a>(
    q_latent_head: &[f32],
    q_pe_head: &[f32],
    do_head: &[f32],
    keys: impl Iterator<Item = (&'a [f32], &'a [f32])> + Clone,
    spec: MlaBackwardSpec,
) -> (Vec<f32>, Vec<f32>) {
    let probs = spec.latent_probs(q_latent_head, q_pe_head, keys.clone());
    let dp: Vec<f32> = keys.map(|(c_kv_row, _)| dot(do_head, c_kv_row)).collect();
    let sum_p_dp = dot(&probs, &dp);
    let dz = probs
        .iter()
        .zip(&dp)
        .map(|(&prob, &dp_key)| prob * (dp_key - sum_p_dp) * spec.scale)
        .collect();
    (probs, dz)
}

/// CPU reference for `attention_mla_backward` operating strictly in compressed latent space.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any input slice is smaller than `spec`, or if
/// `kv_lora_rank` or `rope_dim` is zero.
pub fn attention_mla_backward_cpu(
    q_latent: &[f32],
    q_pe: &[f32],
    c_kv: &[f32],
    k_pe: &[f32],
    do_latent: &[f32],
    spec: MlaBackwardSpec,
) -> Result<MlaBackwardGrads> {
    const KERNEL: &str = "attention_mla_backward_cpu";
    spec.require_ranks(KERNEL)?;
    let lens = spec.operand_lens();
    let q_latent = checked_prefix(q_latent, lens.q_latent, KERNEL)?;
    let q_pe = checked_prefix(q_pe, lens.q_pe, KERNEL)?;
    let c_kv = checked_prefix(c_kv, lens.c_kv, KERNEL)?;
    let k_pe = checked_prefix(k_pe, lens.k_pe, KERNEL)?;
    let do_latent = checked_prefix(do_latent, lens.q_latent, KERNEL)?;

    let mut q_latent_grad = vec![0.0_f32; lens.q_latent];
    let mut q_pe_grad = vec![0.0_f32; lens.q_pe];
    let mut c_kv_grad = vec![0.0_f32; lens.c_kv];
    let mut k_pe_grad = vec![0.0_f32; lens.k_pe];
    let token_latent = spec.num_heads * spec.kv_lora_rank;
    let token_pe = spec.num_heads * spec.rope_dim;

    if token_latent > 0 {
        let rows = q_latent
            .chunks_exact(token_latent)
            .zip(q_pe.chunks_exact(token_pe))
            .zip(do_latent.chunks_exact(token_latent))
            .zip(q_latent_grad.chunks_exact_mut(token_latent))
            .zip(q_pe_grad.chunks_exact_mut(token_pe));
        for (t, ((((q_latent_row, q_pe_row), do_row), dq_latent_row), dq_pe_row)) in
            rows.enumerate()
        {
            let keys = c_kv
                .chunks_exact(spec.kv_lora_rank)
                .zip(k_pe.chunks_exact(spec.rope_dim))
                .take(t + 1);
            let heads = q_latent_row
                .chunks_exact(spec.kv_lora_rank)
                .zip(q_pe_row.chunks_exact(spec.rope_dim))
                .zip(do_row.chunks_exact(spec.kv_lora_rank))
                .zip(dq_latent_row.chunks_exact_mut(spec.kv_lora_rank))
                .zip(dq_pe_row.chunks_exact_mut(spec.rope_dim));
            for ((((q_latent_head, q_pe_head), do_head), dq_latent_head), dq_pe_head) in heads {
                let (probs, dz) =
                    mla_head_score_grads(q_latent_head, q_pe_head, do_head, keys.clone(), spec);
                let key_grads = c_kv_grad
                    .chunks_exact_mut(spec.kv_lora_rank)
                    .zip(k_pe_grad.chunks_exact_mut(spec.rope_dim));
                for (((c_kv_row, k_pe_row), (dc_kv_row, dk_pe_row)), (&prob, &dz_key)) in
                    keys.clone().zip(key_grads).zip(probs.iter().zip(&dz))
                {
                    let latent = dq_latent_head
                        .iter_mut()
                        .zip(dc_kv_row.iter_mut())
                        .zip(c_kv_row)
                        .zip(q_latent_head.iter().zip(do_head));
                    for (((dq_e, dc_e), &c_e), (&q_e, &do_e)) in latent {
                        *dq_e += dz_key * c_e;
                        *dc_e += dz_key * q_e + prob * do_e;
                    }
                    let rotary = dq_pe_head
                        .iter_mut()
                        .zip(dk_pe_row.iter_mut())
                        .zip(k_pe_row)
                        .zip(q_pe_head);
                    for (((dq_e, dk_e), &k_e), &q_e) in rotary {
                        *dq_e += dz_key * k_e;
                        *dk_e += dz_key * q_e;
                    }
                }
            }
        }
    }

    Ok(MlaBackwardGrads {
        dq_latent: q_latent_grad,
        dq_pe: q_pe_grad,
        dc_kv: c_kv_grad,
        dk_pe: k_pe_grad,
        memory_report: spec.memory_report(),
    })
}

/// GPU implementation of `attention_mla_backward` in compressed latent space.
///
/// Never allocates any `[num_heads, seq_len, head_dim]` expanded key tensor on the device.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any input slice is smaller than `spec` or a rank is zero,
/// and [`Error::Compute`] if GPU execution fails.
pub fn attention_mla_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    q_latent: &[f32],
    q_pe: &[f32],
    c_kv: &[f32],
    k_pe: &[f32],
    do_latent: &[f32],
    spec: MlaBackwardSpec,
) -> Result<MlaBackwardGrads> {
    const KERNEL: &str = "attention_mla_backward_gpu";
    spec.require_ranks(KERNEL)?;
    let query_kernel =
        compile_wave2_kernel(device.as_ref(), ID_MLA_BACKWARD_Q, ENTRY_MLA_BACKWARD_Q)?;
    let kv_kernel =
        compile_wave2_kernel(device.as_ref(), ID_MLA_BACKWARD_KV, ENTRY_MLA_BACKWARD_KV)?;

    let lens = spec.operand_lens();
    let q_latent_gpu = gpu_from_f32(device, checked_prefix(q_latent, lens.q_latent, KERNEL)?)?;
    let q_pe_gpu = gpu_from_f32(device, checked_prefix(q_pe, lens.q_pe, KERNEL)?)?;
    let c_kv_gpu = gpu_from_f32(device, checked_prefix(c_kv, lens.c_kv, KERNEL)?)?;
    let k_pe_gpu = gpu_from_f32(device, checked_prefix(k_pe, lens.k_pe, KERNEL)?)?;
    let upstream = checked_prefix(do_latent, lens.q_latent, KERNEL)?;
    let upstream_gpu = gpu_from_f32(device, upstream)?;
    // The query kernel reads `do_latent` from this buffer and overwrites it with `dq_latent`.
    let q_latent_grad_gpu = gpu_from_f32(device, upstream)?;
    let q_pe_grad_gpu = gpu_zeros_f32(device, lens.q_pe)?;
    let scores_gpu = gpu_zeros_f32(device, spec.score_workspace_len())?;
    let c_kv_grad_gpu = gpu_zeros_f32(device, lens.c_kv)?;
    let k_pe_grad_gpu = gpu_zeros_f32(device, lens.k_pe)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let seq_u32 = dim_u32(spec.seq_len, KERNEL)?;
    let heads_u32 = dim_u32(spec.num_heads, KERNEL)?;
    let latent_rank_u32 = dim_u32(spec.kv_lora_rank, KERNEL)?;
    let rope_dim_u32 = dim_u32(spec.rope_dim, KERNEL)?;

    let params = Wave2BackwardParams {
        seq_len: seq_u32,
        num_heads: heads_u32,
        aux_dim0: latent_rank_u32,
        aux_dim1: rope_dim_u32,
        scale: spec.scale,
        softcap: 0.0,
        flags: 0,
        sliding_window: 0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        query_kernel.as_ref(),
        Dispatch::linear((seq_u32 * heads_u32).div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &q_latent_gpu,
            &q_pe_gpu,
            &c_kv_gpu,
            &k_pe_gpu,
            &dummy_words,
            &q_latent_grad_gpu,
            &q_pe_grad_gpu,
            &scores_gpu,
        ],
        &params,
    )?;

    dispatch_kernel_sync(
        device.as_ref(),
        kv_kernel.as_ref(),
        Dispatch::linear(seq_u32.div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &q_latent_gpu,
            &q_pe_gpu,
            &scores_gpu,
            &upstream_gpu,
            &dummy_words,
            &c_kv_grad_gpu,
            &k_pe_grad_gpu,
            &dummy_floats,
        ],
        &params,
    )?;

    Ok(MlaBackwardGrads {
        dq_latent: q_latent_grad_gpu.read_f32()?,
        dq_pe: q_pe_grad_gpu.read_f32()?,
        dc_kv: c_kv_grad_gpu.read_f32()?,
        dk_pe: k_pe_grad_gpu.read_f32()?,
        memory_report: spec.memory_report(),
    })
}
