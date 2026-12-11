//! Grouped-Query Attention (GQA/MHA/MQA) decode and prefill kernels with softcapping and QK-norm.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, spec::NormKind};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for GQA decode attention.
pub const ID_GQA_DECODE: KernelId = KernelId::new("gqa_decode");
/// Kernel identifier for GQA prefill attention.
pub const ID_GQA_PREFILL: KernelId = KernelId::new("gqa_prefill");
/// Kernel identifier for chunked GQA prefill attention (`gqa_prefill_chunk_kernel`, `L170.B.2`).
pub const ID_GQA_PREFILL_CHUNK: KernelId = KernelId::new("gqa_prefill_chunk");
/// Entry point of the chunked GQA prefill kernel in `attention_gqa.tmpl.wgsl`.
const GQA_PREFILL_CHUNK_ENTRY: &str = "gqa_prefill_chunk_kernel";
/// High bit of [`GqaParams::sliding_window`] selecting grouped decode.
///
/// With it set (`gqa_decode_kv_group` in `gqa_core.tmpl.wgsl`), workgroup `x` indexes a KV head
/// and attends all of its query heads, reading each K/V row once.
pub const GQA_HEAD_GROUP_FLAG: u32 = 0x8000_0000;
/// Second-highest bit of [`GqaParams::sliding_window`] enabling fused decode sigmoid output gating.
pub const GQA_OUTPUT_GATE_FLAG: u32 = 0x4000_0000;
/// Bit 29 of [`GqaParams::sliding_window`] selecting 2-stage Split-K stage 2 LSE reduction.
pub const GQA_SPLITK_REDUCE_FLAG: u32 = 0x2000_0000;
/// Bitmask extracting the sliding-window length from [`GqaParams::sliding_window`].
pub const GQA_WINDOW_MASK: u32 = 0x3FFF_FFFF;
/// Kernel identifier for `CoopMat`-tiled `FlashAttention` GQA prefill (`seq_len >= 64`).
pub const ID_ATTENTION_GQA_COOPMAT: KernelId = KernelId::new("attention_gqa_coopmat");
/// Entry point of `attention_gqa_coopmat.tmpl.wgsl`.
pub const ATTENTION_GQA_COOPMAT_ENTRY: &str = "attention_gqa_coopmat_kernel";

/// `@workgroup_size` of `attention_gqa.wgsl` (`gqa_decode_kernel`, `gqa_prefill_kernel`): one
/// workgroup per query head, lanes striding over `head_dim`.
///
/// The registry compiles the template with this value; hosts dispatch `num_heads` (decode) or
/// `num_heads x seq_len` (prefill) workgroups, so no host-side grid math depends on it.
pub const GQA_ATTENTION_WORKGROUP_SIZE: u32 = 128;

/// `@workgroup_size` of `attention_gqa_coopmat.tmpl.wgsl`.
pub const COOPMAT_FA_WORKGROUP_SIZE: u32 = 64;
/// Minimum prefill sequence length for dispatching `CoopMat`-tiled `FlashAttention` (`seq_len >= 64`).
pub const COOPMAT_FA_MIN_SEQ_LEN: u32 = 64;
/// Query tile row count `Br` for `CoopMat` `FlashAttention` (`16x16` tiles).
pub const COOPMAT_FA_TILE_BR: u32 = 16;
/// Key/Value tile column count `Bc` for `CoopMat` `FlashAttention` (`16x16` tiles).
pub const COOPMAT_FA_TILE_BC: u32 = 16;

/// Causal tile status code: diagonal or sliding-window boundary tile requiring per-element masking.
pub const MASK_OPT_PARTIAL: u32 = 0;
/// Causal tile status code: strictly upper-triangular or out-of-window tile (skip both MMA stages).
pub const MASK_OPT_ALL_MASKED: u32 = 1;
/// Causal tile status code: strictly lower-triangular in-window tile (skip per-element mask checks).
pub const MASK_OPT_UNMASKED: u32 = 2;

/// Small epsilon added to softmax denominator to prevent division by zero.
pub const GQA_SOFTMAX_EPSILON: f32 = 1e-20;
/// Initial minimum negative float value for max score tracking.
pub const GQA_INITIAL_MAX_SCORE: f32 = -1e30;
/// Largest per-head dimension the GQA kernels accept (bounded by the WGSL shared-memory tile).
pub const MAX_GQA_HEAD_DIM: usize = 512;

/// Causal block-mask classification for a `(Br, Bc)` `FlashAttention` tile (`llama_flash_attn_mask_opt`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CausalTileMask {
    /// Diagonal or sliding-window boundary tile; apply per-element causal/window masking.
    Partial = MASK_OPT_PARTIAL,
    /// Strictly upper-triangular (`tile_k_start > tile_q_end`) or outside sliding window; skip tile.
    AllMasked = MASK_OPT_ALL_MASKED,
    /// Strictly lower-triangular (`tile_k_end <= tile_q_start`) and inside window; no element mask.
    Unmasked = MASK_OPT_UNMASKED,
}

impl CausalTileMask {
    /// Returns the raw `u32` mask status code matching `attention_gqa_coopmat.tmpl.wgsl`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Converts a raw `u32` status code into [`CausalTileMask`].
    #[must_use]
    pub const fn from_u32(code: u32) -> Self {
        match code {
            MASK_OPT_ALL_MASKED => Self::AllMasked,
            MASK_OPT_UNMASKED => Self::Unmasked,
            _ => Self::Partial,
        }
    }
}

/// Classifies a `(Br, Bc)` `FlashAttention` tile starting at `(query_tile_start, key_tile_start)` for
/// causal + optional sliding-window block-mask skipping (`docs/design/llama_cpp_parity.md` §2.4).
#[must_use]
pub const fn flash_attn_mask_opt(
    query_tile_start: u32,
    key_tile_start: u32,
    br: u32,
    bc: u32,
    sliding_window: u32,
) -> CausalTileMask {
    let q_min = query_tile_start;
    let q_max = query_tile_start.saturating_add(br.saturating_sub(1));
    let k_min = key_tile_start;
    let k_max = key_tile_start.saturating_add(bc.saturating_sub(1));

    if k_min > q_max {
        return CausalTileMask::AllMasked;
    }
    if sliding_window > 0 && q_min >= k_max.saturating_add(sliding_window) {
        return CausalTileMask::AllMasked;
    }
    if k_max <= q_min && (sliding_window == 0 || q_max < k_min.saturating_add(sliding_window)) {
        return CausalTileMask::Unmasked;
    }
    CausalTileMask::Partial
}

/// Push constant parameters for GQA kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GqaParams {
    /// Number of tokens in sequence history.
    pub seq_len: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value attention heads.
    pub num_kv_heads: u32,
    /// Dimension per head.
    pub head_dim: u32,
    /// Attention scale factor (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Attention logit softcapping value (0.0 if disabled, e.g. 50.0 for Gemma2).
    pub softcap: f32,
    /// Sliding window size (0 if full context).
    pub sliding_window: u32,
}

/// Push constant parameters for `CoopMat`-tiled `FlashAttention` GQA prefill (`32 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct AttentionGqaParams {
    /// Number of tokens in sequence history.
    pub seq_len: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value attention heads.
    pub num_kv_heads: u32,
    /// Dimension per head.
    pub head_dim: u32,
    /// Attention scale factor (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Attention logit softcapping value (`0.0` if disabled).
    pub softcap: f32,
    /// Sliding window size (`0` if full context).
    pub sliding_window: u32,
    /// Bitmask enabling `MASK_OPT_ALL_MASKED` (`1`) and `MASK_OPT_UNMASKED` (`2`) tile fast-paths.
    pub mask_opt_skip_flags: u32,
}

impl AttentionGqaParams {
    /// Builds [`AttentionGqaParams`] from [`GqaParams`] and the specified `mask_opt_skip_flags`.
    #[must_use]
    pub const fn from_gqa(params: GqaParams, mask_opt_skip_flags: u32) -> Self {
        Self {
            seq_len: params.seq_len,
            num_heads: params.num_heads,
            num_kv_heads: params.num_kv_heads,
            head_dim: params.head_dim,
            scale: params.scale,
            softcap: params.softcap,
            sliding_window: params.sliding_window,
            mask_opt_skip_flags,
        }
    }

    /// Projects [`AttentionGqaParams`] down to [`GqaParams`].
    #[must_use]
    pub const fn to_gqa(self) -> GqaParams {
        GqaParams {
            seq_len: self.seq_len,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            softcap: self.softcap,
            sliding_window: self.sliding_window,
        }
    }
}

/// Tile execution statistics from a `CoopMat`-tiled `FlashAttention` prefill pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoopMatFaTileStats {
    /// Number of `(Br, Bc)` tiles skipped completely because `flash_attn_mask_opt == AllMasked`.
    pub all_masked_skipped: usize,
    /// Number of `(Br, Bc)` tiles evaluated on the unmasked fast path (`Unmasked`).
    pub unmasked_evaluated: usize,
    /// Number of `(Br, Bc)` tiles evaluated with per-element causal/window masking (`Partial`).
    pub partial_evaluated: usize,
}

/// Parameters for per-head Q/K normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QkNormParams {
    /// Number of tokens in tensor.
    pub num_tokens: usize,
    /// Number of heads.
    pub num_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Epsilon for normalization stability.
    pub eps: f32,
    /// Normalization kind.
    pub norm_kind: NormKind,
}

/// Exact CPU reference for Grouped-Query Attention (GQA/MHA/MQA) decode over an `f32` KV cache.
///
/// Thin wrapper over [`super::attention_gqa_decode::gqa_decode_rows_cpu`] with
/// [`super::attention_gqa_decode::KvRows::F32`] rows.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `params.head_dim` exceeds [`MAX_GQA_HEAD_DIM`], if
/// `num_heads` is not a multiple of `num_kv_heads`, or if any slice length disagrees with `params`.
pub fn gqa_decode_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &GqaParams,
    out: &mut [f32],
) -> Result<()> {
    use super::attention_gqa_decode::{KvRows, gqa_decode_rows_cpu};
    gqa_decode_rows_cpu(q, KvRows::F32(k), KvRows::F32(v), params, out)
}

/// Exact CPU reference for Grouped-Query Attention prefill.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `params.head_dim` exceeds [`MAX_GQA_HEAD_DIM`].
///
/// # Panics
///
/// Panics if slice dimensions do not match expected shapes.
pub fn gqa_prefill_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &GqaParams,
    out: &mut [f32],
) -> Result<()> {
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let seq_len = params.seq_len as usize;

    let q_tok_stride = num_heads * head_dim;
    let out_tok_stride = num_heads * head_dim;
    assert_eq!(q.len(), seq_len * q_tok_stride);
    assert_eq!(k.len(), seq_len * num_kv_heads * head_dim);
    assert_eq!(v.len(), seq_len * num_kv_heads * head_dim);
    assert_eq!(out.len(), seq_len * out_tok_stride);

    for (cur_pos, (q_tok, out_tok)) in q
        .chunks_exact(q_tok_stride)
        .zip(out.chunks_exact_mut(out_tok_stride))
        .enumerate()
    {
        let h_len = cur_pos + 1;
        let k_len = h_len * num_kv_heads * head_dim;
        let v_len = h_len * num_kv_heads * head_dim;
        let k_h = k.get(..k_len).unwrap_or(&[]);
        let v_h = v.get(..v_len).unwrap_or(&[]);
        let Ok(h_u32) = u32::try_from(h_len) else {
            continue;
        };
        let mut cur_params = *params;
        cur_params.seq_len = h_u32;
        gqa_decode_cpu(q_tok, k_h, v_h, &cur_params, out_tok)?;
    }
    Ok(())
}

#[inline]
fn quantize_q8_elem(val: f32, d: f32) -> i32 {
    let v = (val / d).round().clamp(-127.0, 127.0);
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp < 127 {
        return 0;
    }
    let mant = (bits & 0x7F_FFFF) | 0x80_0000;
    let mag = i32::from(
        match u8::try_from((mant >> (150 - exp)).min(127)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 127,
        },
    );
    if (bits >> 31) != 0 { -mag } else { mag }
}

/// Evaluates `dot4I8Packed` MMQ `FlashAttention` (`gqa_flash_attn_mmq`) over packed `GqaKvCache` slices.
///
/// Quantizes each query head vector into `Q8_1` (`i8` + scale) and computes
/// integer `dot4I8Packed` attention scores with `Br = gqa_ratio` KV head-group sharing (`L110.O.2`).
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid.
pub fn gqa_flash_attn_mmq(
    q: &[f32],
    k_unpacked: &[f32],
    v_unpacked: &[f32],
    params: &GqaParams,
    out: &mut [f32],
) -> Result<()> {
    let head_dim = params.head_dim as usize;
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let seq_len = params.seq_len as usize;
    if head_dim == 0 || num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return gqa_decode_cpu(q, k_unpacked, v_unpacked, params, out);
    }
    let gqa_ratio = num_heads.div_euclid(num_kv_heads);
    let kv_stride = num_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];

    for kv_h in 0..num_kv_heads {
        for r in 0..gqa_ratio {
            let q_h = kv_h * gqa_ratio + r;
            let q_slice = q.get(q_h * head_dim..(q_h + 1) * head_dim).unwrap_or(&[]);
            let max_q = q_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d_q = if max_q > 0.0 { max_q / 127.0 } else { 1.0 };

            let mut max_score = f32::NEG_INFINITY;
            for (t, score_slot) in scores.iter_mut().enumerate() {
                let k_base = t * kv_stride + kv_h * head_dim;
                let k_slice = k_unpacked.get(k_base..k_base + head_dim).unwrap_or(&[]);
                let max_k = k_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d_k = if max_k > 0.0 { max_k / 127.0 } else { 1.0 };
                let mut dot_i32 = 0i32;
                for (&qv, &kv) in q_slice.iter().zip(k_slice.iter()) {
                    let qi = quantize_q8_elem(qv, d_q);
                    let ki = quantize_q8_elem(kv, d_k);
                    dot_i32 += qi * ki;
                }
                let hi = match i16::try_from(dot_i32.div_euclid(1024)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let lo = match i16::try_from(dot_i32.rem_euclid(1024)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let score_dot = f32::from(hi) * 1024.0 + f32::from(lo);
                let s = score_dot * d_q * d_k * params.scale;
                if s > max_score {
                    max_score = s;
                }
                *score_slot = s;
            }

            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            if let Some(out_head) = out.get_mut(q_h * head_dim..(q_h + 1) * head_dim) {
                out_head.fill(0.0);
                for (t, &prob) in scores.iter().enumerate() {
                    let w = prob * inv_sum;
                    let v_base = t * kv_stride + kv_h * head_dim;
                    let v_slice = v_unpacked.get(v_base..v_base + head_dim).unwrap_or(&[]);
                    for (dst, &vv) in out_head.iter_mut().zip(v_slice.iter()) {
                        *dst += w * vv;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Exact CPU reference for per-head Q/K normalization.
///
/// # Panics
///
/// Panics if tensor length or weight length is incompatible with heads and head dimensions.
pub fn qk_norm_cpu(
    tensor: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    params: &QkNormParams,
) {
    let num_tokens = params.num_tokens;
    let num_heads = params.num_heads;
    let head_dim = params.head_dim;
    let eps = params.eps;
    let norm_kind = params.norm_kind;

    assert_eq!(tensor.len(), num_tokens * num_heads * head_dim);
    let per_head = weight.len() == num_heads * head_dim;
    if !per_head {
        assert_eq!(weight.len(), head_dim);
    }
    let mut temp = vec![0.0f32; head_dim];
    let def_bias = if matches!(norm_kind, NormKind::LayerNorm) && bias.is_none() {
        vec![0.0f32; head_dim]
    } else {
        Vec::new()
    };
    for t in 0..num_tokens {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            let head_slice = tensor.get_mut(base..base + head_dim).unwrap_or(&mut []);
            let w_slice = if per_head {
                weight.get(h * head_dim..(h + 1) * head_dim).unwrap_or(&[])
            } else {
                weight
            };
            match norm_kind {
                NormKind::RmsNorm => {
                    crate::kernels::norm::rmsnorm_cpu(head_slice, w_slice, eps, &mut temp);
                }
                NormKind::GemmaRmsNorm => {
                    crate::kernels::norm::rmsnorm_gemma_cpu(head_slice, w_slice, eps, &mut temp);
                }
                NormKind::LayerNorm => {
                    let b = bias.unwrap_or(&def_bias);
                    crate::kernels::norm::layernorm_cpu(head_slice, w_slice, b, eps, &mut temp);
                }
            }
            head_slice.copy_from_slice(&temp);
        }
    }
}

/// Dispatch GQA decode attention kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails.
pub fn gqa_decode_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    params: GqaParams,
) -> Result<()> {
    validate_gqa_qkv_prep_head_dim(params.head_dim as usize)?;
    let grid = Dispatch::x(params.num_heads);
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        grid,
        &[q, k, v, out],
        &params,
    )
}

/// Dispatch GQA prefill attention kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails.
pub fn gqa_prefill_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    params: GqaParams,
) -> Result<()> {
    validate_gqa_qkv_prep_head_dim(params.head_dim as usize)?;
    let grid = Dispatch::new(params.num_heads, params.seq_len, 1);
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        grid,
        &[q, k, v, out],
        &params,
    )
}

/// Exact CPU reference for `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill.
///
/// Implements causal block-mask skipping (`ALL_MASKED` / `UNMASKED` / `PARTIAL`) and two-stage
/// online softmax rescale (`docs/design/llama_cpp_parity.md` §2.4).
///
/// Returns [`CoopMatFaTileStats`] summarizing the `(Br, Bc)` tiles skipped vs. evaluated.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions do not match or `head_dim > MAX_GQA_HEAD_DIM`.
pub fn attention_gqa_coopmat_stats_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &AttentionGqaParams,
    out: &mut [f32],
) -> Result<CoopMatFaTileStats> {
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let seq_len = params.seq_len as usize;
    let sliding_window = params.sliding_window as usize;

    if head_dim > MAX_GQA_HEAD_DIM {
        return Err(Error::InvalidShape(format!(
            "attention_gqa_coopmat_cpu: head_dim {head_dim} exceeds MAX_GQA_HEAD_DIM {MAX_GQA_HEAD_DIM}"
        )));
    }
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::InvalidShape(format!(
            "attention_gqa_coopmat_cpu: invalid head counts num_heads={num_heads}, num_kv_heads={num_kv_heads}"
        )));
    }
    let q_tok_stride = num_heads * head_dim;
    let kv_tok_stride = num_kv_heads * head_dim;
    if q.len() != seq_len * q_tok_stride
        || k.len() != seq_len * kv_tok_stride
        || v.len() != seq_len * kv_tok_stride
        || out.len() != seq_len * q_tok_stride
    {
        return Err(Error::InvalidShape(
            "attention_gqa_coopmat_cpu: buffer length mismatch".to_owned(),
        ));
    }

    let br = COOPMAT_FA_TILE_BR as usize;
    let bc = COOPMAT_FA_TILE_BC as usize;
    let query_tile_count = seq_len.div_ceil(br);
    let key_tile_count = seq_len.div_ceil(bc);
    let group_size = num_heads.div_euclid(num_kv_heads);

    let allow_skip_masked = (params.mask_opt_skip_flags & MASK_OPT_ALL_MASKED) != 0;
    let allow_fast_unmasked = (params.mask_opt_skip_flags & MASK_OPT_UNMASKED) != 0;

    let mut stats = CoopMatFaTileStats::default();
    out.fill(0.0);

    for head_idx in 0..num_heads {
        let kv_head = head_idx.div_euclid(group_size);
        for qt in 0..query_tile_count {
            let query_start = qt * br;
            let query_start_u32 = u32::try_from(query_start)
                .map_err(|e| Error::InvalidShape(format!("tile_q_start overflow: {e}")))?;
            let mut row_m = [GQA_INITIAL_MAX_SCORE; 16];
            let mut row_l = [0.0f32; 16];

            for kt in 0..key_tile_count {
                let key_start = kt * bc;
                let key_start_u32 = u32::try_from(key_start)
                    .map_err(|e| Error::InvalidShape(format!("tile_k_start overflow: {e}")))?;
                let tile_status = flash_attn_mask_opt(
                    query_start_u32,
                    key_start_u32,
                    COOPMAT_FA_TILE_BR,
                    COOPMAT_FA_TILE_BC,
                    params.sliding_window,
                );

                if allow_skip_masked && tile_status == CausalTileMask::AllMasked {
                    if head_idx == 0 {
                        stats.all_masked_skipped += 1;
                    }
                    continue;
                }
                if head_idx == 0 {
                    if allow_fast_unmasked && tile_status == CausalTileMask::Unmasked {
                        stats.unmasked_evaluated += 1;
                    } else {
                        stats.partial_evaluated += 1;
                    }
                }

                // Stage 1: Br x Bc attention score tile S = Q_tile * K_tile^T * scale
                let mut tile_s = [[GQA_INITIAL_MAX_SCORE; 16]; 16];
                for (qr, s_row) in tile_s.iter_mut().enumerate().take(br) {
                    let q_pos = query_start + qr;
                    if q_pos >= seq_len {
                        continue;
                    }
                    let q_base = q_pos * q_tok_stride + head_idx * head_dim;
                    let q_vec = q.get(q_base..q_base + head_dim).unwrap_or(&[]);

                    for (kc, s_slot) in s_row.iter_mut().enumerate().take(bc) {
                        let k_pos = key_start + kc;
                        if k_pos >= seq_len {
                            continue;
                        }
                        if !(allow_fast_unmasked && tile_status == CausalTileMask::Unmasked) {
                            if k_pos > q_pos {
                                continue;
                            }
                            if sliding_window > 0 && q_pos >= k_pos + sliding_window {
                                continue;
                            }
                        }
                        let k_base = k_pos * kv_tok_stride + kv_head * head_dim;
                        let k_vec = k.get(k_base..k_base + head_dim).unwrap_or(&[]);
                        let mut dot = 0.0f32;
                        for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                            dot += qv * kv;
                        }
                        let mut score = dot * params.scale;
                        if params.softcap > 0.0 {
                            score = params.softcap * (score / params.softcap).tanh();
                        }
                        *s_slot = score;
                    }
                }

                // Stage 2 & 3: Two-stage online softmax rescale and O_tile accumulation
                for ((qr, s_row), (m_slot, l_slot)) in tile_s
                    .iter()
                    .enumerate()
                    .zip(row_m.iter_mut().zip(row_l.iter_mut()))
                    .take(br)
                {
                    let q_pos = query_start + qr;
                    if q_pos >= seq_len {
                        continue;
                    }
                    let m_prev = *m_slot;
                    let mut m_curr = m_prev;
                    for &s_val in s_row.iter().take(bc) {
                        if s_val > m_curr {
                            m_curr = s_val;
                        }
                    }
                    let rescale_prev = if m_prev > GQA_INITIAL_MAX_SCORE * 0.5 {
                        (m_prev - m_curr).exp()
                    } else {
                        0.0
                    };

                    let mut p_row = [0.0f32; 16];
                    let mut row_sum = 0.0f32;
                    for (p_slot, &s_val) in p_row.iter_mut().zip(s_row.iter()).take(bc) {
                        if s_val > GQA_INITIAL_MAX_SCORE * 0.5 {
                            let p = (s_val - m_curr).exp();
                            *p_slot = p;
                            row_sum += p;
                        }
                    }
                    *l_slot = rescale_prev * (*l_slot) + row_sum;
                    *m_slot = m_curr;

                    let out_base = q_pos * q_tok_stride + head_idx * head_dim;
                    if let Some(out_row) = out.get_mut(out_base..out_base + head_dim) {
                        for val in out_row.iter_mut() {
                            *val *= rescale_prev;
                        }
                        for (kc, &p_val) in p_row.iter().enumerate().take(bc) {
                            let k_pos = key_start + kc;
                            if k_pos >= seq_len || p_val == 0.0 {
                                continue;
                            }
                            let v_base = k_pos * kv_tok_stride + kv_head * head_dim;
                            let v_vec = v.get(v_base..v_base + head_dim).unwrap_or(&[]);
                            for (o_slot, &vv) in out_row.iter_mut().zip(v_vec.iter()) {
                                *o_slot += p_val * vv;
                            }
                        }
                    }
                }
            }

            // Final row normalization by 1 / (L_new + eps)
            for (qr, &l_val) in row_l.iter().enumerate().take(br) {
                let q_pos = query_start + qr;
                if q_pos >= seq_len {
                    continue;
                }
                let inv_l = 1.0 / (l_val + GQA_SOFTMAX_EPSILON);
                let out_base = q_pos * q_tok_stride + head_idx * head_dim;
                if let Some(out_row) = out.get_mut(out_base..out_base + head_dim) {
                    for val in out_row.iter_mut() {
                        *val *= inv_l;
                    }
                }
            }
        }
    }

    Ok(stats)
}

/// Exact CPU reference for `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions do not match or `head_dim > MAX_GQA_HEAD_DIM`.
pub fn attention_gqa_coopmat_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &AttentionGqaParams,
    out: &mut [f32],
) -> Result<()> {
    let stats = attention_gqa_coopmat_stats_cpu(q, k, v, params, out)?;
    tracing::trace!(?stats, "attention_gqa_coopmat_cpu completed");
    Ok(())
}

/// Compiles the `CoopMat`-tiled `FlashAttention` GQA prefill kernel (`ID_ATTENTION_GQA_COOPMAT`).
///
/// # Errors
///
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_attention_gqa_coopmat_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    compile_attention_gqa_coopmat_kernel_typed(device, flm_common::DType::F32)
}

/// Compiles `attention_gqa_coopmat_kernel` specialized for `dtype` (`F32` or `F16`), retaining
/// full `f32` running online-softmax `m`/`l` and tile output accumulators (`L180.C`).
///
/// # Errors
///
/// Returns [`Error::InvalidDType`] if `dtype` is neither `F32` nor `F16`, or [`Error::Compute`]
/// if shader expansion or pipeline compilation fails.
pub fn compile_attention_gqa_coopmat_kernel_typed(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "attention_gqa_coopmat supports f32/f16, got {other}"
            )));
        }
    };
    let expanded = crate::shader::attention_gqa_coopmat::TEST_MATRIX
        .iter()
        .copied()
        .find(|params| params.scalar == scalar)
        .map(crate::shader::attention_gqa_coopmat::Params::expand);
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_ATTENTION_GQA_COOPMAT,
        ATTENTION_GQA_COOPMAT_ENTRY,
        expanded,
    )
}

/// Dispatches the `CoopMat`-tiled `FlashAttention` GQA prefill kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails.
pub fn attention_gqa_coopmat_gpu(
    kernel: &dyn ComputeKernel,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    out: &GpuTensor,
    params: AttentionGqaParams,
) -> Result<()> {
    validate_gqa_qkv_prep_head_dim(params.head_dim as usize)?;
    let num_q_tiles = params.seq_len.div_ceil(COOPMAT_FA_TILE_BR);
    let grid = Dispatch::new(params.num_heads, num_q_tiles, 1);
    crate::kernels::dispatch_kernel_sync(
        q.device().as_ref(),
        kernel,
        grid,
        &[q, k, v, out],
        &params,
    )
}

/// Entry point of the GQA decode kernel in `attention_gqa.tmpl.wgsl`.
const GQA_DECODE_ENTRY: &str = "gqa_decode_kernel";
/// Kernel identifier for fused single-token GQA Q/K norm + RoPE + KV-cache write (`gqa_qkv_prep_f32`).
pub const ID_GQA_QKV_PREP_F32: KernelId = KernelId::new("gqa_qkv_prep_f32");
/// Kernel identifier for batched multi-token GQA Q/K norm + RoPE + KV-cache write (`gqa_qkv_prep_batch_f32`).
pub const ID_GQA_QKV_PREP_BATCH_F32: KernelId = KernelId::new("gqa_qkv_prep_batch_f32");

/// Byte range `[8..12]` of `head_dim: u32` in `GqaQkvPrepParams` / `GqaQkvPrepBatchParams`.
const GQA_QKV_PREP_HEAD_DIM_BYTE_START: usize = 8;
const GQA_QKV_PREP_HEAD_DIM_BYTE_END: usize = 12;

/// Validates that `head_dim` fits within the workgroup `sh_head` bound (`MAX_GQA_HEAD_DIM`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] when `head_dim > MAX_GQA_HEAD_DIM`.
pub fn validate_gqa_qkv_prep_head_dim(head_dim: usize) -> Result<()> {
    if head_dim > MAX_GQA_HEAD_DIM {
        return Err(Error::InvalidShape(format!(
            "gqa_qkv_prep head_dim ({head_dim}) exceeds MAX_GQA_HEAD_DIM ({MAX_GQA_HEAD_DIM})"
        )));
    }
    Ok(())
}

/// Validates the `head_dim` push-constant field (`push_bytes[8..12]`) when `kernel_id` is
/// [`ID_GQA_QKV_PREP_F32`] or [`ID_GQA_QKV_PREP_BATCH_F32`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] when `head_dim > MAX_GQA_HEAD_DIM`.
pub fn validate_qkv_prep_push_constants(kernel_id: KernelId, push_bytes: &[u8]) -> Result<()> {
    if (kernel_id == ID_GQA_QKV_PREP_F32 || kernel_id == ID_GQA_QKV_PREP_BATCH_F32)
        && let Some(hd_slice) =
            push_bytes.get(GQA_QKV_PREP_HEAD_DIM_BYTE_START..GQA_QKV_PREP_HEAD_DIM_BYTE_END)
    {
        let mut hd_bytes = [0_u8; 4];
        hd_bytes.copy_from_slice(hd_slice);
        let head_dim = u32::from_le_bytes(hd_bytes) as usize;
        validate_gqa_qkv_prep_head_dim(head_dim)?;
    }
    Ok(())
}

/// Compiles the indirect-position `gqa_qkv_prep_f32` kernel (`INDIRECT_POS = true`) reading `pos`
/// from `step_words[0]` at `@binding(7)` for secondary command-buffer replay (`L172.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if pipeline compilation fails.
pub fn compile_gqa_qkv_prep_indirect_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tpl = crate::shader::gqa_qkv_prep::Params::builder()
        .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
        .batched(false)
        .subgroup(subgroup)
        .indirect_pos(true)
        .build()
        .template();
    let entry_point: &'static str = crate::shader::gqa_qkv_prep::ENTRY_POINT.into();
    let spec = if device.supports_spirv()
        && let Some(spv) = crate::embedded_spirv::lookup_embedded_for_template(
            crate::shader::gqa_qkv_prep::NAME,
            entry_point,
            &tpl,
        ) {
        gpu_compute::KernelSpec::from_spirv(
            ID_GQA_QKV_PREP_F32,
            spv.words(),
            spv.bindings(),
            spv.workgroup_size(),
        )
        .with_entry_point(entry_point)
        .with_push_constant_size(spv.push_constant_size())
    } else {
        gpu_compute::KernelSpec::new(ID_GQA_QKV_PREP_F32, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile indirect gqa_qkv_prep_f32 failed: {err}")))
}

/// Compiles the indirect-position `gqa_decode_kernel` (`INDIRECT_POS = true`) reading `seq_len`
/// from `step_words[1]` at `@binding(4)` for secondary command-buffer replay (`L172.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_gqa_decode_indirect_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "GQA indirect decode supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tpl = crate::shader::attention_gqa::Params::builder()
        .scalar(scalar)
        .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .indirect_pos(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_GQA_DECODE,
        GQA_DECODE_ENTRY,
        Some(&tpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile indirect gqa_decode failed: {err}")))
}

/// One compiled chunked-prefill kernel, keyed by its device and activation dtype.
struct CachedGqaPrefillChunkKernel {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

/// Compile (or fetch from the per-device cache) the chunked GQA prefill kernel
/// ([`ID_GQA_PREFILL_CHUNK`]) for `dtype` activations.
///
/// Dispatch it with [`GqaParams`] whose `seq_len` is the history length after the chunk and a
/// `num_heads x rows` grid: workgroup `(h, r)` attends query head `h` of chunk row `r`, the token
/// at position `seq_len - rows + r`, over the cached keys up to and including it. Bind the chunk
/// queries (`[rows, num_heads, head_dim]`), the key and value cache halves and the output.
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gqa_prefill_chunk_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedGqaPrefillChunkKernel>>> =
        std::sync::OnceLock::new();
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "gqa_prefill_chunk supports f32/f16 activations, got {other}"
            )));
        }
    };
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("gqa_prefill_chunk cache lock: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let key = std::sync::Arc::downgrade(device);
    if let Some(existing) = entries
        .iter()
        .find(|entry| std::sync::Weak::ptr_eq(&entry.device, &key) && entry.dtype == dtype)
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(existing);
    }
    let caps = device.caps();
    let tmpl = crate::shader::attention_gqa::Params::builder()
        .scalar(scalar)
        .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
        .subgroup(caps.subgroup.supports_basic && caps.subgroup.supports_arithmetic)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        ID_GQA_PREFILL_CHUNK,
        GQA_PREFILL_CHUNK_ENTRY,
        Some(&tmpl),
        None,
    );
    let kernel = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile gqa_prefill_chunk kernel: {e}")))?;
    entries.push(CachedGqaPrefillChunkKernel {
        device: key,
        dtype,
        kernel: std::sync::Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gqa_decode_cpu_mqa() {
        let (num_heads, num_kv_heads, head_dim, seq_len) = (4, 1, 4, 2);
        let q = vec![1.0f32; num_heads * head_dim];
        let k = vec![1.0f32; seq_len * num_kv_heads * head_dim];
        let mut v = vec![0.0f32; seq_len * num_kv_heads * head_dim];
        if let Some(slice) = v.get_mut(0..head_dim) {
            slice.fill(1.0);
        }
        if let Some(slice) = v.get_mut(head_dim..2 * head_dim) {
            slice.fill(2.0);
        }

        let mut out = vec![0.0f32; num_heads * head_dim];
        let s_u32 = u32::try_from(seq_len).expect("valid seq_len");
        let h_u32 = u32::try_from(num_heads).expect("valid num_heads");
        let kv_u32 = u32::try_from(num_kv_heads).expect("valid num_kv_heads");
        let d_u32 = u32::try_from(head_dim).expect("valid head_dim");
        let params = GqaParams {
            seq_len: s_u32,
            num_heads: h_u32,
            num_kv_heads: kv_u32,
            head_dim: d_u32,
            scale: 0.5,
            softcap: 0.0,
            sliding_window: 0,
        };
        gqa_decode_cpu(&q, &k, &v, &params, &mut out).expect("decode within head_dim bound");
        for val in &out {
            assert!((val - 1.5).abs() < 1e-4);
        }
    }

    #[test]
    fn test_gqa_softcapping_cpu() {
        let (q, k, v) = (vec![10.0f32, 10.0], vec![10.0f32, 10.0], vec![3.0f32, 4.0]);
        let mut out = vec![0.0f32; 2];
        let params = GqaParams {
            seq_len: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            scale: 1.0,
            softcap: 50.0,
            sliding_window: 0,
        };
        gqa_decode_cpu(&q, &k, &v, &params, &mut out).expect("decode within head_dim bound");
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert!((out[1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_gqa_decode_cpu_rejects_head_dim_above_bound() {
        let head_dim = MAX_GQA_HEAD_DIM + 1;
        let q = vec![0.0f32; head_dim];
        let k = vec![0.0f32; head_dim];
        let v = vec![0.0f32; head_dim];
        let mut out = vec![0.0f32; head_dim];
        let params = GqaParams {
            seq_len: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: u32::try_from(head_dim).expect("head_dim fits u32"),
            scale: 1.0,
            softcap: 0.0,
            sliding_window: 0,
        };
        let err = gqa_decode_cpu(&q, &k, &v, &params, &mut out)
            .expect_err("head_dim above MAX_GQA_HEAD_DIM must be rejected");
        assert!(
            matches!(err, Error::InvalidShape(_)),
            "expected Error::InvalidShape, got {err:?}"
        );
        let prefill_err = gqa_prefill_cpu(&q, &k, &v, &params, &mut out)
            .expect_err("prefill must propagate the head_dim bound error");
        assert!(matches!(prefill_err, Error::InvalidShape(_)));
    }

    #[test]
    fn test_validate_qkv_prep_push_constants_rejects_oversized_head_dim() {
        let bad_hd = u32::try_from(MAX_GQA_HEAD_DIM + 1).expect("fits u32");
        let ok_hd = u32::try_from(MAX_GQA_HEAD_DIM).expect("fits u32");
        let mut push_bad = [0_u8; 16];
        if let Some(slot) = push_bad.get_mut(8..12) {
            slot.copy_from_slice(&bad_hd.to_le_bytes());
        }
        let mut push_ok = [0_u8; 16];
        if let Some(slot) = push_ok.get_mut(8..12) {
            slot.copy_from_slice(&ok_hd.to_le_bytes());
        }

        for kid in [ID_GQA_QKV_PREP_F32, ID_GQA_QKV_PREP_BATCH_F32] {
            let err = validate_qkv_prep_push_constants(kid, &push_bad)
                .expect_err("head_dim > MAX_GQA_HEAD_DIM must fail");
            assert!(matches!(err, Error::InvalidShape(_)));
            validate_qkv_prep_push_constants(kid, &push_ok).expect("valid head_dim succeeds");
        }
        validate_qkv_prep_push_constants(ID_GQA_DECODE, &push_bad)
            .expect("non-qkv-prep kernel ignores qkv_prep head_dim slice");
    }
}
