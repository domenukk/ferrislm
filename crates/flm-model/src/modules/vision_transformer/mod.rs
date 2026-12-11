//! Multi-head Vision Transformer block with 2D `RoPE` and spatial self-attention (`L115.B.2`).

use flm_common::parallel_scoped::scoped_chunks_mut;
use flm_ops::kernels::elementwise::{
    gelu_slice_cpu, rmsnorm_slice_cpu, softmax_inplace_cpu, vec_dot_f32_cpu,
};

use super::vision::{VisionEncoderOutput, VisionError};

const VIT_PATCH_CHUNK_SIZE: usize = 16;
const MAX_STACK_ROPE_PAIRS: usize = 64;
pub(crate) const VIT_RMSNORM_EPS: f32 = 1e-6;
pub(crate) const VIT_ROPE_THETA: f32 = 10_000.0;
const VIT_SOFTMAX_MIN_SUM: f32 = 1e-12;
const MASKED_SCORE_FLOOR: f32 = -1.0e30;
const PERCEPTUAL_SAMPLE_BUDGET: usize = 4096;
const PERCEPTUAL_CLAMP_LIMIT: f32 = 16.0;
const PERCEPTUAL_QUANT_SCALE: f32 = 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowMaskKind {
    GridTile(usize),
    CoordRadius(usize),
}

pub(crate) fn pad_or_slice_f32(src: &[f32], target_len: usize, pad_val: f32) -> Vec<f32> {
    let mut out: Vec<f32> = src.iter().copied().take(target_len).collect();
    out.resize(target_len, pad_val);
    out
}

pub(crate) fn extract_matrix_cols(
    weights: &[f32],
    out_rows: usize,
    in_cols: usize,
    col_off: usize,
    col_width: usize,
) -> flm_common::Result<Vec<f32>> {
    let mut out = vec![0.0_f32; out_rows.saturating_mul(col_width)];
    for row in 0..out_rows {
        let src_start = row.saturating_mul(in_cols).saturating_add(col_off);
        let dst_start = row.saturating_mul(col_width);
        let src = weights
            .get(src_start..src_start.saturating_add(col_width))
            .ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "matrix column slice [{src_start}..{}] exceeds weights len {}",
                    src_start.saturating_add(col_width),
                    weights.len()
                ))
            })?;
        let dst = out
            .get_mut(dst_start..dst_start.saturating_add(col_width))
            .ok_or_else(|| {
                flm_common::Error::InvalidShape(
                    "matrix column destination slice out of bounds".to_owned(),
                )
            })?;
        dst.copy_from_slice(src);
    }
    Ok(out)
}

pub(super) fn build_spatial_window_mask(
    coords: &[[u32; 2]],
    kind: WindowMaskKind,
) -> flm_common::Result<Vec<f32>> {
    let n = coords.len();
    let mut mask = vec![0.0_f32; n.saturating_mul(n)];
    let param_u32 = match kind {
        WindowMaskKind::GridTile(win) => u32::try_from(win.max(1)).map_err(|err| {
            flm_common::Error::InvalidShape(format!("window_size overflows u32: {err}"))
        })?,
        WindowMaskKind::CoordRadius(limit) => u32::try_from(limit).map_err(|err| {
            flm_common::Error::InvalidShape(format!("window_limit overflows u32: {err}"))
        })?,
    };
    for (i, &[hi, wi]) in coords.iter().enumerate() {
        for (j, &[hj, wj]) in coords.iter().enumerate() {
            let is_masked = match kind {
                WindowMaskKind::GridTile(_) => {
                    hi.div_euclid(param_u32) != hj.div_euclid(param_u32)
                        || wi.div_euclid(param_u32) != wj.div_euclid(param_u32)
                }
                WindowMaskKind::CoordRadius(_) => {
                    hi.abs_diff(hj) >= param_u32 || wi.abs_diff(wj) >= param_u32
                }
            };
            if is_masked {
                let slot = mask.get_mut(i * n + j).ok_or_else(|| {
                    flm_common::Error::InvalidShape("window mask index out of bounds".to_owned())
                })?;
                *slot = MASKED_SCORE_FLOOR;
            }
        }
    }
    Ok(mask)
}

pub(crate) fn usize_to_f32_nonneg(val: usize) -> f32 {
    let u32_val = match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "usize_to_f32_nonneg clamped to u32::MAX");
            u32::MAX
        }
    };
    let hi = match u16::try_from(u32_val >> 16) {
        Ok(h) => h,
        Err(err) => {
            tracing::debug!(error = %err, "high 16-bit word overflow");
            u16::MAX
        }
    };
    let lo = match u16::try_from(u32_val & 0xFFFF) {
        Ok(l) => l,
        Err(err) => {
            tracing::debug!(error = %err, "low 16-bit word overflow");
            u16::MAX
        }
    };
    f32::from(hi).mul_add(65_536.0, f32::from(lo))
}

pub(crate) fn rms_norm_row_into(x: &[f32], weight: &[f32], eps: f32, dst: &mut [f32]) {
    if dst.len() == x.len() && weight.len() >= x.len() {
        rmsnorm_slice_cpu(dst, x, weight, eps);
        return;
    }
    let d = x.len().max(1);
    let mean_sq = vec_dot_f32_cpu(x, x) / usize_to_f32_nonneg(d);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    for ((out, &v), &w) in dst.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *out = v * inv_rms * w;
    }
    if dst.len() > weight.len() {
        for (out, &v) in dst
            .iter_mut()
            .skip(weight.len())
            .zip(x.iter().skip(weight.len()))
        {
            *out = v * inv_rms;
        }
    }
}

pub(crate) fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    rms_norm_row_into(x, weight, eps, &mut out);
    out
}

pub(crate) fn apply_2d_rope_in_place(
    q_or_k: &mut [f32],
    head_dim: usize,
    row_y: usize,
    col_x: usize,
) {
    let half_head = head_dim.div_euclid(2).max(1);
    let pair_count = half_head.div_euclid(2);
    if pair_count == 0 {
        return;
    }
    let half_head_f32 = usize_to_f32_nonneg(half_head);
    let row_y_f32 = usize_to_f32_nonneg(row_y);
    let col_x_f32 = usize_to_f32_nonneg(col_x);

    let mut row_sin_cos_stack = [(0.0_f32, 1.0_f32); MAX_STACK_ROPE_PAIRS];
    let mut col_sin_cos_stack = [(0.0_f32, 1.0_f32); MAX_STACK_ROPE_PAIRS];
    let mut row_sin_cos_heap: Vec<(f32, f32)>;
    let mut col_sin_cos_heap: Vec<(f32, f32)>;
    let row_sin_cos: &mut [(f32, f32)] = if let Some(s) = row_sin_cos_stack.get_mut(..pair_count) {
        s
    } else {
        row_sin_cos_heap = vec![(0.0_f32, 1.0_f32); pair_count];
        &mut row_sin_cos_heap
    };
    let col_sin_cos: &mut [(f32, f32)] = if let Some(s) = col_sin_cos_stack.get_mut(..pair_count) {
        s
    } else {
        col_sin_cos_heap = vec![(0.0_f32, 1.0_f32); pair_count];
        &mut col_sin_cos_heap
    };

    for (p, (slot_y, slot_x)) in row_sin_cos
        .iter_mut()
        .zip(col_sin_cos.iter_mut())
        .enumerate()
    {
        let freq = 1.0_f32 / VIT_ROPE_THETA.powf(usize_to_f32_nonneg(2 * p) / half_head_f32);
        *slot_y = (row_y_f32 * freq).sin_cos();
        *slot_x = (col_x_f32 * freq).sin_cos();
    }

    for head_slice in q_or_k.chunks_exact_mut(head_dim) {
        let (y_part, x_part) = head_slice.split_at_mut(half_head);
        for ([v0_ref, v1_ref], &(s, c)) in y_part
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(row_sin_cos.iter())
        {
            let v0 = *v0_ref;
            let v1 = *v1_ref;
            *v0_ref = v0 * c - v1 * s;
            *v1_ref = v0 * s + v1 * c;
        }
        for ([v0_ref, v1_ref], &(s, c)) in x_part
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(col_sin_cos.iter())
        {
            let v0 = *v0_ref;
            let v1 = *v1_ref;
            *v0_ref = v0 * c - v1 * s;
            *v1_ref = v0 * s + v1 * c;
        }
    }
}

pub(crate) fn dot_slice(row: &[f32], weights: &[f32], offset: usize) -> f32 {
    let w_slice = match weights.get(offset..offset.saturating_add(row.len())) {
        Some(s) => s,
        None => &[],
    };
    vec_dot_f32_cpu(row, w_slice)
}

/// Multi-head Vision Transformer block supporting 2D `RoPE`, windowed (`window_size`) or full
/// bidirectional self-attention, and `SwiGLU` / `GELU` MLP (`L115.B.2`).
#[derive(Debug, Clone)]
pub struct VisionTransformerBlock {
    /// Vision hidden size (`d_vit`).
    pub d_vit: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Optional window size in patches (`0` = full global attention).
    pub window_size: usize,
    /// Pre-attention norm scale `[d_vit]`.
    pub norm1_weight: Vec<f32>,
    /// Query projection `[d_vit, d_vit]`.
    pub q_proj: Vec<f32>,
    /// Key projection `[d_vit, d_vit]`.
    pub k_proj: Vec<f32>,
    /// Value projection `[d_vit, d_vit]`.
    pub v_proj: Vec<f32>,
    /// Output projection `[d_vit, d_vit]`.
    pub o_proj: Vec<f32>,
    /// Pre-MLP norm scale `[d_vit]`.
    pub norm2_weight: Vec<f32>,
    /// MLP up/gate projection `[d_ff, d_vit]`.
    pub mlp_fc1: Vec<f32>,
    /// MLP down projection `[d_vit, d_ff]`.
    pub mlp_fc2: Vec<f32>,
    /// Intermediate MLP dimension (`d_ff`).
    pub d_ff: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VitRopeMode {
    Disabled,
    Enabled,
}

#[derive(Debug, Clone, Copy)]
struct AttentionEvalParams {
    num_patches: usize,
    head_dim: usize,
    gw: usize,
    scale: f32,
}

impl VisionTransformerBlock {
    /// Evaluates one `ViT` block over `[grid_h * grid_w, d_vit]` patches with 2D `RoPE`.
    ///
    /// # Errors
    /// Returns [`VisionError`] if input dimensions mismatch `grid_h * grid_w * d_vit`.
    pub fn forward(
        &self,
        hidden: &[f32],
        grid_h: usize,
        grid_w: usize,
        use_2d_rope: bool,
    ) -> Result<Vec<f32>, VisionError> {
        let num_patches = grid_h * grid_w;
        if hidden.len() != num_patches * self.d_vit || self.num_heads == 0 {
            return Err(VisionError::DimensionMismatch {
                expected: num_patches * self.d_vit,
                got: hidden.len(),
            });
        }
        let head_dim = self.d_vit.div_euclid(self.num_heads).max(1);
        let scale = 1.0_f32 / usize_to_f32_nonneg(head_dim).sqrt();
        let gw = grid_w.max(1);
        let rope_mode = if use_2d_rope {
            VitRopeMode::Enabled
        } else {
            VitRopeMode::Disabled
        };
        let params = AttentionEvalParams {
            num_patches,
            head_dim,
            gw,
            scale,
        };

        let qkv_packed = self.project_qkv(hidden, params, rope_mode);
        let after_attn = self.compute_multihead_attention(hidden, &qkv_packed, params);

        Ok(self.apply_vit_mlp_block(&after_attn, num_patches))
    }

    fn project_qkv(
        &self,
        hidden: &[f32],
        params: AttentionEvalParams,
        rope_mode: VitRopeMode,
    ) -> Vec<f32> {
        let mut qkv_packed = vec![0.0_f32; params.num_patches * self.d_vit * 3];
        let patch_stride = self.d_vit.max(1);
        let packed_stride = patch_stride * 3;
        let chunk_elems = VIT_PATCH_CHUNK_SIZE * packed_stride;

        scoped_chunks_mut(&mut qkv_packed, chunk_elems, |chunk_idx, qkv_chunk| {
            let patch_start = chunk_idx * VIT_PATCH_CHUNK_SIZE;
            let mut normed = vec![0.0_f32; self.d_vit];
            for (local_idx, qkv_patch) in qkv_chunk.chunks_exact_mut(packed_stride).enumerate() {
                let p = patch_start + local_idx;
                let src_start = p * self.d_vit;
                let Some(row) = hidden.get(src_start..src_start + self.d_vit) else {
                    continue;
                };
                rms_norm_row_into(row, &self.norm1_weight, VIT_RMSNORM_EPS, &mut normed);
                let (q_patch, kv_rest) = qkv_patch.split_at_mut(self.d_vit);
                let (k_patch, v_patch) = kv_rest.split_at_mut(self.d_vit);
                for (d, ((q_slot, k_slot), v_slot)) in q_patch
                    .iter_mut()
                    .zip(k_patch.iter_mut())
                    .zip(v_patch.iter_mut())
                    .enumerate()
                {
                    let base = d * self.d_vit;
                    *q_slot = dot_slice(&normed, &self.q_proj, base);
                    *k_slot = dot_slice(&normed, &self.k_proj, base);
                    *v_slot = dot_slice(&normed, &self.v_proj, base);
                }
                if rope_mode == VitRopeMode::Enabled {
                    let py = p.div_euclid(params.gw);
                    let px = p % params.gw;
                    apply_2d_rope_in_place(q_patch, params.head_dim, py, px);
                    apply_2d_rope_in_place(k_patch, params.head_dim, py, px);
                }
            }
        });
        qkv_packed
    }

    fn compute_multihead_attention(
        &self,
        hidden: &[f32],
        qkv_packed: &[f32],
        params: AttentionEvalParams,
    ) -> Vec<f32> {
        let mut after_attn = hidden.to_vec();
        let patch_stride = self.d_vit.max(1);
        let packed_stride = patch_stride * 3;
        let chunk_elems = VIT_PATCH_CHUNK_SIZE * patch_stride;

        scoped_chunks_mut(&mut after_attn, chunk_elems, |chunk_idx, attn_chunk| {
            let patch_start = chunk_idx * VIT_PATCH_CHUNK_SIZE;
            let mut context = vec![0.0_f32; self.d_vit];
            let mut scores = vec![0.0_f32; params.num_patches];
            for (local_idx, out_patch) in attn_chunk.chunks_exact_mut(patch_stride).enumerate() {
                let p = patch_start + local_idx;
                let py = p.div_euclid(params.gw);
                let px = p % params.gw;
                context.fill(0.0);
                for (h, ctx_head) in context
                    .chunks_exact_mut(params.head_dim)
                    .take(self.num_heads)
                    .enumerate()
                {
                    let h_off = h * params.head_dim;
                    let q_start = p * packed_stride + h_off;
                    let q_head = match qkv_packed.get(q_start..q_start + params.head_dim) {
                        Some(s) => s,
                        None => &[],
                    };
                    if self.window_size == 0 {
                        for (j, score_slot) in scores.iter_mut().enumerate() {
                            let k_start = j * packed_stride + self.d_vit + h_off;
                            let k_head = match qkv_packed.get(k_start..k_start + params.head_dim) {
                                Some(s) => s,
                                None => &[],
                            };
                            *score_slot = vec_dot_f32_cpu(q_head, k_head) * params.scale;
                        }
                        softmax_inplace_cpu(&mut scores);
                    } else {
                        let mut max_score = f32::NEG_INFINITY;
                        for (j, score_slot) in scores.iter_mut().enumerate() {
                            let jy = j.div_euclid(params.gw);
                            let jx = j % params.gw;
                            if py.div_euclid(self.window_size) != jy.div_euclid(self.window_size)
                                || px.div_euclid(self.window_size)
                                    != jx.div_euclid(self.window_size)
                            {
                                *score_slot = f32::NEG_INFINITY;
                                continue;
                            }
                            let k_start = j * packed_stride + self.d_vit + h_off;
                            let k_head = match qkv_packed.get(k_start..k_start + params.head_dim) {
                                Some(s) => s,
                                None => &[],
                            };
                            let dot = vec_dot_f32_cpu(q_head, k_head) * params.scale;
                            if dot > max_score {
                                max_score = dot;
                            }
                            *score_slot = dot;
                        }
                        let mut exp_sum = 0.0_f32;
                        for s in &mut scores {
                            if *s > f32::NEG_INFINITY {
                                *s = (*s - max_score).exp();
                                exp_sum += *s;
                            } else {
                                *s = 0.0;
                            }
                        }
                        let inv_sum = 1.0_f32 / exp_sum.max(VIT_SOFTMAX_MIN_SUM);
                        for s in &mut scores {
                            *s *= inv_sum;
                        }
                    }
                    for (j, &prob) in scores.iter().enumerate() {
                        if prob > 0.0 {
                            let v_start = j * packed_stride + 2 * self.d_vit + h_off;
                            let v_head = match qkv_packed.get(v_start..v_start + params.head_dim) {
                                Some(s) => s,
                                None => &[],
                            };
                            for (dst, &v_val) in ctx_head.iter_mut().zip(v_head.iter()) {
                                *dst += prob * v_val;
                            }
                        }
                    }
                }
                for (d, slot) in out_patch.iter_mut().enumerate() {
                    *slot += dot_slice(&context, &self.o_proj, d * self.d_vit);
                }
            }
        });
        after_attn
    }

    fn apply_vit_mlp_block(&self, after_attn: &[f32], num_patches: usize) -> Vec<f32> {
        let mut out = after_attn.to_vec();
        let patch_stride = self.d_vit.max(1);
        let chunk_elems = VIT_PATCH_CHUNK_SIZE * patch_stride;
        let max_len = num_patches.saturating_mul(self.d_vit).min(out.len());
        let Some(out_slice) = out.get_mut(..max_len) else {
            return out;
        };

        scoped_chunks_mut(out_slice, chunk_elems, |chunk_idx, out_chunk| {
            let patch_start = chunk_idx * VIT_PATCH_CHUNK_SIZE;
            let mut normed = vec![0.0_f32; self.d_vit];
            let mut ff_in = vec![0.0_f32; self.d_ff];
            let mut ff_hidden = vec![0.0_f32; self.d_ff];
            for (local_idx, out_row) in out_chunk.chunks_exact_mut(patch_stride).enumerate() {
                let p = patch_start + local_idx;
                let src_start = p * self.d_vit;
                let Some(row) = after_attn.get(src_start..src_start + self.d_vit) else {
                    continue;
                };
                rms_norm_row_into(row, &self.norm2_weight, VIT_RMSNORM_EPS, &mut normed);
                for (f, ff_slot) in ff_in.iter_mut().enumerate() {
                    *ff_slot = dot_slice(&normed, &self.mlp_fc1, f * self.d_vit);
                }
                gelu_slice_cpu(&mut ff_hidden, &ff_in);
                for (d, out_slot) in out_row.iter_mut().enumerate() {
                    *out_slot += dot_slice(&ff_hidden, &self.mlp_fc2, d * self.d_ff);
                }
            }
        });
        out
    }
}

const PERCEPTUAL_HASH_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const PERCEPTUAL_HASH_PRIME: u64 = 0x0100_0000_01b3;

fn f32_to_u32_trunc_nonneg(val: f32) -> u32 {
    const F32_SIGN_BIT: u32 = 0x8000_0000;
    const F32_MANTISSA_BITS: u32 = 23;
    const F32_MANTISSA_MASK: u32 = 0x007F_FFFF;
    const F32_IMPLICIT_ONE: u64 = 1 << 23;
    const F32_EXP_BIAS: i32 = 127;
    const MAX_U32_EXP: i32 = 31;

    if !val.is_finite() || val <= 0.0_f32 {
        return 0;
    }
    let bits = val.to_bits();
    if (bits & F32_SIGN_BIT) != 0 {
        return 0;
    }
    let exp_u8 = (bits >> F32_MANTISSA_BITS).to_le_bytes()[0];
    let exp = i32::from(exp_u8) - F32_EXP_BIAS;
    if exp < 0 {
        return 0;
    }
    if exp > MAX_U32_EXP {
        return u32::MAX;
    }
    let sig = u64::from(bits & F32_MANTISSA_MASK) | F32_IMPLICIT_ONE;
    let int_u64 = if exp >= 23 {
        let shift = u32::from((exp - 23).to_le_bytes()[0]);
        sig << shift
    } else {
        let rshift = u32::from((23 - exp).to_le_bytes()[0]);
        sig >> rshift
    };
    match u32::try_from(int_u64) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "f32_to_u32_trunc_nonneg clamped to u32::MAX");
            u32::MAX
        }
    }
}

fn usize_to_u64_clamped(val: usize) -> u64 {
    match u64::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "usize_to_u64_clamped overflow");
            u64::MAX
        }
    }
}

/// Computes a 64-bit FNV-1a perceptual digest over quantized RGB image samples and `(width, height)`.
#[must_use]
pub fn compute_image_perceptual_digest(rgb_image: &[f32], width: usize, height: usize) -> u64 {
    let mut hash = PERCEPTUAL_HASH_BASIS;
    for byte in usize_to_u64_clamped(width)
        .to_le_bytes()
        .into_iter()
        .chain(usize_to_u64_clamped(height).to_le_bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PERCEPTUAL_HASH_PRIME);
    }
    let step = (rgb_image.len().div_euclid(PERCEPTUAL_SAMPLE_BUDGET)).max(1);
    for &sample in rgb_image.iter().step_by(step) {
        let clamped = sample.clamp(-PERCEPTUAL_CLAMP_LIMIT, PERCEPTUAL_CLAMP_LIMIT);
        let q =
            f32_to_u32_trunc_nonneg((clamped + PERCEPTUAL_CLAMP_LIMIT) * PERCEPTUAL_QUANT_SCALE);
        for byte in q.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PERCEPTUAL_HASH_PRIME);
        }
    }
    hash
}

#[derive(Debug, Clone)]
struct VisionFrameCacheEntry {
    digest: u64,
    width: usize,
    height: usize,
    output: VisionEncoderOutput,
}

/// Bounded LRU perceptual frame cache skipping redundant `ViT` passes on multi-turn follow-ups (`B.58`).
#[derive(Debug, Clone, Default)]
pub struct VisionFrameCache {
    entries: Vec<VisionFrameCacheEntry>,
    max_entries: usize,
    /// Number of cache hits (`0` `ViT` dispatches executed).
    pub hits: usize,
    /// Number of cache misses (`ViT` tower executed).
    pub misses: usize,
}

impl VisionFrameCache {
    /// Creates a new [`VisionFrameCache`] with capacity `max_entries`.
    #[must_use]
    pub const fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn lookup(
        &self,
        digest: u64,
        width: usize,
        height: usize,
    ) -> Option<&VisionEncoderOutput> {
        self.entries
            .iter()
            .find(|e| e.digest == digest && e.width == width && e.height == height)
            .map(|e| &e.output)
    }

    pub(crate) fn insert(
        &mut self,
        digest: u64,
        width: usize,
        height: usize,
        output: VisionEncoderOutput,
    ) {
        let cap = self.max_entries.max(1);
        if self.entries.len() >= cap {
            self.entries.remove(0);
        }
        self.entries.push(VisionFrameCacheEntry {
            digest,
            width,
            height,
            output,
        });
    }
}

pub(crate) mod checkpoint_tower_gpu;
pub mod device_cache;
pub(crate) mod gpu;
pub(crate) mod gpu_cache;
#[cfg(test)]
pub(crate) mod tests;
pub(crate) mod tower_gpu;

pub use checkpoint_tower_gpu::encode_rgb_tensor_with_registry;
pub use device_cache::{
    audio_gpu_submissions_last_call, audio_gpu_submissions_total,
    audio_gpu_weight_upload_bytes_total, reset_audio_gpu_telemetry, reset_vit_gpu_telemetry,
    vit_gpu_submissions_last_call, vit_gpu_submissions_total, vit_gpu_weight_upload_bytes_total,
};
pub use gpu_cache::{
    multimodal_gpu_submit_count, multimodal_gpu_weight_cache_hits,
    multimodal_gpu_weight_upload_count, prune_and_count_multimodal_weight_caches,
    reset_multimodal_gpu_telemetry,
};
