//! Vision transformer block implementation (Norm + Attention + 2D RoPE + MLP).

use flm_common::Result;
use flm_ops::kernels::{
    elementwise::{gelu_erf_cpu, gelu_tanh_cpu, silu_cpu},
    norm::rmsnorm_cpu,
};

use super::config::{VisionActFn, VisionConfig};
use crate::modules::Linear;

const ROPE_THETA: f32 = 10000.0;

/// A single transformer block within the vision encoder.
#[derive(Debug, Clone)]
pub struct VisionBlock {
    /// Pre-attention layer normalization.
    pub norm1_weight: Vec<f32>,
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Attention output projection.
    pub o_proj: Linear,
    /// Post-attention / pre-MLP layer normalization.
    pub norm2_weight: Vec<f32>,
    /// MLP first layer / gate projection.
    pub mlp_gate_or_fc1: Linear,
    /// MLP up projection (used if SwiGLU).
    pub mlp_up: Option<Linear>,
    /// MLP second layer / down projection.
    pub mlp_down_or_fc2: Linear,
    /// Block configuration.
    pub config: VisionConfig,
}

impl VisionBlock {
    /// Creates a new `VisionBlock`.
    #[must_use]
    pub fn new(
        config: VisionConfig,
        (norm1_weight, norm2_weight): (Vec<f32>, Vec<f32>),
        (q_proj, k_proj, v_proj, o_proj): (Linear, Linear, Linear, Linear),
        (mlp_gate_or_fc1, mlp_up, mlp_down_or_fc2): (Linear, Option<Linear>, Linear),
    ) -> Self {
        Self {
            norm1_weight,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            norm2_weight,
            mlp_gate_or_fc1,
            mlp_up,
            mlp_down_or_fc2,
            config,
        }
    }

    /// Execute forward pass of the vision block on CPU for a sequence of tokens.
    ///
    /// # Arguments
    /// * `tokens`: Input token matrix of shape `[num_tokens, hidden_size]`.
    /// * `coords`: 2D spatial coordinates `[grid_h, grid_w]` for each token.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if dimensions do not match.
    pub fn forward_cpu(&self, tokens: &mut [f32], coords: &[[u32; 2]]) -> Result<()> {
        let num_tokens = coords.len();
        let hidden_size = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim;
        let eps = 1e-6f32;

        if tokens.len() != num_tokens.saturating_mul(hidden_size) {
            return Err(flm_common::Error::InvalidShape(format!(
                "VisionBlock token count mismatch: got {} floats, expected {}",
                tokens.len(),
                num_tokens.saturating_mul(hidden_size)
            )));
        }

        // 1. Pre-norm
        let mut norm1_out = vec![0.0f32; tokens.len()];
        for t in 0..num_tokens {
            let row_start = t.saturating_mul(hidden_size);
            let row_end = row_start.saturating_add(hidden_size);
            if let (Some(src), Some(dst)) = (
                tokens.get(row_start..row_end),
                norm1_out.get_mut(row_start..row_end),
            ) {
                rmsnorm_cpu(src, &self.norm1_weight, eps, dst);
            }
        }

        // 2. Q, K, V projections
        let total_qkv = num_tokens.saturating_mul(hidden_size);
        let mut q = vec![0.0f32; total_qkv];
        let mut k = vec![0.0f32; total_qkv];
        let mut v = vec![0.0f32; total_qkv];

        for t in 0..num_tokens {
            let in_start = t.saturating_mul(hidden_size);
            let in_end = in_start.saturating_add(hidden_size);
            if let (Some(x), Some(q_out), Some(k_out), Some(v_out)) = (
                norm1_out.get(in_start..in_end),
                q.get_mut(in_start..in_end),
                k.get_mut(in_start..in_end),
                v.get_mut(in_start..in_end),
            ) {
                self.q_proj.forward(x, q_out);
                self.k_proj.forward(x, k_out);
                self.v_proj.forward(x, v_out);
            }
        }

        // 3. 2D RoPE on Q and K
        apply_2d_rope_cpu(&mut q, &mut k, coords, num_heads, head_dim);

        // 4. Self-Attention
        let mut attn_out = vec![0.0f32; total_qkv];
        let scale = 1.0f32 / usize_to_f32(head_dim).sqrt();

        for h in 0..num_heads {
            let h_offset = h.saturating_mul(head_dim);
            for i in 0..num_tokens {
                let qi_start = i.saturating_mul(hidden_size).saturating_add(h_offset);
                let (h_i, w_i) = coords.get(i).copied().map_or((0, 0), <[u32; 2]>::into);

                // Compute scores against all tokens j
                let mut scores = vec![0.0f32; num_tokens];
                for j in 0..num_tokens {
                    if let Some(w_limit) = self.config.window_size {
                        let (h_j, w_j) = coords.get(j).copied().map_or((0, 0), <[u32; 2]>::into);
                        let dh = h_i.abs_diff(h_j) as usize;
                        let dw = w_i.abs_diff(w_j) as usize;
                        if dh >= w_limit || dw >= w_limit {
                            if let Some(s) = scores.get_mut(j) {
                                *s = f32::NEG_INFINITY;
                            }
                            continue;
                        }
                    }

                    let kj_start = j.saturating_mul(hidden_size).saturating_add(h_offset);
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let q_val = q.get(qi_start.saturating_add(d)).copied().unwrap_or(0.0);
                        let k_val = k.get(kj_start.saturating_add(d)).copied().unwrap_or(0.0);
                        dot += q_val * k_val;
                    }
                    if let Some(s) = scores.get_mut(j) {
                        *s = dot * scale;
                    }
                }

                // Softmax
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    if *s == f32::NEG_INFINITY {
                        *s = 0.0;
                    } else {
                        *s = (*s - max_score).exp();
                        sum_exp += *s;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for s in &mut scores {
                    *s *= inv_sum;
                }

                // Weighted sum of V
                let out_start = i.saturating_mul(hidden_size).saturating_add(h_offset);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..num_tokens {
                        let weight = scores.get(j).copied().unwrap_or(0.0);
                        let vj_val = v
                            .get(
                                j.saturating_mul(hidden_size)
                                    .saturating_add(h_offset)
                                    .saturating_add(d),
                            )
                            .copied()
                            .unwrap_or(0.0);
                        acc += weight * vj_val;
                    }
                    if let Some(target) = attn_out.get_mut(out_start.saturating_add(d)) {
                        *target = acc;
                    }
                }
            }
        }

        // 5. Output projection + Residual addition
        for t in 0..num_tokens {
            let row_start = t.saturating_mul(hidden_size);
            let row_end = row_start.saturating_add(hidden_size);
            let mut proj_out = vec![0.0f32; hidden_size];
            if let (Some(a), Some(tok)) = (
                attn_out.get(row_start..row_end),
                tokens.get_mut(row_start..row_end),
            ) {
                self.o_proj.forward(a, &mut proj_out);
                for (x_val, p_val) in tok.iter_mut().zip(proj_out.iter()) {
                    *x_val += *p_val;
                }
            }
        }

        // 6. Post-attention Norm (norm2)
        let mut norm2_out = vec![0.0f32; tokens.len()];
        for t in 0..num_tokens {
            let row_start = t.saturating_mul(hidden_size);
            let row_end = row_start.saturating_add(hidden_size);
            if let (Some(src), Some(dst)) = (
                tokens.get(row_start..row_end),
                norm2_out.get_mut(row_start..row_end),
            ) {
                rmsnorm_cpu(src, &self.norm2_weight, eps, dst);
            }
        }

        // 7. MLP + Residual addition
        let intermediate_size = self.config.intermediate_size;
        for t in 0..num_tokens {
            let row_start = t.saturating_mul(hidden_size);
            let row_end = row_start.saturating_add(hidden_size);
            let mut mlp_out = vec![0.0f32; hidden_size];

            if let (Some(x), Some(tok)) = (
                norm2_out.get(row_start..row_end),
                tokens.get_mut(row_start..row_end),
            ) {
                match self.config.act_fn {
                    VisionActFn::Swiglu => {
                        let mut gate = vec![0.0f32; intermediate_size];
                        let mut up = vec![0.0f32; intermediate_size];
                        self.mlp_gate_or_fc1.forward(x, &mut gate);
                        if let Some(ref up_l) = self.mlp_up {
                            up_l.forward(x, &mut up);
                        }
                        let mut act = vec![0.0f32; intermediate_size];
                        for ((g, u), a) in gate.iter().zip(up.iter()).zip(act.iter_mut()) {
                            *a = silu_cpu(*g) * *u;
                        }
                        self.mlp_down_or_fc2.forward(&act, &mut mlp_out);
                    }
                    VisionActFn::GeluErf => {
                        let mut h1 = vec![0.0f32; intermediate_size];
                        self.mlp_gate_or_fc1.forward(x, &mut h1);
                        for v in &mut h1 {
                            *v = gelu_erf_cpu(*v);
                        }
                        self.mlp_down_or_fc2.forward(&h1, &mut mlp_out);
                    }
                    VisionActFn::GeluTanh => {
                        let mut h1 = vec![0.0f32; intermediate_size];
                        self.mlp_gate_or_fc1.forward(x, &mut h1);
                        for v in &mut h1 {
                            *v = gelu_tanh_cpu(*v);
                        }
                        self.mlp_down_or_fc2.forward(&h1, &mut mlp_out);
                    }
                    VisionActFn::Silu => {
                        let mut h1 = vec![0.0f32; intermediate_size];
                        self.mlp_gate_or_fc1.forward(x, &mut h1);
                        for v in &mut h1 {
                            *v = silu_cpu(*v);
                        }
                        self.mlp_down_or_fc2.forward(&h1, &mut mlp_out);
                    }
                }

                for (x_val, m_val) in tok.iter_mut().zip(mlp_out.iter()) {
                    *x_val += *m_val;
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn usize_to_f32(val: usize) -> f32 {
    f32::from(match u16::try_from(val).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    })
}

/// Applies 2D Rotary Position Embeddings to query and key matrices.
///
/// Divides `head_dim` into two equal halves:
/// * First half rotated by vertical position `h`.
/// * Second half rotated by horizontal position `w`.
fn apply_2d_rope_cpu(
    q: &mut [f32],
    k: &mut [f32],
    coords: &[[u32; 2]],
    num_heads: usize,
    head_dim: usize,
) {
    let num_tokens = coords.len();
    let hidden_size = num_heads.saturating_mul(head_dim);
    let half_dim = head_dim >> 1;
    let quarter_dim = half_dim >> 1;
    let half_dim_f32 = usize_to_f32(half_dim);

    for t in 0..num_tokens {
        let (pos_h, pos_w) = coords.get(t).copied().map_or((0.0f32, 0.0f32), |c| {
            (
                u16::try_from(c[0]).map_or(0.0f32, f32::from),
                u16::try_from(c[1]).map_or(0.0f32, f32::from),
            )
        });
        let t_base = t.saturating_mul(hidden_size);

        for h in 0..num_heads {
            let h_base = t_base.saturating_add(h.saturating_mul(head_dim));

            // Rotate first half with pos_h
            for p in 0..quarter_dim {
                let freq = 1.0f32 / ROPE_THETA.powf(usize_to_f32(2 * p) / half_dim_f32);
                let angle_h = pos_h * freq;
                let cos_h = angle_h.cos();
                let sin_h = angle_h.sin();

                let i0 = h_base.saturating_add(p);
                let i1 = h_base.saturating_add(p.saturating_add(quarter_dim));

                if let (Some(&q0), Some(&q1)) = (q.get(i0), q.get(i1)) {
                    if let Some(slot) = q.get_mut(i0) {
                        *slot = q0 * cos_h - q1 * sin_h;
                    }
                    if let Some(slot) = q.get_mut(i1) {
                        *slot = q0 * sin_h + q1 * cos_h;
                    }
                }
                if let (Some(&k0), Some(&k1)) = (k.get(i0), k.get(i1)) {
                    if let Some(slot) = k.get_mut(i0) {
                        *slot = k0 * cos_h - k1 * sin_h;
                    }
                    if let Some(slot) = k.get_mut(i1) {
                        *slot = k0 * sin_h + k1 * cos_h;
                    }
                }
            }

            // Rotate second half with pos_w
            let w_offset = half_dim;
            for p in 0..quarter_dim {
                let freq = 1.0f32 / ROPE_THETA.powf(usize_to_f32(2 * p) / half_dim_f32);
                let angle_w = pos_w * freq;
                let cos_w = angle_w.cos();
                let sin_w = angle_w.sin();

                let i0 = h_base.saturating_add(w_offset).saturating_add(p);
                let i1 = h_base
                    .saturating_add(w_offset)
                    .saturating_add(p.saturating_add(quarter_dim));

                if let (Some(&q0), Some(&q1)) = (q.get(i0), q.get(i1)) {
                    if let Some(slot) = q.get_mut(i0) {
                        *slot = q0 * cos_w - q1 * sin_w;
                    }
                    if let Some(slot) = q.get_mut(i1) {
                        *slot = q0 * sin_w + q1 * cos_w;
                    }
                }
                if let (Some(&k0), Some(&k1)) = (k.get(i0), k.get(i1)) {
                    if let Some(slot) = k.get_mut(i0) {
                        *slot = k0 * cos_w - k1 * sin_w;
                    }
                    if let Some(slot) = k.get_mut(i1) {
                        *slot = k0 * sin_w + k1 * cos_w;
                    }
                }
            }
        }
    }
}
