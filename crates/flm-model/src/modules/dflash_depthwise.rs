//! `DFlash2` dynamic depthwise convolution mixer (`L120.A.1`).

use super::dflash::{matvec_row_major, rms_norm_vec, seeded_weights, silu};

/// `DFlash2` dynamic depthwise convolution mixer (`dw_fc1 -> SiLU -> dw_fc2 -> dw_norm`) (`L120.A.1`).
#[derive(Debug, Clone)]
pub struct DFlash2DepthwiseConv {
    /// First depthwise channel projection (`[hidden_size, hidden_size]`).
    pub dw_fc1: Vec<f32>,
    /// Second depthwise kernel generator (`[kernel_size * hidden_size, hidden_size]`).
    pub dw_fc2: Vec<f32>,
    /// Post-depthwise `RMSNorm` weight (`[hidden_size]`).
    pub dw_norm: Vec<f32>,
    /// Depthwise convolution window size (`kernel_size`, typically `3`).
    pub kernel_size: usize,
    /// Channel dimension `hidden_size`.
    pub hidden_size: usize,
}

impl DFlash2DepthwiseConv {
    /// Construct a deterministically seeded [`DFlash2DepthwiseConv`].
    #[must_use]
    pub fn from_seeded_weights(hidden_size: usize, kernel_size: usize, seed: u64) -> Self {
        let d = hidden_size.max(1);
        let k = kernel_size.max(1);
        let scale = crate::modules::dim_to_f32(d).unwrap_or(1.0).powf(-0.5);
        Self {
            dw_fc1: seeded_weights(d * d, seed.wrapping_add(101), scale),
            dw_fc2: seeded_weights(k * d * d, seed.wrapping_add(102), scale),
            dw_norm: vec![1.0_f32; d],
            kernel_size: k,
            hidden_size: d,
        }
    }

    /// Apply `dw_fc1 -> SiLU -> dw_fc2 -> dw_norm` dynamic depthwise convolution across `block_len` positions.
    #[must_use]
    pub fn forward_dynamic_depthwise(&self, block_features: &[f32], block_len: usize) -> Vec<f32> {
        let d = self.hidden_size;
        let k = self.kernel_size;
        if block_len == 0 || d == 0 || block_features.len() < block_len.saturating_mul(d) {
            return block_features.to_vec();
        }

        // Synthesize dynamic depthwise kernel from pooled block conditioning vector.
        let mut pooled = vec![0.0_f32; d];
        let inv_b = crate::modules::dim_to_f32(block_len).unwrap_or(1.0).recip();
        for pos in 0..block_len {
            let offset = pos * d;
            for (c, slot) in pooled.iter_mut().enumerate() {
                *slot += block_features.get(offset + c).copied().unwrap_or(0.0) * inv_b;
            }
        }
        let mut fc1_out = matvec_row_major(&self.dw_fc1, d, d, &pooled);
        for val in &mut fc1_out {
            *val = silu(*val);
        }
        let dyn_kernels = matvec_row_major(&self.dw_fc2, k * d, d, &fc1_out);

        let half_k = k.div_euclid(2);
        let mut out = Vec::with_capacity(block_len * d);
        for pos in 0..block_len {
            let mut conv_pos = vec![0.0_f32; d];
            for (c, conv_val) in conv_pos.iter_mut().enumerate() {
                let base_in = block_features.get(pos * d + c).copied().unwrap_or(0.0);
                let mut acc = base_in;
                for tap in 0..k {
                    let neighbor = (pos + tap).checked_sub(half_k);
                    if let Some(n_pos) = neighbor
                        && n_pos < block_len
                    {
                        let x_val = block_features.get(n_pos * d + c).copied().unwrap_or(0.0);
                        let w_val = dyn_kernels.get(tap * d + c).copied().unwrap_or(0.0);
                        acc = w_val.mul_add(x_val, acc);
                    }
                }
                *conv_val = acc;
            }
            let normed = rms_norm_vec(&conv_pos, &self.dw_norm);
            out.extend_from_slice(&normed);
        }
        out
    }
}
