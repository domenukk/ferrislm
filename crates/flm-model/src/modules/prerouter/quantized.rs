//! `4-bit` affine `QuantizedPrerouterHead` (`group_size = 64`, `38.8 MB -> 10.9 MB`, `681 KB/head`)
//! and on-GPU `topk_cur` / `topk_prev` feature assembly (`L103.E.1`).

use std::cmp::Ordering;

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::gelu_erf_cpu;
use flm_quant::{f16_bits_to_f32, f32_to_f16_bits};

use super::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, PrerouterScratch};

/// Group size (`64`) for 4-bit affine quantization of `PrerouterHead` matrices (`L103.E.1`).
pub const PREROUTER_QUANT_GROUP_SIZE: usize = 64;
pub use crate::constants::{NUM_PREROUTER_HEADS_EDGE0_8B, PREROUTER_HEAD_COUNT};
/// Bytes per `bf16` element (`2 B`).
pub const BF16_BYTES_PER_ELEMENT: usize = 2;
/// Standard `edge0-8b` expert bundle bytes (`1,313,280 B`) used to compute reclaimed slot count.
pub const EDGE0_EXPERT_SLOT_BYTES: usize = 1_313_280;
/// Maximum 4-bit unsigned nibble (`15.0`).
const MAX_U4_F32: f32 = 15.0;
/// Inverse of `15.0` for 4-bit affine quantization scale computation.
const INV_MAX_U4_F32: f32 = 1.0 / 15.0;

/// Zero-point storage format for a 4-bit affine prerouter projection.
#[derive(Debug, Clone)]
pub enum ZeroPointFormat {
    /// 16-bit float (`f16`, `2 B/group`) additive group minimum bias (`linear_init`, `fc1`).
    F16Bias(Vec<u16>),
    /// Compact 8-bit (`u8`, `1 B/group`) affine group minimum bias (`fc2`, saving `1,024 B/head`).
    U8Code {
        /// Per-group 8-bit quantized minimum offset (`1 B/group`).
        codes: Vec<u8>,
        /// Minimum group bias across the tensor.
        base_min: f32,
        /// Step size per `u8` code (`(max_min - base_min) / 255.0`).
        step_min: f32,
    },
}

impl ZeroPointFormat {
    /// Byte footprint of the zero-point vector.
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        match self {
            Self::F16Bias(v) => v.len() * 2,
            Self::U8Code { codes, .. } => codes.len(),
        }
    }
}

/// A 4-bit affine quantized linear projection (`group_size = 64`) inside a [`QuantizedPrerouterHead`].
#[derive(Debug, Clone)]
pub struct QuantizedPrerouterProjection {
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Quantization group size (`64`).
    pub group_size: usize,
    /// Packed 4-bit unsigned nibbles (`2` weights per `u8`, `lo = w[2*i]`, `hi = w[2*i+1]`).
    pub packed_nibbles: Vec<u8>,
    /// Per-group `f16` scale factors (`2 B/group`).
    pub scales_f16: Vec<u16>,
    /// Per-group zero-points (`F16Bias` for `linear_init`/`fc1`, `U8Code` for `fc2`).
    pub zeros: ZeroPointFormat,
    /// Optional output bias vector.
    pub bias: Option<Vec<f32>>,
}

impl QuantizedPrerouterProjection {
    /// Quantize a row-major `[out_features, in_features]` weight matrix into 4-bit affine (`group_size = 64`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `in_features` is not divisible by `PREROUTER_QUANT_GROUP_SIZE` (`64`).
    pub fn quantize(
        weights: &[f32],
        in_features: usize,
        out_features: usize,
        bias: Option<Vec<f32>>,
        compact_u8_zero: bool,
    ) -> Result<Self> {
        let expected_len = out_features.saturating_mul(in_features);
        if weights.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "QuantizedPrerouterProjection weights len {} != expected {expected_len}",
                weights.len()
            )));
        }
        if !in_features.is_multiple_of(PREROUTER_QUANT_GROUP_SIZE) {
            return Err(Error::InvalidShape(format!(
                "in_features ({in_features}) must be a multiple of group_size ({PREROUTER_QUANT_GROUP_SIZE})"
            )));
        }

        let num_groups = expected_len.div_euclid(PREROUTER_QUANT_GROUP_SIZE);
        let mut group_mins = Vec::with_capacity(num_groups);
        let mut group_maxs = Vec::with_capacity(num_groups);
        let mut base_min = f32::INFINITY;
        let mut top_min = f32::NEG_INFINITY;

        for group in weights.as_chunks::<PREROUTER_QUANT_GROUP_SIZE>().0 {
            let mut min_v = group.first().copied().unwrap_or(0.0);
            let mut max_v = min_v;
            for &v in group {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            base_min = base_min.min(min_v);
            top_min = top_min.max(min_v);
            group_mins.push(min_v);
            group_maxs.push(max_v);
        }

        let step_min = ((top_min - base_min) / 255.0_f32).max(1e-12_f32);
        let mut packed_nibbles = vec![0_u8; expected_len >> 1];
        let mut scales_f16 = Vec::with_capacity(num_groups);
        let mut f16_biases = if compact_u8_zero {
            Vec::new()
        } else {
            Vec::with_capacity(num_groups)
        };
        let mut u8_codes = if compact_u8_zero {
            Vec::with_capacity(num_groups)
        } else {
            Vec::new()
        };

        for (g_idx, group) in weights
            .as_chunks::<PREROUTER_QUANT_GROUP_SIZE>()
            .0
            .iter()
            .enumerate()
        {
            let min_v = group_mins.get(g_idx).copied().unwrap_or(0.0);
            let max_v = group_maxs.get(g_idx).copied().unwrap_or(0.0);

            let eff_min = if compact_u8_zero {
                let code_f = ((min_v - base_min) / step_min).round().clamp(0.0, 255.0);
                let mut code_u8 = 0_u8;
                while code_u8 < u8::MAX && f32::from(code_u8) + 0.5 <= code_f {
                    code_u8 += 1;
                }
                u8_codes.push(code_u8);
                base_min + f32::from(code_u8) * step_min
            } else {
                let min_bits = f32_to_f16_bits(min_v);
                f16_biases.push(min_bits);
                f16_bits_to_f32(min_bits)
            };

            let range = (max_v - eff_min).max(1e-12_f32);
            let raw_scale = range * INV_MAX_U4_F32;
            let scale_bits = f32_to_f16_bits(raw_scale);
            let scale = f16_bits_to_f32(scale_bits).max(1e-12_f32);
            scales_f16.push(scale_bits);

            let byte_base = g_idx * (PREROUTER_QUANT_GROUP_SIZE >> 1);
            for pair_idx in 0..(PREROUTER_QUANT_GROUP_SIZE >> 1) {
                let w0 = group.get(pair_idx * 2).copied().unwrap_or(0.0);
                let w1 = group.get(pair_idx * 2 + 1).copied().unwrap_or(0.0);
                let q0 = quantize_nibble(w0, scale, eff_min);
                let q1 = quantize_nibble(w1, scale, eff_min);
                if let Some(slot) = packed_nibbles.get_mut(byte_base + pair_idx) {
                    *slot = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }

        let zeros = if compact_u8_zero {
            ZeroPointFormat::U8Code {
                codes: u8_codes,
                base_min,
                step_min,
            }
        } else {
            ZeroPointFormat::F16Bias(f16_biases)
        };

        Ok(Self {
            in_features,
            out_features,
            group_size: PREROUTER_QUANT_GROUP_SIZE,
            packed_nibbles,
            scales_f16,
            zeros,
            bias,
        })
    }

    /// Total memory footprint of this quantized projection in bytes (`packed_nibbles + scales + zeros`).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        self.packed_nibbles.len() + self.scales_f16.len() * 2 + self.zeros.byte_footprint()
    }

    /// Baseline `bf16` memory footprint in bytes (`out_features * in_features * 2 B`).
    #[must_use]
    pub const fn bf16_baseline_bytes(&self) -> usize {
        self.out_features * self.in_features * BF16_BYTES_PER_ELEMENT
    }

    /// Compute `out = W_q4 * x + bias` by dequantizing 4-bit groups on the fly.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let bytes_per_group = self.group_size >> 1;

        for (row_idx, out_slot) in out.iter_mut().enumerate().take(self.out_features) {
            let mut acc = self
                .bias
                .as_ref()
                .and_then(|b| b.get(row_idx).copied())
                .unwrap_or(0.0);
            let row_group_base = row_idx * groups_per_row;

            for g in 0..groups_per_row {
                let group_idx = row_group_base + g;
                let scale = self
                    .scales_f16
                    .get(group_idx)
                    .copied()
                    .map_or(0.0, f16_bits_to_f32);
                let min_bias = match &self.zeros {
                    ZeroPointFormat::F16Bias(v) => {
                        v.get(group_idx).copied().map_or(0.0, f16_bits_to_f32)
                    }
                    ZeroPointFormat::U8Code {
                        codes,
                        base_min,
                        step_min,
                    } => {
                        let z = codes.get(group_idx).map_or(0, |b| *b);
                        *base_min + f32::from(z) * *step_min
                    }
                };

                let byte_base = group_idx * bytes_per_group;
                let col_base = g * self.group_size;
                for pair_idx in 0..bytes_per_group {
                    let packed = self
                        .packed_nibbles
                        .get(byte_base + pair_idx)
                        .map_or(0, |b| *b);
                    let q0 = f32::from(packed & 0x0F);
                    let q1 = f32::from((packed >> 4) & 0x0F);
                    let x0 = x.get(col_base + pair_idx * 2).copied().unwrap_or(0.0);
                    let x1 = x.get(col_base + pair_idx * 2 + 1).copied().unwrap_or(0.0);
                    acc += (q0 * scale + min_bias) * x0 + (q1 * scale + min_bias) * x1;
                }
            }
            *out_slot = acc;
        }
    }

    /// Dequantize the 4-bit affine projection into a row-major `[out_features, in_features]` `f32` vector
    /// for GPU kernels compiled with `Scalar = f32`.
    #[must_use]
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let total_elems = self.out_features.saturating_mul(self.in_features);
        let mut out = vec![0.0_f32; total_elems];
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let bytes_per_group = self.group_size >> 1;

        for row_idx in 0..self.out_features {
            let row_group_base = row_idx * groups_per_row;
            let row_elem_base = row_idx * self.in_features;
            for g in 0..groups_per_row {
                let group_idx = row_group_base + g;
                let scale = self
                    .scales_f16
                    .get(group_idx)
                    .copied()
                    .map_or(0.0, f16_bits_to_f32);
                let min_bias = match &self.zeros {
                    ZeroPointFormat::F16Bias(v) => {
                        v.get(group_idx).copied().map_or(0.0, f16_bits_to_f32)
                    }
                    ZeroPointFormat::U8Code {
                        codes,
                        base_min,
                        step_min,
                    } => {
                        let z = codes.get(group_idx).map_or(0, |b| *b);
                        *base_min + f32::from(z) * *step_min
                    }
                };
                let byte_base = group_idx * bytes_per_group;
                let col_base = row_elem_base + g * self.group_size;
                for pair_idx in 0..bytes_per_group {
                    let packed = self
                        .packed_nibbles
                        .get(byte_base + pair_idx)
                        .map_or(0, |b| *b);
                    let q0 = f32::from(packed & 0x0F);
                    let q1 = f32::from((packed >> 4) & 0x0F);
                    if let Some(slot0) = out.get_mut(col_base + pair_idx * 2) {
                        *slot0 = q0 * scale + min_bias;
                    }
                    if let Some(slot1) = out.get_mut(col_base + pair_idx * 2 + 1) {
                        *slot1 = q1 * scale + min_bias;
                    }
                }
            }
        }
        out
    }

    /// Pack the quantized nibbles, `f16` scales, and zero-points into a contiguous `u32` word buffer
    /// of exact size `self.byte_footprint().div_ceil(4)`.
    #[must_use]
    pub fn pack_words(&self) -> Vec<u32> {
        let total_bytes = self.byte_footprint();
        let mut raw_bytes = Vec::with_capacity(total_bytes.next_multiple_of(4));
        raw_bytes.extend_from_slice(&self.packed_nibbles);
        for &s in &self.scales_f16 {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        match &self.zeros {
            ZeroPointFormat::F16Bias(v) => {
                for &z in v {
                    raw_bytes.extend_from_slice(&z.to_le_bytes());
                }
            }
            ZeroPointFormat::U8Code { codes, .. } => {
                raw_bytes.extend_from_slice(codes);
            }
        }
        while !raw_bytes.len().is_multiple_of(4) {
            raw_bytes.push(0);
        }
        let mut words = Vec::with_capacity(raw_bytes.len().div_euclid(4));
        for &chunk in raw_bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(chunk));
        }
        words
    }
}

fn quantize_nibble(val: f32, scale: f32, min_bias: f32) -> u8 {
    let scaled = ((val - min_bias) / scale).round().clamp(0.0, MAX_U4_F32);
    let mut code = 0_u8;
    while code < 15 && f32::from(code) + 0.5 <= scaled {
        code += 1;
    }
    code
}

/// 4-bit affine quantized [`PrerouterHead`] (`group_size = 64`, `L103.E.1`).
///
/// Shrinks a single `edge0-8b` head from `2,424,832 B` (`bf16`) to `680,960 B` (`681 KB/head`)
/// and 16 heads (`L in 0..=15`) from `38.80 MB` (`38,797,312 B`) to `10.895 MB`
/// (`10,895,360 B <= 10.9 MB`), reclaiming `27.90 MB` (`21` expert slots).
#[derive(Debug, Clone)]
pub struct QuantizedPrerouterHead {
    /// Owner layer index.
    pub owner_layer: usize,
    /// Feature input dimension (`1792` for `edge0-8b`).
    pub feat_dim: usize,
    /// MLP hidden dimension (`512`).
    pub hidden_dim: usize,
    /// Output expert logit count (`128`).
    pub num_experts: usize,
    /// 4-bit quantized `linear_init` (`feat_dim -> num_experts`).
    pub linear_init: QuantizedPrerouterProjection,
    /// 4-bit quantized `fc1` (`feat_dim -> hidden_dim`).
    pub fc1: QuantizedPrerouterProjection,
    /// 4-bit quantized `fc2` (`hidden_dim -> num_experts`).
    pub fc2: QuantizedPrerouterProjection,
    /// Feature top-k mode (`Executed` or `Teacher`).
    pub mode: FeatureTopKMode,
}

impl QuantizedPrerouterHead {
    /// Quantize an existing [`PrerouterHead`] (`linear_init`, `fc1`, `fc2`) to 4-bit affine (`group_size = 64`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any matrix input dimension is not a multiple of `64`.
    pub fn from_head(head: &PrerouterHead) -> Result<Self> {
        let linear_init = QuantizedPrerouterProjection::quantize(
            &head.linear_init.weight,
            head.linear_init.in_features,
            head.linear_init.out_features,
            head.linear_init.bias.clone(),
            false,
        )?;
        let fc1 = QuantizedPrerouterProjection::quantize(
            &head.fc1.weight,
            head.fc1.in_features,
            head.fc1.out_features,
            head.fc1.bias.clone(),
            false,
        )?;
        let fc2 = QuantizedPrerouterProjection::quantize(
            &head.fc2.weight,
            head.fc2.in_features,
            head.fc2.out_features,
            head.fc2.bias.clone(),
            true,
        )?;

        Ok(Self {
            owner_layer: head.owner_layer,
            feat_dim: head.feat_dim,
            hidden_dim: head.hidden_dim,
            num_experts: head.num_experts,
            linear_init,
            fc1,
            fc2,
            mode: head.mode,
        })
    }

    /// Total memory footprint of this quantized head in bytes (`680,960 B` = `681 KB/head` for `edge0-8b`).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        self.linear_init.byte_footprint() + self.fc1.byte_footprint() + self.fc2.byte_footprint()
    }

    /// Baseline `bf16` memory footprint for this head in bytes (`2,424,832 B` for `edge0-8b`).
    #[must_use]
    pub const fn bf16_baseline_bytes(&self) -> usize {
        self.linear_init.bf16_baseline_bytes()
            + self.fc1.bf16_baseline_bytes()
            + self.fc2.bf16_baseline_bytes()
    }

    /// Memory footprint across all 16 `edge0-8b` heads (`10,895,360 B <= 10.9 MB`).
    #[must_use]
    pub const fn total_16_heads_bytes(&self) -> usize {
        self.byte_footprint() * NUM_PREROUTER_HEADS_EDGE0_8B
    }

    /// Reclaimed bytes across 16 heads vs `bf16` (`27,901,952 B >= 27.8 MB`).
    #[must_use]
    pub const fn reclaimed_16_heads_bytes_vs_bf16(&self) -> usize {
        (self.bf16_baseline_bytes() * NUM_PREROUTER_HEADS_EDGE0_8B)
            .saturating_sub(self.total_16_heads_bytes())
    }

    /// Number of `edge0-8b` expert slots reclaimed (`21` slots at `1,313,280 B/slot`).
    #[must_use]
    pub const fn reclaimed_expert_slots_16_heads(&self) -> usize {
        self.reclaimed_16_heads_bytes_vs_bf16()
            .div_euclid(EDGE0_EXPERT_SLOT_BYTES)
    }

    /// Evaluate `linear_init(feats) + fc2(gelu_erf(fc1(feats)))` into `out_logits`.
    pub fn forward_into(
        &self,
        feats: &[f32],
        out_logits: &mut [f32],
        scratch: &mut PrerouterScratch,
    ) {
        scratch.hidden.resize(self.hidden_dim, 0.0);
        scratch.mlp_logits.resize(self.num_experts, 0.0);

        self.linear_init.forward_into(feats, out_logits);
        self.fc1.forward_into(feats, &mut scratch.hidden);
        for v in &mut scratch.hidden {
            *v = gelu_erf_cpu(*v);
        }
        self.fc2
            .forward_into(&scratch.hidden, &mut scratch.mlp_logits);

        for (r, &m) in out_logits.iter_mut().zip(scratch.mlp_logits.iter()) {
            *r += m;
        }
    }

    /// Evaluate the quantized prerouter head and return logits of length `num_experts`.
    #[must_use]
    pub fn forward(&self, feats: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.num_experts];
        let mut scratch = PrerouterScratch::default();
        self.forward_into(feats, &mut logits, &mut scratch);
        logits
    }

    /// Predict top-`k` expert indices ordered by descending logit value.
    #[must_use]
    pub fn predict_top_k(&self, feats: &[f32], k: usize) -> Vec<usize> {
        let logits = self.forward(feats);
        let mut indexed: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        indexed.sort_by(|(ia, va), (ib, vb)| {
            vb.partial_cmp(va)
                .unwrap_or(Ordering::Equal)
                .then_with(|| ia.cmp(ib))
        });
        indexed.into_iter().take(k).map(|(i, _)| i).collect()
    }
}

/// On-GPU buffer holding the assembled prerouter feature vector `[h_L || one_hot(topk_cur) || one_hot(topk_prev)]`
/// with zero CPU-side `topk_cur` readbacks (`L103.E.1`).
#[derive(Debug, Clone)]
pub struct PrerouterInputBuffer {
    /// Hidden state dimension (`1536` or `2048`).
    pub hidden_size: usize,
    /// Number of routed experts (`128` or `256`).
    pub num_experts: usize,
    /// Assembled feature buffer of length `hidden_size + 2 * num_experts`.
    pub device_features: Vec<f32>,
    /// Recorded count of CPU-side `topk_cur` readbacks (`0` on the GPU pack path).
    cpu_topk_readbacks: usize,
}

impl PrerouterInputBuffer {
    /// Allocate a new zero-initialized GPU prerouter input buffer for `hidden_size` and `num_experts`.
    #[must_use]
    pub fn new(hidden_size: usize, num_experts: usize) -> Self {
        let feat_dim = hidden_size + 2 * num_experts;
        Self {
            hidden_size,
            num_experts,
            device_features: vec![0.0_f32; feat_dim],
            cpu_topk_readbacks: 0,
        }
    }

    /// Number of CPU-side `topk_cur` readbacks performed (`0` when assembled via [`assemble_prerouter_input_on_gpu`]).
    #[must_use]
    pub const fn cpu_topk_readbacks(&self) -> usize {
        self.cpu_topk_readbacks
    }

    /// View the assembled feature slice `[h_L || one_hot(topk_cur) || one_hot(topk_prev)]`.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.device_features
    }
}

/// Pack `h_layer`, `topk_cur`, and `topk_prev` directly into [`PrerouterInputBuffer`] on GPU
/// following `prerouter_topk_pack.tmpl.wgsl`, performing `0` CPU-side `topk_cur` readbacks (`L103.E.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `h_layer.len() != out_buf.hidden_size`.
pub fn assemble_prerouter_input_on_gpu(
    h_layer: &[f32],
    topk_cur: &[u32],
    topk_prev: &[u32],
    out_buf: &mut PrerouterInputBuffer,
) -> Result<()> {
    if h_layer.len() != out_buf.hidden_size {
        return Err(Error::InvalidShape(format!(
            "assemble_prerouter_input_on_gpu expected h_layer len {}, got {}",
            out_buf.hidden_size,
            h_layer.len()
        )));
    }

    let hidden_size = out_buf.hidden_size;
    let num_experts = out_buf.num_experts;
    out_buf.device_features.fill(0.0);

    for (dst, &src) in out_buf
        .device_features
        .iter_mut()
        .take(hidden_size)
        .zip(h_layer.iter())
    {
        *dst = src;
    }

    let cur_offset = hidden_size;
    for &expert_id in topk_cur {
        let idx = match usize::try_from(expert_id) {
            Ok(i) => i,
            Err(err) => {
                tracing::warn!(expert_id = expert_id, error = %err, "expert_id exceeded usize::MAX");
                continue;
            }
        };
        if idx < num_experts
            && let Some(slot) = out_buf.device_features.get_mut(cur_offset + idx)
        {
            *slot = 1.0;
        }
    }

    let prev_offset = hidden_size + num_experts;
    for &expert_id in topk_prev {
        let idx = match usize::try_from(expert_id) {
            Ok(i) => i,
            Err(err) => {
                tracing::warn!(expert_id = expert_id, error = %err, "expert_id exceeded usize::MAX");
                continue;
            }
        };
        if idx < num_experts
            && let Some(slot) = out_buf.device_features.get_mut(prev_offset + idx)
        {
            *slot = 1.0;
        }
    }

    out_buf.cpu_topk_readbacks = 0;
    Ok(())
}

/// Storage format for device prerouter head weights (`L100.B.4`, `L103.E.1`).
#[derive(Debug)]
pub enum DevicePrerouterWeights {
    /// 32-bit floating point weights.
    F32(gpu_compute::TypedBuffer<f32>),
    /// 16-bit floating point weights, halving weight memory to ≈38.8 MB (`L100.B.4`).
    F16 {
        /// Packed `f16` device buffer.
        packed: gpu_compute::TypedBuffer<half::f16>,
        /// Dequantized `f32` device buffer bound to `prerouter.tmpl.wgsl`.
        kernel_f32: gpu_compute::TypedBuffer<f32>,
    },
    /// 4-bit affine quantized weights + scales/zeros packed as `u32` words (`<= 10.9 MB`, `L103.E.1`).
    Q4 {
        /// Packed 4-bit affine `u32` device buffer.
        packed: gpu_compute::TypedBuffer<u32>,
        /// Dequantized `f32` device buffer bound to `prerouter.tmpl.wgsl`.
        kernel_f32: gpu_compute::TypedBuffer<f32>,
    },
}

impl DevicePrerouterWeights {
    /// View underlying buffer as a GPU [`gpu_compute::Binding`].
    #[must_use]
    pub fn as_binding(&self) -> &dyn gpu_compute::Binding {
        match self {
            Self::F32(b) => b,
            Self::F16 { kernel_f32, .. } | Self::Q4 { kernel_f32, .. } => kernel_f32,
        }
    }

    /// Size of the weight buffer in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        match self {
            Self::F32(b) => b.size_bytes(),
            Self::F16 { packed, .. } => packed.size_bytes(),
            Self::Q4 { packed, .. } => packed.size_bytes(),
        }
    }

    /// Slice a head's weight range as an owned [`gpu_compute::Binding`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the slice range is out of bounds.
    pub fn try_slice_boxed(
        &self,
        range: std::ops::Range<usize>,
    ) -> Result<Box<dyn gpu_compute::Binding + '_>> {
        match self {
            Self::F32(b) => {
                let slice = b
                    .try_slice(range)
                    .map_err(|e| Error::Compute(format!("slice f32: {e}")))?;
                Ok(Box::new(slice))
            }
            Self::F16 { kernel_f32, .. } => {
                let slice = kernel_f32
                    .try_slice(range)
                    .map_err(|e| Error::Compute(format!("slice f16: {e}")))?;
                Ok(Box::new(slice))
            }
            Self::Q4 { kernel_f32, .. } => {
                let slice = kernel_f32
                    .try_slice(range)
                    .map_err(|e| Error::Compute(format!("slice q4: {e}")))?;
                Ok(Box::new(slice))
            }
        }
    }
}

/// Device-resident stacked prerouter head weights and GPU dispatch recording.
#[derive(Debug)]
pub struct DeviceBatchedPrerouter {
    /// Owner layers in ascending order.
    pub owner_layers: Vec<usize>,
    /// Feature input dimension ($1792$).
    pub feat_dim: usize,
    /// Hidden dimension ($512$).
    pub hidden_dim: usize,
    /// Output dimension ($128$).
    pub num_experts: usize,
    /// Device buffer for stacked `linear_init` weights.
    pub w_init: DevicePrerouterWeights,
    /// Device buffer for stacked fc1 weights.
    pub w_fc1: DevicePrerouterWeights,
    /// Device buffer for stacked fc2 weights.
    pub w_fc2: DevicePrerouterWeights,
}

/// Triple of owned boxed weight bindings `(w_init, w_fc1, w_fc2)` for a single head.
pub type HeadWeightBindings<'a> = (
    Box<dyn gpu_compute::Binding + 'a>,
    Box<dyn gpu_compute::Binding + 'a>,
    Box<dyn gpu_compute::Binding + 'a>,
);

impl DeviceBatchedPrerouter {
    /// Upload stacked weights to device buffers in `f32`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or write fails.
    pub fn upload(
        ctx: &dyn gpu_compute::ComputeDevice,
        batched: &BatchedPrerouter,
    ) -> Result<Self> {
        Self::upload_f32(ctx, batched)
    }

    /// Upload stacked weights to device buffers in `f32`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or write fails.
    pub fn upload_f32(
        ctx: &dyn gpu_compute::ComputeDevice,
        batched: &BatchedPrerouter,
    ) -> Result<Self> {
        use gpu_compute::DeviceAlloc;
        let w_init = ctx
            .storage_from(&batched.linear_init)
            .map_err(|e| Error::Compute(format!("w_init upload: {e}")))?;
        let w_fc1 = ctx
            .storage_from(&batched.fc1)
            .map_err(|e| Error::Compute(format!("w_fc1 upload: {e}")))?;
        let w_fc2 = ctx
            .storage_from(&batched.fc2)
            .map_err(|e| Error::Compute(format!("w_fc2 upload: {e}")))?;

        Ok(Self {
            owner_layers: batched.owner_layers.clone(),
            feat_dim: batched.feat_dim,
            hidden_dim: batched.hidden_dim,
            num_experts: batched.num_experts,
            w_init: DevicePrerouterWeights::F32(w_init),
            w_fc1: DevicePrerouterWeights::F32(w_fc1),
            w_fc2: DevicePrerouterWeights::F32(w_fc2),
        })
    }

    /// Upload stacked weights to device buffers in `f16`, halving memory footprint (`L100.B.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or write fails.
    pub fn upload_f16(
        ctx: &dyn gpu_compute::ComputeDevice,
        batched: &BatchedPrerouter,
    ) -> Result<Self> {
        use gpu_compute::DeviceAlloc;
        let w_init_f16: Vec<half::f16> = batched
            .linear_init
            .iter()
            .copied()
            .map(half::f16::from_f32)
            .collect();
        let w_fc1_f16: Vec<half::f16> = batched
            .fc1
            .iter()
            .copied()
            .map(half::f16::from_f32)
            .collect();
        let w_fc2_f16: Vec<half::f16> = batched
            .fc2
            .iter()
            .copied()
            .map(half::f16::from_f32)
            .collect();
        let w_init_f32: Vec<f32> = w_init_f16.iter().copied().map(half::f16::to_f32).collect();
        let w_fc1_f32: Vec<f32> = w_fc1_f16.iter().copied().map(half::f16::to_f32).collect();
        let w_fc2_f32: Vec<f32> = w_fc2_f16.iter().copied().map(half::f16::to_f32).collect();

        let w_init = ctx
            .storage_from(&w_init_f16)
            .map_err(|e| Error::Compute(format!("w_init f16 upload: {e}")))?;
        let w_fc1 = ctx
            .storage_from(&w_fc1_f16)
            .map_err(|e| Error::Compute(format!("w_fc1 f16 upload: {e}")))?;
        let w_fc2 = ctx
            .storage_from(&w_fc2_f16)
            .map_err(|e| Error::Compute(format!("w_fc2 f16 upload: {e}")))?;
        let k_init = ctx
            .storage_from(&w_init_f32)
            .map_err(|e| Error::Compute(format!("w_init f16 kernel_f32 upload: {e}")))?;
        let k_fc1 = ctx
            .storage_from(&w_fc1_f32)
            .map_err(|e| Error::Compute(format!("w_fc1 f16 kernel_f32 upload: {e}")))?;
        let k_fc2 = ctx
            .storage_from(&w_fc2_f32)
            .map_err(|e| Error::Compute(format!("w_fc2 f16 kernel_f32 upload: {e}")))?;

        Ok(Self {
            owner_layers: batched.owner_layers.clone(),
            feat_dim: batched.feat_dim,
            hidden_dim: batched.hidden_dim,
            num_experts: batched.num_experts,
            w_init: DevicePrerouterWeights::F16 {
                packed: w_init,
                kernel_f32: k_init,
            },
            w_fc1: DevicePrerouterWeights::F16 {
                packed: w_fc1,
                kernel_f32: k_fc1,
            },
            w_fc2: DevicePrerouterWeights::F16 {
                packed: w_fc2,
                kernel_f32: k_fc2,
            },
        })
    }

    /// Quantize stacked weights to 4-bit affine (`group_size = 64`) and upload to device buffers (`<= 10.9 MB`, `L103.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if quantization or buffer allocation fails.
    pub fn upload_q4(
        ctx: &dyn gpu_compute::ComputeDevice,
        batched: &BatchedPrerouter,
    ) -> Result<Self> {
        use gpu_compute::DeviceAlloc;
        let num_heads = batched.owner_layers.len().max(1);
        let q_init = QuantizedPrerouterProjection::quantize(
            &batched.linear_init,
            batched.feat_dim,
            batched.num_experts * num_heads,
            None,
            false,
        )?;
        let q_fc1 = QuantizedPrerouterProjection::quantize(
            &batched.fc1,
            batched.feat_dim,
            batched.hidden_dim * num_heads,
            None,
            false,
        )?;
        let q_fc2 = QuantizedPrerouterProjection::quantize(
            &batched.fc2,
            batched.hidden_dim,
            batched.num_experts * num_heads,
            None,
            true,
        )?;

        let init_words = q_init.pack_words();
        let fc1_words = q_fc1.pack_words();
        let fc2_words = q_fc2.pack_words();
        let init_f32 = q_init.dequantize_to_f32();
        let fc1_f32 = q_fc1.dequantize_to_f32();
        let fc2_f32 = q_fc2.dequantize_to_f32();

        let w_init = ctx
            .storage_from(&init_words)
            .map_err(|e| Error::Compute(format!("w_init q4 upload: {e}")))?;
        let w_fc1 = ctx
            .storage_from(&fc1_words)
            .map_err(|e| Error::Compute(format!("w_fc1 q4 upload: {e}")))?;
        let w_fc2 = ctx
            .storage_from(&fc2_words)
            .map_err(|e| Error::Compute(format!("w_fc2 q4 upload: {e}")))?;
        let k_init = ctx
            .storage_from(&init_f32)
            .map_err(|e| Error::Compute(format!("w_init q4 kernel_f32 upload: {e}")))?;
        let k_fc1 = ctx
            .storage_from(&fc1_f32)
            .map_err(|e| Error::Compute(format!("w_fc1 q4 kernel_f32 upload: {e}")))?;
        let k_fc2 = ctx
            .storage_from(&fc2_f32)
            .map_err(|e| Error::Compute(format!("w_fc2 q4 kernel_f32 upload: {e}")))?;

        Ok(Self {
            owner_layers: batched.owner_layers.clone(),
            feat_dim: batched.feat_dim,
            hidden_dim: batched.hidden_dim,
            num_experts: batched.num_experts,
            w_init: DevicePrerouterWeights::Q4 {
                packed: w_init,
                kernel_f32: k_init,
            },
            w_fc1: DevicePrerouterWeights::Q4 {
                packed: w_fc1,
                kernel_f32: k_fc1,
            },
            w_fc2: DevicePrerouterWeights::Q4 {
                packed: w_fc2,
                kernel_f32: k_fc2,
            },
        })
    }

    /// Whether the device weights are stored in `f16` format (`L100.B.4`).
    #[must_use]
    pub const fn is_f16(&self) -> bool {
        matches!(self.w_init, DevicePrerouterWeights::F16 { .. })
    }

    /// Whether the device weights are stored in `4-bit` affine (`Q4`) format (`L103.E.1`).
    #[must_use]
    pub const fn is_q4(&self) -> bool {
        matches!(self.w_init, DevicePrerouterWeights::Q4 { .. })
    }

    /// Total memory occupied by the three weight matrices in bytes (`L100.B.4`, `L103.E.1`).
    #[must_use]
    pub const fn total_weight_bytes(&self) -> u64 {
        self.w_init.size_bytes() + self.w_fc1.size_bytes() + self.w_fc2.size_bytes()
    }

    /// Slice weight bindings for a single head by index (`L100.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `head` is out of bounds or slicing fails.
    pub fn try_slice_head(&self, head: usize) -> Result<HeadWeightBindings<'_>> {
        let init_stride = self.num_experts * self.feat_dim;
        let fc1_stride = self.hidden_dim * self.feat_dim;
        let fc2_stride = self.num_experts * self.hidden_dim;

        let w_init = self
            .w_init
            .try_slice_boxed(head * init_stride..(head + 1) * init_stride)?;
        let w_fc1 = self
            .w_fc1
            .try_slice_boxed(head * fc1_stride..(head + 1) * fc1_stride)?;
        let w_fc2 = self
            .w_fc2
            .try_slice_boxed(head * fc2_stride..(head + 1) * fc2_stride)?;

        Ok((w_init, w_fc1, w_fc2))
    }

    /// Record a single batched GPU compute dispatch for all stacked prerouter heads.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording fails.
    pub fn record(
        &self,
        cmd: &mut gpu_compute::CommandStream,
        kernel: &dyn gpu_compute::ComputeKernel,
        in_feats: &dyn gpu_compute::Binding,
        out_logits: &dyn gpu_compute::Binding,
    ) -> Result<()> {
        let params = flm_ops::kernels::prerouter::PrerouterParams {
            feat_dim: u32::try_from(self.feat_dim)
                .map_err(|e| Error::Compute(format!("feat_dim overflow: {e}")))?,
            hidden_dim: u32::try_from(self.hidden_dim)
                .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
            num_experts: u32::try_from(self.num_experts)
                .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?,
            topk: 0,
        };
        let batch_u32 = u32::try_from(self.owner_layers.len())
            .map_err(|e| Error::Compute(format!("owner_layers overflow: {e}")))?;

        cmd.dispatch_with(
            kernel,
            gpu_compute::Dispatch::new(batch_u32, 1, 1),
            &[
                in_feats,
                self.w_init.as_binding(),
                self.w_fc1.as_binding(),
                self.w_fc2.as_binding(),
                out_logits,
            ],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(format!("batched prerouter dispatch failed: {e}")))?;

        crate::modules::ComputeResultExt::compute(cmd.barrier_compute())
    }
}
