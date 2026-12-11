//! Bit-plane split 4-bit quantization (`PlaneSplitScheme::Affine4BitPlaneSplit`, `L103.F.1`, `L144.A.3`).
//!
//! Splits each `1,313,280 B` (`1.253 MiB`) `edge0-8b` expert bundle into:
//! - **Plane 0 (`737,280 B = 720 KiB`)**: `2-bit` MSB base weights (`576,000 B`) + all `bf16` group
//!   scales and zeros (`144,000 B`) + norms and biases (`17,280 B`).
//! - **Plane 1 (`576,000 B = 562.5 KiB`)**: pure `2-bit` LSB refinement nibbles (`576,000 B`),
//!   with `0 B` extra scales (`PLANE1_EXTRA_SCALE_BYTES == 0`).
//!
//! Supports bit-exact reconstruction `(msb_2bit << 2) | lsb_2bit == u4` (`StreamMode::Verify`)
//! and Plane-0-only `StreamMode::SoftMiss` fallback `(msb_2bit << 2) | 1`.

use serde::{Deserialize, Serialize};

use crate::{QuantError, bf16_bits_to_f32, f32_to_bf16_bits};

pub mod worker;

pub use worker::{
    EXPERT_BUNDLE_UPLOAD_BYTES, STAGE1_UP_GATE_BYTES, STAGE2_DOWN_BYTES, TimelineStageEvent,
    TwoStageUploadReceipt, UploadTimelineGate,
};

/// Total byte size of an `edge0-8b` 4-bit expert bundle (`1,313,280 B` = `1.253 MiB`).
pub const EDGE0_EXPERT_BUNDLE_BYTES: usize = 1_313_280;
/// Total number of 4-bit weights across `up_proj`, `gate_proj`, and `down_proj` (`2,304,000` weights).
pub const EDGE0_EXPERT_TOTAL_WEIGHTS: usize = 2_304_000;
/// Group size for 4-bit affine quantization (`64` weights/group -> `36,000` groups/expert).
pub const PLANE_SPLIT_GROUP_SIZE: usize = 64;
/// Number of quantization groups per `edge0-8b` expert (`2,304,000 >> 6 = 36,000`).
pub const EDGE0_EXPERT_NUM_GROUPS: usize = EDGE0_EXPERT_TOTAL_WEIGHTS >> 6;
/// Packed 2-bit MSB base weight bytes in Plane 0 (`2,304,000 * 2 / 8 = 576,000 B`).
pub const PLANE0_MSB_WEIGHT_BYTES: usize = 576_000;
/// Group `bf16` scales (`72,000 B`) + `bf16` zeros (`72,000 B`) in Plane 0 (`144,000 B`).
pub const PLANE0_SCALES_ZEROS_BYTES: usize = 144_000;
/// Norms and projection biases stored in Plane 0 (`17,280 B`).
pub const PLANE0_NORMS_BIASES_BYTES: usize = 17_280;
/// Total byte size of Plane 0 (`576,000 + 144,000 + 17,280 = 737,280 B = 720 KiB`).
pub const PLANE0_TOTAL_BYTES: usize =
    PLANE0_MSB_WEIGHT_BYTES + PLANE0_SCALES_ZEROS_BYTES + PLANE0_NORMS_BIASES_BYTES;
/// Total byte size of Plane 1 (`576,000 B = 562.5 KiB` pure 2-bit LSB nibbles).
pub const PLANE1_TOTAL_BYTES: usize = 576_000;
/// Extra scale bytes in Plane 1 (`0 B`).
pub const PLANE1_EXTRA_SCALE_BYTES: usize = 0;

/// Extended weight quantization scheme including [`PlaneSplitScheme::Affine4BitPlaneSplit`] (`L103.F.1`, `L144.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneSplitScheme {
    /// Unquantized / raw floating point.
    Plain,
    /// Standard 4-bit affine quantization (`GROUP_SIZE = 64`).
    Affine4,
    /// Bit-plane split 4-bit affine quantization (`737,280 B` MSB Base Plane 0 + `576,000 B` LSB Delta Plane 1).
    Affine4BitPlaneSplit,
    /// 8-bit affine quantization (`GROUP_SIZE = 64`).
    Affine8,
    /// Calibration-based 4-bit GPTQ quantization.
    Gptq4,
    /// Calibration-based 4-bit AWQ quantization.
    Awq4,
    /// Microscaling FP4 (`group = 32`).
    Mxfp4,
    /// Block FP8 E4M3 (`block = 32`).
    Fp8E4m3,
    /// Hierarchical 256-weight super-block quantization (`Q4_K`, `4.50 bpw`, `L137.B.1`).
    Q4K,
    /// Non-linear 4-bit Gaussian-quantile codebook quantization (`IQ4_NL`, `4.50 bpw`, `L137.B.1`).
    Iq4Nl,
}

impl PlaneSplitScheme {
    /// Plane-0 byte budget (`737,280 B`) when using `Affine4BitPlaneSplit`.
    #[must_use]
    pub const fn plane0_bytes(self) -> usize {
        match self {
            Self::Affine4BitPlaneSplit => PLANE0_TOTAL_BYTES,
            _ => EDGE0_EXPERT_BUNDLE_BYTES,
        }
    }

    /// Plane-1 byte budget (`576,000 B`) when using `Affine4BitPlaneSplit`.
    #[must_use]
    pub const fn plane1_bytes(self) -> usize {
        match self {
            Self::Affine4BitPlaneSplit => PLANE1_TOTAL_BYTES,
            _ => 0,
        }
    }
}

impl From<flm_common::WeightScheme> for PlaneSplitScheme {
    fn from(s: flm_common::WeightScheme) -> Self {
        match s {
            flm_common::WeightScheme::Plain => Self::Plain,
            flm_common::WeightScheme::Affine4 { .. } => Self::Affine4,
            flm_common::WeightScheme::Affine8 { .. } => Self::Affine8,
            flm_common::WeightScheme::Gptq4 { .. } => Self::Gptq4,
            flm_common::WeightScheme::Awq4 { .. } => Self::Awq4,
            flm_common::WeightScheme::Mxfp4 => Self::Mxfp4,
            flm_common::WeightScheme::Fp8E4m3 { .. } => Self::Fp8E4m3,
            flm_common::WeightScheme::Iq4Nl => Self::Iq4Nl,
            flm_common::WeightScheme::Q4K
            | flm_common::WeightScheme::Q6K
            | flm_common::WeightScheme::Q5K
            | flm_common::WeightScheme::Q3K
            | flm_common::WeightScheme::Q2K
            | flm_common::WeightScheme::Iq4Xs => Self::Q4K,
        }
    }
}

impl From<PlaneSplitScheme> for flm_common::WeightScheme {
    fn from(s: PlaneSplitScheme) -> Self {
        match s {
            PlaneSplitScheme::Plain => Self::Plain,
            PlaneSplitScheme::Affine4 | PlaneSplitScheme::Affine4BitPlaneSplit => {
                Self::Affine4 { group: 64 }
            }
            PlaneSplitScheme::Affine8 => Self::Affine8 { group: 64 },
            PlaneSplitScheme::Gptq4 => Self::Gptq4 {
                group: 64,
                act_order: false,
            },
            PlaneSplitScheme::Awq4 => Self::Awq4 { group: 64 },
            PlaneSplitScheme::Mxfp4 => Self::Mxfp4,
            PlaneSplitScheme::Fp8E4m3 => Self::Fp8E4m3 { block: 32 },
            PlaneSplitScheme::Q4K => Self::Q4K,
            PlaneSplitScheme::Iq4Nl => Self::Iq4Nl,
        }
    }
}

/// Streaming miss resolution mode for `PlaneSplitScheme::Affine4BitPlaneSplit` (`L103.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// Bit-exact reconstruction combining Plane 0 (`msb_2bit`) and Plane 1 (`lsb_2bit`):
    /// `(msb_2bit << 2) | lsb_2bit == u4`.
    Verify,
    /// Plane-0-only fallback when Plane 1 is omitted:
    /// `(msb_2bit << 2) | 1` (midpoint code in `{1, 5, 9, 13}`).
    SoftMiss,
}

/// Reconstruct an exact 4-bit unsigned weight nibble (`0..=15`) from its 2-bit MSB and 2-bit LSB planes.
#[must_use]
pub const fn reconstruct_u4_exact(msb_2bit: u8, lsb_2bit: u8) -> u8 {
    ((msb_2bit & 0x03) << 2) | (lsb_2bit & 0x03)
}

/// Reconstruct a 4-bit unsigned weight nibble (`{1, 5, 9, 13}`) from Plane 0 (`msb_2bit`) alone
/// under `StreamMode::SoftMiss` (`(msb_2bit << 2) | 1`).
#[must_use]
pub const fn reconstruct_u4_soft_miss(msb_2bit: u8) -> u8 {
    ((msb_2bit & 0x03) << 2) | 1
}

/// Plane 0 (`737,280 B = 720 KiB`): `2-bit` MSB base weights (`576,000 B`) + all `bf16` group
/// scales/zeros (`144,000 B`) + norms/biases (`17,280 B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane0MsbBase {
    /// Packed 2-bit MSB weights (`4` weights per byte, `576,000 B` for `2,304,000` weights).
    pub msb_2bit_packed: Vec<u8>,
    /// Per-group `bf16` scales (`36,000` `u16` words = `72,000 B`).
    pub scales_bf16: Vec<u16>,
    /// Per-group `bf16` zero-biases (`36,000` `u16` words = `72,000 B`).
    pub zeros_bf16: Vec<u16>,
    /// Expert norms and biases (`17,280 B`).
    pub norms_and_biases: Vec<u8>,
}

impl Plane0MsbBase {
    /// Total byte size of Plane 0 (`737,280 B = 720 KiB` for `edge0-8b`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.msb_2bit_packed.len()
            + self.scales_bf16.len() * 2
            + self.zeros_bf16.len() * 2
            + self.norms_and_biases.len()
    }
}

/// Plane 1 (`576,000 B = 562.5 KiB`): pure `2-bit` LSB refinement nibbles (`0 B` extra scales).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane1LsbDelta {
    /// Packed 2-bit LSB refinement nibbles (`4` weights per byte, `576,000 B` for `2,304,000` weights).
    pub lsb_2bit_packed: Vec<u8>,
}

impl Plane1LsbDelta {
    /// Total byte size of Plane 1 (`576,000 B = 562.5 KiB` for `edge0-8b`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.lsb_2bit_packed.len()
    }

    /// Extra scale bytes stored in Plane 1 (`0 B` — all group scales live in Plane 0).
    #[must_use]
    pub const fn extra_scale_bytes(&self) -> usize {
        PLANE1_EXTRA_SCALE_BYTES
    }
}

/// Decomposed `PlaneSplitScheme::Affine4BitPlaneSplit` expert bundle (`Plane 0 + Plane 1 = 1,313,280 B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Affine4BitPlaneSplitBundle {
    /// Active quantization scheme (`PlaneSplitScheme::Affine4BitPlaneSplit`).
    pub scheme: PlaneSplitScheme,
    /// Total number of 4-bit weights in the bundle (`2,304,000` for `edge0-8b`).
    pub num_weights: usize,
    /// Plane 0 (`737,280 B` MSB base + scales/zeros + norms/biases).
    pub plane0: Plane0MsbBase,
    /// Plane 1 (`576,000 B` pure 2-bit LSB delta, `0 B` scales).
    pub plane1: Plane1LsbDelta,
}

impl Affine4BitPlaneSplitBundle {
    /// Split `u4` nibbles (`0..=15`), `bf16` group scales/zeros, and norms/biases into
    /// Plane 0 (`737,280 B`) and Plane 1 (`576,000 B`).
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `u4_nibbles.len()` is not divisible by `64`.
    pub fn from_u4_bundle(
        u4_nibbles: &[u8],
        scales_bf16: Vec<u16>,
        zeros_bf16: Vec<u16>,
        norms_and_biases: Vec<u8>,
    ) -> Result<Self, QuantError> {
        let num_weights = u4_nibbles.len();
        if num_weights == 0 || !num_weights.is_multiple_of(PLANE_SPLIT_GROUP_SIZE) {
            return Err(QuantError::DimensionMismatch(format!(
                "num_weights ({num_weights}) must be a positive multiple of {PLANE_SPLIT_GROUP_SIZE}"
            )));
        }
        let expected_groups = num_weights >> 6;
        if scales_bf16.len() != expected_groups || zeros_bf16.len() != expected_groups {
            return Err(QuantError::DimensionMismatch(format!(
                "scales/zeros len ({}, {}) != expected_groups ({expected_groups})",
                scales_bf16.len(),
                zeros_bf16.len()
            )));
        }

        let packed_2bit_len = num_weights >> 2;
        let mut msb_2bit_packed = vec![0_u8; packed_2bit_len];
        let mut lsb_2bit_packed = vec![0_u8; packed_2bit_len];

        for (byte_idx, chunk) in u4_nibbles.as_chunks::<4>().0.iter().enumerate() {
            let mut msb_byte = 0_u8;
            let mut lsb_byte = 0_u8;
            for (sub_idx, &u4_raw) in chunk.iter().enumerate() {
                let u4 = u4_raw & 0x0F;
                let msb_2bit = (u4 >> 2) & 0x03;
                let lsb_2bit = u4 & 0x03;
                let shift = sub_idx * 2;
                msb_byte |= msb_2bit << shift;
                lsb_byte |= lsb_2bit << shift;
            }
            if let Some(m_slot) = msb_2bit_packed.get_mut(byte_idx) {
                *m_slot = msb_byte;
            }
            if let Some(l_slot) = lsb_2bit_packed.get_mut(byte_idx) {
                *l_slot = lsb_byte;
            }
        }

        Ok(Self {
            scheme: PlaneSplitScheme::Affine4BitPlaneSplit,
            num_weights,
            plane0: Plane0MsbBase {
                msb_2bit_packed,
                scales_bf16,
                zeros_bf16,
                norms_and_biases,
            },
            plane1: Plane1LsbDelta { lsb_2bit_packed },
        })
    }

    /// Total serialized size in bytes (`plane0.byte_len() + plane1.byte_len() == 1,313,280 B`).
    #[must_use]
    pub const fn total_bundle_bytes(&self) -> usize {
        self.plane0.byte_len() + self.plane1.byte_len()
    }

    /// Reconstruct the 4-bit nibbles (`0..=15`) under `mode` (`StreamMode::Verify` or `StreamMode::SoftMiss`).
    #[must_use]
    pub fn reconstruct_u4_nibbles(&self, mode: StreamMode) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.num_weights);
        for (&msb_byte, &lsb_byte) in self
            .plane0
            .msb_2bit_packed
            .iter()
            .zip(self.plane1.lsb_2bit_packed.iter())
        {
            for sub_idx in 0..4 {
                let shift = sub_idx * 2;
                let msb_2bit = (msb_byte >> shift) & 0x03;
                let u4 = match mode {
                    StreamMode::Verify => {
                        let lsb_2bit = (lsb_byte >> shift) & 0x03;
                        reconstruct_u4_exact(msb_2bit, lsb_2bit)
                    }
                    StreamMode::SoftMiss => reconstruct_u4_soft_miss(msb_2bit),
                };
                out.push(u4);
            }
        }
        out
    }

    /// Reconstruct the 4-bit nibbles (`0..=15`) under `mode` (alias for [`Self::reconstruct_u4_nibbles`]).
    #[must_use]
    pub fn reconstruct_u4_vec(&self, mode: StreamMode) -> Vec<u8> {
        self.reconstruct_u4_nibbles(mode)
    }

    /// Relative RMSE between full Plane-0 + Plane-1 (`StreamMode::Verify`) and Plane-0-only (`StreamMode::SoftMiss`) dequantized weights.
    #[must_use]
    pub fn soft_miss_relative_rmse(&self) -> f32 {
        let verify_nibbles = self.reconstruct_u4_nibbles(StreamMode::Verify);
        let soft_nibbles = self.reconstruct_u4_nibbles(StreamMode::SoftMiss);
        let mut sq_err_sum = 0.0_f32;
        let mut sq_ref_sum = 0.0_f32;
        for (idx, (&v_u4, &s_u4)) in verify_nibbles.iter().zip(soft_nibbles.iter()).enumerate() {
            let group_idx = idx >> 6;
            let scale = self
                .plane0
                .scales_bf16
                .get(group_idx)
                .copied()
                .map_or(0.0, bf16_bits_to_f32);
            let zero_bias = self
                .plane0
                .zeros_bf16
                .get(group_idx)
                .copied()
                .map_or(0.0, bf16_bits_to_f32);
            let w_ref = f32::from(v_u4) * scale + zero_bias;
            let w_soft = (f32::from(s_u4) + 0.5_f32) * scale + zero_bias;
            let diff = w_ref - w_soft;
            sq_err_sum += diff * diff;
            sq_ref_sum += w_ref * w_ref;
        }
        if sq_ref_sum <= 1e-12 {
            0.0
        } else {
            (sq_err_sum / sq_ref_sum).sqrt()
        }
    }

    /// Dequantize a matrix slice of shape `[rows, cols]` from the plane-split bundle and multiply by `x`.
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if `rows * cols > self.num_weights` or `x.len() != cols`.
    pub fn qmv_plane_split_f32(
        &self,
        x: &[f32],
        rows: usize,
        cols: usize,
        mode: StreamMode,
    ) -> Result<Vec<f32>, QuantError> {
        let count = rows.saturating_mul(cols);
        if count > self.num_weights
            || x.len() != cols
            || !cols.is_multiple_of(PLANE_SPLIT_GROUP_SIZE)
        {
            return Err(QuantError::DimensionMismatch(format!(
                "Invalid qmv_plane_split_f32 dimensions rows={rows}, cols={cols}, x_len={}",
                x.len()
            )));
        }
        let groups_per_row = cols >> 6;
        let mut out = vec![0.0_f32; rows];

        for (r, out_slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for g in 0..groups_per_row {
                let group_idx = r * groups_per_row + g;
                let scale = self
                    .plane0
                    .scales_bf16
                    .get(group_idx)
                    .copied()
                    .map_or(0.0, bf16_bits_to_f32);
                let zero_bias = self
                    .plane0
                    .zeros_bf16
                    .get(group_idx)
                    .copied()
                    .map_or(0.0, bf16_bits_to_f32);

                let weight_base = group_idx * PLANE_SPLIT_GROUP_SIZE;
                let byte_base = weight_base >> 2;
                let col_base = g * PLANE_SPLIT_GROUP_SIZE;

                for b_idx in 0..(PLANE_SPLIT_GROUP_SIZE >> 2) {
                    let msb_byte = self
                        .plane0
                        .msb_2bit_packed
                        .get(byte_base + b_idx)
                        .map_or(0, |b| *b);
                    let lsb_byte = self
                        .plane1
                        .lsb_2bit_packed
                        .get(byte_base + b_idx)
                        .map_or(0, |b| *b);
                    for sub_idx in 0..4 {
                        let shift = sub_idx * 2;
                        let msb_2bit = (msb_byte >> shift) & 0x03;
                        let q_f32 = match mode {
                            StreamMode::Verify => {
                                let lsb_2bit = (lsb_byte >> shift) & 0x03;
                                f32::from(reconstruct_u4_exact(msb_2bit, lsb_2bit))
                            }
                            StreamMode::SoftMiss => {
                                f32::from(reconstruct_u4_soft_miss(msb_2bit)) + 0.5_f32
                            }
                        };
                        let w_val = q_f32 * scale + zero_bias;
                        let x_val = x
                            .get(col_base + b_idx * 4 + sub_idx)
                            .copied()
                            .unwrap_or(0.0);
                        acc += w_val * x_val;
                    }
                }
            }
            *out_slot = acc;
        }
        Ok(out)
    }

    /// Serialize this plane-split bundle and upload via [`UploadTimelineGate`] (`L103.F.1`).
    ///
    /// Copies Stage 1 (`884,736 B` `up + gate` + norms) followed by Stage 2 (`428,544 B` `down`).
    ///
    /// # Errors
    /// Returns [`QuantError::DimensionMismatch`] if the bundle size does not match `1,313,280 B` or upload fails.
    pub fn upload_with_timeline_gate(
        &self,
        gate: &UploadTimelineGate,
        ticket_id: u64,
        dst_slot: &mut [u8],
    ) -> Result<TwoStageUploadReceipt, QuantError> {
        let mut raw = Vec::with_capacity(self.total_bundle_bytes());
        raw.extend_from_slice(&self.plane0.msb_2bit_packed);
        raw.extend_from_slice(bytemuck::cast_slice::<u16, u8>(&self.plane0.scales_bf16));
        raw.extend_from_slice(bytemuck::cast_slice::<u16, u8>(&self.plane0.zeros_bf16));
        raw.extend_from_slice(&self.plane0.norms_and_biases);
        raw.extend_from_slice(&self.plane1.lsb_2bit_packed);

        gate.execute_two_stage_bundle_upload(ticket_id, &raw, dst_slot)
            .map_err(QuantError::DimensionMismatch)
    }

    /// Helper to build a canonical `1,313,280 B` (`edge0-8b`) plane-split bundle from a seed.
    ///
    /// # Errors
    /// Returns [`QuantError`] if construction fails.
    pub fn synthetic_edge0_bundle(seed: u64) -> Result<Self, QuantError> {
        let mut u4_nibbles = vec![0_u8; EDGE0_EXPERT_TOTAL_WEIGHTS];
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for slot in &mut u4_nibbles {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *slot = (state & 0x0F) as u8;
        }
        let scales_bf16 = vec![f32_to_bf16_bits(0.015_f32); EDGE0_EXPERT_NUM_GROUPS];
        let zeros_bf16 = vec![f32_to_bf16_bits(-0.1125_f32); EDGE0_EXPERT_NUM_GROUPS];
        let norms_and_biases = vec![0x5A_u8; PLANE0_NORMS_BIASES_BYTES];
        Self::from_u4_bundle(&u4_nibbles, scales_bf16, zeros_bf16, norms_and_biases)
    }
}
