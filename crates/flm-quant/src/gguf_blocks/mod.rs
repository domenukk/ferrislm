//! Host dequantizers, dot products, and block layouts for all GGUF tensor types (`L144.A.2`).
//!
//! Layouts and dequantization match upstream `llama.cpp/ggml/src/ggml-quants.c` and `ggml-common.h`.

mod dispatch;

use dispatch::le_u16_at;
pub use dispatch::{dequantize_block, dequantize_gguf_row, vec_dot_gguf};

use crate::{
    calibration::quantizers::i32_to_f32,
    convert::f16_bits_to_f32,
    gguf_tables::{
        KSIGNS_IQ2XS, grid_iq1_2048, grid_iq2_256, grid_iq2_512, grid_iq2_1024, grid_iq3_256,
        grid_iq3_512,
    },
};
pub use crate::{
    iq4_nl::{BlockIQ4_NL, BlockIQ4_XS, BlockTQ1_0, BlockTQ2_0, KVALUES_IQ4NL_F32},
    k_quants::{BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K},
};

#[inline]
pub(super) fn b_at(slice: &[u8], idx: usize) -> u8 {
    match slice.get(idx) {
        Some(&b) => b,
        None => 0,
    }
}

#[inline]
fn u16_at(slice: &[u16], idx: usize) -> u16 {
    match slice.get(idx) {
        Some(&v) => v,
        None => 0,
    }
}

#[inline]
pub(super) fn set_f32(out: &mut [f32], idx: usize, val: f32) {
    if let Some(slot) = out.get_mut(idx) {
        *slot = val;
    }
}

/// 4-bit symmetric quantization block (`Q4_0`, 32 elements / 18 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_0 {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// 32 4-bit nibbles packed into 16 bytes.
    pub qs: [u8; 16],
}

/// 4-bit quantization block with min (`Q4_1`, 32 elements / 20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_1 {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// IEEE 754 half-precision minimum value.
    pub m: u16,
    /// 32 4-bit nibbles packed into 16 bytes.
    pub qs: [u8; 16],
}

/// 5-bit symmetric quantization block (`Q5_0`, 32 elements / 22 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ5_0 {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// 5th bit of each of the 32 elements.
    pub qh: [u8; 4],
    /// Low 4 bits of each of the 32 elements.
    pub qs: [u8; 16],
}

/// 5-bit quantization block with min (`Q5_1`, 32 elements / 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ5_1 {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// IEEE 754 half-precision minimum value.
    pub m: u16,
    /// 5th bit of each of the 32 elements.
    pub qh: [u8; 4],
    /// Low 4 bits of each of the 32 elements.
    pub qs: [u8; 16],
}

/// 8-bit symmetric quantization block (`Q8_0`, 32 elements / 34 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// 32 signed 8-bit quantized values.
    pub qs: [i8; 32],
}

/// 8-bit quantization block with sum (`Q8_1`, 32 elements / 36 bytes).
pub use flm_cpu_kernels::blocks::BlockQ8_1F16 as BlockQ8_1;

/// 2-bit non-linear quantization block (`IQ2_XXS`, 256 elements / 66 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ2_XXS {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// Packed grid indices and signs (64 bytes = 32 u16 words).
    pub qs: [u16; 32],
}

/// 2-bit non-linear quantization block (`IQ2_XS`, 256 elements / 74 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ2_XS {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// Packed grid indices and signs (64 bytes = 32 u16 words).
    pub qs: [u16; 32],
    /// 8 sub-block scales.
    pub scales: [u8; 8],
}

/// 2-bit non-linear quantization block (`IQ2_S`, 256 elements / 82 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ2_S {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// Low 8 bits of grid index and sign bits.
    pub qs: [u8; 64],
    /// High bits of grid index.
    pub qh: [u8; 8],
    /// 8 sub-block scales.
    pub scales: [u8; 8],
}

/// 3-bit non-linear quantization block (`IQ3_XXS`, 256 elements / 98 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ3_XXS {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// Packed grid indices (64 bytes) and signs/scales (32 bytes).
    pub qs: [u8; 96],
}

/// 3-bit non-linear quantization block (`IQ3_S`, 256 elements / 110 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ3_S {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// Low 8 bits of grid index.
    pub qs: [u8; 64],
    /// High bit of grid index.
    pub qh: [u8; 8],
    /// 32 sign bytes.
    pub signs: [u8; 32],
    /// 4 scale bytes.
    pub scales: [u8; 4],
}

/// 1-bit non-linear quantization block (`IQ1_S`, 256 elements / 50 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ1_S {
    /// IEEE 754 half-precision scale factor.
    pub d: u16,
    /// 32 grid indices.
    pub qs: [u8; 32],
    /// 8 sub-block scales and grid index high bits.
    pub qh: [u16; 8],
}

/// 1-bit non-linear quantization block (`IQ1_M`, 256 elements / 56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIQ1_M {
    /// 32 grid indices.
    pub qs: [u8; 32],
    /// High bits of grid indices.
    pub qh: [u8; 16],
    /// Packed sub-block scales and super-block scale.
    pub scales: [u8; 8],
}

impl BlockQ4_0 {
    /// Dequantize all 32 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 32]) {
        let d = f16_bits_to_f32(self.d);
        for j in 0..16 {
            let q = b_at(&self.qs, j);
            let x0 = i32::from(q & 0x0F) - 8;
            let x1 = i32::from(q >> 4) - 8;
            set_f32(out, j, i32_to_f32(x0) * d);
            set_f32(out, j + 16, i32_to_f32(x1) * d);
        }
    }
}

impl BlockQ4_1 {
    /// Dequantize all 32 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 32]) {
        let d = f16_bits_to_f32(self.d);
        let m = f16_bits_to_f32(self.m);
        for j in 0..16 {
            let q = b_at(&self.qs, j);
            let x0 = f32::from(q & 0x0F);
            let x1 = f32::from(q >> 4);
            set_f32(out, j, x0 * d + m);
            set_f32(out, j + 16, x1 * d + m);
        }
    }
}

impl BlockQ5_0 {
    /// Dequantize all 32 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 32]) {
        let d = f16_bits_to_f32(self.d);
        let qh = u32::from_le_bytes(self.qh);
        for j in 0..16 {
            let q = b_at(&self.qs, j);
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x0 = (u32::from(q & 0x0F) | xh_0).cast_signed() - 16;
            let x1 = (u32::from(q >> 4) | xh_1).cast_signed() - 16;
            set_f32(out, j, i32_to_f32(x0) * d);
            set_f32(out, j + 16, i32_to_f32(x1) * d);
        }
    }
}

impl BlockQ5_1 {
    /// Dequantize all 32 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 32]) {
        let d = f16_bits_to_f32(self.d);
        let m = f16_bits_to_f32(self.m);
        let qh = u32::from_le_bytes(self.qh);
        for j in 0..16 {
            let q = b_at(&self.qs, j);
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x0 = i32_to_f32((u32::from(q & 0x0F) | xh_0).cast_signed());
            let x1 = i32_to_f32((u32::from(q >> 4) | xh_1).cast_signed());
            set_f32(out, j, x0 * d + m);
            set_f32(out, j + 16, x1 * d + m);
        }
    }
}

impl BlockQ8_0 {
    /// Dequantize all 32 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 32]) {
        let d = f16_bits_to_f32(self.d);
        for (dst, &q) in out.iter_mut().zip(self.qs.iter()) {
            *dst = f32::from(q) * d;
        }
    }
}

impl BlockIQ2_XXS {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for ib32 in 0..8 {
            let q0 = u32::from(u16_at(&self.qs, ib32 * 4));
            let q1 = u32::from(u16_at(&self.qs, ib32 * 4 + 1));
            let q2 = u32::from(u16_at(&self.qs, ib32 * 4 + 2));
            let q3 = u32::from(u16_at(&self.qs, ib32 * 4 + 3));
            let aux32_0 = q0 | (q1 << 16);
            let aux32_1 = q2 | (q3 << 16);
            let scale_nib = (aux32_1 >> 28) as u8;
            let db = d * (0.5 + f32::from(scale_nib)) * 0.25;
            for l in 0..4 {
                let grid_idx = ((aux32_0 >> (8 * l)) & 0xFF) as usize;
                let sign_idx = ((aux32_1 >> (7 * l)) & 127) as usize;
                let signs = b_at(&KSIGNS_IQ2XS, sign_idx);
                for j in 0..8 {
                    let sign = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let grid_elem = grid_iq2_256(grid_idx, j);
                    set_f32(out, ib32 * 32 + l * 8 + j, db * grid_elem * sign);
                }
            }
        }
    }
}

impl BlockIQ2_XS {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for ib32 in 0..8 {
            let sc = b_at(&self.scales, ib32);
            let db0 = d * (0.5 + f32::from(sc & 0x0F)) * 0.25;
            let db1 = d * (0.5 + f32::from(sc >> 4)) * 0.25;
            for l in 0..4 {
                let dl = if l < 2 { db0 } else { db1 };
                let q = u16_at(&self.qs, 4 * ib32 + l);
                let grid_idx = usize::from(q & 511);
                let signs = b_at(&KSIGNS_IQ2XS, usize::from(q >> 9));
                for j in 0..8 {
                    let sign = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let grid_elem = grid_iq2_512(grid_idx, j);
                    set_f32(out, ib32 * 32 + l * 8 + j, dl * grid_elem * sign);
                }
            }
        }
    }
}

impl BlockIQ2_S {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for ib32 in 0..8 {
            let sc = b_at(&self.scales, ib32);
            let db0 = d * (0.5 + f32::from(sc & 0x0F)) * 0.25;
            let db1 = d * (0.5 + f32::from(sc >> 4)) * 0.25;
            let qh_b = usize::from(b_at(&self.qh, ib32));
            for l in 0..4 {
                let dl = if l < 2 { db0 } else { db1 };
                let grid_idx =
                    usize::from(b_at(&self.qs, ib32 * 4 + l)) | ((qh_b << (8 - 2 * l)) & 0x300);
                let signs = b_at(&self.qs, 32 + ib32 * 4 + l);
                for j in 0..8 {
                    let sign = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let grid_elem = grid_iq2_1024(grid_idx, j);
                    set_f32(out, ib32 * 32 + l * 8 + j, dl * grid_elem * sign);
                }
            }
        }
    }
}

impl BlockIQ3_XXS {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                b_at(&self.qs, 64 + ib32 * 4),
                b_at(&self.qs, 64 + ib32 * 4 + 1),
                b_at(&self.qs, 64 + ib32 * 4 + 2),
                b_at(&self.qs, 64 + ib32 * 4 + 3),
            ]);
            let scale_nib = (aux32 >> 28) as u8;
            let db = d * (0.5 + f32::from(scale_nib)) * 0.5;
            for l in 0..4 {
                let sign_idx = ((aux32 >> (7 * l)) & 127) as usize;
                let signs = b_at(&KSIGNS_IQ2XS, sign_idx);
                let grid1_idx = usize::from(b_at(&self.qs, ib32 * 8 + 2 * l));
                let grid2_idx = usize::from(b_at(&self.qs, ib32 * 8 + 2 * l + 1));
                for j in 0..4 {
                    let s0 = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let s1 = if (signs & (1 << (j + 4))) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    set_f32(
                        out,
                        ib32 * 32 + l * 8 + j,
                        db * grid_iq3_256(grid1_idx, j) * s0,
                    );
                    set_f32(
                        out,
                        ib32 * 32 + l * 8 + j + 4,
                        db * grid_iq3_256(grid2_idx, j) * s1,
                    );
                }
            }
        }
    }
}

impl BlockIQ3_S {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for p in 0..4 {
            let ib_base = p * 2;
            let scale_b = b_at(&self.scales, p);
            let db1 = d * (1.0 + 2.0 * f32::from(scale_b & 0x0F));
            let db2 = d * (1.0 + 2.0 * f32::from(scale_b >> 4));
            let qh0 = usize::from(b_at(&self.qh, p * 2));
            let qh1 = usize::from(b_at(&self.qh, p * 2 + 1));

            for l in 0..4 {
                let grid1_idx =
                    usize::from(b_at(&self.qs, ib_base * 8 + 2 * l)) | ((qh0 << (8 - 2 * l)) & 256);
                let grid2_idx = usize::from(b_at(&self.qs, ib_base * 8 + 2 * l + 1))
                    | ((qh0 << (7 - 2 * l)) & 256);
                let signs = b_at(&self.signs, ib_base * 4 + l);
                for j in 0..4 {
                    let s0 = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let s1 = if (signs & (1 << (j + 4))) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    set_f32(
                        out,
                        ib_base * 32 + l * 8 + j,
                        db1 * grid_iq3_512(grid1_idx, j) * s0,
                    );
                    set_f32(
                        out,
                        ib_base * 32 + l * 8 + j + 4,
                        db1 * grid_iq3_512(grid2_idx, j) * s1,
                    );
                }
            }
            let ib1 = ib_base + 1;
            for l in 0..4 {
                let grid1_idx =
                    usize::from(b_at(&self.qs, ib1 * 8 + 2 * l)) | ((qh1 << (8 - 2 * l)) & 256);
                let grid2_idx =
                    usize::from(b_at(&self.qs, ib1 * 8 + 2 * l + 1)) | ((qh1 << (7 - 2 * l)) & 256);
                let signs = b_at(&self.signs, ib1 * 4 + l);
                for j in 0..4 {
                    let s0 = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let s1 = if (signs & (1 << (j + 4))) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    set_f32(
                        out,
                        ib1 * 32 + l * 8 + j,
                        db2 * grid_iq3_512(grid1_idx, j) * s0,
                    );
                    set_f32(
                        out,
                        ib1 * 32 + l * 8 + j + 4,
                        db2 * grid_iq3_512(grid2_idx, j) * s1,
                    );
                }
            }
        }
    }
}

impl BlockIQ1_S {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let d = f16_bits_to_f32(self.d);
        for ib in 0..8 {
            let qh_ib = u16_at(&self.qh, ib);
            let dl = d * (2.0 * f32::from((qh_ib >> 12) & 7) + 1.0);
            let delta = if (qh_ib & 0x8000) != 0 { -0.125 } else { 0.125 };
            for l in 0..4 {
                let grid_idx = usize::from(b_at(&self.qs, ib * 4 + l))
                    | (usize::from((qh_ib >> (3 * l)) & 7) << 8);
                for j in 0..8 {
                    let grid_val = grid_iq1_2048(grid_idx, j);
                    set_f32(out, ib * 32 + l * 8 + j, dl * (grid_val + delta));
                }
            }
        }
    }
}

impl BlockIQ1_M {
    /// Dequantize all 256 elements into `out`.
    pub fn dequantize_into(&self, out: &mut [f32; 256]) {
        let sc0 = le_u16_at(&self.scales, 0);
        let sc1 = le_u16_at(&self.scales, 2);
        let sc2 = le_u16_at(&self.scales, 4);
        let sc3 = le_u16_at(&self.scales, 6);
        let sc_u16 = [sc0, sc1, sc2, sc3];
        let scale_u16 =
            (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        let d = f16_bits_to_f32(scale_u16);

        for ib in 0..8 {
            let sc_entry = u16_at(&sc_u16, ib >> 1);
            let shift = 6 * (ib & 1);
            let dl1 = d * (2.0 * f32::from((sc_entry >> shift) & 7) + 1.0);
            let dl2 = d * (2.0 * f32::from((sc_entry >> (shift + 3)) & 7) + 1.0);

            let qh0 = b_at(&self.qh, ib * 2);
            let qh1 = b_at(&self.qh, ib * 2 + 1);
            let qh0_u = usize::from(qh0);
            let qh1_u = usize::from(qh1);

            let idx0 = usize::from(b_at(&self.qs, ib * 4)) | ((qh0_u << 8) & 0x700);
            let idx1 = usize::from(b_at(&self.qs, ib * 4 + 1)) | ((qh0_u << 4) & 0x700);
            let idx2 = usize::from(b_at(&self.qs, ib * 4 + 2)) | ((qh1_u << 8) & 0x700);
            let idx3 = usize::from(b_at(&self.qs, ib * 4 + 3)) | ((qh1_u << 4) & 0x700);

            let delta0 = if (qh0 & 0x08) != 0 { -0.125 } else { 0.125 };
            let delta1 = if (qh0 & 0x80) != 0 { -0.125 } else { 0.125 };
            let delta2 = if (qh1 & 0x08) != 0 { -0.125 } else { 0.125 };
            let delta3 = if (qh1 & 0x80) != 0 { -0.125 } else { 0.125 };

            for j in 0..8 {
                set_f32(out, ib * 32 + j, dl1 * (grid_iq1_2048(idx0, j) + delta0));
                set_f32(
                    out,
                    ib * 32 + 8 + j,
                    dl1 * (grid_iq1_2048(idx1, j) + delta1),
                );
                set_f32(
                    out,
                    ib * 32 + 16 + j,
                    dl2 * (grid_iq1_2048(idx2, j) + delta2),
                );
                set_f32(
                    out,
                    ib * 32 + 24 + j,
                    dl2 * (grid_iq1_2048(idx3, j) + delta3),
                );
            }
        }
    }
}

const F64_SIGN_SHIFT: u32 = 63;
const F64_EXP_SHIFT: u32 = 52;
const F64_EXP_MASK: u64 = 0x7FF;
const F64_EXP_SPECIAL: u32 = 0x7FF;
const F64_FRAC_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
const F64_IMPLICIT_ONE: u64 = 1_u64 << F64_EXP_SHIFT;
const F64_TO_F32_FRAC_SHIFT: u32 = 29;
const F64_NORMAL_REM_MASK: u64 = (1_u64 << F64_TO_F32_FRAC_SHIFT) - 1;
const F64_NORMAL_HALF_BIT: u64 = 1_u64 << (F64_TO_F32_FRAC_SHIFT - 1);
const F64_EXP_MAX_F32_NORMAL: u32 = 1150;
const F64_EXP_MIN_F32_NORMAL: u32 = 897;
const F64_EXP_MIN_F32_SUBNORMAL_ROUND: u32 = 873;
const F64_TO_F32_BIAS_DIFF: u32 = 896;
const F64_SUBNORMAL_SHIFT_BASE: u32 = 926;

const F32_SIGN_SHIFT: u32 = 31;
const F32_EXP_SHIFT: u32 = 23;
const F32_EXP_BIAS: u32 = 127;
const F32_EXP_INF_BITS: u32 = 0x7F80_0000;
const F32_QNAN_BIT: u32 = 0x0040_0000;
const F32_FRAC_MASK: u32 = 0x007F_FFFF;
const I64_SIGN_MAX_BIT: u32 = 63;

#[inline]
const fn u64_low_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, _, _, _, _] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Convert IEEE-754 binary64 raw bits into `f32` using exact round-to-nearest-even (`L174.A.2`).
#[inline]
#[must_use]
pub const fn f64_bits_to_f32(bits: u64) -> f32 {
    let sign = u64_low_u32(bits >> F64_SIGN_SHIFT) << F32_SIGN_SHIFT;
    let exp64 = u64_low_u32((bits >> F64_EXP_SHIFT) & F64_EXP_MASK);
    let frac64 = bits & F64_FRAC_MASK;

    if exp64 == F64_EXP_SPECIAL {
        if frac64 == 0 {
            return f32::from_bits(sign | F32_EXP_INF_BITS);
        }
        let payload = (u64_low_u32(frac64 >> F64_TO_F32_FRAC_SHIFT) | F32_QNAN_BIT) & F32_FRAC_MASK;
        return f32::from_bits(sign | F32_EXP_INF_BITS | payload);
    }

    if exp64 > F64_EXP_MAX_F32_NORMAL {
        return f32::from_bits(sign | F32_EXP_INF_BITS);
    }

    if exp64 >= F64_EXP_MIN_F32_NORMAL {
        let exp32 = exp64 - F64_TO_F32_BIAS_DIFF;
        let mant23 = u64_low_u32(frac64 >> F64_TO_F32_FRAC_SHIFT);
        let rem = frac64 & F64_NORMAL_REM_MASK;
        let round_up =
            rem > F64_NORMAL_HALF_BIT || (rem == F64_NORMAL_HALF_BIT && (mant23 & 1) != 0);
        let packed = ((exp32 << F32_EXP_SHIFT) | mant23) + if round_up { 1 } else { 0 };
        return f32::from_bits(sign | packed);
    }

    if exp64 >= F64_EXP_MIN_F32_SUBNORMAL_ROUND {
        let sig53 = F64_IMPLICIT_ONE | frac64;
        let shift = F64_SUBNORMAL_SHIFT_BASE - exp64;
        let mant_sub = u64_low_u32(sig53 >> shift);
        let half = 1_u64 << (shift - 1);
        let rem = sig53 & ((1_u64 << shift) - 1);
        let round_up = rem > half || (rem == half && (mant_sub & 1) != 0);
        return f32::from_bits(sign | (mant_sub + if round_up { 1 } else { 0 }));
    }

    f32::from_bits(sign)
}

/// Convert signed 64-bit integer `val` into `f32` using exact IEEE-754 round-to-nearest-even (`L174.A.2`).
#[inline]
#[must_use]
pub const fn i64_to_f32(val: i64) -> f32 {
    if val == 0 {
        return 0.0_f32;
    }
    let sign = if val < 0 { 1_u32 << F32_SIGN_SHIFT } else { 0 };
    let mag = val.unsigned_abs();
    let e = I64_SIGN_MAX_BIT - mag.leading_zeros();
    let exp32 = F32_EXP_BIAS + e;

    if e <= F32_EXP_SHIFT {
        let mant23 = (u64_low_u32(mag) << (F32_EXP_SHIFT - e)) & F32_FRAC_MASK;
        return f32::from_bits(sign | (exp32 << F32_EXP_SHIFT) | mant23);
    }

    let shift = e - F32_EXP_SHIFT;
    let mant23 = u64_low_u32(mag >> shift) & F32_FRAC_MASK;
    let half = 1_u64 << (shift - 1);
    let rem = mag & ((1_u64 << shift) - 1);
    let round_up = rem > half || (rem == half && (mant23 & 1) != 0);
    let packed = ((exp32 << F32_EXP_SHIFT) | mant23) + if round_up { 1 } else { 0 };
    f32::from_bits(sign | packed)
}
