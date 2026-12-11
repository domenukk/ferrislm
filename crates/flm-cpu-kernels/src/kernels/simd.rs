//! Portable SIMD building blocks shared by every quantized CPU kernel (`L180.B`).
//!
//! Everything here is safe [`wide`] code. [`IntDot::run_tile`] hoists the runtime-verified
//! `#[target_feature(...)]` attribute of [`Avx2Dot`], [`AvxVnniDot`], [`Avx512VnniDot`],
//! [`Sdot`], and [`I8mm`] onto the outer tile loop so LLVM keeps activation registers live across
//! every block of a tile without ABI call spills.
#![forbid(unsafe_code)]

use wide::{bytemuck::cast, i8x16, i16x16, i32x4, i32x8, u8x16};

use crate::{
    kernels::{
        arm_dotprod::Sdot,
        arm_int_dot::I8mm,
        x86_int_dot::{Avx2Dot, Avx512VnniDot, AvxVnniDot},
    },
    tier::CpuKernelTier,
};

/// 32 signed bytes as two 128-bit vectors.
pub(crate) type I8x32 = [i8x16; 2];

/// Mask selecting one 4-bit code in each byte.
const NIBBLE_MASK: u8 = 0x0F;
/// Bit width of one 4-bit code.
const NIBBLE_BITS: u32 = 4;

/// Load 32 signed bytes.
#[inline]
pub(crate) fn load_i8x32(bytes: &[i8; 32]) -> I8x32 {
    cast(*bytes)
}

/// Load 32 unsigned bytes.
#[inline]
pub(crate) fn load_u8x32(bytes: &[u8; 32]) -> [u8x16; 2] {
    cast(*bytes)
}

/// Split packed bytes into their low and high nibbles (codes `0..=15`).
#[inline]
pub(crate) fn split_nibbles(bytes: u8x16) -> (i8x16, i8x16) {
    let mask = u8x16::splat(NIBBLE_MASK);
    (
        cast(bytes & mask),
        cast(bytes.unbounded_shr_scalar(NIBBLE_BITS) & mask),
    )
}

/// Unpack four packed words (eight nibbles each, low nibble first, little-endian bytes) into
/// 32 codes in element order; matches [`crate::kernels::neon::unpack_nibbles_32`].
#[inline]
pub(crate) fn unpack_nibble_words(words: [u32; 4]) -> I8x32 {
    let bytes: u8x16 = cast(words.map(u32::to_le));
    let mask = u8x16::splat(NIBBLE_MASK);
    let lo = bytes & mask;
    let hi = bytes.unbounded_shr_scalar(NIBBLE_BITS) & mask;
    [
        cast(u8x16::unpack_low(lo, hi)),
        cast(u8x16::unpack_high(lo, hi)),
    ]
}

/// The first four packed words of `words`, zero-padded when shorter.
#[inline]
pub(crate) fn first_words(words: &[u32]) -> [u32; 4] {
    if let Some(&w) = words.first_chunk::<4>() {
        return w;
    }
    let mut padded = [0u32; 4];
    for (dst, &src) in padded.iter_mut().zip(words) {
        *dst = src;
    }
    padded
}

/// Horizontal sums of four accumulators: `[Σa, Σb, Σc, Σd]`.
#[inline]
pub(crate) fn reduce4(a: i32x4, b: i32x4, c: i32x4, d: i32x4) -> i32x4 {
    i32x4::new([
        a.reduce_add(),
        b.reduce_add(),
        c.reduce_add(),
        d.reduce_add(),
    ])
}

/// Add the low and high halves of an 8-lane vector.
#[inline]
fn fold_halves(v: i32x8) -> i32x4 {
    let [lo, hi]: [i32x4; 2] = cast(v);
    lo + hi
}

/// Add adjacent lane pairs: `[v0 + v1, v2 + v3, v4 + v5, v6 + v7]`.
#[inline]
const fn fold_pairs(v: i32x8) -> i32x4 {
    let [v0, v1, v2, v3, v4, v5, v6, v7] = v.to_array();
    i32x4::new([
        v0.wrapping_add(v1),
        v2.wrapping_add(v3),
        v4.wrapping_add(v5),
        v6.wrapping_add(v7),
    ])
}

/// `i16` multipliers that turn [`i16x16::dot`] into a widening pairwise sum.
#[inline]
const fn ones_i16() -> i16x16 {
    i16x16::splat(1)
}

/// Integer dot-product strategy shared by every quantized kernel.
///
/// All results are exact `i32` sums, so every strategy is bit-identical to the scalar reference.
pub(crate) trait IntDot: Copy {
    /// Execute a whole-tile kernel `f(self)` inside one `#[target_feature]` scope so LLVM inlines
    /// every SIMD op across the outer block/token loop without ABI register spills (`L180.B`).
    #[inline]
    fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
        f(self)
    }

    /// Lane-wise 4-byte dot product: `acc[j] + Σ_{k<4} a[4j + k] · b[4j + k]`.
    fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4;

    /// Partial sums of a 32-element signed dot product; the lanes add up to `Σ a · b`.
    #[inline]
    fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let [a0, a1] = a;
        let [b0, b1] = b;
        self.dot4(self.dot4(acc, a0, b0), a1, b1)
    }

    /// Four per-row 32-byte signed dot products `[rows[0] · q, rows[1] · q, rows[2] · q, rows[3] · q]`.
    #[inline]
    fn dot32_rows4(self, rows: &[I8x32; 4], q: I8x32) -> i32x4 {
        let [r0, r1, r2, r3] = *rows;
        let z = i32x4::ZERO;
        reduce4(
            self.dot32(z, r0, q),
            self.dot32(z, r1, q),
            self.dot32(z, r2, q),
            self.dot32(z, r3, q),
        )
    }

    /// Eight per-row dots of one interleaved `Q4_0x8` block.
    ///
    /// `cols[j]` holds column group `j` (4 columns) of rows `0..4` and `4..8` as 4-bit codes
    /// (`0..=15`); `acts[j]` broadcasts the matching four activation bytes to every row.
    #[inline]
    fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let mut lo = i32x4::ZERO;
        let mut hi = i32x4::ZERO;
        for (&(w03, w47), &a) in cols.iter().zip(acts) {
            lo = self.dot4(lo, w03, a);
            hi = self.dot4(hi, w47, a);
        }
        cast([lo, hi])
    }
}

/// Plain `wide` strategy: `i8 × i8 → i16` widening multiplies and `i16 → i32` pairwise sums.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Portable;

impl IntDot for Portable {
    #[inline]
    fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
        acc + fold_pairs(a.widening_mul(b).dot(ones_i16()))
    }

    #[inline]
    fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let [a0, a1] = a;
        let [b0, b1] = b;
        let ones = ones_i16();
        acc + fold_halves(a0.widening_mul(b0).dot(ones) + a1.widening_mul(b1).dot(ones))
    }

    #[inline]
    fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let mut s03 = i16x16::ZERO;
        let mut s47 = i16x16::ZERO;
        for (&(w03, w47), &a) in cols.iter().zip(acts) {
            s03 += w03.widening_mul(a);
            s47 += w47.widening_mul(a);
        }
        let ones = ones_i16();
        cast([fold_pairs(s03.dot(ones)), fold_pairs(s47.dot(ones))])
    }
}

/// The fastest [`IntDot`] strategy available for a kernel tier on the host CPU.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BestDot {
    /// Portable `wide` strategy (every target).
    Portable(Portable),
    /// `x86_64` `AVX2+FMA` 256-bit `vpmaddwd` strategy.
    Avx2(Avx2Dot),
    /// `x86_64` `AVX-VNNI` `{vex} vpdpbusd` strategy.
    AvxVnni(AvxVnniDot),
    /// `x86_64` `AVX-512 VNNI` `vpdpbusd` strategy.
    Avx512Vnni(Avx512VnniDot),
    /// ARMv8.2 `sdot` strategy (`AArch64` with `FEAT_DotProd`).
    Sdot(Sdot),
    /// ARMv8.6 `smmla` / `usmmla` strategy (`AArch64` with `FEAT_I8MM`).
    I8mm(I8mm),
}

impl BestDot {
    /// Pick the strategy for `tier` once the host CPU is verified to implement its ISA.
    #[inline]
    pub(crate) fn for_tier(tier: CpuKernelTier) -> Self {
        match tier {
            CpuKernelTier::NeonI8mm => I8mm::detect().map_or_else(
                || Sdot::detect().map_or(Self::Portable(Portable), Self::Sdot),
                Self::I8mm,
            ),
            CpuKernelTier::NeonDotprod => {
                Sdot::detect().map_or(Self::Portable(Portable), Self::Sdot)
            }
            CpuKernelTier::Avx2Fma | CpuKernelTier::Avx512 => {
                Avx2Dot::detect().map_or(Self::Portable(Portable), Self::Avx2)
            }
            CpuKernelTier::AvxVnni => AvxVnniDot::detect().map_or_else(
                || Avx2Dot::detect().map_or(Self::Portable(Portable), Self::Avx2),
                Self::AvxVnni,
            ),
            CpuKernelTier::Avx512Vnni => Avx512VnniDot::detect().map_or_else(
                || Avx2Dot::detect().map_or(Self::Portable(Portable), Self::Avx2),
                Self::Avx512Vnni,
            ),
            CpuKernelTier::Scalar => Self::Portable(Portable),
        }
    }
}

/// Evaluate `$body` inside a whole-tile `#[target_feature]` scope with `$dot` bound to the fastest
/// [`IntDot`] for `$tier`; monomorphized once per strategy so inner loops never branch or spill.
macro_rules! with_int_dot {
    ($tier:expr, | $dot:ident | $body:expr) => {
        match $crate::kernels::simd::BestDot::for_tier($tier) {
            $crate::kernels::simd::BestDot::Portable($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
            $crate::kernels::simd::BestDot::Avx2($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
            $crate::kernels::simd::BestDot::AvxVnni($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
            $crate::kernels::simd::BestDot::Avx512Vnni($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
            $crate::kernels::simd::BestDot::Sdot($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
            $crate::kernels::simd::BestDot::I8mm($dot) => {
                $crate::kernels::simd::IntDot::run_tile($dot, |$dot| $body)
            }
        }
    };
}
pub(crate) use with_int_dot;

#[cfg(test)]
mod tests {
    use super::{BestDot, I8x32, IntDot, Portable, load_i8x32, unpack_nibble_words};
    use crate::{
        kernels::arm_int_dot::{smmla_2x8x2_reference, usmmla_2x8x2_reference},
        tier::CpuKernelTier,
    };

    fn bytes(seed: u8) -> [i8; 32] {
        std::array::from_fn(|i| {
            let v = match u8::try_from(i) {
                Ok(idx) => idx.wrapping_mul(37).wrapping_add(seed),
                Err(err) => panic!("index out of u8 range: {err}"),
            };
            v.cast_signed()
        })
    }

    fn scalar_dot(a: &[i8; 32], b: &[i8; 32]) -> i32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum()
    }

    fn check<D: IntDot>(dot: D) {
        dot.run_tile(|dot| {
            for seed in [0u8, 1, 128, 255] {
                let (a, b) = (bytes(seed), bytes(seed.wrapping_add(91)));
                let (av, bv): (I8x32, I8x32) = (load_i8x32(&a), load_i8x32(&b));
                let got = dot.dot32(wide::i32x4::ZERO, av, bv).reduce_add();
                assert_eq!(got, scalar_dot(&a, &b), "seed {seed}");

                let r0 = bytes(seed.wrapping_add(3));
                let r1 = bytes(seed.wrapping_add(17));
                let r2 = bytes(seed.wrapping_add(43));
                let r3 = bytes(seed.wrapping_add(89));
                let rows = [
                    load_i8x32(&r0),
                    load_i8x32(&r1),
                    load_i8x32(&r2),
                    load_i8x32(&r3),
                ];
                let got4 = dot.dot32_rows4(&rows, bv).to_array();
                assert_eq!(
                    got4,
                    [
                        scalar_dot(&r0, &b),
                        scalar_dot(&r1, &b),
                        scalar_dot(&r2, &b),
                        scalar_dot(&r3, &b),
                    ],
                    "rows4 seed {seed}"
                );
            }
            let extremes = [i8::MIN; 32];
            let ev = load_i8x32(&extremes);
            assert_eq!(
                dot.dot32(wide::i32x4::ZERO, ev, ev).reduce_add(),
                32 * 128 * 128
            );
            assert_eq!(
                dot.dot32_rows4(&[ev, ev, ev, ev], ev).to_array(),
                [32 * 128 * 128; 4]
            );
        });
    }

    #[test]
    fn every_strategy_matches_scalar_dot() {
        check(Portable);
        for tier in crate::supported_tiers() {
            match BestDot::for_tier(tier) {
                BestDot::Portable(d) => check(d),
                BestDot::Avx2(d) => check(d),
                BestDot::AvxVnni(d) => check(d),
                BestDot::Avx512Vnni(d) => check(d),
                BestDot::Sdot(d) => check(d),
                BestDot::I8mm(d) => check(d),
            }
        }
        assert!(matches!(
            BestDot::for_tier(CpuKernelTier::Scalar),
            BestDot::Portable(_)
        ));
    }

    #[test]
    fn arm_i8mm_2x8x2_packing_matches_scalar_rows4_and_rows8() {
        let r0 = bytes(11);
        let r1 = bytes(29);
        let q = bytes(73);
        let [r0_a, r0_b, r0_c, r0_d]: [[i8; 8]; 4] = bytemuck::cast(r0);
        let [r1_a, r1_b, r1_c, r1_d]: [[i8; 8]; 4] = bytemuck::cast(r1);
        let [q_a, q_b, q_c, q_d]: [[i8; 8]; 4] = bytemuck::cast(q);
        let pack16 = |lo: [i8; 8], hi: [i8; 8]| -> [i8; 16] { bytemuck::cast([lo, hi]) };
        let s0 = smmla_2x8x2_reference([0; 4], pack16(r0_a, r1_a), pack16(q_a, q_a));
        let s1 = smmla_2x8x2_reference(s0, pack16(r0_b, r1_b), pack16(q_b, q_b));
        let s2 = smmla_2x8x2_reference(s1, pack16(r0_c, r1_c), pack16(q_c, q_c));
        let acc_01 = smmla_2x8x2_reference(s2, pack16(r0_d, r1_d), pack16(q_d, q_d));
        assert_eq!(acc_01[0], scalar_dot(&r0, &q));
        assert_eq!(acc_01[2], scalar_dot(&r1, &q));

        let u_row0 = [3u8, 15, 7, 0, 12, 9, 4, 1];
        let u_row1 = [14u8, 2, 8, 11, 5, 6, 10, 13];
        let a_u: [u8; 16] = bytemuck::cast([u_row0, u_row1]);
        let b_s = pack16(q_a, q_a);
        let us = usmmla_2x8x2_reference([0; 4], a_u, b_s);
        let exp0: i32 = u_row0
            .iter()
            .zip(&q_a)
            .map(|(&u, &x)| i32::from(u) * i32::from(x))
            .sum();
        let exp1: i32 = u_row1
            .iter()
            .zip(&q_a)
            .map(|(&u, &x)| i32::from(u) * i32::from(x))
            .sum();
        assert_eq!(us[0], exp0);
        assert_eq!(us[2], exp1);
    }

    #[test]
    fn unpack_nibble_words_matches_scalar_layout() {
        let words = [0x7654_3210_u32, 0xFEDC_BA98, 0x0F1E_2D3C, 0x8899_AABB];
        let mut packed = [0u8; 32];
        for (i, slot) in packed.iter_mut().enumerate() {
            let nib = crate::kernels::neon::unpack_nibbles_32(&words);
            *slot = match nib.get(i) {
                Some(v) => v.cast_unsigned(),
                None => 0,
            };
        }
        let got: [i8; 32] = bytemuck::cast(unpack_nibble_words(words));
        assert_eq!(got.map(i8::cast_unsigned), packed);
    }
}
