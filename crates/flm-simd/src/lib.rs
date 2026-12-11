#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

/// Runtime backend detection and dispatch: portable scalar reference and [`wide`] SIMD vector backend.
pub mod backend {
    use std::sync::OnceLock;

    /// Name reported for the portable scalar backend.
    const NAME_SCALAR: &str = "scalar";

    /// Name reported for the portable `wide` SIMD backend.
    const NAME_WIDE: &str = "wide";

    /// Cached result of [`SimdBackend::detect`].
    static ACTIVE: OnceLock<SimdBackend> = OnceLock::new();

    /// A concrete implementation of the crate's kernels: the canonical 4-bit group
    /// dot product and the [`crate::bytes`] scan primitives.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum SimdBackend {
        /// Portable scalar implementation; the definition of the canonical order.
        Scalar,
        /// Portable `wide` SIMD implementation.
        Wide,
    }

    impl SimdBackend {
        /// Every backend this build contains, narrowest first.
        #[must_use]
        pub const fn compiled() -> &'static [Self] {
            &[Self::Scalar, Self::Wide]
        }

        /// Stable identifier for logs, banners and benchmark reports.
        #[must_use]
        pub const fn name(self) -> &'static str {
            match self {
                Self::Scalar => NAME_SCALAR,
                Self::Wide => NAME_WIDE,
            }
        }

        /// Whether the current CPU can execute this backend.
        #[must_use]
        pub const fn is_available(self) -> bool {
            match self {
                Self::Scalar | Self::Wide => true,
            }
        }

        /// Select the widest backend this CPU supports.
        #[must_use]
        pub const fn detect() -> Self {
            Self::Wide
        }

        /// Dot product of `x` with the 4-bit weights packed in `packed`, on this backend.
        #[must_use]
        pub fn group_dot_u4(self, x: &[f32], packed: &[u32]) -> f32 {
            match self {
                Self::Scalar => crate::scalar::group_dot_u4(x, packed),
                Self::Wide => crate::vector::group_dot_u4(x, packed),
            }
        }

        /// Simultaneous 4-row dot product of `x` with 4 rows of 4-bit weights (`w0`, `w1`, `w2`, `w3`).
        #[must_use]
        pub fn group_dot_u4_x4(
            self,
            x: &[f32],
            w0: &[u32],
            w1: &[u32],
            w2: &[u32],
            w3: &[u32],
        ) -> [f32; 4] {
            match self {
                Self::Scalar => crate::scalar::group_dot_u4_x4(x, w0, w1, w2, w3),
                Self::Wide => crate::vector::group_dot_u4_x4(x, w0, w1, w2, w3),
            }
        }

        /// Write all start indices in `haystack` where slice matches `needle` into `out`, reusing `out`'s buffer (`L152.C.3`).
        pub fn find_ngram_matches_u32_into(
            self,
            haystack: &[u32],
            needle: &[u32],
            out: &mut Vec<usize>,
        ) {
            match self {
                Self::Scalar => crate::scalar::find_ngram_matches_u32_into(haystack, needle, out),
                Self::Wide => crate::vector::find_ngram_matches_u32_into(haystack, needle, out),
            }
        }

        /// Find all start indices in `haystack` where slice matches `needle`, on this backend (`L152.C.3`).
        #[must_use]
        pub fn find_ngram_matches_u32(self, haystack: &[u32], needle: &[u32]) -> Vec<usize> {
            match self {
                Self::Scalar => crate::scalar::find_ngram_matches_u32(haystack, needle),
                Self::Wide => crate::vector::find_ngram_matches_u32(haystack, needle),
            }
        }
    }

    /// The backend selected for this process, detected once on first use.
    #[must_use]
    pub fn active_backend() -> SimdBackend {
        *ACTIVE.get_or_init(SimdBackend::detect)
    }

    /// Dot product of `x` with the 4-bit weights packed in `packed`, on [`active_backend`].
    #[inline]
    #[must_use]
    pub fn group_dot_u4(x: &[f32], packed: &[u32]) -> f32 {
        active_backend().group_dot_u4(x, packed)
    }

    /// Simultaneous 4-row dot product of `x` with 4 rows of 4-bit weights on [`active_backend`].
    #[inline]
    #[must_use]
    pub fn group_dot_u4_x4(x: &[f32], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [f32; 4] {
        active_backend().group_dot_u4_x4(x, w0, w1, w2, w3)
    }

    /// Write all start indices in `haystack` where slice matches `needle` into `out` on [`active_backend`] (`L152.C.3`).
    #[inline]
    pub fn find_ngram_matches_u32_into(haystack: &[u32], needle: &[u32], out: &mut Vec<usize>) {
        active_backend().find_ngram_matches_u32_into(haystack, needle, out);
    }

    /// Find all start indices in `haystack` where slice matches `needle`, on [`active_backend`] (`L152.C.3`).
    #[inline]
    #[must_use]
    pub fn find_ngram_matches_u32(haystack: &[u32], needle: &[u32]) -> Vec<usize> {
        active_backend().find_ngram_matches_u32(haystack, needle)
    }
}

pub use backend::{find_ngram_matches_u32, find_ngram_matches_u32_into};

/// Byte classification and scanning primitives for the pre-tokenizer.
pub mod bytes;

/// The canonical accumulation layout every backend reproduces bit-for-bit.
///
/// Backends differ in how many lanes they evaluate per instruction, never in how
/// partial sums are grouped. Keeping the grouping identical is what lets the parity
/// tests assert *bitwise* equality instead of a tolerance, and what makes a decode
/// reproducible across hosts with different instruction sets.
pub mod layout {
    use wide::{f32x8, i32x8, u32x8};

    /// Number of independent `f32` accumulator lanes.
    pub const LANES: usize = 8;

    /// Number of 4-bit nibbles packed into one `u32` word.
    pub const NIBBLES_PER_WORD: usize = 8;

    /// Bit mask selecting a single nibble, at the width of the byte it lives in.
    pub const NIBBLE_MASK: u8 = 0x0F;

    /// Bits occupied by one nibble.
    pub const NIBBLE_BITS: u32 = 4;

    /// Packed words consumed per vectorised block.
    pub const WORDS_PER_BLOCK: usize = 2;

    /// Activation elements consumed per vectorised block.
    pub const BLOCK_ELEMS: usize = LANES * WORDS_PER_BLOCK;

    /// Per-lane right-shift amounts extracting nibble `0..8` from a broadcast `u32` word.
    const LANE_SHIFTS: u32x8 = u32x8::new([0, 4, 8, 12, 16, 20, 24, 28]);

    /// Broadcast mask isolating the low 4-bit nibble in each 32-bit lane.
    const LANE_NIBBLE_MASK: u32x8 = u32x8::splat(NIBBLE_MASK as u32);

    /// Unpack one packed word into its eight nibble magnitudes, LSB-first.
    #[inline]
    #[must_use]
    pub fn unpack_word(word: u32) -> [f32; NIBBLES_PER_WORD] {
        let mut nibbles = [0.0f32; NIBBLES_PER_WORD];
        let mut rest = word;
        for nibble in &mut nibbles {
            let [low_byte, ..] = rest.to_le_bytes();
            *nibble = f32::from(low_byte & NIBBLE_MASK);
            rest >>= NIBBLE_BITS;
        }
        nibbles
    }

    /// Unpack a single 32-bit word containing 8 4-bit unsigned nibbles (`0..=15`) into an 8-lane [`i32x8`], LSB-first.
    #[inline]
    #[must_use]
    pub fn unpack_word_i32x8(word: u32) -> i32x8 {
        let shifted = u32x8::splat(word).unbounded_shr(LANE_SHIFTS) & LANE_NIBBLE_MASK;
        bytemuck::cast(shifted)
    }

    /// Unpack a single 32-bit word containing 8 4-bit nibbles into an 8-lane [`f32x8`] vector, LSB-first.
    #[inline]
    #[must_use]
    pub fn unpack_word_f32x8(word: u32) -> f32x8 {
        unpack_word_i32x8(word).round_float()
    }

    /// Reduce the eight lane accumulators in the canonical pairwise order.
    #[inline]
    #[must_use]
    pub fn reduce_lanes(lanes: [f32; LANES]) -> f32 {
        let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
        ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
    }

    /// Reduce an [`f32x8`] accumulator vector using [`reduce_lanes`]'s canonical pairwise order.
    #[inline]
    #[must_use]
    pub fn reduce_lanes_f32x8(lanes: f32x8) -> f32 {
        reduce_lanes(lanes.to_array())
    }

    /// Accumulate the elements left over after whole blocks, sequentially.
    #[inline]
    #[must_use]
    pub fn tail_dot(reduced: f32, x_rest: &[f32], packed_rest: &[u32]) -> f32 {
        let mut sum = reduced;
        for (x_chunk, &word) in x_rest.chunks(LANES).zip(packed_rest) {
            for (&value, nibble) in x_chunk.iter().zip(unpack_word(word)) {
                sum += value * nibble;
            }
        }
        sum
    }

    #[cfg(test)]
    mod tests {
        use super::{LANES, reduce_lanes, unpack_word};
        use crate::{
            Int8DotIsa, SimdBackend, dot_f32, dot_i8, find_ngram_matches_u32, group_dot_u4,
            group_dot_u4_x4,
        };

        fn bits(values: [f32; 8]) -> [u32; 8] {
            values.map(f32::to_bits)
        }

        #[test]
        fn unpack_word_is_lsb_first() {
            assert_eq!(
                bits(unpack_word(0x7654_3210)),
                bits([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
            );
            assert_eq!(
                bits(unpack_word(0xFEDC_BA98)),
                bits([8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
            );
        }

        #[test]
        fn reduce_lanes_uses_the_canonical_tree() {
            let lanes = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            assert_eq!(lanes.len(), LANES);
            let expected = ((1.0f32 + 2.0) + (3.0 + 4.0)) + ((5.0 + 6.0) + (7.0 + 8.0));
            assert_eq!(reduce_lanes(lanes).to_bits(), expected.to_bits());
        }

        #[test]
        fn group_dot_u4_and_x4_handle_ragged_lengths() {
            let x_full: [f32; 32] = core::array::from_fn(|i| {
                let idx = u16::try_from(i).expect("index < 32 fits in u16");
                f32::from(idx) * 0.5 + 1.0
            });
            let w0 = [0x7654_3210u32, 0xFEDC_BA98, 0x1357_9BDF, 0x2468_ACE0];
            let w1 = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
            let w2 = [0x9999_AAAAu32, 0xBBBB_CCCC, 0xDDDD_EEEE, 0xFFFF_1234];
            let w3 = [0x1234_5678u32, 0x9ABC_DEF1, 0x2345_6789, 0xABCD_EF12];

            for len in [5usize, 12, 19, 28] {
                let x = x_full.get(..len).unwrap_or(&[]);
                let words_needed = len.div_ceil(LANES);
                let packed0 = w0.get(..words_needed).unwrap_or(&[]);
                let packed1 = w1.get(..words_needed).unwrap_or(&[]);
                let packed2 = w2.get(..words_needed).unwrap_or(&[]);
                let packed3 = w3.get(..words_needed).unwrap_or(&[]);

                let scalar_single = SimdBackend::Scalar.group_dot_u4(x, packed0);
                let wide_single = SimdBackend::Wide.group_dot_u4(x, packed0);
                assert_eq!(
                    scalar_single.to_bits(),
                    wide_single.to_bits(),
                    "single-row parity failed at ragged len={len}"
                );
                assert_eq!(
                    group_dot_u4(x, packed0).to_bits(),
                    scalar_single.to_bits(),
                    "dispatched group_dot_u4 failed at ragged len={len}"
                );

                // Also verify when `packed` has full even length (4 words) so `word_blocks.remainder()` would have been empty.
                let scalar_even_packed = SimdBackend::Scalar.group_dot_u4(x, &w0);
                let wide_even_packed = SimdBackend::Wide.group_dot_u4(x, &w0);
                assert_eq!(
                    scalar_even_packed.to_bits(),
                    scalar_single.to_bits(),
                    "even-packed scalar tail dropped elements at len={len}"
                );
                assert_eq!(
                    wide_even_packed.to_bits(),
                    scalar_single.to_bits(),
                    "even-packed wide tail dropped elements at len={len}"
                );

                // Ensure the trailing element at `len - 1` actually contributed to the sum.
                let prefix = x_full.get(..len - 1).unwrap_or(&[]);
                let prefix_dot = SimdBackend::Scalar.group_dot_u4(prefix, &w0);
                assert!(
                    (scalar_single - prefix_dot).abs() > 0.0,
                    "last ragged element at len={len} must contribute to dot product"
                );

                let scalar_x4 =
                    SimdBackend::Scalar.group_dot_u4_x4(x, packed0, packed1, packed2, packed3);
                let wide_x4 =
                    SimdBackend::Wide.group_dot_u4_x4(x, packed0, packed1, packed2, packed3);
                let wide_x4_even = SimdBackend::Wide.group_dot_u4_x4(x, &w0, &w1, &w2, &w3);
                let dispatched_x4 = group_dot_u4_x4(x, &w0, &w1, &w2, &w3);
                assert_eq!(
                    scalar_x4.map(f32::to_bits),
                    wide_x4.map(f32::to_bits),
                    "x4 parity failed at ragged len={len}"
                );
                assert_eq!(
                    scalar_x4.map(f32::to_bits),
                    wide_x4_even.map(f32::to_bits),
                    "x4 even-packed parity failed at ragged len={len}"
                );
                assert_eq!(
                    scalar_x4.map(f32::to_bits),
                    dispatched_x4.map(f32::to_bits),
                    "dispatched x4 parity failed at ragged len={len}"
                );
            }
        }

        #[test]
        fn dot_f32_and_dot_i8_cover_ragged_and_aligned_slices() {
            let a_f32 = [
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ];
            let b_f32 = [
                0.5f32, 1.5, -1.0, 2.0, 0.25, 4.0, -0.5, 1.0, 2.0, 3.0, -2.0, 0.5,
            ];
            let expected_f32 = ((1.0f32 * 0.5 + 2.0 * 1.5) + (-3.0 + 4.0 * 2.0))
                + ((5.0 * 0.25 + 6.0 * 4.0) + (7.0 * -0.5 + 8.0 * 1.0))
                + 9.0 * 2.0
                + 10.0 * 3.0
                + 11.0 * -2.0
                + 12.0 * 0.5;
            assert_eq!(dot_f32(&a_f32, &b_f32).to_bits(), expected_f32.to_bits());
            assert_eq!(dot_f32(&[], &[]).to_bits(), 0.0f32.to_bits());

            let a_i8: [i8; 19] = [
                1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17, -18, 19,
            ];
            let b_i8: [i8; 19] = [
                2, 3, -1, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15, 16, -17, 18, 2,
            ];
            let expected_i8: i32 = a_i8.iter().zip(b_i8.iter()).fold(0i32, |acc, (&x, &y)| {
                acc.wrapping_add(i32::from(x) * i32::from(y))
            });
            assert_eq!(dot_i8(&a_i8, &b_i8), expected_i8);
            for &isa in Int8DotIsa::all_variants() {
                assert_eq!(isa.dot_i8(&a_i8, &b_i8), expected_i8);
            }
        }

        #[test]
        fn find_ngram_matches_u32_parity_across_backends() {
            let haystack: [u32; 22] = [
                10, 20, 30, 40, 10, 20, 30, 50, 10, 20, 30, 60, 70, 80, 10, 20, 30, 90, 10, 20, 30,
                100,
            ];
            let needle = [10u32, 20, 30];
            let expected = vec![0, 4, 8, 14, 18];
            assert_eq!(
                SimdBackend::Scalar.find_ngram_matches_u32(&haystack, &needle),
                expected
            );
            assert_eq!(
                SimdBackend::Wide.find_ngram_matches_u32(&haystack, &needle),
                expected
            );
            assert_eq!(find_ngram_matches_u32(&haystack, &needle), expected);
            assert_eq!(find_ngram_matches_u32(&haystack, &[]).len(), 0);
            assert_eq!(find_ngram_matches_u32(&[1, 2], &needle).len(), 0);
        }
    }
}

/// Integer SIMD dot-product kernels (`Q4 × Q8_1 -> i32` and `i8 × i8 -> i32`) (`L110.A.1`).
pub mod int8_dot;
/// Portable scalar backend.
pub mod scalar;
/// Arm `SMIDR_EL1` physical Streaming Mode Compute Unit (`SMCU`) thread cap detection (`L110.N.1`).
pub mod smcu;
/// Portable SIMD vector backend powered by [`wide`].
pub mod vector;

pub use backend::{SimdBackend, active_backend, group_dot_u4, group_dot_u4_x4};
pub use bytes::{
    BLOCK_LEN, ByteClass, ByteSet, ascii_only, boundary_mask, classify_and_boundaries,
    classify_block, find_first_in_set,
};
pub use int8_dot::{
    Int8DotIsa, Q4_WORDS_PER_BLOCK32, Q8_BLOCK_ELEMS, dot_i8, dot_i8_scalar, dot_i8_wide,
    group_dot_q4_q8, group_dot_q4_q8_scalar, group_dot_q4_q8_wide, group_dot_q4_q8_x4,
    group_dot_q4_q8_x4_scalar, group_dot_q4_q8_x4_wide, unpack_word_i32x8, widen_i8x8_to_i32x8,
};
pub use layout::{
    BLOCK_ELEMS, LANES, NIBBLE_BITS, NIBBLE_MASK, NIBBLES_PER_WORD, WORDS_PER_BLOCK, reduce_lanes,
    tail_dot, unpack_word,
};
pub use smcu::{
    DEFAULT_SYSFS_CPU_ROOT, SMIDR_EL1_AFFINITY_SHIFT, SMIDR_EL1_IMPLEMENTER_SHIFT,
    SMIDR_EL1_RELATIVE_PATH, SMIDR_EL1_SH_BIT, SmcuDetectError, SmidrEl1Register, detect_num_smcus,
    detect_num_smcus_from_smidr_hex, detect_num_smcus_from_sysfs, sme_thread_cap,
};
pub use vector::{dot_f32, unpack_word_f32x8};
