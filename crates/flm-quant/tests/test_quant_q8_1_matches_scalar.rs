// verification-level: V5
//! The vectorized `Q8_1` block quantizer is bit-identical to the scalar specification.
//!
//! Compares [`block_quantizer`] (AVX2 when available) and [`quantize_row_q8_1`] against
//! [`BlockQ8_1::from_slice`] on random blocks, exact `.5` ties, non-finite inputs, all-zero
//! blocks, a tiny `amax` whose reciprocal overflows, and ragged row tails.
#![cfg(test)]

use flm_cpu_kernels::kernels::quant_q8_1::{Q8_1Parts, block_quantizer, quantize_block_scalar};
use flm_quant::{BlockQ8_1, Q8_BLOCK_ELEMS, quantize_row_q8_1};

/// Random blocks per test.
const TRIALS: usize = 2_000;
/// Seed for the deterministic generator.
const SEED: u64 = 0x0008_0001_5EED_0002;
/// Spread of random magnitudes (`x ∈ [-SPREAD, SPREAD)`).
const SPREAD: f32 = 8.0;
/// Largest quantized magnitude; `amax = MAX_MAG` makes `x · inv_d == x` so `.5` ties are exact.
const MAX_MAG: f32 = 127.0;
/// An `amax` small enough that `127 / amax` overflows to `+inf`.
const TINY_AMAX: f32 = 1e-38;
/// Row lengths exercising full blocks and ragged tails.
const ROW_LENS: [usize; 5] = [1, 31, 32, 33, 97];

struct Lcg(u64);

impl Lcg {
    const fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// Uniform `f32` in `[-SPREAD, SPREAD)` from 16 random bits.
    fn next_f32(&mut self) -> f32 {
        let [.., b6, b7] = self.next_u64().to_le_bytes();
        f32::from(i16::from_le_bytes([b6, b7])) / 32_768.0 * SPREAD
    }

    fn block(&mut self) -> [f32; Q8_BLOCK_ELEMS] {
        std::array::from_fn(|_elem_idx| self.next_f32())
    }
}

fn reference(x: &[f32; Q8_BLOCK_ELEMS]) -> Q8_1Parts {
    let block = BlockQ8_1::from_slice(x);
    Q8_1Parts {
        d: block.d,
        sum: block.sum,
        qs: block.qs,
    }
}

fn assert_bit_identical(x: &[f32; Q8_BLOCK_ELEMS], label: &str) {
    let want = reference(x);
    for (name, got) in [
        ("scalar", quantize_block_scalar(x)),
        ("dispatched", block_quantizer()(x)),
    ] {
        assert_eq!(got.qs, want.qs, "{label}/{name}: qs differ for {x:?}");
        assert_eq!(
            got.d.to_bits(),
            want.d.to_bits(),
            "{label}/{name}: d differs"
        );
        assert_eq!(
            got.sum.to_bits(),
            want.sum.to_bits(),
            "{label}/{name}: sum differs"
        );
    }
}

#[test]
fn random_blocks_bit_identical() {
    let mut rng = Lcg(SEED);
    for _trial in 0..TRIALS {
        assert_bit_identical(&rng.block(), "random");
    }
}

#[test]
fn half_ties_round_away_from_zero() {
    let mut rng = Lcg(SEED);
    for _trial in 0..TRIALS {
        let mut x = rng.block().map(|v| (v * 2.0).round() / 2.0);
        if let Some(first) = x.first_mut() {
            *first = MAX_MAG;
        }
        assert_bit_identical(&x, "ties");
        assert_bit_identical(&x.map(|v| -v), "neg-ties");
    }
}

#[test]
fn special_blocks_bit_identical() {
    let mut rng = Lcg(SEED);
    assert_bit_identical(&[0.0; Q8_BLOCK_ELEMS], "zeros");
    assert_bit_identical(&[-0.0; Q8_BLOCK_ELEMS], "neg-zeros");
    assert_bit_identical(&[f32::NAN; Q8_BLOCK_ELEMS], "nans");
    assert_bit_identical(&[f32::INFINITY; Q8_BLOCK_ELEMS], "infs");
    let mut tiny = [0.0; Q8_BLOCK_ELEMS];
    for (idx, slot) in tiny.iter_mut().enumerate() {
        *slot = if idx % 2 == 0 { TINY_AMAX } else { -TINY_AMAX };
    }
    if let Some(slot) = tiny.get_mut(1) {
        *slot = 0.0;
    }
    assert_bit_identical(&tiny, "tiny-amax");
    for special in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN_POSITIVE,
    ] {
        for _trial in 0..TRIALS.div_euclid(Q8_BLOCK_ELEMS) {
            let mut x = rng.block();
            let pos = usize::try_from(rng.next_u64() % 32).expect("pos < 32 fits in usize");
            if let Some(slot) = x.get_mut(pos) {
                *slot = special;
            }
            assert_bit_identical(&x, "special");
        }
    }
}

#[test]
fn rows_with_ragged_tails_match_from_slice() {
    let mut rng = Lcg(SEED);
    for len in ROW_LENS {
        let x: Vec<f32> = (0..len).map(|_elem_idx| rng.next_f32()).collect();
        let mut got = vec![BlockQ8_1::zeroed(); BlockQ8_1::blocks_for_len(len)];
        quantize_row_q8_1(&x, &mut got);
        let want: Vec<BlockQ8_1> = x
            .chunks(Q8_BLOCK_ELEMS)
            .map(BlockQ8_1::from_slice)
            .collect();
        assert_eq!(got.len(), want.len(), "len {len}: block count");
        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.qs, w.qs, "len {len} block {idx}: qs");
            assert_eq!(g.d.to_bits(), w.d.to_bits(), "len {len} block {idx}: d");
            assert_eq!(
                g.sum.to_bits(),
                w.sum.to_bits(),
                "len {len} block {idx}: sum"
            );
        }
    }
}
