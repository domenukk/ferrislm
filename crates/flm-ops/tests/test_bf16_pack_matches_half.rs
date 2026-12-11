// verification-level: V5
//! The branch-free `bf16` KV packers ([`pack_kv_bf16_words`], [`extend_packed_bf16_words`]) must
//! narrow every `f32` bit-identically to `half::bf16::from_f32` (round half to even, quiet NaN),
//! including rounding ties, carries into the exponent, infinities, subnormals and NaN payloads.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_ops::kernels::{extend_packed_bf16_words, pack_kv_bf16_words};
use half::bf16;

const SEED: u64 = 0x0B16_DEAD_BEEF_0001;
const RANDOM_VALUES: usize = 1 << 16;
const HIGH_HALF_SHIFT: u32 = 16;
const LOW_HALF_MASK: u32 = 0xFFFF;
/// Hand-picked bit patterns: zeros, ties (even / odd kept bit), round-up carries into the
/// exponent, largest finite, infinities, subnormals, signalling and quiet NaNs of both signs.
const EDGE_BITS: [u32; 16] = [
    0x0000_0000,
    0x8000_0000,
    0x3F80_8000,
    0x3F81_8000,
    0x3F80_8001,
    0x3FFF_FFFF,
    0x7F7F_FFFF,
    0xFF7F_FFFF,
    0x7F80_0000,
    0xFF80_0000,
    0x0000_0001,
    0x0080_8000,
    0x7F80_0001,
    0xFF80_0001,
    0x7FC0_0000,
    0xFFFF_FFFF,
];

fn reference_words(values: &[f32]) -> Vec<u32> {
    values
        .chunks(2)
        .map(|pair| {
            let lo = pair
                .first()
                .copied()
                .map_or(0, |v| u32::from(bf16::from_f32(v).to_bits()));
            let hi = pair
                .get(1)
                .copied()
                .map_or(0, |v| u32::from(bf16::from_f32(v).to_bits()));
            lo | (hi << HIGH_HALF_SHIFT)
        })
        .collect()
}

fn assert_packers_match(values: &[f32]) {
    let expected = reference_words(values);
    let packed = pack_kv_bf16_words(values);
    for (i, (got, want)) in packed.iter().zip(&expected).enumerate() {
        assert_eq!(
            got,
            want,
            "word {i}: {:#06x}/{:#06x} vs {:#06x}/{:#06x}",
            got & LOW_HALF_MASK,
            got >> HIGH_HALF_SHIFT,
            want & LOW_HALF_MASK,
            want >> HIGH_HALF_SHIFT
        );
    }
    assert_eq!(packed.len(), expected.len());
    let mut extended = vec![f32::from_bits(0x1234_5678)];
    extend_packed_bf16_words(values, &mut extended);
    assert_eq!(
        extended.len(),
        expected.len() + 1,
        "extend keeps the existing prefix"
    );
    let same = extended
        .iter()
        .skip(1)
        .map(|w| w.to_bits())
        .eq(expected.iter().copied());
    assert!(same, "extend_packed_bf16_words differs from the reference");
}

#[test]
fn bf16_packers_match_half_on_edge_values() {
    let values: Vec<f32> = EDGE_BITS.iter().copied().map(f32::from_bits).collect();
    assert_packers_match(&values);
    assert_packers_match(values.get(..EDGE_BITS.len() - 1).expect("odd length tail"));
}

#[test]
fn bf16_packers_match_half_on_random_bit_patterns() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    let values: Vec<f32> = (0..RANDOM_VALUES)
        .map(|_idx| {
            let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
            f32::from_bits(u32::from_le_bytes([b0, b1, b2, b3]))
        })
        .collect();
    assert_packers_match(&values);
}
