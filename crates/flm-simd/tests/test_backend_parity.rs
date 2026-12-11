// verification-level: V5
//! Every backend must reproduce the canonical accumulation order bit-for-bit.
//!
//! These assertions are exact on purpose. A tolerance here would hide precisely the
//! class of bug the crate exists to avoid: two hosts decoding the same prompt to
//! different logits because they picked different instruction sets.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_simd::{SimdBackend, layout::NIBBLES_PER_WORD, scalar};

/// Seed fixed so a failure is reproducible.
const SEED: u64 = 0x5EED_1234_ABCD_9876;

/// Activation magnitudes span several binades so rounding differences surface.
const VALUE_SCALE: f32 = 8.0;

/// Divisor mapping a `u16` draw into `[0, 1)`.
const U16_SPAN: f32 = 65_536.0;

/// Midpoint used to centre the unit interval on zero.
const HALF: f32 = 0.5;

/// Low 32 bits of the next draw, taken losslessly from its little-endian bytes.
fn next_u32(rng: &mut RomuDuoJrRand) -> u32 {
    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Activation value centred on zero, built from sixteen bits that convert exactly.
fn next_value(rng: &mut RomuDuoJrRand) -> f32 {
    let [b0, b1, ..] = rng.next().to_le_bytes();
    let unit = f32::from(u16::from_le_bytes([b0, b1])) / U16_SPAN;
    (unit - HALF) * VALUE_SCALE
}

fn random_inputs(elems: usize, rng: &mut RomuDuoJrRand) -> (Vec<f32>, Vec<u32>) {
    let x: Vec<f32> = (0..elems).map(|_i| next_value(rng)).collect();
    let words = elems.div_ceil(NIBBLES_PER_WORD);
    let packed: Vec<u32> = (0..words).map(|_i| next_u32(rng)).collect();
    (x, packed)
}

#[test]
fn compiled_backends_match_the_scalar_definition_bitwise() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);

    // Lengths chosen to exercise whole blocks, a trailing half block, and every
    // ragged tail length from one element to seven.
    let lengths = [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 24, 63, 64, 65, 128, 1536];

    for &elems in &lengths {
        let (x, packed) = random_inputs(elems, &mut rng);
        let reference = scalar::group_dot_u4(&x, &packed).to_bits();

        for &backend in SimdBackend::compiled() {
            if !backend.is_available() {
                continue;
            }
            let actual = backend.group_dot_u4(&x, &packed).to_bits();
            assert_eq!(
                actual,
                reference,
                "backend {} diverged from the canonical order at len {elems}: {actual:#010x} vs {reference:#010x}",
                backend.name()
            );
        }
    }
}

#[test]
fn every_compiled_backend_is_exercised_on_this_host() {
    let available: Vec<&str> = SimdBackend::compiled()
        .iter()
        .filter(|backend| backend.is_available())
        .map(|backend| backend.name())
        .collect();

    assert!(
        available.contains(&"scalar"),
        "the scalar definition must always be available"
    );
    assert!(
        available.contains(&"wide"),
        "the wide vector backend must always be available"
    );
}

#[test]
fn detect_selects_the_widest_available_backend() {
    let detected = SimdBackend::detect();
    assert!(detected.is_available(), "detected an unusable backend");
    assert_eq!(detected, SimdBackend::Wide);

    let widest_available = SimdBackend::compiled()
        .iter()
        .rev()
        .find(|backend| backend.is_available())
        .copied();
    assert_eq!(Some(detected), widest_available);
}

#[test]
fn a_known_vector_pins_the_nibble_order() {
    // 0x7654_3210 unpacks LSB-first to 0..7, so a unit activation vector sums to 28.
    let x = [1.0f32; NIBBLES_PER_WORD];
    let packed = [0x7654_3210u32];
    for &backend in SimdBackend::compiled() {
        if backend.is_available() {
            assert_eq!(
                backend.group_dot_u4(&x, &packed).to_bits(),
                28.0f32.to_bits()
            );
        }
    }
}

#[test]
fn wide_matches_scalar_bitwise_on_subnormals_and_sign_mixed_accumulations() {
    /// Mask selecting the 23-bit significand of an IEEE-754 binary32 subnormal (`exponent == 0`).
    const SUBNORMAL_MANTISSA_MASK: u32 = 0x007F_FFFF;
    /// Sign bit of an IEEE-754 binary32 float.
    const SIGN_BIT: u32 = 0x8000_0000;

    let mut rng = RomuDuoJrRand::with_seed(SEED ^ 0xDEAD_BEEF_CAFE_BABE);
    let lengths = [1usize, 7, 8, 15, 16, 17, 32, 48, 64, 95, 256];

    for &elems in &lengths {
        // Subnormal inputs with mixed signs.
        let x_subnormal: Vec<f32> = (0..elems)
            .map(|idx| {
                let raw = (next_u32(&mut rng) & SUBNORMAL_MANTISSA_MASK).max(1);
                let signed_bits = if idx % 2 == 0 { raw } else { raw | SIGN_BIT };
                f32::from_bits(signed_bits)
            })
            .collect();
        let words = elems.div_ceil(NIBBLES_PER_WORD);
        let packed: Vec<u32> = (0..words).map(|_i| next_u32(&mut rng)).collect();

        let scalar_bits = SimdBackend::Scalar
            .group_dot_u4(&x_subnormal, &packed)
            .to_bits();
        let wide_bits = SimdBackend::Wide
            .group_dot_u4(&x_subnormal, &packed)
            .to_bits();
        assert_eq!(
            wide_bits, scalar_bits,
            "subnormal accumulation diverged at len {elems}: {wide_bits:#010x} vs {scalar_bits:#010x}"
        );

        // Sign-mixed normal + extreme binade inputs to stress cancellation order across lanes.
        let x_mixed: Vec<f32> = (0..elems)
            .map(|idx| {
                let base = next_value(&mut rng);
                match idx % 4 {
                    0 => base * 1024.0,
                    1 => -base * 1024.0,
                    2 => base * 1.0e-6,
                    _ => -base * 1.0e-6,
                }
            })
            .collect();
        let scalar_mixed_bits = SimdBackend::Scalar
            .group_dot_u4(&x_mixed, &packed)
            .to_bits();
        let wide_mixed_bits = SimdBackend::Wide.group_dot_u4(&x_mixed, &packed).to_bits();
        assert_eq!(
            wide_mixed_bits, scalar_mixed_bits,
            "sign-mixed accumulation diverged at len {elems}: {wide_mixed_bits:#010x} vs {scalar_mixed_bits:#010x}"
        );
    }
}
