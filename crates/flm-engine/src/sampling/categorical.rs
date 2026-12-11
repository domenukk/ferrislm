#![forbid(unsafe_code)]
//! Categorical draw primitives shared by the CPU and GPU samplers.
//!
//! * [`derive_step_seed`] is the single per-step seed derivation both samplers use, so a seeded
//!   request draws from the same PRNG stream whichever device samples it.
//! * [`unit_uniform_from_bits`] turns a raw 64-bit PRNG draw into a uniform `f64` on `[0, 1)` with
//!   the full 53-bit binary64 mantissa resolution.
//! * [`select_categorical_index`] inverts the CDF of unnormalised weights in `f64`.

use fast_rands::{Rand, RomuDuoJrRand};

/// Golden-ratio 64-bit Weyl increment separating consecutive step positions.
const GOLDEN_RATIO_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
/// First `splitmix64` finalizer multiplier.
const SPLITMIX_MUL_FIRST: u64 = 0xBF58_476D_1CE4_E5B9;
/// Second `splitmix64` finalizer multiplier.
const SPLITMIX_MUL_SECOND: u64 = 0x94D0_49BB_1331_11EB;
/// First `splitmix64` xor-shift distance.
const SPLITMIX_SHIFT_FIRST: u32 = 30;
/// Second `splitmix64` xor-shift distance.
const SPLITMIX_SHIFT_SECOND: u32 = 27;
/// Final `splitmix64` xor-shift distance.
const SPLITMIX_SHIFT_FINAL: u32 = 31;

/// Random bits carried by a binary64 mantissa, including the implicit leading bit (`53`).
const UNIFORM_MANTISSA_BITS: u32 = f64::MANTISSA_DIGITS;
/// Low bits of a raw 64-bit draw discarded so exactly [`UNIFORM_MANTISSA_BITS`] remain.
const UNIFORM_DISCARD_BITS: u32 = u64::BITS - UNIFORM_MANTISSA_BITS;
/// `2^-53`: the spacing of the uniform grid on `[0, 1)` (`f64::EPSILON` is `2^-52`).
const UNIFORM_GRID_STEP: f64 = f64::EPSILON / 2.0;
/// `2^32`: weight of the high 32-bit word when rebuilding a 53-bit integer as `f64`.
const HIGH_WORD_WEIGHT: f64 = 4_294_967_296.0;

/// Derive the PRNG seed for one sampling step from a request's base seed and the token position.
///
/// `position` is the length of the token history the sampled token is appended to. The CPU
/// sampler passes `history.len()`; the GPU sampler records its draw while the input token is not
/// yet in the history and therefore passes `token_history.len() + 1`. Both reach this function,
/// so the two devices agree on every step's seed.
#[must_use]
pub const fn derive_step_seed(base_seed: u64, position: u64) -> u64 {
    let mut z = base_seed.wrapping_add(position.wrapping_mul(GOLDEN_RATIO_SEED_STEP));
    z = (z ^ (z >> SPLITMIX_SHIFT_FIRST)).wrapping_mul(SPLITMIX_MUL_FIRST);
    z = (z ^ (z >> SPLITMIX_SHIFT_SECOND)).wrapping_mul(SPLITMIX_MUL_SECOND);
    z ^ (z >> SPLITMIX_SHIFT_FINAL)
}

/// Draw a fresh, non-deterministic base seed for a request that did not ask for one.
#[must_use]
pub fn fresh_request_seed() -> u64 {
    fast_rands::random_seed()
}

/// Seed for one sampling step at token `position` (see [`derive_step_seed`]).
///
/// A request without a base seed is non-deterministic by contract, so each step then draws fresh
/// entropy. Callers that want one seed per request resolve it once up front with
/// [`crate::sampling::SamplingOptions::with_resolved_seed`].
#[must_use]
pub fn resolve_step_seed(base_seed: Option<u64>, position: usize) -> u64 {
    base_seed.map_or_else(fresh_request_seed, |base| {
        derive_step_seed(base, position as u64)
    })
}

/// Map a raw 64-bit PRNG draw onto a uniform `f64` on `[0, 1)` with 53-bit resolution.
///
/// The top 53 bits are kept and rebuilt exactly as `high * 2^32 + low` (both words convert to
/// `f64` without rounding), then scaled by `2^-53`. The largest result is `1 - 2^-53`.
#[must_use]
pub(crate) fn unit_uniform_from_bits(raw: u64) -> f64 {
    let mantissa = raw >> UNIFORM_DISCARD_BITS;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = mantissa.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(HIGH_WORD_WEIGHT, f64::from(low)) * UNIFORM_GRID_STEP
}

/// Select the token whose cumulative-weight interval contains `uniform * total_weight`.
///
/// `weights` holds `(token_index, weight)` pairs with non-negative finite weights and
/// `total_weight` must be their `f64` sum accumulated in the same order. `uniform` must lie in
/// `[0, 1)`. Zero-weight tokens are never selected. Returns `None` only when the preconditions
/// are violated (for example an empty table or a `total_weight` larger than the table's sum).
#[must_use]
pub(crate) fn select_categorical_index(
    weights: &[(usize, f32)],
    total_weight: f64,
    uniform: f64,
) -> Option<usize> {
    let target = uniform * total_weight;
    let mut cumulative = 0.0f64;
    for &(token_index, weight) in weights {
        cumulative += f64::from(weight);
        if target < cumulative {
            return Some(token_index);
        }
    }
    None
}

/// Draw one token ID from pre-computed `(token_index, weight)` pairs using 53-bit inverse-CDF
/// sampling over `f64` cumulative sums.
///
/// # Errors
/// Returns [`flm_common::Error::NanPoisoning`] if `sum_prob` is invalid or `indexed_vals` is
/// empty, or [`flm_common::Error::Compute`] if CDF inversion or index conversion fails.
pub(crate) fn draw_categorical_from_indexed(
    indexed_vals: &[(usize, f32)],
    sum_prob: f64,
    seed: Option<u64>,
) -> flm_common::Result<u32> {
    if sum_prob <= 0.0 || !sum_prob.is_finite() || indexed_vals.is_empty() {
        return Err(flm_common::Error::NanPoisoning(
            "Invalid probability distribution during categorical sampling".to_owned(),
        ));
    }
    let mut rng = match seed {
        Some(s) => RomuDuoJrRand::with_seed(s),
        None => RomuDuoJrRand::new(),
    };
    let uniform = unit_uniform_from_bits(rng.next());
    let token_idx = select_categorical_index(indexed_vals, sum_prob, uniform).ok_or_else(|| {
        flm_common::Error::Compute(format!(
            "Categorical CDF inversion found no token for uniform {uniform} over total mass {sum_prob}"
        ))
    })?;
    u32::try_from(token_idx).map_err(|err| flm_common::Error::Compute(err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Probability mass of the rare tail token in the resolution tests.
    const RARE_TOKEN_PROBABILITY: f32 = 1.0e-6;
    /// Resolution of the removed 16-bit sampler: draws were `(rng % 65535) / 65535`.
    const LEGACY_UNIFORM_DENOMINATOR: f64 = 65_535.0;
    /// Largest draw the removed 16-bit sampler could produce, `65534 / 65535`.
    const LEGACY_MAX_UNIFORM: f64 = (LEGACY_UNIFORM_DENOMINATOR - 1.0) / LEGACY_UNIFORM_DENOMINATOR;

    fn two_token_table() -> ([(usize, f32); 2], f64) {
        let common = 1.0f32 - RARE_TOKEN_PROBABILITY;
        let table = [(0usize, common), (1usize, RARE_TOKEN_PROBABILITY)];
        let total = f64::from(common) + f64::from(RARE_TOKEN_PROBABILITY);
        (table, total)
    }

    #[test]
    fn uniform_spans_unit_interval_with_53_bit_grid() {
        assert_eq!(unit_uniform_from_bits(0).to_bits(), 0.0f64.to_bits());
        let one_grid_step = 1u64 << UNIFORM_DISCARD_BITS;
        assert_eq!(
            unit_uniform_from_bits(one_grid_step).to_bits(),
            UNIFORM_GRID_STEP.to_bits()
        );
        let max = unit_uniform_from_bits(u64::MAX);
        assert!(max < 1.0, "uniform must stay below 1, got {max}");
        assert_eq!(max.to_bits(), (1.0 - UNIFORM_GRID_STEP).to_bits());
        // Independent reference: `(raw >> 11) * 2^-53` computed through `u128` → decimal-free path.
        let raw = 0xDEAD_BEEF_CAFE_F00Du64;
        let reference = f64::from(u32::try_from(raw >> 43).expect("21-bit high part"))
            * HIGH_WORD_WEIGHT
            * UNIFORM_GRID_STEP
            + f64::from(u32::try_from((raw >> 11) & u64::from(u32::MAX)).expect("32-bit low part"))
                * UNIFORM_GRID_STEP;
        assert_eq!(unit_uniform_from_bits(raw).to_bits(), reference.to_bits());
    }

    #[test]
    fn rare_token_is_reachable_with_f64_cdf_but_not_with_legacy_16_bit_draws() {
        let (table, total) = two_token_table();
        let rare_threshold = f64::from(1.0f32 - RARE_TOKEN_PROBABILITY);

        // Independent reference: the rare token owns `[1 - p, 1)` of the unit interval.
        let inside_rare_band = 1.0 - f64::from(RARE_TOKEN_PROBABILITY) / 2.0;
        assert!(inside_rare_band > rare_threshold);
        assert_eq!(
            select_categorical_index(&table, total, inside_rare_band),
            Some(1)
        );
        assert_eq!(
            select_categorical_index(&table, total, unit_uniform_from_bits(u64::MAX)),
            Some(1)
        );
        assert_eq!(select_categorical_index(&table, total, 0.5), Some(0));

        // The removed sampler's largest draw fell below the rare band, so it could never emit the
        // rare token: this is the regression the 53-bit path fixes.
        assert!(LEGACY_MAX_UNIFORM * total < rare_threshold * total);
        assert_eq!(
            select_categorical_index(&table, total, LEGACY_MAX_UNIFORM),
            Some(0)
        );
    }

    #[test]
    fn zero_weight_tokens_are_never_selected() {
        let table = [(0usize, 0.0f32), (1usize, 1.0f32), (2usize, 0.0f32)];
        for uniform in [0.0, 0.25, 0.999_999] {
            assert_eq!(select_categorical_index(&table, 1.0, uniform), Some(1));
        }
        assert_eq!(select_categorical_index(&[], 1.0, 0.5), None);
    }

    #[test]
    fn step_seed_matches_independent_splitmix_reference_and_separates_positions() {
        fn reference(base: u64, position: u64) -> u64 {
            let mut z = base.wrapping_add(position.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        for (base, position) in [(0u64, 0u64), (42, 7), (u64::MAX, 157_184)] {
            assert_eq!(derive_step_seed(base, position), reference(base, position));
        }
        assert_ne!(derive_step_seed(42, 7), derive_step_seed(42, 8));
    }
}
