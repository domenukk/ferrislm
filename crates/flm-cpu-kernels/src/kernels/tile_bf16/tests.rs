//! Parity and tail-length tests for `BF16` tile-8, tile-4, single-row, and 4×4 kernels.

use super::{
    BF16_TILE8_LANES, dot_bf16_bf16_for_tier, dot_bf16_bf16_scalar, f32_to_bf16_rne,
    qmm_tile_bf16_bf16_for_tier, qmv_tile_bf16_bf16_for_tier, qmv_tile8_bf16_bf16_for_tier,
    qmv_tile8_bf16_f32_for_tier, qmv_tile8_bf16_f32_scalar,
};
use crate::{kernels::tile_qmv::TILE_LANES, supported_tiers, tier::CpuKernelTier};

const BF16_PARITY_TOL: f32 = 1.0e-6;
/// Dual-term `BF16_hi + BF16_lo` `VDPBF16PS`/`BFDOT` captures 16 mantissa bits (`2^-16 ≈ 1.5e-5` per element).
const BF16_F32_DUAL_TERM_TOL: f32 = 1.0e-4;
const COL_LENGTHS: [usize; 10] = [0, 1, 3, 7, 8, 9, 15, 16, 65, 337];

fn synth_f32(row: usize, col: usize, seed: usize) -> f32 {
    if row == 1 {
        return 0.0;
    }
    let raw = seed
        .wrapping_mul(1_315_423_911)
        .wrapping_add(row.wrapping_mul(31_337))
        .wrapping_add(col.wrapping_mul(2_654_435_761));
    let bytes = raw.to_le_bytes();
    let bucket = u16::from_le_bytes([bytes[0], bytes[1] & 0x03]);
    let val = (f32::from(bucket) - 512.0) * 0.004;
    if row == 2 { -val.abs() } else { val }
}

fn encode_bf16_row(cols: usize, row: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cols * 2);
    for c in 0..cols {
        out.extend_from_slice(&f32_to_bf16_rne(synth_f32(row, c, seed)).to_le_bytes());
    }
    out
}

#[test]
fn bf16_tile8_tile4_dot1_and_qmm_parity_across_tiers_and_tails() {
    let tiers = supported_tiers();
    assert!(tiers.contains(&CpuKernelTier::Scalar));
    for &cols in &COL_LENGTHS {
        let rows_owned: Vec<Vec<u8>> = (0..BF16_TILE8_LANES)
            .map(|r| encode_bf16_row(cols, r, 0xBF16_0001))
            .collect();
        let rows8: [&[u8]; BF16_TILE8_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());
        let rows4: [&[u8]; TILE_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());

        let x_f32: Vec<f32> = (0..cols).map(|c| synth_f32(9, c, 0xBF16_AAAA)).collect();
        let xs_bf16_owned: Vec<Vec<u16>> = (0..5usize)
            .map(|t| {
                (0..cols)
                    .map(|c| f32_to_bf16_rne(synth_f32(10 + t, c, 0xBF16_BBBB + t)))
                    .collect()
            })
            .collect();
        let xs_bf16_5: [&[u16]; 5] = core::array::from_fn(|t| xs_bf16_owned[t].as_slice());

        let ref_bf16_8: [f32; BF16_TILE8_LANES] =
            core::array::from_fn(|r| dot_bf16_bf16_scalar(rows8[r], xs_bf16_5[0]));
        let ref_f32_8 = qmv_tile8_bf16_f32_scalar(rows8, &x_f32);

        for &tier in &tiers {
            let got8 = qmv_tile8_bf16_bf16_for_tier(tier, rows8, xs_bf16_5[0]);
            let got4 = qmv_tile_bf16_bf16_for_tier(tier, rows4, xs_bf16_5[0]);
            let got_qmm = qmm_tile_bf16_bf16_for_tier(tier, rows4, xs_bf16_5);
            let got_f32_8 = qmv_tile8_bf16_f32_for_tier(tier, rows8, &x_f32);

            for lane in 0..BF16_TILE8_LANES {
                let got1 = dot_bf16_bf16_for_tier(tier, rows8[lane], xs_bf16_5[0]);
                assert_eq!(
                    got8[lane].to_bits(),
                    got1.to_bits(),
                    "bf16 tile8 vs dot1 mismatch tier={tier:?} cols={cols} lane={lane}"
                );
                let diff = (got8[lane] - ref_bf16_8[lane]).abs();
                let tol = BF16_PARITY_TOL * (1.0 + ref_bf16_8[lane].abs());
                assert!(
                    diff <= tol,
                    "bf16 tile8 vs scalar mismatch tier={tier:?} cols={cols} lane={lane}: got={} ref={} diff={diff}",
                    got8[lane],
                    ref_bf16_8[lane]
                );

                let diff_f32 = (got_f32_8[lane] - ref_f32_8[lane]).abs();
                let tol_f32 = BF16_F32_DUAL_TERM_TOL * (1.0 + ref_f32_8[lane].abs());
                assert!(
                    diff_f32 <= tol_f32,
                    "bf16_f32 tile8 vs scalar mismatch tier={tier:?} cols={cols} lane={lane}: got={} ref={}",
                    got_f32_8[lane],
                    ref_f32_8[lane]
                );
            }
            for lane in 0..TILE_LANES {
                assert_eq!(
                    got4[lane].to_bits(),
                    got8[lane].to_bits(),
                    "bf16 tile4 vs tile8 mismatch tier={tier:?} cols={cols} lane={lane}"
                );
            }
            for tok in 0..5 {
                let per_tok = qmv_tile_bf16_bf16_for_tier(tier, rows4, xs_bf16_5[tok]);
                for lane in 0..TILE_LANES {
                    assert_eq!(
                        got_qmm[tok][lane].to_bits(),
                        per_tok[lane].to_bits(),
                        "bf16 qmm vs tile4 mismatch tier={tier:?} cols={cols} tok={tok} lane={lane}"
                    );
                }
            }
        }
        // Zero row must remain exactly zero across every tier.
        for &tier in &tiers {
            let got8 = qmv_tile8_bf16_bf16_for_tier(tier, rows8, xs_bf16_5[0]);
            assert_eq!(
                got8[1].to_bits(),
                0.0f32.to_bits(),
                "zero row must produce +0.0 tier={tier:?}"
            );
        }
    }
}
