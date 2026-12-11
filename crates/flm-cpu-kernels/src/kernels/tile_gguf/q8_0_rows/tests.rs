//! Parity and edge-case tests for contiguous `Q8_0`/`Q4_0 × Q8_1` GEMV and 4×4 GEMM kernels.

use fast_rands::{Rand, RomuDuoJrRand};
use half::f16;

use super::{
    Q8_GEMM_TOK_LANES, Q8_TILE8_LANES, RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES,
    dot_row_q4_0_q8_1_for_tier, dot_row_q4_0_q8_1_scalar, dot_row_q8_0_q8_1_for_tier,
    dot_row_q8_0_q8_1_scalar, qmm_rows4_tok4_q8_0_q8_1_acc_for_tier,
    qmm_rows4_tok4_q8_0_q8_1_for_tier, qmm_rows4_tok4_q8_0_q8_1_scalar,
    qmv_rows4_q4_0_q8_1_for_tier, qmv_rows4_q8_0_q8_1_for_tier, qmv_rows8_q4_0_q8_1_for_tier,
    qmv_rows8_q4_0_q8_1_scalar, qmv_rows8_q8_0_q8_1_for_tier, qmv_rows8_q8_0_q8_1_scalar,
};
use crate::{
    blocks::{BlockQ8_1, Q8_BLOCK_ELEMS, i32_to_f32},
    kernels::tile_qmv::{Q8_1Block, TILE_LANES},
    supported_tiers,
    table::CpuKernelTable,
    tier::CpuKernelTier,
};

const BLOCK_COUNTS: [usize; 7] = [0, 1, 3, 5, 17, 65, 80];

fn dot_row_q8_0_q8_1_fma_ref(row: &[u8], x: &[BlockQ8_1]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_Q8_0_BLOCK_BYTES>();
    let mut acc = 0.0f32;
    for (wb, xb) in wc.iter().zip(x.iter()) {
        let wd = f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let mut prod = 0i32;
        for (k, &xq) in xb.qs().iter().enumerate() {
            prod += i32::from(wb[2 + k].cast_signed()) * i32::from(xq);
        }
        acc = (wd * xb.d()).mul_add(i32_to_f32(prod), acc);
    }
    acc
}

fn rand_byte(rng: &mut RomuDuoJrRand) -> u8 {
    rng.next().to_le_bytes()[4]
}

fn scale_f16_bits(row: usize, blk: usize, seed: u32) -> u16 {
    let tag = (row * 13 + blk * 7 + (seed as usize)) % 11;
    match tag {
        0 => 0x0000,                             // +0.0
        1 => 0x8000,                             // -0.0
        2 => 0x0001,                             // smallest positive subnormal
        3 => f16::from_f32(-0.031_25).to_bits(), // negative scale
        4 => f16::from_f32(-0.125).to_bits(),    // negative scale
        _ => {
            let mag = 0.015_625 * f32::from(u8::try_from((tag % 7) + 1).expect("small tag"));
            let signed = if (row + blk).is_multiple_of(3) {
                -mag
            } else {
                mag
            };
            f16::from_f32(signed).to_bits()
        }
    }
}

fn make_q8_0_row(n_blocks: usize, row: usize, seed: u32) -> Vec<u8> {
    let mut rng = RomuDuoJrRand::with_seed(
        u64::from(seed)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(u64::try_from(row).expect("row fits u64") * 997 + 1),
    );
    let mut out = Vec::with_capacity(n_blocks * RAW_Q8_0_BLOCK_BYTES);
    for blk in 0..n_blocks {
        out.extend_from_slice(&scale_f16_bits(row, blk, seed).to_le_bytes());
        for k in 0..Q8_BLOCK_ELEMS {
            let b = if blk == 0 && k == 0 && row == 0 {
                i8::MIN.cast_unsigned()
            } else if blk == 0 && k == 1 && row == 0 {
                i8::MAX.cast_unsigned()
            } else {
                rand_byte(&mut rng)
            };
            out.push(b);
        }
    }
    out
}

fn make_q4_0_row(n_blocks: usize, row: usize, seed: u32) -> Vec<u8> {
    let mut rng = RomuDuoJrRand::with_seed(
        u64::from(seed)
            .wrapping_mul(0x517C_C1B7)
            .wrapping_add(u64::try_from(row).expect("row fits u64") * 1_301 + 3),
    );
    let mut out = Vec::with_capacity(n_blocks * RAW_Q4_0_BLOCK_BYTES);
    for blk in 0..n_blocks {
        out.extend_from_slice(&scale_f16_bits(row, blk, seed).to_le_bytes());
        for _ in 0..16 {
            out.push(rand_byte(&mut rng));
        }
    }
    out
}

fn make_q8_1_vec(n_blocks: usize, seed: u32) -> Vec<BlockQ8_1> {
    let mut rng = RomuDuoJrRand::with_seed(u64::from(seed).wrapping_add(17));
    (0..n_blocks)
        .map(|blk| {
            if blk % 9 == 4 {
                return BlockQ8_1::zeroed();
            }
            let mut vals = [0.0f32; Q8_BLOCK_ELEMS];
            for slot in &mut vals {
                let raw = i16::from(rand_byte(&mut rng)) - 128;
                *slot = f32::from(raw) * 0.015_625;
            }
            BlockQ8_1::from_slice(&vals)
        })
        .collect()
}

fn assert_q8_parity(
    got: f32,
    expected_non_fma: f32,
    expected_fma: f32,
    tier: CpuKernelTier,
    ctx: &str,
) {
    let expected = if cfg!(target_arch = "aarch64") && tier != CpuKernelTier::Scalar {
        expected_fma
    } else {
        expected_non_fma
    };
    assert_eq!(
        got.to_bits(),
        expected.to_bits(),
        "{ctx}: tier={tier:?} got={got} expected={expected}"
    );
}

#[test]
fn q8_0_rows_and_qmm4x4_parity_across_tiers_tails_and_edge_scales() {
    let tiers = supported_tiers();
    assert!(tiers.contains(&CpuKernelTier::Scalar));

    for &n_blocks in &BLOCK_COUNTS {
        let rows_owned: Vec<Vec<u8>> = (0..Q8_TILE8_LANES)
            .map(|r| make_q8_0_row(n_blocks, r, 0x51A0_0001))
            .collect();
        let rows8: [&[u8]; Q8_TILE8_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());
        let rows4: [&[u8]; TILE_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());

        let xs_owned: Vec<Vec<BlockQ8_1>> = (0..Q8_GEMM_TOK_LANES)
            .map(|t| {
                make_q8_1_vec(
                    n_blocks,
                    0x9E37_0000_u32.wrapping_add(u32::try_from(t).expect("t fits u32") * 313),
                )
            })
            .collect();
        let xs4: [&[BlockQ8_1]; Q8_GEMM_TOK_LANES] =
            core::array::from_fn(|t| xs_owned[t].as_slice());

        let ref_rows8 = qmv_rows8_q8_0_q8_1_scalar(rows8, xs4[0]);
        let ref_rows8_fma: [f32; Q8_TILE8_LANES] =
            core::array::from_fn(|r| dot_row_q8_0_q8_1_fma_ref(rows8[r], xs4[0]));
        let ref_qmm = qmm_rows4_tok4_q8_0_q8_1_scalar(rows4, xs4);
        let ref_qmm_fma: [[f32; TILE_LANES]; Q8_GEMM_TOK_LANES] = core::array::from_fn(|t| {
            core::array::from_fn(|r| dot_row_q8_0_q8_1_fma_ref(rows4[r], xs4[t]))
        });

        for &tier in &tiers {
            let tbl = CpuKernelTable::for_tier(tier);
            let got8 = qmv_rows8_q8_0_q8_1_for_tier(tier, rows8, xs4[0]);
            let got4 = qmv_rows4_q8_0_q8_1_for_tier(tier, rows4, xs4[0]);
            let got_qmm = tbl.qmm_rows4_tok4_q8_0_q8_1(rows4, xs4);

            for lane in 0..Q8_TILE8_LANES {
                let got1 = dot_row_q8_0_q8_1_for_tier(tier, rows8[lane], xs4[0]);
                assert_eq!(
                    got8[lane].to_bits(),
                    got1.to_bits(),
                    "rows8 vs dot1 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
                assert_q8_parity(
                    got8[lane],
                    ref_rows8[lane],
                    ref_rows8_fma[lane],
                    tier,
                    &format!("rows8 n_blocks={n_blocks} lane={lane}"),
                );
                let ref1 = dot_row_q8_0_q8_1_scalar(rows8[lane], xs4[0]);
                assert_eq!(ref1.to_bits(), ref_rows8[lane].to_bits());
            }
            for lane in 0..TILE_LANES {
                assert_eq!(
                    got4[lane].to_bits(),
                    got8[lane].to_bits(),
                    "rows4 vs rows8 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
            }
            for tok in 0..Q8_GEMM_TOK_LANES {
                let per_tok = qmv_rows4_q8_0_q8_1_for_tier(tier, rows4, xs4[tok]);
                for lane in 0..TILE_LANES {
                    assert_eq!(
                        got_qmm[tok][lane].to_bits(),
                        per_tok[lane].to_bits(),
                        "qmm4x4 vs rows4 mismatch tier={tier:?} n_blocks={n_blocks} tok={tok} lane={lane}"
                    );
                    assert_q8_parity(
                        got_qmm[tok][lane],
                        ref_qmm[tok][lane],
                        ref_qmm_fma[tok][lane],
                        tier,
                        &format!("qmm4x4 n_blocks={n_blocks} tok={tok} lane={lane}"),
                    );
                }
            }

            // K-strip accumulation must stay 0-ULP bit-exact to full-K execution.
            if n_blocks > 3 {
                let split = if n_blocks > 64 { 64 } else { 3 };
                let lo_bytes = split * RAW_Q8_0_BLOCK_BYTES;
                let rows4_lo: [&[u8]; TILE_LANES] = core::array::from_fn(|r| &rows4[r][..lo_bytes]);
                let rows4_hi: [&[u8]; TILE_LANES] = core::array::from_fn(|r| &rows4[r][lo_bytes..]);
                let xs4_lo: [&[BlockQ8_1]; Q8_GEMM_TOK_LANES] =
                    core::array::from_fn(|t| &xs4[t][..split]);
                let xs4_hi: [&[BlockQ8_1]; Q8_GEMM_TOK_LANES] =
                    core::array::from_fn(|t| &xs4[t][split..]);
                let mut acc = [[0.0f32; TILE_LANES]; Q8_GEMM_TOK_LANES];
                qmm_rows4_tok4_q8_0_q8_1_acc_for_tier(tier, rows4_lo, xs4_lo, &mut acc);
                qmm_rows4_tok4_q8_0_q8_1_acc_for_tier(tier, rows4_hi, xs4_hi, &mut acc);
                for tok in 0..Q8_GEMM_TOK_LANES {
                    for lane in 0..TILE_LANES {
                        assert_eq!(
                            acc[tok][lane].to_bits(),
                            got_qmm[tok][lane].to_bits(),
                            "k-strip acc mismatch tier={tier:?} n_blocks={n_blocks} tok={tok} lane={lane}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn q4_0_rows_bit_exact_parity_across_tiers_tails_and_edge_scales() {
    let tiers = supported_tiers();
    for &n_blocks in &BLOCK_COUNTS {
        let rows_owned: Vec<Vec<u8>> = (0..Q8_TILE8_LANES)
            .map(|r| make_q4_0_row(n_blocks, r, 0x4040_0007))
            .collect();
        let rows8: [&[u8]; Q8_TILE8_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());
        let rows4: [&[u8]; TILE_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());
        let xs = make_q8_1_vec(n_blocks, 0x4040_BEEF);

        let ref8 = qmv_rows8_q4_0_q8_1_scalar(rows8, &xs);
        for &tier in &tiers {
            let got8 = qmv_rows8_q4_0_q8_1_for_tier(tier, rows8, &xs);
            let got4 = qmv_rows4_q4_0_q8_1_for_tier(tier, rows4, &xs);
            for lane in 0..Q8_TILE8_LANES {
                let got1 = dot_row_q4_0_q8_1_for_tier(tier, rows8[lane], &xs);
                let ref1 = dot_row_q4_0_q8_1_scalar(rows8[lane], &xs);
                assert_eq!(
                    got8[lane].to_bits(),
                    ref8[lane].to_bits(),
                    "q4_0 rows8 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
                assert_eq!(
                    got1.to_bits(),
                    ref1.to_bits(),
                    "q4_0 dot1 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
                assert_eq!(got1.to_bits(), got8[lane].to_bits());
            }
            for lane in 0..TILE_LANES {
                assert_eq!(
                    got4[lane].to_bits(),
                    ref8[lane].to_bits(),
                    "q4_0 rows4 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
            }
        }
    }
}

#[test]
fn q8_0_qmm4x4_handles_short_mismatched_tail_slices_safely() {
    let rows_owned: Vec<Vec<u8>> = (0..TILE_LANES)
        .map(|r| make_q8_0_row(5 + r, r, 0x7711_2233))
        .collect();
    let rows4: [&[u8]; TILE_LANES] = core::array::from_fn(|r| rows_owned[r].as_slice());
    let xs_owned: Vec<Vec<BlockQ8_1>> = (0..Q8_GEMM_TOK_LANES)
        .map(|t| make_q8_1_vec(3 + t, 0x8822_4455 + u32::try_from(t).expect("t fits u32")))
        .collect();
    let xs4: [&[BlockQ8_1]; Q8_GEMM_TOK_LANES] = core::array::from_fn(|t| xs_owned[t].as_slice());
    let expected = qmm_rows4_tok4_q8_0_q8_1_scalar(rows4, xs4);
    let min_blocks = 3usize;
    let expected_fma: [[f32; TILE_LANES]; Q8_GEMM_TOK_LANES] = core::array::from_fn(|t| {
        core::array::from_fn(|r| {
            dot_row_q8_0_q8_1_fma_ref(
                &rows4[r][..min_blocks * RAW_Q8_0_BLOCK_BYTES],
                &xs4[t][..min_blocks],
            )
        })
    });

    for tier in supported_tiers() {
        let got = qmm_rows4_tok4_q8_0_q8_1_for_tier(tier, rows4, xs4);
        for tok in 0..Q8_GEMM_TOK_LANES {
            for lane in 0..TILE_LANES {
                assert_q8_parity(
                    got[tok][lane],
                    expected[tok][lane],
                    expected_fma[tok][lane],
                    tier,
                    &format!("short_tail tok={tok} lane={lane}"),
                );
            }
        }
    }
}
