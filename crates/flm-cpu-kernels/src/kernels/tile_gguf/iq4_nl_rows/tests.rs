//! Parity and edge-case tests for contiguous zero-copy `IQ4_NL × Q8_1` GEMV and 4×4 GEMM kernels.

use fast_rands::{Rand, RomuDuoJrRand};
use half::f16;

use super::{
    IQ4_GEMM_TOK_LANES, IQ4_TILE8_LANES, RAW_IQ4_NL_BLOCK_BYTES, dot_row_iq4_nl_q8_1_for_tier,
    dot_row_iq4_nl_q8_1_scalar, qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier,
    qmm_rows4_tok4_iq4_nl_q8_1_scalar, qmv_rows4_iq4_nl_q8_1_for_tier,
    qmv_rows8_iq4_nl_q8_1_for_tier, qmv_rows8_iq4_nl_q8_1_scalar,
};
use crate::{
    blocks::{BlockIQ4_NL, BlockQ8_1, KVALUES_IQ4NL, Q8_BLOCK_ELEMS, i32_to_f32},
    kernels::{
        tile_gguf::qmv_tile_iq4_nl_q8_1_scalar,
        tile_qmv::{Q8_1Block, TILE_LANES},
    },
    supported_tiers,
    table::CpuKernelTable,
    tier::CpuKernelTier,
};

const BLOCK_COUNTS: [usize; 7] = [0, 1, 3, 5, 17, 65, 80];

fn dot_row_iq4_nl_q8_1_fma_ref(row: &[u8], x: &[BlockQ8_1]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let mut acc = 0.0f32;
    for (wb, xb) in wc.iter().zip(x.iter()) {
        let wd = f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let xq = xb.qs();
        let mut prod = 0i32;
        for j in 0..16 {
            let byte = wb[2 + j];
            let lo = KVALUES_IQ4NL[usize::from(byte & 0x0F)];
            let hi = KVALUES_IQ4NL[usize::from(byte >> 4)];
            prod += i32::from(lo) * i32::from(xq[j]) + i32::from(hi) * i32::from(xq[16 + j]);
        }
        acc = (wd * xb.d()).mul_add(i32_to_f32(prod), acc);
    }
    acc
}

fn rand_byte(rng: &mut RomuDuoJrRand) -> u8 {
    rng.next().to_le_bytes()[4]
}

fn scale_f16_bits(row: usize, blk: usize, seed: u32) -> u16 {
    let tag = (row * 11 + blk * 5 + (seed as usize)) % 9;
    match tag {
        0 => 0x0000,
        1 => 0x8000,
        2 => f16::from_f32(-0.0625).to_bits(),
        3 => 0x0001,
        _ => {
            let mag = 0.025 * f32::from(u8::try_from((tag % 6) + 1).expect("small tag"));
            let signed = if (row + blk).is_multiple_of(2) {
                mag
            } else {
                -mag
            };
            f16::from_f32(signed).to_bits()
        }
    }
}

fn make_iq4_nl_row(n_blocks: usize, row: usize, seed: u32) -> (Vec<u8>, Vec<BlockIQ4_NL>) {
    let mut rng = RomuDuoJrRand::with_seed(
        u64::from(seed)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(u64::try_from(row).expect("row fits u64") * 733 + 5),
    );
    let mut raw = Vec::with_capacity(n_blocks * RAW_IQ4_NL_BLOCK_BYTES);
    let mut blks = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let d_bits = scale_f16_bits(row, blk, seed);
        let mut qs = [0u8; 16];
        for (j, slot) in qs.iter_mut().enumerate() {
            *slot = if blk == 0 {
                // Exercise every 4-bit codebook index 0..=15 in both low and high nibbles.
                let lo = u8::try_from(j).expect("j < 16");
                let hi = 15u8 - lo;
                lo | (hi << 4)
            } else {
                rand_byte(&mut rng)
            };
        }
        raw.extend_from_slice(&d_bits.to_le_bytes());
        raw.extend_from_slice(&qs);
        blks.push(BlockIQ4_NL { d: d_bits, qs });
    }
    (raw, blks)
}

fn make_q8_1_vec(n_blocks: usize, seed: u32) -> Vec<BlockQ8_1> {
    let mut rng = RomuDuoJrRand::with_seed(u64::from(seed).wrapping_add(29));
    (0..n_blocks)
        .map(|blk| {
            if blk % 7 == 3 {
                return BlockQ8_1::zeroed();
            }
            let mut vals = [0.0f32; Q8_BLOCK_ELEMS];
            for slot in &mut vals {
                let raw = i16::from(rand_byte(&mut rng)) - 128;
                *slot = f32::from(raw) * 0.02;
            }
            BlockQ8_1::from_slice(&vals)
        })
        .collect()
}

fn assert_iq4_parity(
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
fn iq4_nl_contiguous_rows_and_qmm4x4_match_scalar_and_tile_reference() {
    let tiers = supported_tiers();
    for &n_blocks in &BLOCK_COUNTS {
        let mut raw_rows = Vec::with_capacity(IQ4_TILE8_LANES);
        let mut blk_rows = Vec::with_capacity(IQ4_TILE8_LANES);
        for r in 0..IQ4_TILE8_LANES {
            let (raw, blks) = make_iq4_nl_row(n_blocks, r, 0x1404_0001);
            raw_rows.push(raw);
            blk_rows.push(blks);
        }
        let rows8: [&[u8]; IQ4_TILE8_LANES] = core::array::from_fn(|r| raw_rows[r].as_slice());
        let rows4: [&[u8]; TILE_LANES] = core::array::from_fn(|r| raw_rows[r].as_slice());

        let xs_owned: Vec<Vec<BlockQ8_1>> = (0..IQ4_GEMM_TOK_LANES)
            .map(|t| {
                make_q8_1_vec(
                    n_blocks,
                    0x2404_0000_u32.wrapping_add(u32::try_from(t).expect("t fits u32") * 409),
                )
            })
            .collect();
        let xs4: [&[BlockQ8_1]; IQ4_GEMM_TOK_LANES] =
            core::array::from_fn(|t| xs_owned[t].as_slice());

        let tile4: Vec<[BlockIQ4_NL; TILE_LANES]> = (0..n_blocks)
            .map(|b| core::array::from_fn(|r| blk_rows[r][b]))
            .collect();
        let tile_ref = qmv_tile_iq4_nl_q8_1_scalar(&tile4, xs4[0]);

        let ref_rows8 = qmv_rows8_iq4_nl_q8_1_scalar(rows8, xs4[0]);
        let ref_rows8_fma: [f32; IQ4_TILE8_LANES] =
            core::array::from_fn(|r| dot_row_iq4_nl_q8_1_fma_ref(rows8[r], xs4[0]));
        let ref_qmm = qmm_rows4_tok4_iq4_nl_q8_1_scalar(rows4, xs4);
        let ref_qmm_fma: [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES] = core::array::from_fn(|t| {
            core::array::from_fn(|r| dot_row_iq4_nl_q8_1_fma_ref(rows4[r], xs4[t]))
        });
        for lane in 0..TILE_LANES {
            assert_eq!(ref_rows8[lane].to_bits(), tile_ref[lane].to_bits());
        }

        for &tier in &tiers {
            let tbl = CpuKernelTable::for_tier(tier);
            let got8 = qmv_rows8_iq4_nl_q8_1_for_tier(tier, rows8, xs4[0]);
            let got4 = qmv_rows4_iq4_nl_q8_1_for_tier(tier, rows4, xs4[0]);
            let got_qmm = tbl.qmm_rows4_tok4_iq4_nl_q8_1(rows4, xs4);

            for lane in 0..IQ4_TILE8_LANES {
                let got1 = dot_row_iq4_nl_q8_1_for_tier(tier, rows8[lane], xs4[0]);
                let ref1 = dot_row_iq4_nl_q8_1_scalar(rows8[lane], xs4[0]);
                assert_eq!(ref1.to_bits(), ref_rows8[lane].to_bits());
                assert_eq!(
                    got8[lane].to_bits(),
                    got1.to_bits(),
                    "iq4_nl rows8 vs dot1 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
                assert_iq4_parity(
                    got8[lane],
                    ref_rows8[lane],
                    ref_rows8_fma[lane],
                    tier,
                    &format!("iq4_nl rows8 n_blocks={n_blocks} lane={lane}"),
                );
            }
            for lane in 0..TILE_LANES {
                assert_eq!(
                    got4[lane].to_bits(),
                    got8[lane].to_bits(),
                    "iq4_nl rows4 vs rows8 mismatch tier={tier:?} n_blocks={n_blocks} lane={lane}"
                );
            }
            for tok in 0..IQ4_GEMM_TOK_LANES {
                let per_tok = qmv_rows4_iq4_nl_q8_1_for_tier(tier, rows4, xs4[tok]);
                for lane in 0..TILE_LANES {
                    assert_eq!(
                        got_qmm[tok][lane].to_bits(),
                        per_tok[lane].to_bits(),
                        "iq4_nl qmm4x4 vs rows4 mismatch tier={tier:?} n_blocks={n_blocks} tok={tok} lane={lane}"
                    );
                    assert_iq4_parity(
                        got_qmm[tok][lane],
                        ref_qmm[tok][lane],
                        ref_qmm_fma[tok][lane],
                        tier,
                        &format!("iq4_nl qmm4x4 n_blocks={n_blocks} tok={tok} lane={lane}"),
                    );
                }
            }

            if n_blocks > 3 {
                let split = if n_blocks > 64 { 64 } else { 3 };
                let lo_bytes = split * RAW_IQ4_NL_BLOCK_BYTES;
                let rows4_lo: [&[u8]; TILE_LANES] = core::array::from_fn(|r| &rows4[r][..lo_bytes]);
                let rows4_hi: [&[u8]; TILE_LANES] = core::array::from_fn(|r| &rows4[r][lo_bytes..]);
                let xs4_lo: [&[BlockQ8_1]; IQ4_GEMM_TOK_LANES] =
                    core::array::from_fn(|t| &xs4[t][..split]);
                let xs4_hi: [&[BlockQ8_1]; IQ4_GEMM_TOK_LANES] =
                    core::array::from_fn(|t| &xs4[t][split..]);
                let mut acc = [[0.0f32; TILE_LANES]; IQ4_GEMM_TOK_LANES];
                qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier(tier, rows4_lo, xs4_lo, &mut acc);
                qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier(tier, rows4_hi, xs4_hi, &mut acc);
                for tok in 0..IQ4_GEMM_TOK_LANES {
                    for lane in 0..TILE_LANES {
                        assert_eq!(
                            acc[tok][lane].to_bits(),
                            got_qmm[tok][lane].to_bits(),
                            "iq4_nl k-strip acc mismatch tier={tier:?} n_blocks={n_blocks} tok={tok} lane={lane}"
                        );
                    }
                }
            }
        }
    }
}
