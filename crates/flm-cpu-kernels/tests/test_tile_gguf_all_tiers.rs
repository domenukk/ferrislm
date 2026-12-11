// verification-level: V3
//! Cross-tier parity and Gate-R sensitivity tests for `tile_gguf` kernels (`Q8_0`, `IQ4_NL`, `Q4_K`, `Q6_K`).

use flm_cpu_kernels::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K, CpuFeatureSet, CpuKernelTable,
    CpuKernelTier, K_SCALE_BYTES, Q8_BLOCK_ELEMS, QK_K,
    kernels::{
        tile_gguf::{
            IQ4_NL_QS_BYTES, IQ4_XS_QS_BYTES, IQ4_XS_SCALES_L_BYTES, Iq4XsBlock, Q2_K_QS_BYTES,
            Q2_K_SCALES_BYTES, Q2kBlock, Q3_K_HMASK_BYTES, Q3_K_QS_BYTES, Q3kBlock, Q4_K_QS_BYTES,
            Q5_K_QH_BYTES, Q5_K_QS_BYTES, Q5kBlock, Q6_K_QH_BYTES, Q6_K_QL_BYTES, Q6_K_SCALES,
            Q6kBlock, Q8_K_BSUMS, qmv_tile_iq4_nl_q8_1_scalar, qmv_tile_iq4_xs_q8_k_scalar,
            qmv_tile_pair_q8_0_q8_1_scalar, qmv_tile_q2_k_q8_k_scalar, qmv_tile_q3_k_q8_k_scalar,
            qmv_tile_q4_k_q8_k_scalar, qmv_tile_q5_k_q8_k_scalar, qmv_tile_q6_k_q8_k_scalar,
            qmv_tile_q8_0_q8_1_scalar, vec_dot_q6_k_q8_k_scalar,
        },
        tile_qmv::TILE_LANES,
    },
};
use half::f16;

#[derive(Clone, Copy, Debug)]
struct TestBlockQ6K {
    ql: [u8; Q6_K_QL_BYTES],
    qh: [u8; Q6_K_QH_BYTES],
    scales: [i8; Q6_K_SCALES],
    d: u16,
}

impl Q6kBlock for TestBlockQ6K {
    fn ql(&self) -> &[u8; Q6_K_QL_BYTES] {
        &self.ql
    }

    fn qh(&self) -> &[u8; Q6_K_QH_BYTES] {
        &self.qh
    }

    fn scales(&self) -> &[i8; Q6_K_SCALES] {
        &self.scales
    }

    fn d_bits(&self) -> u16 {
        self.d
    }
}

#[inline]
const fn u32_from_usize(v: usize) -> u32 {
    let [b0, b1, b2, b3, ..] = v.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[inline]
fn f32_from_usize(v: usize) -> f32 {
    let [b0, b1, ..] = v.to_le_bytes();
    f32::from(u16::from_le_bytes([b0, b1]))
}

#[inline]
const fn high_u8(h: u32) -> u8 {
    h.to_le_bytes()[3]
}

#[inline]
fn centered_i8(h: u32, modulus: i16, offset: i16) -> i8 {
    let rem = i16::from(high_u8(h)) % modulus - offset;
    rem.to_le_bytes()[0].cast_signed()
}

fn make_q8_1_vec(n_blocks: usize, seed: u32) -> Vec<BlockQ8_1> {
    (0..n_blocks)
        .map(|b| {
            let mut vals = [0.0f32; Q8_BLOCK_ELEMS];
            for (k, slot) in vals.iter_mut().enumerate() {
                let idx = u32_from_usize(b * Q8_BLOCK_ELEMS + k) ^ seed;
                let byte = idx
                    .wrapping_mul(1_103_515_245)
                    .wrapping_add(12_345)
                    .to_le_bytes()[2];
                let s = i16::from(byte) - 128;
                *slot = f32::from(s) * 0.03125;
            }
            BlockQ8_1::from_slice(&vals)
        })
        .collect()
}

fn make_q8_k_vec(n_blocks: usize, seed: u32) -> Vec<BlockQ8_K> {
    (0..n_blocks)
        .map(|b| {
            let mut qs = [0i8; QK_K];
            for (k, slot) in qs.iter_mut().enumerate() {
                let idx = u32_from_usize(b * QK_K + k) ^ seed;
                let h = idx.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *slot = centered_i8(h, 251, 125);
            }
            let mut bsums = [0i16; Q8_K_BSUMS];
            for (seg, bsum_slot) in bsums.iter_mut().enumerate() {
                let base = seg * 16;
                let mut sum = 0i16;
                for k in 0..16 {
                    if let Some(&q) = qs.get(base + k) {
                        sum = sum.saturating_add(i16::from(q));
                    }
                }
                *bsum_slot = sum;
            }
            let d = 0.015_625_f32 * (f32_from_usize(b) * 0.25 + 0.75);
            BlockQ8_K { d, qs, bsums }
        })
        .collect()
}

fn make_q8_0_tile(n_blocks: usize, seed: u32) -> Vec<[BlockQ8_0; TILE_LANES]> {
    (0..n_blocks)
        .map(|b| {
            std::array::from_fn(|r| {
                let mut qs = [0i8; Q8_BLOCK_ELEMS];
                for (k, slot) in qs.iter_mut().enumerate() {
                    let h = (u32_from_usize(b * 131 + r * 37 + k * 17) ^ seed)
                        .wrapping_mul(0x9E37_79B9);
                    *slot = centered_i8(h, 251, 125);
                }
                let scale = 0.025_f32 * ((f32_from_usize(r) + 1.0) + f32_from_usize(b) * 0.125);
                BlockQ8_0 {
                    d: f16::from_f32(scale).to_bits(),
                    qs,
                }
            })
        })
        .collect()
}

fn make_iq4_nl_tile(n_blocks: usize, seed: u32) -> Vec<[BlockIQ4_NL; TILE_LANES]> {
    (0..n_blocks)
        .map(|b| {
            std::array::from_fn(|r| {
                let mut qs = [0u8; IQ4_NL_QS_BYTES];
                for (k, slot) in qs.iter_mut().enumerate() {
                    let h =
                        (u32_from_usize(b * 97 + r * 53 + k * 29) ^ seed).wrapping_mul(0x85EB_CA6B);
                    *slot = high_u8(h);
                }
                let scale = 0.0375_f32 * ((f32_from_usize(r) + 0.5) - f32_from_usize(b) * 0.1);
                BlockIQ4_NL {
                    d: f16::from_f32(scale).to_bits(),
                    qs,
                }
            })
        })
        .collect()
}

fn make_q4_k_tile(n_blocks: usize, seed: u32) -> Vec<[BlockQ4_K; TILE_LANES]> {
    (0..n_blocks)
        .map(|b| {
            std::array::from_fn(|r| {
                let mut scales = [0u8; K_SCALE_BYTES];
                for (k, slot) in scales.iter_mut().enumerate() {
                    let h =
                        (u32_from_usize(b * 73 + r * 41 + k * 19) ^ seed).wrapping_mul(0xC2B2_AE35);
                    *slot = high_u8(h);
                }
                let mut qs = [0u8; Q4_K_QS_BYTES];
                for (k, slot) in qs.iter_mut().enumerate() {
                    let h = (u32_from_usize(b * 151 + r * 67 + k * 13) ^ seed)
                        .wrapping_mul(0x27D4_EB2F);
                    *slot = high_u8(h);
                }
                let d = f16::from_f32(0.03125 * (f32_from_usize(r) + 1.25)).to_bits();
                let dmin = f16::from_f32(0.015_625 * (f32_from_usize(b) + 0.75)).to_bits();
                BlockQ4_K {
                    d,
                    dmin,
                    scales,
                    qs,
                }
            })
        })
        .collect()
}

fn make_q6_k_tile(n_blocks: usize, seed: u32) -> Vec<[TestBlockQ6K; TILE_LANES]> {
    (0..n_blocks)
        .map(|b| {
            std::array::from_fn(|r| {
                let mut ql = [0u8; Q6_K_QL_BYTES];
                for (k, slot) in ql.iter_mut().enumerate() {
                    let h =
                        (u32_from_usize(b * 83 + r * 47 + k * 11) ^ seed).wrapping_mul(0x9E37_79B9);
                    *slot = high_u8(h);
                }
                let mut qh = [0u8; Q6_K_QH_BYTES];
                for (k, slot) in qh.iter_mut().enumerate() {
                    let h = (u32_from_usize(b * 109 + r * 59 + k * 23) ^ seed)
                        .wrapping_mul(0x85EB_CA6B);
                    *slot = high_u8(h);
                }
                let mut scales = [0i8; Q6_K_SCALES];
                for (k, slot) in scales.iter_mut().enumerate() {
                    let h =
                        (u32_from_usize(b * 61 + r * 31 + k * 7) ^ seed).wrapping_mul(0xC2B2_AE35);
                    *slot = centered_i8(h, 63, 31);
                }
                let d = f16::from_f32(0.019_531_25 * (f32_from_usize(r) + 1.5)).to_bits();
                TestBlockQ6K { ql, qh, scales, d }
            })
        })
        .collect()
}

#[test]
fn qmv_tile_q8_0_and_pair_match_scalar_across_all_tiers() {
    let features = CpuFeatureSet::detect();
    let tile_a = make_q8_0_tile(7, 0x1111_2222);
    let tile_b = make_q8_0_tile(7, 0x3333_4444);
    let x = make_q8_1_vec(7, 0x5555_6666);

    let ref_a = qmv_tile_q8_0_q8_1_scalar(&tile_a, &x);
    let ref_pair = qmv_tile_pair_q8_0_q8_1_scalar(&tile_a, &tile_b, &x);
    assert_eq!(ref_a.map(f32::to_bits), ref_pair.0.map(f32::to_bits));

    // Also verify against single-row `vec_dot_q8_0_q8_1_blocks`
    let scalar_table = CpuKernelTable::for_tier(CpuKernelTier::Scalar);
    for (r, &ref_lane) in ref_a.iter().enumerate() {
        let row_blocks: Vec<BlockQ8_0> = tile_a.iter().map(|pack| pack[r]).collect();
        let row_dot = scalar_table.vec_dot_q8_0_q8_1_blocks(&row_blocks, &x);
        assert_eq!(
            ref_lane.to_bits(),
            row_dot.to_bits(),
            "Q8_0 tile lane {r} disagrees with single-row scalar dot"
        );
    }

    for tier in features.supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        let got_a = table.qmv_tile_q8_0_q8_1(&tile_a, &x);
        let got_pair = table.qmv_tile_pair_q8_0_q8_1(&tile_a, &tile_b, &x);
        for r in 0..TILE_LANES {
            assert_eq!(
                got_a[r].to_bits(),
                ref_a[r].to_bits(),
                "qmv_tile_q8_0_q8_1 tier {tier:?} lane {r}: got {} vs ref {}",
                got_a[r],
                ref_a[r]
            );
            assert_eq!(
                got_pair.0[r].to_bits(),
                ref_pair.0[r].to_bits(),
                "qmv_tile_pair_q8_0_q8_1.0 tier {tier:?} lane {r}"
            );
            assert_eq!(
                got_pair.1[r].to_bits(),
                ref_pair.1[r].to_bits(),
                "qmv_tile_pair_q8_0_q8_1.1 tier {tier:?} lane {r}"
            );
        }
    }
}

#[test]
fn qmv_tile_iq4_nl_matches_scalar_across_all_tiers() {
    let features = CpuFeatureSet::detect();
    let tile = make_iq4_nl_tile(9, 0xAAAA_BBBB);
    let x = make_q8_1_vec(9, 0xCCCC_DDDD);

    let ref_lanes = qmv_tile_iq4_nl_q8_1_scalar(&tile, &x);
    let scalar_table = CpuKernelTable::for_tier(CpuKernelTier::Scalar);
    for (r, &ref_lane) in ref_lanes.iter().enumerate() {
        let row_blocks: Vec<BlockIQ4_NL> = tile.iter().map(|pack| pack[r]).collect();
        let row_dot = scalar_table.vec_dot_iq4_nl_q8_1_blocks(&row_blocks, &x);
        assert_eq!(
            ref_lane.to_bits(),
            row_dot.to_bits(),
            "IQ4_NL tile lane {r} disagrees with single-row scalar dot"
        );
    }

    for tier in features.supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        let got = table.qmv_tile_iq4_nl_q8_1(&tile, &x);
        for r in 0..TILE_LANES {
            assert_eq!(
                got[r].to_bits(),
                ref_lanes[r].to_bits(),
                "qmv_tile_iq4_nl_q8_1 tier {tier:?} lane {r}: got {} vs ref {}",
                got[r],
                ref_lanes[r]
            );
        }

        // Gate-R sensitivity check: mutating high nibble in block 4 lane 2 must change lane 2 only
        let mut mutated = tile.clone();
        mutated[4][2].qs[7] ^= 0xF0;
        let got_mut = table.qmv_tile_iq4_nl_q8_1(&mutated, &x);
        assert_ne!(
            got_mut[2].to_bits(),
            got[2].to_bits(),
            "IQ4_NL tier {tier:?} ignored high-nibble weight mutation"
        );
        assert_eq!(got_mut[0].to_bits(), got[0].to_bits());
        assert_eq!(got_mut[1].to_bits(), got[1].to_bits());
        assert_eq!(got_mut[3].to_bits(), got[3].to_bits());
    }
}

#[test]
fn qmv_tile_q4_k_matches_scalar_across_all_tiers() {
    let features = CpuFeatureSet::detect();
    let tile = make_q4_k_tile(5, 0x1357_9BDF);
    let x = make_q8_k_vec(5, 0x2468_ACE0);

    let ref_lanes = qmv_tile_q4_k_q8_k_scalar(&tile, &x);
    let scalar_table = CpuKernelTable::for_tier(CpuKernelTier::Scalar);
    for (r, &ref_lane) in ref_lanes.iter().enumerate() {
        let row_blocks: Vec<BlockQ4_K> = tile.iter().map(|pack| pack[r]).collect();
        let row_dot = scalar_table.vec_dot_q4_k_q8_k_blocks(&row_blocks, &x);
        assert_eq!(
            ref_lane.to_bits(),
            row_dot.to_bits(),
            "Q4_K tile lane {r} disagrees with single-row scalar dot"
        );
    }

    for tier in features.supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        let got = table.qmv_tile_q4_k_q8_k(&tile, &x);
        for r in 0..TILE_LANES {
            assert_eq!(
                got[r].to_bits(),
                ref_lanes[r].to_bits(),
                "qmv_tile_q4_k_q8_k tier {tier:?} lane {r}: got {} vs ref {}",
                got[r],
                ref_lanes[r]
            );
        }

        // Gate-R sensitivity check: mutating `dmin` in block 2 lane 1 must change lane 1 only
        let mut mutated = tile.clone();
        mutated[2][1].dmin = f16::from_f32(0.25).to_bits();
        let got_mut = table.qmv_tile_q4_k_q8_k(&mutated, &x);
        assert_ne!(
            got_mut[1].to_bits(),
            got[1].to_bits(),
            "Q4_K tier {tier:?} ignored dmin mutation"
        );
        assert_eq!(got_mut[0].to_bits(), got[0].to_bits());
        assert_eq!(got_mut[2].to_bits(), got[2].to_bits());
        assert_eq!(got_mut[3].to_bits(), got[3].to_bits());
    }
}

#[test]
fn qmv_tile_q6_k_and_vec_dot_match_scalar_across_all_tiers() {
    let features = CpuFeatureSet::detect();
    let tile = make_q6_k_tile(4, 0xCAFE_BABE);
    let x = make_q8_k_vec(4, 0xDEAD_BEEF);

    let ref_lanes = qmv_tile_q6_k_q8_k_scalar(&tile, &x);

    for tier in features.supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        let got = table.qmv_tile_q6_k_q8_k(&tile, &x);
        for r in 0..TILE_LANES {
            assert_eq!(
                got[r].to_bits(),
                ref_lanes[r].to_bits(),
                "qmv_tile_q6_k_q8_k tier {tier:?} lane {r}: got {} vs ref {}",
                got[r],
                ref_lanes[r]
            );
        }

        for (pack, x_blk) in tile.iter().zip(x.iter()) {
            for w_blk in pack {
                let ref_single = vec_dot_q6_k_q8_k_scalar(w_blk, x_blk);
                let got_single = table.vec_dot_q6_k_q8_k(w_blk, x_blk);
                assert_eq!(
                    got_single.to_bits(),
                    ref_single.to_bits(),
                    "vec_dot_q6_k_q8_k tier {tier:?}: got {got_single} vs ref {ref_single}"
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TestBlockQ5K {
    d: u16,
    dmin: u16,
    scales: [u8; K_SCALE_BYTES],
    qh: [u8; Q5_K_QH_BYTES],
    qs: [u8; Q5_K_QS_BYTES],
}

impl Q5kBlock for TestBlockQ5K {
    fn d_bits(&self) -> u16 {
        self.d
    }
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }
    fn qh(&self) -> &[u8; Q5_K_QH_BYTES] {
        &self.qh
    }
    fn qs(&self) -> &[u8; Q5_K_QS_BYTES] {
        &self.qs
    }
}

#[derive(Clone, Copy)]
struct TestBlockQ3K {
    hmask: [u8; Q3_K_HMASK_BYTES],
    qs: [u8; Q3_K_QS_BYTES],
    scales: [u8; K_SCALE_BYTES],
    d: u16,
}

impl Q3kBlock for TestBlockQ3K {
    fn d_bits(&self) -> u16 {
        self.d
    }
    fn hmask(&self) -> &[u8; Q3_K_HMASK_BYTES] {
        &self.hmask
    }
    fn qs(&self) -> &[u8; Q3_K_QS_BYTES] {
        &self.qs
    }
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }
}

#[derive(Clone, Copy)]
struct TestBlockQ2K {
    scales: [u8; Q2_K_SCALES_BYTES],
    qs: [u8; Q2_K_QS_BYTES],
    d: u16,
    dmin: u16,
}

impl Q2kBlock for TestBlockQ2K {
    fn d_bits(&self) -> u16 {
        self.d
    }
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }
    fn scales(&self) -> &[u8; Q2_K_SCALES_BYTES] {
        &self.scales
    }
    fn qs(&self) -> &[u8; Q2_K_QS_BYTES] {
        &self.qs
    }
}

#[derive(Clone, Copy)]
struct TestBlockIq4Xs {
    d: u16,
    scales_h: u16,
    scales_l: [u8; IQ4_XS_SCALES_L_BYTES],
    qs: [u8; IQ4_XS_QS_BYTES],
}

impl Iq4XsBlock for TestBlockIq4Xs {
    fn d_bits(&self) -> u16 {
        self.d
    }
    fn scales_h(&self) -> u16 {
        self.scales_h
    }
    fn scales_l(&self) -> &[u8; IQ4_XS_SCALES_L_BYTES] {
        &self.scales_l
    }
    fn qs(&self) -> &[u8; IQ4_XS_QS_BYTES] {
        &self.qs
    }
}

fn fill_bytes<const N: usize>(seed: u32) -> [u8; N] {
    std::array::from_fn(|i| high_u8((u32_from_usize(i * 37 + 11) ^ seed).wrapping_mul(0x9E37_79B9)))
}

#[test]
fn qmv_tile_q5_k_q3_k_q2_k_iq4_xs_match_scalar_across_all_tiers() {
    let features = CpuFeatureSet::detect();
    let x = make_q8_k_vec(5, 0x0102_0304);

    let q5_tile: Vec<[TestBlockQ5K; TILE_LANES]> = (0..5)
        .map(|b| {
            std::array::from_fn(|r| {
                let s = u32_from_usize(b * 97 + r * 31) ^ 0xA5A5_1234;
                TestBlockQ5K {
                    d: f16::from_f32(0.025 * (f32_from_usize(r) + 1.0)).to_bits(),
                    dmin: f16::from_f32(0.0125 * (f32_from_usize(b) + 0.5)).to_bits(),
                    scales: fill_bytes(s),
                    qh: fill_bytes(s ^ 0x1111),
                    qs: fill_bytes(s ^ 0x2222),
                }
            })
        })
        .collect();
    let q3_tile: Vec<[TestBlockQ3K; TILE_LANES]> = (0..5)
        .map(|b| {
            std::array::from_fn(|r| {
                let s = u32_from_usize(b * 89 + r * 43) ^ 0x5A5A_4321;
                TestBlockQ3K {
                    hmask: fill_bytes(s),
                    qs: fill_bytes(s ^ 0x3333),
                    scales: fill_bytes(s ^ 0x4444),
                    d: f16::from_f32(0.03125 * (f32_from_usize(r) + 0.75)).to_bits(),
                }
            })
        })
        .collect();
    let q2_tile: Vec<[TestBlockQ2K; TILE_LANES]> = (0..5)
        .map(|b| {
            std::array::from_fn(|r| {
                let s = u32_from_usize(b * 71 + r * 53) ^ 0x7777_8888;
                TestBlockQ2K {
                    scales: fill_bytes(s),
                    qs: fill_bytes(s ^ 0x5555),
                    d: f16::from_f32(0.04 * (f32_from_usize(r) + 1.25)).to_bits(),
                    dmin: f16::from_f32(0.02 * (f32_from_usize(b) + 0.5)).to_bits(),
                }
            })
        })
        .collect();
    let iq4_xs_tile: Vec<[TestBlockIq4Xs; TILE_LANES]> = (0..5)
        .map(|b| {
            std::array::from_fn(|r| {
                let s = u32_from_usize(b * 61 + r * 67) ^ 0x9999_AAAA;
                let [sh0, sh1] = fill_bytes::<2>(s ^ 0x6666);
                TestBlockIq4Xs {
                    d: f16::from_f32(0.015 * (f32_from_usize(r) + 1.5)).to_bits(),
                    scales_h: u16::from_le_bytes([sh0, sh1]),
                    scales_l: fill_bytes(s ^ 0x7777),
                    qs: fill_bytes(s ^ 0x8888),
                }
            })
        })
        .collect();

    let ref_q5 = qmv_tile_q5_k_q8_k_scalar(&q5_tile, &x);
    let ref_q3 = qmv_tile_q3_k_q8_k_scalar(&q3_tile, &x);
    let ref_q2 = qmv_tile_q2_k_q8_k_scalar(&q2_tile, &x);
    let ref_iq4 = qmv_tile_iq4_xs_q8_k_scalar(&iq4_xs_tile, &x);

    for tier in features.supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        assert_eq!(
            table.qmv_tile_q5_k_q8_k(&q5_tile, &x).map(f32::to_bits),
            ref_q5.map(f32::to_bits),
            "Q5_K mismatch on {tier:?}"
        );
        assert_eq!(
            table.qmv_tile_q3_k_q8_k(&q3_tile, &x).map(f32::to_bits),
            ref_q3.map(f32::to_bits),
            "Q3_K mismatch on {tier:?}"
        );
        assert_eq!(
            table.qmv_tile_q2_k_q8_k(&q2_tile, &x).map(f32::to_bits),
            ref_q2.map(f32::to_bits),
            "Q2_K mismatch on {tier:?}"
        );
        assert_eq!(
            table
                .qmv_tile_iq4_xs_q8_k(&iq4_xs_tile, &x)
                .map(f32::to_bits),
            ref_iq4.map(f32::to_bits),
            "IQ4_XS mismatch on {tier:?}"
        );
    }
}
