// verification-level: V5
//! Acceptance tests for the fused 4-row tile `Affine4 × Q8_1` kernel (`L141.C.1`).
//!
//! Verifies:
//! 1. Every supported tier's [`CpuKernelTable::qmv_tile_affine4_q8_1`] is bit-identical to the
//!    scalar reference [`qmv_tile_affine4_q8_1_with`] across group sizes and block counts,
//!    including a trailing partial group;
//! 2. Each output lane equals the single-row dot of its own row, so the `hadd` reduction keeps
//!    rows in lane order;
//! 3. **Gate R:** perturbing one lane's bias changes exactly that lane, proving the bias term and
//!    the per-lane parameter mapping are load-bearing.
#![cfg(test)]

use std::convert::identity;

use flm_cpu_kernels::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K, CpuKernelTable, K_SCALE_BYTES,
    Q8_BLOCK_ELEMS, QK_K,
    blocks::i32_to_f32,
    kernels::{
        scalar,
        tile_gguf::{
            IQ4_NL_QS_BYTES, Q4_K_QS_BYTES, qmv_tile_iq4_nl_q8_1_scalar, qmv_tile_q4_k_q8_k_scalar,
            qmv_tile_q8_0_q8_1_scalar,
        },
        tile_qmv::{
            ROW_BLOCK_WORDS, TILE_BLOCK_WORDS, TILE_LANES, TileBlockWords, TileLanes,
            qmv_tile_affine4_q8_1_with,
        },
    },
    supported_tiers,
};

/// Activation blocks per quantization group exercised (group sizes 32, 64, 128).
const BLOCKS_PER_GROUP_CASES: [usize; 3] = [1, 2, 4];
/// Activation block counts exercised; 3 and 17 leave a trailing partial group.
const NUM_BLOCKS_CASES: [usize; 4] = [1, 3, 8, 17];
/// Random trials per shape.
const TRIALS_PER_SHAPE: usize = 8;
/// Seed for the deterministic operand generator.
const SEED: u64 = 0x0001_41C0_01F0_5ED7_u64;
/// Bias perturbation applied to one lane in the Gate R test.
const GATE_R_BIAS_DELTA: f32 = 0.5;

struct Lcg(u64);

impl Lcg {
    const fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    const fn next_u32(&mut self) -> u32 {
        let b = self.next_u64().to_le_bytes();
        u32::from_le_bytes([b[4], b[5], b[6], b[7]])
    }

    const fn next_i8_sym(&mut self) -> i8 {
        let v = self.next_u64().to_le_bytes()[5].cast_signed();
        if v == i8::MIN { -127 } else { v }
    }

    /// Uniform `f32` in `[-1, 1)` built from 16 random bits (exactly representable).
    fn next_unit_f32(&mut self) -> f32 {
        let b = self.next_u64().to_le_bytes();
        let bits = i16::from_le_bytes([b[6], b[7]]);
        f32::from(bits) / 32_768.0
    }
}

struct TileCase {
    words: Vec<TileBlockWords>,
    scales: Vec<TileLanes>,
    biases: Vec<TileLanes>,
    x: Vec<BlockQ8_1>,
    blocks_per_group: usize,
}

impl TileCase {
    fn random(rng: &mut Lcg, num_blocks: usize, blocks_per_group: usize) -> Self {
        let num_groups = num_blocks.div_ceil(blocks_per_group);
        let words = std::iter::repeat_with(|| std::array::from_fn(|_lane| rng.next_u32()))
            .take(num_blocks)
            .collect();
        let scales = std::iter::repeat_with(|| std::array::from_fn(|_group| rng.next_unit_f32()))
            .take(num_groups)
            .collect();
        let biases = std::iter::repeat_with(|| std::array::from_fn(|_group| rng.next_unit_f32()))
            .take(num_groups)
            .collect();
        let x = std::iter::repeat_with(|| {
            let qs: [i8; Q8_BLOCK_ELEMS] = std::array::from_fn(|_elem| rng.next_i8_sym());
            let d = rng.next_unit_f32().abs() + f32::EPSILON;
            let q_sum: i32 = qs.iter().map(|&q| i32::from(q)).sum();
            BlockQ8_1::from_raw(d, d * i32_to_f32(q_sum), qs)
        })
        .take(num_blocks)
        .collect();
        Self {
            words,
            scales,
            biases,
            x,
            blocks_per_group,
        }
    }

    fn eval(&self, table: &CpuKernelTable) -> TileLanes {
        table.qmv_tile_affine4_q8_1(
            &self.words,
            &self.scales,
            &self.biases,
            self.blocks_per_group,
            &self.x,
        )
    }

    fn reference(&self) -> TileLanes {
        qmv_tile_affine4_q8_1_with(
            scalar::dot_affine4_q8_1_x4,
            &self.words,
            &self.scales,
            &self.biases,
            self.blocks_per_group,
            &self.x,
            (identity, identity),
        )
    }

    /// Lane `lane` computed from its own row only, with the single-row integer dot.
    fn single_row_lane(&self, lane: usize) -> f32 {
        let mut acc = 0.0f32;
        let groups = self
            .x
            .chunks(self.blocks_per_group)
            .zip(self.words.chunks(self.blocks_per_group))
            .zip(self.scales.iter().zip(&self.biases));
        for ((blocks, words), (sc, bi)) in groups {
            let (Some(&s), Some(&b)) = (sc.get(lane), bi.get(lane)) else {
                return f32::NAN;
            };
            for (blk, w) in blocks.iter().zip(words) {
                let row_start = lane * ROW_BLOCK_WORDS;
                let row = w.get(row_start..row_start + ROW_BLOCK_WORDS).unwrap_or(&[]);
                let dot = scalar::dot_affine4_q8_1(&blk.qs, row);
                acc += (s * blk.d) * i32_to_f32(dot) + b * blk.sum;
            }
        }
        acc
    }
}

fn to_bits(lanes: TileLanes) -> [u32; TILE_LANES] {
    lanes.map(f32::to_bits)
}

#[test]
fn test_fused_tile_qmv_bit_identical_to_scalar_reference_on_every_tier() {
    assert_eq!(TILE_BLOCK_WORDS, TILE_LANES * ROW_BLOCK_WORDS);
    let tiers = supported_tiers();
    assert!(
        !tiers.is_empty(),
        "at least the scalar tier must be supported"
    );
    let mut rng = Lcg(SEED);
    let mut checked = 0usize;
    for &blocks_per_group in &BLOCKS_PER_GROUP_CASES {
        for &num_blocks in &NUM_BLOCKS_CASES {
            for _ in 0..TRIALS_PER_SHAPE {
                let case = TileCase::random(&mut rng, num_blocks, blocks_per_group);
                let reference = case.reference();
                assert!(reference.iter().all(|v| v.is_finite()));
                for &tier in &tiers {
                    let got = case.eval(CpuKernelTable::for_tier(tier));
                    assert_eq!(
                        to_bits(got),
                        to_bits(reference),
                        "tier {tier:?} bpg {blocks_per_group} blocks {num_blocks}: {got:?} vs {reference:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(
        checked,
        BLOCKS_PER_GROUP_CASES.len() * NUM_BLOCKS_CASES.len() * TRIALS_PER_SHAPE * tiers.len()
    );
}

#[test]
fn test_fused_tile_qmv_lanes_follow_row_order() {
    let mut rng = Lcg(SEED ^ 0xA5A5);
    let case = TileCase::random(&mut rng, NUM_BLOCKS_CASES[2], BLOCKS_PER_GROUP_CASES[1]);
    for tier in supported_tiers() {
        let got = case.eval(CpuKernelTable::for_tier(tier));
        for (lane, &value) in got.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                case.single_row_lane(lane).to_bits(),
                "tier {tier:?} lane {lane} must equal its own row's dot"
            );
        }
    }
}

#[test]
fn test_gate_r_fused_tile_qmv_bias_lane_is_load_bearing() {
    let mut rng = Lcg(SEED ^ 0x5A5A);
    let mut case = TileCase::random(&mut rng, NUM_BLOCKS_CASES[1], BLOCKS_PER_GROUP_CASES[0]);
    let perturbed_lane = TILE_LANES - 1;
    for tier in supported_tiers() {
        let table = CpuKernelTable::for_tier(tier);
        let before = case.eval(table);
        if let Some(bias) = case
            .biases
            .first_mut()
            .and_then(|g| g.get_mut(perturbed_lane))
        {
            *bias += GATE_R_BIAS_DELTA;
        }
        let after = case.eval(table);
        if let Some(bias) = case
            .biases
            .first_mut()
            .and_then(|g| g.get_mut(perturbed_lane))
        {
            *bias -= GATE_R_BIAS_DELTA;
        }
        for (lane, (b, a)) in before.iter().zip(&after).enumerate() {
            if lane == perturbed_lane {
                assert_ne!(
                    b.to_bits(),
                    a.to_bits(),
                    "tier {tier:?}: bias must reach lane {lane}"
                );
            } else {
                assert_eq!(
                    b.to_bits(),
                    a.to_bits(),
                    "tier {tier:?}: lane {lane} must not see lane {perturbed_lane}'s bias"
                );
            }
        }
    }
}

#[test]
fn test_gguf_tile_qmv_bit_identical_to_scalar_reference_on_every_tier() {
    let mut rng = Lcg(SEED ^ 0xC001_660F);
    let tiers = supported_tiers();
    for &num_blocks in &NUM_BLOCKS_CASES {
        let x_q8_1: Vec<BlockQ8_1> = (0..num_blocks)
            .map(|_block_idx| {
                let qs: [i8; Q8_BLOCK_ELEMS] = std::array::from_fn(|_elem_idx| rng.next_i8_sym());
                let d = rng.next_unit_f32().abs() + f32::EPSILON;
                let q_sum: i32 = qs.iter().map(|&q| i32::from(q)).sum();
                BlockQ8_1::from_raw(d, d * i32_to_f32(q_sum), qs)
            })
            .collect();
        let tile_q8_0: Vec<[BlockQ8_0; TILE_LANES]> = (0..num_blocks)
            .map(|_block_idx| {
                std::array::from_fn(|_lane_idx| BlockQ8_0 {
                    d: half::f16::from_f32(rng.next_unit_f32() * 0.5).to_bits(),
                    qs: std::array::from_fn(|_elem_idx| rng.next_i8_sym()),
                })
            })
            .collect();
        let tile_iq4: Vec<[BlockIQ4_NL; TILE_LANES]> = (0..num_blocks)
            .map(|_block_idx| {
                std::array::from_fn(|_lane_idx| BlockIQ4_NL {
                    d: half::f16::from_f32(rng.next_unit_f32() * 0.5).to_bits(),
                    qs: std::array::from_fn::<u8, IQ4_NL_QS_BYTES, _>(|_byte_idx| {
                        rng.next_u64().to_le_bytes()[3]
                    }),
                })
            })
            .collect();
        let x_q8_k: Vec<BlockQ8_K> = (0..num_blocks)
            .map(|_block_idx| {
                let qs: [i8; QK_K] = std::array::from_fn(|_elem_idx| rng.next_i8_sym());
                let mut bsums = [0i16; 16];
                for (seg_idx, seg) in qs.as_chunks::<16>().0.iter().enumerate() {
                    if let Some(slot) = bsums.get_mut(seg_idx) {
                        *slot = seg.iter().map(|&q| i16::from(q)).sum();
                    }
                }
                BlockQ8_K {
                    d: rng.next_unit_f32().abs() + f32::EPSILON,
                    qs,
                    bsums,
                }
            })
            .collect();
        let tile_q4_k: Vec<[BlockQ4_K; TILE_LANES]> = (0..num_blocks)
            .map(|_block_idx| {
                std::array::from_fn(|_lane_idx| BlockQ4_K {
                    d: half::f16::from_f32(rng.next_unit_f32().abs() * 0.5 + f32::EPSILON)
                        .to_bits(),
                    dmin: half::f16::from_f32(rng.next_unit_f32().abs() * 0.25).to_bits(),
                    scales: std::array::from_fn::<u8, K_SCALE_BYTES, _>(|_byte_idx| {
                        rng.next_u64().to_le_bytes()[2]
                    }),
                    qs: std::array::from_fn::<u8, Q4_K_QS_BYTES, _>(|_byte_idx| {
                        rng.next_u64().to_le_bytes()[4]
                    }),
                })
            })
            .collect();

        let ref_q8_0 = qmv_tile_q8_0_q8_1_scalar(&tile_q8_0, &x_q8_1);
        let ref_iq4 = qmv_tile_iq4_nl_q8_1_scalar(&tile_iq4, &x_q8_1);
        let ref_q4_k = qmv_tile_q4_k_q8_k_scalar(&tile_q4_k, &x_q8_k);

        for &tier in &tiers {
            let table = CpuKernelTable::for_tier(tier);
            let got_q8_0 = table.qmv_tile_q8_0_q8_1(&tile_q8_0, &x_q8_1);
            let (pair_a, pair_b) = table.qmv_tile_pair_q8_0_q8_1(&tile_q8_0, &tile_q8_0, &x_q8_1);
            let got_iq4 = table.qmv_tile_iq4_nl_q8_1(&tile_iq4, &x_q8_1);
            let got_q4_k = table.qmv_tile_q4_k_q8_k(&tile_q4_k, &x_q8_k);
            assert_eq!(to_bits(got_q8_0), to_bits(ref_q8_0), "Q8_0 tier {tier:?}");
            assert_eq!(
                to_bits(pair_a),
                to_bits(ref_q8_0),
                "Q8_0 pair_a tier {tier:?}"
            );
            assert_eq!(
                to_bits(pair_b),
                to_bits(ref_q8_0),
                "Q8_0 pair_b tier {tier:?}"
            );
            assert_eq!(to_bits(got_iq4), to_bits(ref_iq4), "IQ4_NL tier {tier:?}");
            assert_eq!(to_bits(got_q4_k), to_bits(ref_q4_k), "Q4_K tier {tier:?}");
        }
    }
}
