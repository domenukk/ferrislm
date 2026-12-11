// verification-level: V5
//! Acceptance tests for the interleaved 8-row `Q4_0 × Q8_1` micro-kernels.
//!
//! Verifies:
//! 1. [`BlockQ4_0x8::set_row`] stores GGUF `Q4_0` nibbles losslessly (column `j` = low nibble of
//!    byte `j`, column `j + 16` = high nibble);
//! 2. every supported tier is bit-identical to [`gemm_scalar`] for 1..=4 tokens and several
//!    block counts;
//! 3. the scalar reference matches an `f64` dot of dequantized weights and activations;
//! 4. **Gate R:** perturbing one row's scale changes exactly that row's output.
#![cfg(test)]

use flm_cpu_kernels::{
    BlockQ4_0x8, BlockQ8_1, CpuFeatureSet, Q4_0x8Kernel, Q8_BLOCK_ELEMS,
    blocks::i32_to_f32,
    kernels::tile_q4_0::{
        Q4_0_ROW_BLOCK_BYTES, Q4_0X8_ROWS, RowLanes, gemm_pair_scalar, gemm_scalar,
    },
    supported_tiers,
};
use half::f16;

/// Column block counts exercised.
const NUM_BLOCKS_CASES: [usize; 3] = [1, 3, 9];
/// Random trials per shape.
const TRIALS: usize = 6;
/// Seed for the deterministic operand generator.
const SEED: u64 = 0x0004_0C80_5EED_0001;
/// Relative tolerance of the scalar reference against the `f64` dot.
const F64_REL_TOL: f64 = 1e-5;
/// Scale multiplier applied to one row in the Gate R test.
const GATE_R_SCALE: f32 = 2.0;
/// Code that maps to zero.
const ZERO_CODE: f64 = 8.0;
/// Mask selecting one 4-bit code.
const NIBBLE_MASK: u8 = 0x0F;
/// Bit width of one 4-bit code.
const NIBBLE_BITS: u32 = 4;

struct Lcg(u64);

impl Lcg {
    const fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    const fn next_byte(&mut self) -> u8 {
        self.next_u64().to_le_bytes()[5]
    }

    const fn next_i8_sym(&mut self) -> i8 {
        let v = self.next_byte().cast_signed();
        if v == i8::MIN { -127 } else { v }
    }

    /// Uniform `f32` in `[-1, 1)` built from 16 random bits.
    fn next_unit_f32(&mut self) -> f32 {
        let b = self.next_u64().to_le_bytes();
        f32::from(i16::from_le_bytes([b[6], b[7]])) / 32_768.0
    }

    fn block_q8_1(&mut self) -> BlockQ8_1 {
        let qs: [i8; Q8_BLOCK_ELEMS] = std::array::from_fn(|_elem_idx| self.next_i8_sym());
        let d = self.next_unit_f32().abs() + f32::EPSILON;
        let q_sum: i32 = qs.iter().map(|&q| i32::from(q)).sum();
        BlockQ8_1::from_raw(d, d * i32_to_f32(q_sum), qs)
    }

    fn row_qs(&mut self) -> [u8; Q4_0_ROW_BLOCK_BYTES] {
        std::array::from_fn(|_byte_idx| self.next_byte())
    }

    fn block_q4_0x8(&mut self) -> BlockQ4_0x8 {
        let mut block = BlockQ4_0x8::ZERO;
        for row in 0..Q4_0X8_ROWS {
            let d = f16::from_f32(self.next_unit_f32() / 16.0);
            block.set_row(row, d, &self.row_qs());
        }
        block
    }
}

struct Case {
    blocks: Vec<BlockQ4_0x8>,
    x: Vec<Vec<BlockQ8_1>>,
}

impl Case {
    fn random(rng: &mut Lcg, num_blocks: usize, tokens: usize) -> Self {
        Self {
            blocks: (0..num_blocks)
                .map(|_block_idx| rng.block_q4_0x8())
                .collect(),
            x: (0..tokens)
                .map(|_token_idx| (0..num_blocks).map(|_b_idx| rng.block_q8_1()).collect())
                .collect(),
        }
    }

    fn token_slices<const NT: usize>(&self) -> [&[BlockQ8_1]; NT] {
        std::array::from_fn(|t| self.x.get(t).map_or(&[][..], Vec::as_slice))
    }

    /// `Σ_k w[row][k] · x[token][k]` in `f64` from dequantized operands.
    fn f64_dot(&self, token: usize, row: usize) -> f64 {
        let Some(xs) = self.x.get(token) else {
            return f64::NAN;
        };
        let mut acc = 0.0f64;
        for (block, xb) in self.blocks.iter().zip(xs) {
            for (col, &q) in xb.qs.iter().enumerate() {
                let Some(w) = block.weight(row, col) else {
                    return f64::NAN;
                };
                acc += f64::from(w) * f64::from(xb.d) * f64::from(q);
            }
        }
        acc
    }

    fn f64_scale(&self, token: usize, row: usize) -> f64 {
        let Some(xs) = self.x.get(token) else {
            return f64::NAN;
        };
        let mut acc = 0.0f64;
        for (block, xb) in self.blocks.iter().zip(xs) {
            let d = block.d.get(row).map_or(f64::NAN, |d| f64::from(d.to_f32()));
            acc += (d * ZERO_CODE * f64::from(xb.d) * 127.0 * 32.0).abs();
        }
        acc
    }
}

fn assert_bit_identical<const NT: usize>(got: &[RowLanes; NT], want: &[RowLanes; NT], what: &str) {
    for (t, (g, w)) in got.iter().zip(want).enumerate() {
        for (r, (gv, wv)) in g.iter().zip(w).enumerate() {
            assert_eq!(
                gv.to_bits(),
                wv.to_bits(),
                "{what}: token {t} row {r}: {gv} vs {wv}"
            );
        }
    }
}

fn check_all_tiers<const NT: usize>(case: &Case) {
    let want = gemm_scalar(&case.blocks, case.token_slices::<NT>());
    for tier in supported_tiers() {
        let kernel = Q4_0x8Kernel::select(tier, CpuFeatureSet::detect());
        let got = kernel.gemm(&case.blocks, case.token_slices::<NT>());
        assert_bit_identical(&got, &want, &format!("{tier:?} ({kernel:?}), NT={NT}"));
    }
}

fn check_all_tiers_pair<const NT: usize>(case_a: &Case, case_b: &Case) {
    let (want_a, want_b) =
        gemm_pair_scalar(&case_a.blocks, &case_b.blocks, case_a.token_slices::<NT>());
    for tier in supported_tiers() {
        let kernel = Q4_0x8Kernel::select(tier, CpuFeatureSet::detect());
        let (got_a, got_b) =
            kernel.gemm_pair(&case_a.blocks, &case_b.blocks, case_a.token_slices::<NT>());
        assert_bit_identical(
            &got_a,
            &want_a,
            &format!("pair A {tier:?} ({kernel:?}), NT={NT}"),
        );
        assert_bit_identical(
            &got_b,
            &want_b,
            &format!("pair B {tier:?} ({kernel:?}), NT={NT}"),
        );
    }
}

#[test]
fn test_set_row_stores_gguf_nibbles_losslessly() {
    let mut rng = Lcg(SEED);
    let mut block = BlockQ4_0x8::ZERO;
    let rows: Vec<[u8; Q4_0_ROW_BLOCK_BYTES]> =
        (0..Q4_0X8_ROWS).map(|_row_idx| rng.row_qs()).collect();
    for (row, qs) in rows.iter().enumerate() {
        block.set_row(row, f16::ONE, qs);
    }
    for (row, qs) in rows.iter().enumerate() {
        for (j, &byte) in qs.iter().enumerate() {
            assert_eq!(
                block.code(row, j),
                Some(byte & NIBBLE_MASK),
                "row {row} col {j}"
            );
            assert_eq!(
                block.code(row, j + Q4_0_ROW_BLOCK_BYTES),
                Some(byte >> NIBBLE_BITS),
                "row {row} col {}",
                j + Q4_0_ROW_BLOCK_BYTES
            );
        }
    }
    assert_eq!(block.code(Q4_0X8_ROWS, 0), None);
    assert_eq!(block.code(0, Q8_BLOCK_ELEMS), None);
    assert!(
        (0..Q4_0X8_ROWS).all(|r| BlockQ4_0x8::ZERO.weight(r, 0) == Some(0.0)),
        "padding block must dequantize to zero"
    );
}

#[test]
fn test_every_tier_is_bit_identical_to_scalar() {
    let mut rng = Lcg(SEED ^ 1);
    for &num_blocks in &NUM_BLOCKS_CASES {
        for _ in 0..TRIALS {
            let case = Case::random(&mut rng, num_blocks, 4);
            let case_b = Case::random(&mut rng, num_blocks, 4);
            check_all_tiers::<1>(&case);
            check_all_tiers::<2>(&case);
            check_all_tiers::<3>(&case);
            check_all_tiers::<4>(&case);
            check_all_tiers_pair::<1>(&case, &case_b);
            check_all_tiers_pair::<2>(&case, &case_b);
            check_all_tiers_pair::<4>(&case, &case_b);
        }
    }
}

#[test]
fn test_extremal_unsigned_nibble_times_min_signed_i8_no_i16_overflow() {
    let mut max_block = BlockQ4_0x8::ZERO;
    for row in 0..Q4_0X8_ROWS {
        let sign = if row % 2 == 0 { 1.0_f32 } else { -0.5_f32 };
        max_block.set_row(row, f16::from_f32(sign), &[0xFF_u8; Q4_0_ROW_BLOCK_BYTES]);
    }
    let min_q = [i8::MIN; Q8_BLOCK_ELEMS];
    let q_sum: i32 = min_q.iter().map(|&q| i32::from(q)).sum();
    let xb_min = BlockQ8_1::from_raw(0.25, 0.25 * i32_to_f32(q_sum), min_q);
    let max_q = [i8::MAX; Q8_BLOCK_ELEMS];
    let q_sum_max: i32 = max_q.iter().map(|&q| i32::from(q)).sum();
    let xb_max = BlockQ8_1::from_raw(0.25, 0.25 * i32_to_f32(q_sum_max), max_q);

    let case = Case {
        blocks: vec![max_block, max_block],
        x: vec![vec![xb_min, xb_max], vec![xb_max, xb_min]],
    };
    check_all_tiers::<2>(&case);
    check_all_tiers_pair::<2>(&case, &case);
}

#[test]
fn test_scalar_matches_f64_dequantized_dot() {
    let mut rng = Lcg(SEED ^ 2);
    for &num_blocks in &NUM_BLOCKS_CASES {
        let case = Case::random(&mut rng, num_blocks, 4);
        let got = gemm_scalar(&case.blocks, case.token_slices::<4>());
        for (t, lanes) in got.iter().enumerate() {
            for (r, &v) in lanes.iter().enumerate() {
                let want = case.f64_dot(t, r);
                let tol = F64_REL_TOL * case.f64_scale(t, r).max(f64::MIN_POSITIVE);
                assert!(
                    (f64::from(v) - want).abs() <= tol,
                    "token {t} row {r}: {v} vs {want} (tol {tol})"
                );
            }
        }
    }
}

#[test]
fn test_gate_r_row_scale_is_load_bearing() {
    let mut rng = Lcg(SEED ^ 3);
    let case = Case::random(&mut rng, NUM_BLOCKS_CASES[1], 1);
    let kernel = Q4_0x8Kernel::active();
    let base = kernel.gemm(&case.blocks, case.token_slices::<1>());
    for target in 0..Q4_0X8_ROWS {
        let mut perturbed = Case {
            blocks: case.blocks.clone(),
            x: case.x.clone(),
        };
        for block in &mut perturbed.blocks {
            if let Some(d) = block.d.get_mut(target) {
                *d = f16::from_f32(d.to_f32() * GATE_R_SCALE);
            }
        }
        let got = kernel.gemm(&perturbed.blocks, perturbed.token_slices::<1>());
        for (r, (g, b)) in got[0].iter().zip(&base[0]).enumerate() {
            if r == target {
                assert_ne!(g.to_bits(), b.to_bits(), "row {r} must change");
            } else {
                assert_eq!(g.to_bits(), b.to_bits(), "row {r} must not change");
            }
        }
    }
}
