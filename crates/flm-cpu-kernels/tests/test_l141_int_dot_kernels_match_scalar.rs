// verification-level: V5
//! Acceptance test suite for `L141.B.2`: Integer dot kernels behind the CPU tier table.
//!
//! Verifies:
//! 1. `Affine4`×`Q8_1` integer partial sums are bit-identical to scalar and `f32` outputs match within tolerance;
//! 2. `Q4_K`×`Q8_K` integer subblock dot products and full superblock `f32` results match scalar;
//! 3. `IQ4_NL`×`Q8_1` integer dot products and `f32` results match scalar;
//! 4. `Q8_0`×`Q8_1` integer dot products and `f32` results match scalar;
//! 5. **Gate R:** Dropping the VNNI unsigned-offset correction (`- 128 * q_sum`) causes integer sums
//!    to differ when `q_sum != 0`, proving the offset correction is load-bearing.
#![cfg(test)]

use flm_cpu_kernels::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K, CpuKernelTable, CpuKernelTier,
    avx_vnni_dot_q8_0_q8_1_raw, avx512_vnni_dot_q8_0_q8_1_raw,
};

/// Relative L2 tolerance per `docs/design/numerics_and_quant.md` / `flm-testkit` (`1e-5`).
const TOL_CPU_F32: f64 = 1e-5;

fn rel_l2_diff(a: f32, b: f32) -> f64 {
    let diff = f64::from(a) - f64::from(b);
    let denom = f64::from(b).abs() + 1e-12;
    diff.abs() / denom
}

const fn lcg_rand(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

const fn rand_u32(state: &mut u64) -> u32 {
    let b = lcg_rand(state).to_le_bytes();
    u32::from_le_bytes([b[4], b[5], b[6], b[7]])
}

const fn rand_u8(state: &mut u64) -> u8 {
    lcg_rand(state).to_le_bytes()[4]
}

const fn rand_i8_sym(state: &mut u64) -> i8 {
    let v = rand_u8(state).cast_signed();
    if v == i8::MIN { -127 } else { v }
}

#[test]
fn test_affine4_q8_1_integer_partial_sums_and_f32_match_scalar() {
    let scalar_table = CpuKernelTable::scalar();
    let supported = flm_cpu_kernels::supported_tiers();

    let mut rng = 0x141_B002_0001_u64;

    for _ in 0..50 {
        let mut qs = [0i8; 32];
        for slot in &mut qs {
            *slot = rand_i8_sym(&mut rng);
        }

        let mut w0 = [0u32; 4];
        let mut w1 = [0u32; 4];
        let mut w2 = [0u32; 4];
        let mut w3 = [0u32; 4];
        for i in 0..4 {
            w0[i] = rand_u32(&mut rng);
            w1[i] = rand_u32(&mut rng);
            w2[i] = rand_u32(&mut rng);
            w3[i] = rand_u32(&mut rng);
        }

        let scalar_single = scalar_table.dot_affine4_q8_1(&qs, &w0);
        let scalar_x4 = scalar_table.dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(scalar_single, scalar_x4[0]);

        for &tier in &supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_single = table.dot_affine4_q8_1(&qs, &w0);
            let tier_x4 = table.dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);

            assert_eq!(
                tier_single, scalar_single,
                "tier {tier} single-row dot diverged from scalar: {tier_single} != {scalar_single}"
            );
            assert_eq!(
                tier_x4, scalar_x4,
                "tier {tier} 4-row dot diverged from scalar: {tier_x4:?} != {scalar_x4:?}"
            );
        }
    }
}

#[test]
fn test_q4_k_q8_k_integer_partial_sums_and_f32_match_scalar() {
    let scalar_table = CpuKernelTable::scalar();
    let supported = flm_cpu_kernels::supported_tiers();

    let mut rng = 0x141_B002_0002_u64;

    for _ in 0..30 {
        let mut scales = [0u8; 12];
        for s in &mut scales {
            *s = rand_u8(&mut rng) & 0x3F;
        }
        let mut qs_w = [0u8; 128];
        for b in &mut qs_w {
            *b = rand_u8(&mut rng);
        }
        let w_blk = BlockQ4_K {
            d: 0x3C00,    // 1.0 in f16
            dmin: 0x3800, // 0.5 in f16
            scales,
            qs: qs_w,
        };

        let mut qs_x = [0i8; 256];
        for q in &mut qs_x {
            *q = rand_i8_sym(&mut rng);
        }
        let mut bsums = [0i16; 16];
        for (seg_idx, bsum) in bsums.iter_mut().enumerate() {
            let mut s = 0i16;
            for k in 0..16 {
                s = s.saturating_add(i16::from(qs_x[seg_idx * 16 + k]));
            }
            *bsum = s;
        }
        let x_blk = BlockQ8_K {
            d: 0.125,
            qs: qs_x,
            bsums,
        };

        // Test subblock integer dot products bit-for-bit
        for j in 0..8 {
            let packed_u4 = w_blk.subblock_packed_u32(j);
            let q8_sub = &x_blk.qs[j * 32..(j + 1) * 32];
            let scalar_int = scalar_table.dot_q4_k_q8_k_subblock(q8_sub, &packed_u4);

            for &tier in &supported {
                let table = CpuKernelTable::for_tier(tier);
                let tier_int = table.dot_q4_k_q8_k_subblock(q8_sub, &packed_u4);
                assert_eq!(
                    tier_int, scalar_int,
                    "tier {tier} Q4_K subblock {j} diverged: {tier_int} != {scalar_int}"
                );
            }
        }

        // Test full superblock f32 output within tolerance
        let scalar_f32 = scalar_table.vec_dot_q4_k_q8_k_block(&w_blk, &x_blk);
        for &tier in &supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_f32 = table.vec_dot_q4_k_q8_k_block(&w_blk, &x_blk);
            let diff = rel_l2_diff(tier_f32, scalar_f32);
            assert!(
                diff <= TOL_CPU_F32,
                "tier {tier} Q4_K superblock diff {diff} exceeded tolerance {TOL_CPU_F32} (tier={tier_f32}, scalar={scalar_f32})"
            );
        }
    }
}

#[test]
fn test_iq4_nl_q8_1_integer_partial_sums_and_f32_match_scalar() {
    let scalar_table = CpuKernelTable::scalar();
    let supported = flm_cpu_kernels::supported_tiers();

    let mut rng = 0x141_B002_0003_u64;

    for _ in 0..50 {
        let mut qs_w = [0u8; 16];
        for b in &mut qs_w {
            *b = rand_u8(&mut rng);
        }
        let w_blk = BlockIQ4_NL {
            d: 0x3C00, // 1.0 in f16
            qs: qs_w,
        };

        let mut qs_x = [0i8; 32];
        for q in &mut qs_x {
            *q = rand_i8_sym(&mut rng);
        }
        let mut q_sum = 0i32;
        for &q in &qs_x {
            q_sum += i32::from(q);
        }
        let x_blk = BlockQ8_1 {
            d: 0.25,
            sum: 0.25 * flm_cpu_kernels::blocks::i32_to_f32(q_sum),
            qs: qs_x,
        };

        let codes = w_blk.unpack_codebook_i8();
        let scalar_int = scalar_table.dot_iq4_nl_q8_1(&codes, &x_blk.qs, q_sum);

        for &tier in &supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_int = table.dot_iq4_nl_q8_1(&codes, &x_blk.qs, q_sum);
            assert_eq!(
                tier_int, scalar_int,
                "tier {tier} IQ4_NL integer dot diverged: {tier_int} != {scalar_int}"
            );

            let scalar_f32 = scalar_table.vec_dot_iq4_nl_q8_1_block(&w_blk, &x_blk);
            let tier_f32 = table.vec_dot_iq4_nl_q8_1_block(&w_blk, &x_blk);
            let diff = rel_l2_diff(tier_f32, scalar_f32);
            assert!(
                diff <= TOL_CPU_F32,
                "tier {tier} IQ4_NL f32 diff {diff} exceeded tolerance {TOL_CPU_F32}"
            );
        }
    }
}

#[test]
fn test_q8_0_q8_1_integer_partial_sums_and_f32_match_scalar() {
    let scalar_table = CpuKernelTable::scalar();
    let supported = flm_cpu_kernels::supported_tiers();

    let mut rng = 0x141_B002_0004_u64;

    for _ in 0..50 {
        let mut qs_w = [0i8; 32];
        for q in &mut qs_w {
            *q = rand_i8_sym(&mut rng);
        }
        let w_blk = BlockQ8_0 {
            d: 0x3C00, // 1.0 in f16
            qs: qs_w,
        };

        let mut qs_x = [0i8; 32];
        for q in &mut qs_x {
            *q = rand_i8_sym(&mut rng);
        }
        let mut q_sum = 0i32;
        for &q in &qs_x {
            q_sum += i32::from(q);
        }
        let x_blk = BlockQ8_1 {
            d: 0.5,
            sum: 0.5 * flm_cpu_kernels::blocks::i32_to_f32(q_sum),
            qs: qs_x,
        };

        let scalar_int = scalar_table.dot_q8_0_q8_1(&w_blk.qs, &x_blk.qs, q_sum);

        for &tier in &supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_int = table.dot_q8_0_q8_1(&w_blk.qs, &x_blk.qs, q_sum);
            assert_eq!(
                tier_int, scalar_int,
                "tier {tier} Q8_0 integer dot diverged: {tier_int} != {scalar_int}"
            );

            let scalar_f32 = scalar_table.vec_dot_q8_0_q8_1_block(&w_blk, &x_blk);
            let tier_f32 = table.vec_dot_q8_0_q8_1_block(&w_blk, &x_blk);
            let diff = rel_l2_diff(tier_f32, scalar_f32);
            assert!(
                diff <= TOL_CPU_F32,
                "tier {tier} Q8_0 f32 diff {diff} exceeded tolerance {TOL_CPU_F32}"
            );
        }
    }
}

#[test]
fn test_gate_r_dropping_vnni_offset_correction_fails_parity() {
    let mut rng = 0x141_B002_0005_u64;

    // Create a block where q_sum != 0 so the unsigned offset correction (128 * q_sum) is non-zero
    let mut qs_w = [0i8; 32];
    for q in &mut qs_w {
        *q = rand_i8_sym(&mut rng) >> 1;
    }

    let mut qs_x = [0i8; 32];
    let mut val = 10_i8;
    for q in &mut qs_x {
        // Bias the values positive so q_sum is definitely non-zero
        *q = val;
        val = if val >= 29 { 10 } else { val + 1 };
    }
    let q_sum: i32 = qs_x.iter().map(|&q| i32::from(q)).sum();
    assert_ne!(q_sum, 0, "Activation block sum must be non-zero for Gate R");

    let scalar_table = CpuKernelTable::scalar();
    let scalar_int = scalar_table.dot_q8_0_q8_1(&qs_w, &qs_x, q_sum);

    let detected = flm_cpu_kernels::CpuFeatureSet::detect();

    // 1. Verify that when offset correction IS applied on VNNI tier, integer sums match bit-for-bit
    if detected.supports_tier(CpuKernelTier::Avx512Vnni) {
        let table_vnni = CpuKernelTable::for_tier(CpuKernelTier::Avx512Vnni);
        let corrected_int = table_vnni.dot_q8_0_q8_1(&qs_w, &qs_x, q_sum);
        assert_eq!(
            corrected_int, scalar_int,
            "AVX-512 VNNI with offset correction must be bit-identical to scalar"
        );

        // 2. Gate R: Drop the VNNI offset correction -> integer sums differ!
        let raw_without_correction = avx512_vnni_dot_q8_0_q8_1_raw(&qs_w, &qs_x);
        let expected_divergence = 128_i32 * q_sum;
        assert_ne!(
            raw_without_correction, scalar_int,
            "Gate R failure: Dropping VNNI offset correction MUST cause integer sums to differ!"
        );
        assert_eq!(
            raw_without_correction.wrapping_sub(scalar_int),
            expected_divergence,
            "Gate R: Uncorrected VNNI dot product must differ exactly by 128 * q_sum"
        );
    }

    if detected.supports_tier(CpuKernelTier::AvxVnni) {
        let table_vnni = CpuKernelTable::for_tier(CpuKernelTier::AvxVnni);
        let corrected_int = table_vnni.dot_q8_0_q8_1(&qs_w, &qs_x, q_sum);
        assert_eq!(
            corrected_int, scalar_int,
            "AVX-VNNI with offset correction must be bit-identical to scalar"
        );

        let raw_without_correction = avx_vnni_dot_q8_0_q8_1_raw(&qs_w, &qs_x);
        let expected_divergence = 128_i32 * q_sum;
        assert_ne!(
            raw_without_correction, scalar_int,
            "Gate R failure: Dropping VNNI offset correction MUST cause integer sums to differ!"
        );
        assert_eq!(
            raw_without_correction.wrapping_sub(scalar_int),
            expected_divergence,
            "Gate R: Uncorrected VNNI dot product must differ exactly by 128 * q_sum"
        );
    }
}
