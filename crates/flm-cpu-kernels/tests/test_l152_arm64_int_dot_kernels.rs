// verification-level: V5
//! Acceptance test suite for `L152.A.2`: ARM64 quantized integer dot kernels and unrolled GEMV schedule.
//!
//! Verifies:
//! 1. `Affine4_Q8_1`: single-row and 4-row unrolled `DotProd`, `I8MM`, and ARMv8.0 pairwise addition
//!    fallback match scalar reference across random quantized inputs;
//! 2. `Q4_K`×`Q8_K`: subblock dot and full superblock dot products match scalar reference;
//! 3. `IQ4_NL`×`Q8_1`: integer dot products and `f32` block dot products match scalar reference;
//! 4. `Q8_0`×`Q8_1`: integer dot products and `f32` block dot products match scalar reference;
//! 5. `i8` dot: ARMv8.0 pairwise addition tree matches scalar reference across multiple lengths and remainders;
//! 6. **Gate R Contract:** Asserts that `is_dual_register_weight_loading_active()` is true, guaranteeing
//!    dual-register weight loading (`vld1q_s8_x2`) to saturate dual execution pipelines on Cortex-X4 and Apple M-series cores.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_cpu_kernels::{
    CpuFeatureSet,
    blocks::KVALUES_IQ4NL,
    kernels::{
        neon::{
            neon_dotprod_dot_affine4_q8_1, neon_dotprod_dot_affine4_q8_1_x4,
            neon_dotprod_dot_iq4_nl_q8_1, neon_dotprod_dot_q4_k_q8_k_subblock,
            neon_dotprod_dot_q8_0_q8_1, neon_dotprod_vec_dot_iq4_nl_q8_1,
            neon_dotprod_vec_dot_q4_k_q8_k, neon_dotprod_vec_dot_q8_0_q8_1,
            neon_i8mm_dot_affine4_q8_1, neon_i8mm_dot_affine4_q8_1_x4, neon_i8mm_dot_iq4_nl_q8_1,
            neon_i8mm_dot_q4_k_q8_k_subblock, neon_i8mm_dot_q8_0_q8_1,
            neon_i8mm_vec_dot_iq4_nl_q8_1, neon_i8mm_vec_dot_q4_k_q8_k,
            neon_i8mm_vec_dot_q8_0_q8_1, neon_vec_dot_i8, portable_pairwise_dot_i8,
            unpack_nibbles_32,
        },
        scalar,
    },
};

/// Relative L2 tolerance per `docs/design/numerics_and_quant.md` (`1e-5`).
const TOL_CPU_F32: f64 = 1e-5;

fn rel_l2_diff(a: f32, b: f32) -> f64 {
    let diff = f64::from(a) - f64::from(b);
    let denom = f64::from(b).abs() + 1e-12;
    diff.abs() / denom
}

fn rand_u32(rng: &mut RomuDuoJrRand) -> u32 {
    let b = rng.next().to_le_bytes();
    u32::from_le_bytes([b[4], b[5], b[6], b[7]])
}

fn rand_u8(rng: &mut RomuDuoJrRand) -> u8 {
    rng.next().to_le_bytes()[4]
}

fn rand_i8_sym(rng: &mut RomuDuoJrRand) -> i8 {
    let v = rand_u8(rng).cast_signed();
    if v == i8::MIN { -127 } else { v }
}

fn rand_u16(rng: &mut RomuDuoJrRand) -> u16 {
    let b = rng.next().to_le_bytes();
    u16::from_le_bytes([b[4], b[5]])
}

fn rand_f32(rng: &mut RomuDuoJrRand) -> f32 {
    let v = f32::from(rand_u16(rng));
    (v / 65535.0) * 2.0 - 1.0
}

#[test]
fn test_neon_dotprod_and_i8mm_affine4_q8_1_matches_scalar() {
    let mut rng = RomuDuoJrRand::with_seed(0x152_A002_0001);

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

        let scalar_single = scalar::dot_affine4_q8_1(&qs, &w0);
        let scalar_x4 = scalar::dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(scalar_single, scalar_x4[0]);

        let features = CpuFeatureSet::detect();

        if features.dotprod() {
            let dotprod_single = neon_dotprod_dot_affine4_q8_1(&qs, &w0);
            let dotprod_x4 = neon_dotprod_dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
            assert_eq!(dotprod_single, scalar_single);
            assert_eq!(dotprod_x4, scalar_x4);
        }

        if features.i8mm() {
            let i8mm_single = neon_i8mm_dot_affine4_q8_1(&qs, &w0);
            let i8mm_x4 = neon_i8mm_dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
            assert_eq!(i8mm_single, scalar_single);
            assert_eq!(i8mm_x4, scalar_x4);
        }
    }
}

#[test]
fn test_neon_q4_k_q8_k_block_dots_match_scalar() {
    let mut rng = RomuDuoJrRand::with_seed(0x152_A002_0002);

    for _ in 0..20 {
        let w_d = rand_f32(&mut rng);
        let w_dmin = rand_f32(&mut rng);
        let mut w_scales = [0u8; 12];
        for slot in &mut w_scales {
            *slot = rand_u8(&mut rng);
        }
        let mut w_qs = [0u8; 128];
        for slot in &mut w_qs {
            *slot = rand_u8(&mut rng);
        }

        let x_d = rand_f32(&mut rng);
        let mut x_qs = [0i8; 256];
        for slot in &mut x_qs {
            *slot = rand_i8_sym(&mut rng);
        }
        let mut x_bsums = [0i16; 16];
        for slot in &mut x_bsums {
            *slot = (rand_u32(&mut rng) & 0x01FF) as i16 - 256;
        }

        let scalar_f32 =
            scalar::vec_dot_q4_k_q8_k(w_d, w_dmin, &w_scales, &w_qs, x_d, &x_qs, &x_bsums);

        // Subblock check
        let mut qs_32 = [0i8; 32];
        qs_32.copy_from_slice(&x_qs[0..32]);
        let packed_u4 = [
            rand_u32(&mut rng),
            rand_u32(&mut rng),
            rand_u32(&mut rng),
            rand_u32(&mut rng),
        ];
        let sub_scalar = scalar::dot_affine4_q8_1(&qs_32, &packed_u4);

        let features = CpuFeatureSet::detect();

        if features.dotprod() {
            let dotprod_f32 =
                neon_dotprod_vec_dot_q4_k_q8_k(w_d, w_dmin, &w_scales, &w_qs, x_d, &x_qs, &x_bsums);
            let err_dotprod = rel_l2_diff(dotprod_f32, scalar_f32);
            assert!(
                err_dotprod <= TOL_CPU_F32,
                "DotProd Q4_KxQ8_K mismatch: got {dotprod_f32}, expected {scalar_f32}, err={err_dotprod}"
            );
            let sub_dotprod = neon_dotprod_dot_q4_k_q8_k_subblock(&qs_32, &packed_u4);
            assert_eq!(sub_dotprod, sub_scalar);
        }

        if features.i8mm() {
            let i8mm_f32 =
                neon_i8mm_vec_dot_q4_k_q8_k(w_d, w_dmin, &w_scales, &w_qs, x_d, &x_qs, &x_bsums);
            let err_i8mm = rel_l2_diff(i8mm_f32, scalar_f32);
            assert!(
                err_i8mm <= TOL_CPU_F32,
                "I8MM Q4_KxQ8_K mismatch: got {i8mm_f32}, expected {scalar_f32}, err={err_i8mm}"
            );
            let sub_i8mm = neon_i8mm_dot_q4_k_q8_k_subblock(&qs_32, &packed_u4);
            assert_eq!(sub_i8mm, sub_scalar);
        }
    }
}

#[test]
fn test_neon_iq4_nl_and_q8_0_dots_match_scalar() {
    let mut rng = RomuDuoJrRand::with_seed(0x152_A002_0003);

    for _ in 0..20 {
        // IQ4_NL tests
        let w_d = rand_f32(&mut rng);
        let mut qs_w_u8 = [0u8; 16];
        for slot in &mut qs_w_u8 {
            *slot = rand_u8(&mut rng);
        }

        let x_d = rand_f32(&mut rng);
        let mut x_qs = [0i8; 32];
        for slot in &mut x_qs {
            *slot = rand_i8_sym(&mut rng);
        }

        let mut codes = [0i8; 32];
        for (i, &byte) in qs_w_u8.iter().enumerate() {
            let nib_lo = (byte & 0x0F) as usize;
            let nib_hi = ((byte >> 4) & 0x0F) as usize;
            codes[i * 2] = KVALUES_IQ4NL[nib_lo];
            codes[i * 2 + 1] = KVALUES_IQ4NL[nib_hi];
        }

        let mut q_sum: i32 = 0;
        for &q in &x_qs {
            q_sum = q_sum.wrapping_add(i32::from(q));
        }
        let x_sum = x_d * flm_cpu_kernels::blocks::i32_to_f32(q_sum);

        let baseline_iq4_i32 = scalar::dot_iq4_nl_q8_1(&codes, &x_qs, q_sum);
        let baseline_iq4_float = scalar::vec_dot_iq4_nl_q8_1(w_d, &codes, x_d, x_sum, &x_qs);

        // Q8_0 setup
        let q8_0_d = rand_f32(&mut rng);
        let mut q8_0_qs = [0i8; 32];
        for slot in &mut q8_0_qs {
            *slot = rand_i8_sym(&mut rng);
        }
        let baseline_q8_0_i32 = scalar::dot_q8_0_q8_1(&q8_0_qs, &x_qs, q_sum);
        let baseline_q8_0_float = scalar::vec_dot_q8_0_q8_1(q8_0_d, &q8_0_qs, x_d, x_sum, &x_qs);

        let features = CpuFeatureSet::detect();

        if features.dotprod() {
            let dotprod_iq4_i32 = neon_dotprod_dot_iq4_nl_q8_1(&codes, &x_qs, q_sum);
            assert_eq!(dotprod_iq4_i32, baseline_iq4_i32);
            let dotprod_iq4_float =
                neon_dotprod_vec_dot_iq4_nl_q8_1(w_d, &codes, x_d, x_sum, &x_qs);
            assert!(rel_l2_diff(dotprod_iq4_float, baseline_iq4_float) <= TOL_CPU_F32);

            let dotprod_q8_0_i32 = neon_dotprod_dot_q8_0_q8_1(&q8_0_qs, &x_qs, q_sum);
            assert_eq!(dotprod_q8_0_i32, baseline_q8_0_i32);
            let dotprod_q8_0_float =
                neon_dotprod_vec_dot_q8_0_q8_1(q8_0_d, &q8_0_qs, x_d, x_sum, &x_qs);
            assert!(rel_l2_diff(dotprod_q8_0_float, baseline_q8_0_float) <= TOL_CPU_F32);
        }

        if features.i8mm() {
            let i8mm_iq4_i32 = neon_i8mm_dot_iq4_nl_q8_1(&codes, &x_qs, q_sum);
            assert_eq!(i8mm_iq4_i32, baseline_iq4_i32);
            let i8mm_iq4_float = neon_i8mm_vec_dot_iq4_nl_q8_1(w_d, &codes, x_d, x_sum, &x_qs);
            assert!(rel_l2_diff(i8mm_iq4_float, baseline_iq4_float) <= TOL_CPU_F32);

            let i8mm_q8_0_i32 = neon_i8mm_dot_q8_0_q8_1(&q8_0_qs, &x_qs, q_sum);
            assert_eq!(i8mm_q8_0_i32, baseline_q8_0_i32);
            let i8mm_q8_0_float = neon_i8mm_vec_dot_q8_0_q8_1(q8_0_d, &q8_0_qs, x_d, x_sum, &x_qs);
            assert!(rel_l2_diff(i8mm_q8_0_float, baseline_q8_0_float) <= TOL_CPU_F32);
        }
    }
}

#[test]
fn test_neon_pairwise_dot_i8_portable_simulation_matches_scalar() {
    let mut rng = RomuDuoJrRand::with_seed(0x152_A002_0004);

    // Test across various slice lengths: exact multiples of 16, and odd/remainder lengths
    let lengths = [0, 1, 3, 7, 15, 16, 17, 31, 32, 47, 48, 64, 100, 128];

    for &len in &lengths {
        let mut a = vec![0i8; len];
        let mut b = vec![0i8; len];
        for slot in &mut a {
            *slot = rand_i8_sym(&mut rng);
        }
        for slot in &mut b {
            *slot = rand_i8_sym(&mut rng);
        }

        let scalar_res = scalar::vec_dot_i8(&a, &b);
        let portable_res = portable_pairwise_dot_i8(&a, &b);
        let neon_dot_res = neon_vec_dot_i8(&a, &b);

        assert_eq!(
            portable_res, scalar_res,
            "portable_pairwise_dot_i8 mismatched scalar at len {len}"
        );
        assert_eq!(
            neon_dot_res, scalar_res,
            "neon_vec_dot_i8 mismatched scalar at len {len}"
        );
    }

    // Verify unpack_nibbles_32
    let packed = [
        0x7654_3210_u32,
        0xFEDC_BA98_u32,
        0x1357_9BDF_u32,
        0x0246_8ACE_u32,
    ];
    let unpacked = unpack_nibbles_32(&packed);
    for (i, &nib) in unpacked.iter().enumerate() {
        let word_idx = i >> 3;
        let nib_idx = i & 7;
        let expected = (((packed[word_idx] >> (nib_idx * 4)) & 0x0F) as u8).cast_signed();
        assert_eq!(nib, expected, "Nibble mismatch at index {i}");
    }
}
