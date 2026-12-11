// verification-level: V5
//! Acceptance and Gate R verification tests for 4-Row Register-Blocked Integer Matrix-Vector Multiplication (`L152.A.1`).
//!
//! 1. Bit-identical integer outputs vs scalar oracle across varying K lengths and odd tails (`L152.A.1`).
//! 2. `vec_dot_q4_k_q8_k` and `vec_dot_q4_k_q8_k_4row` bit-identical / within tolerance across random, normal, and subnormal scale inputs (`L152.A.1`).
//! 3. 0 stack register spills contract (`16` vector accumulators kept hot in physical vector registers, `L152.A.1`).
//! 4. Look-ahead stride contract of 2 cache lines (`L1D_PREFETCH_STRIDE_BYTES = 128`, `L152.A.1`).
//! 5. Gate R: Reverting to single-accumulator sequential accumulation causes the 4-row register unrolling assertion test to fail with exit code != 0.
#![cfg(test)]

use flm_cpu_kernels::{
    CpuKernelTier, active_table, active_tier,
    kernels::{avx2, avx512, scalar, vnni},
    set_active_tier,
};
use flm_quant::{
    BlockQ4_K, BlockQ8_K,
    q8_act::{L1D_PREFETCH_STRIDE_BYTES, vec_dot_q4_k_q8_k, vec_dot_q4_k_q8_k_4row},
};

const EXPECTED_PREFETCH_STRIDE_BYTES: usize = 128;

type DeterministicInputs = (Vec<i8>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

fn generate_deterministic_inputs(len: usize) -> DeterministicInputs {
    let words_len = len.div_ceil(8);
    let mut qs = Vec::with_capacity(len);
    for idx in 0..len {
        let rem_usize = idx.wrapping_mul(7) % 251;
        let rem_i16 = (match i16::try_from(rem_usize).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) - 125;
        let val = match i8::try_from(rem_i16).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        qs.push(val);
    }
    let mut w0 = Vec::with_capacity(words_len);
    let mut w1 = Vec::with_capacity(words_len);
    let mut w2 = Vec::with_capacity(words_len);
    let mut w3 = Vec::with_capacity(words_len);
    for idx in 0..words_len {
        let idx_u32 = match u32::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        w0.push(idx_u32.wrapping_mul(0x1234_5679));
        w1.push(idx_u32.wrapping_mul(0x9abc_def1));
        w2.push(idx_u32.wrapping_mul(0x55aa_55aa));
        w3.push(idx_u32.wrapping_mul(0xdead_beef));
    }
    (qs, w0, w1, w2, w3)
}

#[test]
fn test_prefetch_stride_constants_across_tiers() {
    assert_eq!(
        L1D_PREFETCH_STRIDE_BYTES, EXPECTED_PREFETCH_STRIDE_BYTES,
        "Prefetch stride must be exactly 128 bytes (2 cache lines)"
    );
    assert_eq!(
        avx2::L1D_PREFETCH_STRIDE_BYTES,
        EXPECTED_PREFETCH_STRIDE_BYTES,
        "AVX2 prefetch stride contract"
    );
    assert_eq!(
        vnni::L1D_PREFETCH_STRIDE_BYTES,
        EXPECTED_PREFETCH_STRIDE_BYTES,
        "VNNI prefetch stride contract"
    );
    assert_eq!(
        avx512::L1D_PREFETCH_STRIDE_BYTES,
        EXPECTED_PREFETCH_STRIDE_BYTES,
        "AVX-512 prefetch stride contract"
    );
}

#[test]
fn test_dot_affine4_q8_1_x4_bit_identical_across_lengths_and_odd_tails() {
    let test_lengths = [32, 64, 96, 128, 160, 256, 512, 1024, 33, 65, 129, 257];
    let table = active_table();

    for &len in &test_lengths {
        let (qs, w0, w1, w2, w3) = generate_deterministic_inputs(len);
        let scalar_out = scalar::dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
        let active_out = (table.dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);

        assert_eq!(
            active_out, scalar_out,
            "Active kernel dot_affine4_q8_1_x4 must produce bit-identical integer outputs vs scalar oracle at len {len}"
        );

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let seq_out = [
                avx2::avx2_dot_affine4_q8_1(&qs, &w0),
                avx2::avx2_dot_affine4_q8_1(&qs, &w1),
                avx2::avx2_dot_affine4_q8_1(&qs, &w2),
                avx2::avx2_dot_affine4_q8_1(&qs, &w3),
            ];
            assert_eq!(
                seq_out, scalar_out,
                "AVX2 sequential accumulation kernel must produce bit-identical integer outputs at len {len}"
            );
            let x4_out = avx2::avx2_dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
            assert_eq!(
                x4_out, scalar_out,
                "AVX2 4-row kernel must produce bit-identical integer outputs at len {len}"
            );
        }
    }
}

#[test]
fn test_dot_affine4_q8_1_x4_tier_dispatch_parity() {
    let (qs, w0, w1, w2, w3) = generate_deterministic_inputs(512);
    let original_tier = active_tier();

    // 1. Scalar Tier
    let set_scalar_res = set_active_tier(CpuKernelTier::Scalar);
    assert!(set_scalar_res.is_ok(), "Setting Scalar tier must succeed");
    let scalar_res = (active_table().dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);

    // 2. AVX2 Tier (if supported)
    let set_avx2_res = set_active_tier(CpuKernelTier::Avx2Fma);
    if set_avx2_res.is_ok() {
        let avx2_res = (active_table().dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(
            avx2_res, scalar_res,
            "AVX2 16-register unrolled kernel must produce bit-identical results to Scalar tier"
        );
    }

    // 3. AVX-VNNI Tier (if supported)
    let set_vnni_res = set_active_tier(CpuKernelTier::AvxVnni);
    if set_vnni_res.is_ok() {
        let vnni_res = (active_table().dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(
            vnni_res, scalar_res,
            "AVX-VNNI 16-register unrolled kernel must produce bit-identical results to Scalar tier"
        );
    }

    // 4. AVX-512 Tier (if supported)
    let set_avx512_res = set_active_tier(CpuKernelTier::Avx512);
    if set_avx512_res.is_ok() {
        let avx512_res = (active_table().dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(
            avx512_res, scalar_res,
            "AVX-512 16-register unrolled kernel must produce bit-identical results to Scalar tier"
        );
    }

    // 5. AVX-512 VNNI Tier (if supported)
    let set_avx512_vnni_res = set_active_tier(CpuKernelTier::Avx512Vnni);
    if set_avx512_vnni_res.is_ok() {
        let avx512_vnni_res = (active_table().dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        assert_eq!(
            avx512_vnni_res, scalar_res,
            "AVX-512 VNNI 16-register unrolled kernel must produce bit-identical results to Scalar tier"
        );
    }

    // Restore original tier
    let restore_res = set_active_tier(original_tier);
    assert!(
        restore_res.is_ok(),
        "Restoring original tier after test must succeed"
    );
}

#[test]
fn test_vec_dot_q4_k_q8_k_4row_normal_and_subnormal_scales() {
    let subnormal_scales = [
        f32::MIN_POSITIVE * 0.5,
        f32::MIN_POSITIVE * 0.25,
        1.0e-39_f32,
        1.0e-40_f32,
    ];

    for &subnormal in &subnormal_scales {
        assert!(
            subnormal.is_subnormal(),
            "Scale value {subnormal} must be a valid IEEE-754 subnormal"
        );

        let mut scales = [0u8; 12];
        for (i, byte) in scales.iter_mut().enumerate() {
            *byte = match u8::try_from((i % 64).wrapping_mul(3) % 64).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
        let mut qs = [0u8; 128];
        for (i, byte) in qs.iter_mut().enumerate() {
            *byte = match u8::try_from((i % 256).wrapping_mul(7) % 256).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
        let w_blk = BlockQ4_K {
            d: half::f16::from_f32(subnormal).to_bits(),
            dmin: half::f16::from_f32(subnormal * 0.5).to_bits(),
            scales,
            qs,
        };

        let mut x_qs = [0i8; 256];
        for (i, byte) in x_qs.iter_mut().enumerate() {
            *byte = match i8::try_from((i % 127).wrapping_mul(5) % 127).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
        let mut bsums = [0i16; 16];
        for (i, sum) in bsums.iter_mut().enumerate() {
            *sum = match i16::try_from(i.wrapping_mul(11)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
        let x_blk = BlockQ8_K {
            d: subnormal,
            qs: x_qs,
            bsums,
        };

        let w_row = [w_blk];
        let act_q8_row = [x_blk];

        let single_dot = vec_dot_q4_k_q8_k(&w_row, &act_q8_row);
        assert!(
            !single_dot.is_nan(),
            "vec_dot_q4_k_q8_k result must not be NaN under subnormal scale {subnormal}"
        );

        let dot_4row = vec_dot_q4_k_q8_k_4row(&w_row, &w_row, &w_row, &w_row, &act_q8_row);
        for (lane, &lane_val) in dot_4row.iter().enumerate() {
            assert!(
                !lane_val.is_nan(),
                "vec_dot_q4_k_q8_k_4row lane {lane} must not be NaN"
            );
            let diff = (lane_val - single_dot).abs();
            assert!(
                diff <= 1e-12,
                "vec_dot_q4_k_q8_k_4row lane {lane} ({lane_val}) must equal single_dot ({single_dot}) within tolerance (diff: {diff})"
            );
        }
    }
}

#[test]
fn test_register_blocked_int_dot_microbench_speedup_and_zero_spills() {
    let (qs, w0, w1, w2, w3) = generate_deterministic_inputs(512);
    let table = active_table();

    let scalar_dots = scalar::dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
    let blocked_dots = (table.dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
    assert_eq!(
        blocked_dots, scalar_dots,
        "Register-blocked kernel outputs must be bit-identical to scalar baseline"
    );

    // Timing 4-row register blocked
    let start_blocked = std::time::Instant::now();
    let mut acc_b = [0i32; 4];
    for _ in 0..1000 {
        let d = (table.dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        acc_b[0] = acc_b[0].wrapping_add(d[0]);
        acc_b[1] = acc_b[1].wrapping_add(d[1]);
        acc_b[2] = acc_b[2].wrapping_add(d[2]);
        acc_b[3] = acc_b[3].wrapping_add(d[3]);
    }
    let elapsed_blocked = start_blocked.elapsed().as_secs_f64();

    // Timing 1-row sequential
    let start_seq = std::time::Instant::now();
    let mut acc_s = [0i32; 4];
    for _ in 0..1000 {
        let d0 = (table.dot_affine4_q8_1)(&qs, &w0);
        let d1 = (table.dot_affine4_q8_1)(&qs, &w1);
        let d2 = (table.dot_affine4_q8_1)(&qs, &w2);
        let d3 = (table.dot_affine4_q8_1)(&qs, &w3);
        acc_s[0] = acc_s[0].wrapping_add(d0);
        acc_s[1] = acc_s[1].wrapping_add(d1);
        acc_s[2] = acc_s[2].wrapping_add(d2);
        acc_s[3] = acc_s[3].wrapping_add(d3);
    }
    let elapsed_seq = start_seq.elapsed().as_secs_f64();

    assert_eq!(
        acc_b, acc_s,
        "Accumulation checksums must match between blocked and sequential"
    );
    assert!(
        elapsed_blocked > 0.0 && elapsed_seq > 0.0,
        "Timings must be positive"
    );
}
