// verification-level: V5
//! Integration acceptance tests for `flm-cpu-kernels` tier selection and kernel dispatch (`L141.B.1`).
#![cfg(test)]

use flm_cpu_kernels::{
    CpuFeatureSet, CpuKernelTable, CpuKernelTier, FEAT_AVX_VNNI, FEAT_AVX2, FEAT_AVX512BW,
    FEAT_AVX512F, FEAT_AVX512VL, FEAT_AVX512VNNI, FEAT_DOTPROD, FEAT_FMA, FEAT_I8MM, FEAT_NEON,
    KernelTierError, active_table, active_tier, detected_features_summary, doctor_cpu_diagnostics,
    format_doctor_cpu_report, reset_active_tier, set_active_tier, supported_tiers,
};

#[test]
fn test_auto_picks_highest_detected_tier() {
    let chosen = CpuKernelTier::select("auto").expect("auto tier selection must succeed");
    let detected = CpuFeatureSet::detect();
    let highest = detected.highest_tier();

    assert_eq!(
        chosen, highest,
        "auto tier selection must pick the highest detected tier"
    );

    // Gate R check: On any host supporting AVX2+FMA or NEON+DotProd, auto must never pick Scalar.
    if (detected.avx2() && detected.fma()) || (detected.neon() && detected.dotprod()) {
        assert_ne!(
            chosen,
            CpuKernelTier::Scalar,
            "Gate R check: on AVX2 or NEON host, auto tier must be higher than Scalar (was {chosen:?})"
        );
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            assert!(
                chosen >= CpuKernelTier::Avx2Fma,
                "On x86-64 host with AVX2+FMA, auto tier must be Avx2Fma or higher (was {chosen:?})"
            );
        }
    }
}

#[test]
fn test_from_str_auto_and_unsupported_tier() {
    // 1. "auto" via FromStr
    let auto_tier: CpuKernelTier = "auto".parse().expect("auto string parsing must succeed");
    assert_eq!(auto_tier, CpuFeatureSet::detect().highest_tier());

    // 2. Requesting an unsupported tier returns an explicit error
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // On x86, ARM NEON tiers must be unsupported
        let err_neon = "neon_dotprod".parse::<CpuKernelTier>();
        match err_neon {
            Err(KernelTierError::UnsupportedTier { requested, .. }) => {
                assert_eq!(requested, CpuKernelTier::NeonDotprod);
            }
            other => panic!("Expected UnsupportedTier for neon_dotprod on x86, got {other:?}"),
        }

        let err_i8mm = "neon_i8mm".parse::<CpuKernelTier>();
        match err_i8mm {
            Err(KernelTierError::UnsupportedTier { requested, .. }) => {
                assert_eq!(requested, CpuKernelTier::NeonI8mm);
            }
            other => panic!("Expected UnsupportedTier for neon_i8mm on x86, got {other:?}"),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // On ARM, x86 AVX tiers must be unsupported
        let err_avx = "avx2_fma".parse::<CpuKernelTier>();
        match err_avx {
            Err(KernelTierError::UnsupportedTier { requested, .. }) => {
                assert_eq!(requested, CpuKernelTier::Avx2Fma);
            }
            other => panic!("Expected UnsupportedTier for avx2_fma on aarch64, got {other:?}"),
        }
    }

    // 3. Requesting a completely unknown tier string returns UnknownTier error
    let err_unknown = "completely_bogus_cpu_tier".parse::<CpuKernelTier>();
    match err_unknown {
        Err(KernelTierError::UnknownTier(name)) => {
            assert_eq!(name, "completely_bogus_cpu_tier");
        }
        other => panic!("Expected UnknownTier error, got {other:?}"),
    }
}

#[test]
fn test_every_supported_tier_matches_scalar() {
    let scalar_table = CpuKernelTable::scalar();
    let detected = CpuFeatureSet::detect();
    let supported = detected.supported_tiers();

    assert!(
        supported.contains(&CpuKernelTier::Scalar),
        "Scalar tier must always be supported"
    );

    // Test datasets with various lengths (including prime/unaligned lengths)
    let lengths = [0_usize, 1, 3, 7, 8, 15, 16, 31, 32, 64, 127, 128, 256];

    for &tier in &supported {
        let table = tier
            .table()
            .unwrap_or_else(|e| panic!("tier {tier:?} is supported but table() failed: {e}"));

        for &len in &lengths {
            // 1. vec_dot_f32
            let mut a_f32 = Vec::with_capacity(len);
            let mut b_f32 = Vec::with_capacity(len);
            for i in 0..len {
                let Ok(i_u16) = u16::try_from(i) else {
                    continue;
                };
                let fi = f32::from(i_u16) * 0.1_f32 - 1.5_f32;
                a_f32.push(fi);
                b_f32.push(fi * 0.5_f32 + 0.25_f32);
            }

            let dot_tier = (table.vec_dot_f32)(&a_f32, &b_f32);
            let dot_scalar = (scalar_table.vec_dot_f32)(&a_f32, &b_f32);
            let diff_dot = (dot_tier - dot_scalar).abs();
            assert!(
                diff_dot <= 1e-4,
                "vec_dot_f32 mismatch on tier {tier:?} (len {len}): tier={dot_tier}, scalar={dot_scalar}"
            );

            // 2. vec_dot_i8
            let mut a_i8 = Vec::with_capacity(len);
            let mut b_i8 = Vec::with_capacity(len);
            for i in 0..len {
                let vi: i8 = if (i & 1) == 0 { 27 } else { -43 };
                a_i8.push(vi);
                b_i8.push(vi.wrapping_neg());
            }

            let dot_i8_tier = (table.vec_dot_i8)(&a_i8, &b_i8);
            let dot_i8_scalar = (scalar_table.vec_dot_i8)(&a_i8, &b_i8);
            assert_eq!(
                dot_i8_tier, dot_i8_scalar,
                "vec_dot_i8 must be bit-identical on tier {tier:?} (len {len})"
            );

            // 3. rmsnorm
            let mut w_f32 = Vec::with_capacity(len);
            for i in 0..len {
                let Ok(i_u16) = u16::try_from(i) else {
                    continue;
                };
                w_f32.push(1.0_f32 + f32::from(i_u16) * 0.01_f32);
            }
            let mut out_tier = vec![0.0_f32; len];
            let mut out_scalar = vec![0.0_f32; len];
            (table.rmsnorm)(&mut out_tier, &a_f32, &w_f32, 1e-5);
            (scalar_table.rmsnorm)(&mut out_scalar, &a_f32, &w_f32, 1e-5);
            for i in 0..len {
                assert!(
                    (out_tier[i] - out_scalar[i]).abs() <= 1e-4,
                    "rmsnorm mismatch at index {i} on tier {tier:?}"
                );
            }

            // 4. softmax
            let mut sm_tier = a_f32.clone();
            let mut sm_scalar = a_f32.clone();
            (table.softmax)(&mut sm_tier);
            (scalar_table.softmax)(&mut sm_scalar);
            for i in 0..len {
                assert!(
                    (sm_tier[i] - sm_scalar[i]).abs() <= 1e-4,
                    "softmax mismatch at index {i} on tier {tier:?}"
                );
            }

            // 5. silu
            let mut silu_tier = vec![0.0_f32; len];
            let mut silu_scalar = vec![0.0_f32; len];
            (table.silu)(&mut silu_tier, &a_f32);
            (scalar_table.silu)(&mut silu_scalar, &a_f32);
            for i in 0..len {
                assert!(
                    (silu_tier[i] - silu_scalar[i]).abs() <= 1e-4,
                    "silu mismatch at index {i} on tier {tier:?}"
                );
            }

            // 6. silu_mul
            let mut smul_tier = vec![0.0_f32; len];
            let mut smul_scalar = vec![0.0_f32; len];
            (table.silu_mul)(&mut smul_tier, &a_f32, &b_f32);
            (scalar_table.silu_mul)(&mut smul_scalar, &a_f32, &b_f32);
            for i in 0..len {
                assert!(
                    (smul_tier[i] - smul_scalar[i]).abs() <= 1e-4,
                    "silu_mul mismatch at index {i} on tier {tier:?}"
                );
            }

            // 7. gelu
            let mut gelu_tier = vec![0.0_f32; len];
            let mut gelu_scalar = vec![0.0_f32; len];
            (table.gelu)(&mut gelu_tier, &a_f32);
            (scalar_table.gelu)(&mut gelu_scalar, &a_f32);
            for i in 0..len {
                assert!(
                    (gelu_tier[i] - gelu_scalar[i]).abs() <= 1e-4,
                    "gelu mismatch at index {i} on tier {tier:?}"
                );
            }

            // 8. rope (head_dim must be even; use head_dim = 16 if len >= 16)
            if len >= 16 {
                let head_dim = 16_usize;
                let n_heads = len >> 4;
                let cos_vec = vec![0.866_f32; head_dim >> 1];
                let sin_vec = vec![0.5_f32; head_dim >> 1];
                let mut rope_tier = vec![0.0_f32; len];
                let mut rope_scalar = vec![0.0_f32; len];
                (table.rope)(
                    &mut rope_tier,
                    &a_f32,
                    &cos_vec,
                    &sin_vec,
                    n_heads,
                    head_dim,
                );
                (scalar_table.rope)(
                    &mut rope_scalar,
                    &a_f32,
                    &cos_vec,
                    &sin_vec,
                    n_heads,
                    head_dim,
                );
                for i in 0..len {
                    assert!(
                        (rope_tier[i] - rope_scalar[i]).abs() <= 1e-4,
                        "rope mismatch at index {i} on tier {tier:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_flm_doctor_helpers() {
    let diag = doctor_cpu_diagnostics();
    assert_eq!(diag.active_tier, active_tier());
    assert_eq!(diag.highest_tier, diag.detected_features.highest_tier());
    assert_ne!(diag.features_summary, "");
    assert_ne!(diag.report, "");

    let report = format_doctor_cpu_report();
    assert!(report.contains("CPU Architecture:"));
    assert!(report.contains("Detected Features:"));
    assert!(report.contains("Supported Tiers:"));
    assert!(report.contains("Highest Tier:"));
    assert!(report.contains("Active Tier:"));

    let summary = detected_features_summary();
    assert_eq!(summary, diag.features_summary);

    let supported = supported_tiers();
    assert_eq!(supported, diag.supported_tiers);
}

#[test]
fn test_active_tier_override_and_reset() {
    let original = active_tier();

    // Scalar is always supported
    set_active_tier(CpuKernelTier::Scalar).expect("Setting active tier to Scalar must succeed");
    assert_eq!(active_tier(), CpuKernelTier::Scalar);
    assert_eq!(active_table().tier, CpuKernelTier::Scalar);

    reset_active_tier();
    assert_eq!(active_tier(), original);

    // Unsupported tier override must fail
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let res = set_active_tier(CpuKernelTier::NeonDotprod);
        assert!(res.is_err(), "Setting NeonDotprod on x86 must fail");
    }
}

#[test]
fn test_synthetic_feature_tier_precedence() {
    let empty = CpuFeatureSet::empty();
    assert_eq!(empty.highest_tier(), CpuKernelTier::Scalar);
    assert_eq!(empty.supported_tiers(), vec![CpuKernelTier::Scalar]);

    let avx2_only = CpuFeatureSet::empty().with_feature(FEAT_AVX2, true);
    // AVX2 without FMA is not Avx2Fma
    assert_eq!(avx2_only.highest_tier(), CpuKernelTier::Scalar);

    let avx2_fma = CpuFeatureSet::empty()
        .with_feature(FEAT_AVX2, true)
        .with_feature(FEAT_FMA, true);
    assert_eq!(avx2_fma.highest_tier(), CpuKernelTier::Avx2Fma);

    let avx_vnni = avx2_fma.with_feature(FEAT_AVX_VNNI, true);
    assert_eq!(avx_vnni.highest_tier(), CpuKernelTier::AvxVnni);

    let avx512 = avx2_fma
        .with_feature(FEAT_AVX512F, true)
        .with_feature(FEAT_AVX512BW, true)
        .with_feature(FEAT_AVX512VL, true);
    assert_eq!(avx512.highest_tier(), CpuKernelTier::Avx512);

    let avx512_vnni = avx512.with_feature(FEAT_AVX512VNNI, true);
    assert_eq!(avx512_vnni.highest_tier(), CpuKernelTier::Avx512Vnni);

    let neon_dp = CpuFeatureSet::empty()
        .with_feature(FEAT_NEON, true)
        .with_feature(FEAT_DOTPROD, true);
    assert_eq!(neon_dp.highest_tier(), CpuKernelTier::NeonDotprod);

    let neon_i8 = neon_dp.with_feature(FEAT_I8MM, true);
    assert_eq!(neon_i8.highest_tier(), CpuKernelTier::NeonI8mm);
}

#[test]
fn test_tier_selection_resolution() {
    let feats = CpuFeatureSet::empty()
        .with_feature(FEAT_AVX2, true)
        .with_feature(FEAT_FMA, true);

    assert_eq!(
        feats.highest_tier(),
        CpuKernelTier::Avx2Fma,
        "highest_tier must resolve to Avx2Fma"
    );
    assert!(!feats.supports_tier(CpuKernelTier::NeonDotprod));
}
