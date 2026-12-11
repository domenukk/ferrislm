// verification-level: V5
//! Acceptance tests for GPU architecture derivation and kernel execution tuning (`L142.B.1`).
#![cfg(test)]
#![forbid(unsafe_code)]

use gpu_compute::caps::{
    GpuArchitecture, KernelTuning, TUNING_ADRENO, TUNING_AMD_RDNA1, TUNING_AMD_RDNA2,
    TUNING_AMD_RDNA3, TUNING_APPLE_M, TUNING_GENERIC, TUNING_INTEL_XE2, TUNING_MALI,
    TUNING_NVIDIA_AMPERE_OR_NEWER, TUNING_NVIDIA_TURING, VENDOR_ID_AMD, VENDOR_ID_APPLE,
    VENDOR_ID_ARM, VENDOR_ID_INTEL, VENDOR_ID_NVIDIA, VENDOR_ID_QUALCOMM,
};

#[test]
fn test_amd_architecture_derivation() {
    // RDNA3 device IDs
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x744C, "AMD Radeon RX 7900 XTX"),
        GpuArchitecture::AmdRdna3
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x7448, "AMD Radeon RX 7900 XT"),
        GpuArchitecture::AmdRdna3
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x7480, "AMD Radeon RX 7600"),
        GpuArchitecture::AmdRdna3
    );

    // RDNA2 device IDs
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x73BF, "AMD Radeon RX 6800 XT"),
        GpuArchitecture::AmdRdna2
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x73DF, "AMD Radeon RX 6700 XT"),
        GpuArchitecture::AmdRdna2
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x743F, "AMD Radeon RX 6400"),
        GpuArchitecture::AmdRdna2
    );

    // RDNA1 device IDs
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x731F, "AMD Radeon RX 5700 XT"),
        GpuArchitecture::AmdRdna1
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x7340, "AMD Radeon RX 5500 XT"),
        GpuArchitecture::AmdRdna1
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x7360, "AMD Radeon Pro 5600M"),
        GpuArchitecture::AmdRdna1
    );

    // AMD fallback by name
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x0000, "AMD Custom GPU (RDNA 3)"),
        GpuArchitecture::AmdRdna3
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x0000, "AMD Custom GPU (RDNA 2)"),
        GpuArchitecture::AmdRdna2
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_AMD, 0x0000, "AMD Custom GPU (RDNA 1)"),
        GpuArchitecture::AmdRdna1
    );
}

#[test]
fn test_intel_architecture_derivation() {
    // Xe2 Battlemage
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_INTEL, 0xE202, "Intel Arc B580"),
        GpuArchitecture::IntelXe2
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_INTEL, 0xE20B, "Intel Arc Battlemage"),
        GpuArchitecture::IntelXe2
    );

    // Xe2 Lunar Lake
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_INTEL, 0x6420, "Intel Arc 140V"),
        GpuArchitecture::IntelXe2
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_INTEL, 0x64A0, "Intel Lunar Lake GPU"),
        GpuArchitecture::IntelXe2
    );

    // Name fallback
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_INTEL, 0x0000, "Intel Graphics (Xe2)"),
        GpuArchitecture::IntelXe2
    );
}

#[test]
fn test_nvidia_architecture_derivation() {
    // Turing
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x1E04, "NVIDIA GeForce RTX 2080 Ti"),
        GpuArchitecture::NvidiaTuring
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2182, "NVIDIA GeForce GTX 1660 Ti"),
        GpuArchitecture::NvidiaTuring
    );

    // Ampere
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2204, "NVIDIA GeForce RTX 3090"),
        GpuArchitecture::NvidiaAmpereOrNewer
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2080, "NVIDIA A100-SXM4-40GB"),
        GpuArchitecture::NvidiaAmpereOrNewer
    );

    // Ada Lovelace
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2684, "NVIDIA GeForce RTX 4090"),
        GpuArchitecture::NvidiaAmpereOrNewer
    );

    // Hopper
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2321, "NVIDIA H100 80GB HBM3"),
        GpuArchitecture::NvidiaAmpereOrNewer
    );

    // Blackwell
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_NVIDIA, 0x2900, "NVIDIA B200 Tensor Core GPU"),
        GpuArchitecture::NvidiaAmpereOrNewer
    );
}

#[test]
fn test_apple_silicon_derivation() {
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_APPLE, 0x0000, "Apple M1"),
        GpuArchitecture::AppleM
    );
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_APPLE, 0x1234, "Apple M2 Max"),
        GpuArchitecture::AppleM
    );
    // Name fallback without Apple vendor ID
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "Apple M3 Pro"),
        GpuArchitecture::AppleM
    );
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "Apple M4"),
        GpuArchitecture::AppleM
    );
}

#[test]
fn test_qualcomm_adreno_derivation() {
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_QUALCOMM, 0x0000, "Qualcomm Adreno 750"),
        GpuArchitecture::Adreno
    );
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "Adreno (TM) 740"),
        GpuArchitecture::Adreno
    );
}

#[test]
fn test_arm_mali_derivation() {
    assert_eq!(
        GpuArchitecture::derive(VENDOR_ID_ARM, 0x0000, "Mali-G715"),
        GpuArchitecture::Mali
    );
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "ARM Immortalis-G720"),
        GpuArchitecture::Mali
    );
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "Mali-G78"),
        GpuArchitecture::Mali
    );
}

#[test]
fn test_unknown_and_software_map_to_generic() {
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, "llvmpipe (LLVM 17.0.6, 256 bits)"),
        GpuArchitecture::Generic
    );
    assert_eq!(
        GpuArchitecture::derive(0x9999, 0x8888, "Unknown Hypervisor Virtual GPU"),
        GpuArchitecture::Generic
    );
    assert_eq!(
        GpuArchitecture::derive(0x0000, 0x0000, ""),
        GpuArchitecture::Generic
    );
}

#[test]
fn test_all_architectures_provide_non_zero_tuning() {
    let all_archs = [
        GpuArchitecture::AmdRdna1,
        GpuArchitecture::AmdRdna2,
        GpuArchitecture::AmdRdna3,
        GpuArchitecture::IntelXe2,
        GpuArchitecture::NvidiaTuring,
        GpuArchitecture::NvidiaAmpereOrNewer,
        GpuArchitecture::AppleM,
        GpuArchitecture::Adreno,
        GpuArchitecture::Mali,
        GpuArchitecture::Generic,
    ];

    for arch in all_archs {
        let tuning = arch.kernel_tuning();
        assert!(
            tuning.workgroup_size > 0,
            "workgroup_size must be non-zero for {arch:?}"
        );
        assert!(
            tuning.rows_per_workgroup > 0,
            "rows_per_workgroup must be non-zero for {arch:?}"
        );
        assert!(
            tuning.subgroup_size > 0,
            "subgroup_size must be non-zero for {arch:?}"
        );
        assert!(
            tuning.cooperative_matrix_tile_m > 0,
            "cooperative_matrix_tile_m must be non-zero for {arch:?}"
        );
        assert!(
            tuning.cooperative_matrix_tile_n > 0,
            "cooperative_matrix_tile_n must be non-zero for {arch:?}"
        );
        assert!(
            tuning.cooperative_matrix_tile_k > 0,
            "cooperative_matrix_tile_k must be non-zero for {arch:?}"
        );
    }
}

#[test]
fn test_tuning_constants_match_variants() {
    assert_eq!(GpuArchitecture::AmdRdna1.kernel_tuning(), TUNING_AMD_RDNA1);
    assert_eq!(GpuArchitecture::AmdRdna2.kernel_tuning(), TUNING_AMD_RDNA2);
    assert_eq!(GpuArchitecture::AmdRdna3.kernel_tuning(), TUNING_AMD_RDNA3);
    assert_eq!(GpuArchitecture::IntelXe2.kernel_tuning(), TUNING_INTEL_XE2);
    assert_eq!(
        GpuArchitecture::NvidiaTuring.kernel_tuning(),
        TUNING_NVIDIA_TURING
    );
    assert_eq!(
        GpuArchitecture::NvidiaAmpereOrNewer.kernel_tuning(),
        TUNING_NVIDIA_AMPERE_OR_NEWER
    );
    assert_eq!(GpuArchitecture::AppleM.kernel_tuning(), TUNING_APPLE_M);
    assert_eq!(GpuArchitecture::Adreno.kernel_tuning(), TUNING_ADRENO);
    assert_eq!(GpuArchitecture::Mali.kernel_tuning(), TUNING_MALI);
    assert_eq!(GpuArchitecture::Generic.kernel_tuning(), TUNING_GENERIC);
}

#[test]
fn test_architecture_display_and_as_str() {
    let cases = [
        (GpuArchitecture::AmdRdna1, "amd-rdna1"),
        (GpuArchitecture::AmdRdna2, "amd-rdna2"),
        (GpuArchitecture::AmdRdna3, "amd-rdna3"),
        (GpuArchitecture::IntelXe2, "intel-xe2"),
        (GpuArchitecture::NvidiaTuring, "nvidia-turing"),
        (
            GpuArchitecture::NvidiaAmpereOrNewer,
            "nvidia-ampere-or-newer",
        ),
        (GpuArchitecture::AppleM, "apple-m"),
        (GpuArchitecture::Adreno, "adreno"),
        (GpuArchitecture::Mali, "mali"),
        (GpuArchitecture::Generic, "generic"),
    ];

    for (arch, expected_str) in cases {
        assert_eq!(arch.as_str(), expected_str);
        assert_eq!(format!("{arch}"), expected_str);
    }
}

#[test]
fn test_kernel_tuning_default_matches_generic() {
    assert_eq!(KernelTuning::default(), TUNING_GENERIC);
    assert_eq!(GpuArchitecture::default(), GpuArchitecture::Generic);
}
