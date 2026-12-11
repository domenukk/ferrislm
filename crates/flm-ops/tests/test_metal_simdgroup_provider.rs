// verification-level: V5
//! Acceptance test suite for MoltenVK `VK_EXT_metal_objects` + Native Metal `simdgroup_matrix` `KernelProvider` (`L71.B.1`).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Shape;
use flm_ops::{
    GpuTensor,
    kernels::gemm::{GemmCpuInputs, GemmTensors, gemm_cpu, gemm_gpu},
    metal_simdgroup::{
        METAL_SIMDGROUP_QMM_MSL_SOURCE, MetalSimdgroupGemmProvider,
        dispatch_metal_simdgroup_gemm_4bit, execute_simdgroup_tiled_qmm_4bit,
    },
    registry::KernelRegistry,
};
use gpu_compute::{
    Binding, ComputeDevice, DeviceCaps, DeviceKindHint, KernelProvider, KernelSource, KernelSpec,
    MailboxSupport, ProviderId, SubgroupSupport, UploadStrategy, vulkan::Context,
};

const TEST_M: usize = 16;
const TEST_N: usize = 16;
const TEST_K: usize = 64;
const QUANT_GROUP_SIZE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const TOLERANCE_3WAY: f32 = 1e-5;
const RNG_SEED: u64 = 718_101;
const SCALE_MIN: f32 = 0.02;
const SCALE_MAX: f32 = 0.08;
const BIAS_MIN: f32 = -0.3;
const BIAS_MAX: f32 = 0.3;
const ACTIVATION_MIN: f32 = -1.0;
const ACTIVATION_MAX: f32 = 1.0;

const fn make_dummy_caps(supports_metal: bool) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * 1024 * 1024,
        max_buffer_size: 128 * 1024 * 1024,
        min_storage_buffer_offset_alignment: 64,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: true,
        supports_timestamps: false,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: supports_metal,
        has_integer_dot_product: false,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::IntegratedGpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

#[test]
fn test_metal_simdgroup_provider_contract_and_msl_source() {
    let provider = MetalSimdgroupGemmProvider::new();
    assert_eq!(provider.id(), ProviderId::new("metal_simdgroup"));

    // Verify MSL shader source embeddings
    assert!(
        METAL_SIMDGROUP_QMM_MSL_SOURCE.contains("simdgroup_multiply_accumulate"),
        "MSL source must contain simdgroup_multiply_accumulate"
    );
    assert!(
        METAL_SIMDGROUP_QMM_MSL_SOURCE.contains("simdgroup_float8x8"),
        "MSL source must contain simdgroup_float8x8"
    );
    assert!(
        METAL_SIMDGROUP_QMM_MSL_SOURCE
            .contains("simdgroup_matrix<Scalar, SIMDGROUP_TILE_DIM, SIMDGROUP_TILE_DIM>"),
        "MSL source must contain templated simdgroup_matrix<Scalar, SIMDGROUP_TILE_DIM, SIMDGROUP_TILE_DIM>"
    );
    let expanded_msl = flm_ops::metal_simdgroup::metal_simdgroup_qmm_template()
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .expect("MSL template expansion must succeed");
    assert!(
        expanded_msl.source.contains("using Scalar = float;"),
        "Expanded MSL must contain using Scalar = float;"
    );
    assert!(
        expanded_msl
            .source
            .contains("constant uint SIMDGROUP_TILE_DIM = 8u;"),
        "Expanded MSL must contain constant uint SIMDGROUP_TILE_DIM = 8u;"
    );
    assert!(
        METAL_SIMDGROUP_QMM_MSL_SOURCE.contains("simdgroup_load"),
        "MSL source must contain simdgroup_load"
    );
    assert!(
        METAL_SIMDGROUP_QMM_MSL_SOURCE.contains("simdgroup_store"),
        "MSL source must contain simdgroup_store"
    );

    // Verify KernelProvider claims based on caps.has_metal_objects
    let caps_no_metal = make_dummy_caps(false);
    assert!(!caps_no_metal.has_metal_objects());
    assert_eq!(provider.claims(&caps_no_metal).len(), 0);

    let caps_metal = make_dummy_caps(true);
    assert!(caps_metal.has_metal_objects());
    let claims = provider.claims(&caps_metal);
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0], flm_ops::coop_matrix_qmm::ID_QMM);

    // Verify compile method produces a valid ComputeKernel
    let tmpl = flm_ops::metal_simdgroup::metal_simdgroup_qmm_template();
    let spec = KernelSpec {
        id: flm_ops::coop_matrix_qmm::ID_QMM,
        entry_point: "gemm_4bit_simdgroup_kernel",
        source: KernelSource::Msl {
            source: METAL_SIMDGROUP_QMM_MSL_SOURCE,
            template: Some(&tmpl),
            bindings: &[],
            workgroup_size: [64, 1, 1],
            push_constant_size: 16,
        },
    };
    let compiled = provider
        .compile(flm_ops::coop_matrix_qmm::ID_QMM, &spec)
        .expect("compilation of claimed kernel must succeed");
    assert_eq!(compiled.id(), flm_ops::coop_matrix_qmm::ID_QMM);
    assert_eq!(compiled.workgroup_size(), [64, 1, 1]);
}

#[test]
fn test_metal_simdgroup_3way_kernel_parity() {
    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED);

    let a_len = TEST_M * TEST_K;
    let mut a = Vec::with_capacity(a_len);
    for _ in 0..a_len {
        let f = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
        a.push(ACTIVATION_MIN + (ACTIVATION_MAX - ACTIVATION_MIN) * f);
    }

    let words_per_row = TEST_K.div_euclid(NIBBLES_PER_WORD);
    let total_words = TEST_N * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1));
    }

    let groups_per_row = TEST_K.div_euclid(QUANT_GROUP_SIZE);
    let total_groups = TEST_N * groups_per_row;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        let fs = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
        scales.push(SCALE_MIN + (SCALE_MAX - SCALE_MIN) * fs);
        let fb = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
        biases.push(BIAS_MIN + (BIAS_MAX - BIAS_MIN) * fb);
    }

    // 1. Simdgroup tiled reference execution
    let mut simdgroup_out = vec![0.0f32; TEST_M * TEST_N];
    execute_simdgroup_tiled_qmm_4bit(
        &a,
        &w_q,
        &scales,
        &biases,
        (TEST_M, TEST_N, TEST_K, QUANT_GROUP_SIZE),
        &mut simdgroup_out,
    )
    .expect("simdgroup tiled reference execution must succeed");

    // 2. CPU reference execution (gemm_cpu)
    let mut cpu_out = vec![0.0f32; TEST_M * TEST_N];
    let mut cpu_inputs = GemmCpuInputs {
        a: &a,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m: TEST_M,
        n: TEST_N,
        k: TEST_K,
        out_c: &mut cpu_out,
    };
    gemm_cpu(&mut cpu_inputs).expect("CPU reference GEMM must succeed");

    // Parity Check 1: Simdgroup tiled reference vs CPU reference
    for (idx, (s_val, c_val)) in simdgroup_out.iter().zip(cpu_out.iter()).enumerate() {
        let diff = (s_val - c_val).abs();
        assert!(
            diff <= TOLERANCE_3WAY,
            "simdgroup vs cpu diff at {idx}: |{s_val} - {c_val}| = {diff} > {TOLERANCE_3WAY}"
        );
    }

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut on_dev_out = vec![0.0_f32; TEST_M * TEST_N];
    MetalSimdgroupGemmProvider::new()
        .execute_on_device(
            cpu_dev,
            &a,
            (&w_q, &scales, &biases),
            (TEST_M, TEST_N, TEST_K, QUANT_GROUP_SIZE),
            &mut on_dev_out,
        )
        .expect("execute_on_device on CpuDevice must succeed");
    assert_eq!(on_dev_out, simdgroup_out);

    // 3. GPU / WGSL gemm_4bit execution (3-way parity if GPU context available)
    match Context::new() {
        Ok(ctx) => {
            let ctx = Arc::new(ctx);
            let reg = KernelRegistry::new(ctx.clone()).expect("compile kernel registry");
            let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([TEST_M, TEST_K]), &a)
                .expect("alloc a_gpu");
            let w_gpu =
                GpuTensor::from_u32(ctx.clone(), Shape::from([TEST_N, words_per_row]), &w_q)
                    .expect("alloc w_gpu");
            let s_gpu =
                GpuTensor::from_f32(ctx.clone(), Shape::from([TEST_N, groups_per_row]), &scales)
                    .expect("alloc s_gpu");
            let b_gpu =
                GpuTensor::from_f32(ctx.clone(), Shape::from([TEST_N, groups_per_row]), &biases)
                    .expect("alloc b_gpu");
            let out_gpu =
                GpuTensor::alloc_f32(ctx, Shape::from([TEST_M, TEST_N])).expect("alloc out_gpu");

            let gemm_tensors = GemmTensors {
                a: &a_gpu,
                w_q: &w_gpu,
                scales: &s_gpu,
                biases: &b_gpu,
                out_c: &out_gpu,
                proj_bias: None,
            };

            gemm_gpu(&reg.gemm_4bit, &gemm_tensors, TEST_M, TEST_N, TEST_K)
                .expect("GPU gemm dispatch must succeed");
            let gpu_res = out_gpu.read_f32().expect("read gpu results");

            // Parity Check 2: Simdgroup tiled reference vs GPU WGSL
            for (idx, (s_val, g_val)) in simdgroup_out.iter().zip(gpu_res.iter()).enumerate() {
                let diff = (s_val - g_val).abs();
                assert!(
                    diff <= TOLERANCE_3WAY,
                    "simdgroup vs gpu diff at {idx}: |{s_val} - {g_val}| = {diff} > {TOLERANCE_3WAY}"
                );
            }

            // Parity Check 3: Hardware Metal simdgroup_matrix kernel execution via VK_EXT_metal_objects
            if reg.device.caps().has_metal_objects() {
                let out_metal =
                    GpuTensor::alloc_f32(reg.device.clone(), Shape::from([TEST_M, TEST_N]))
                        .expect("alloc out_metal");
                dispatch_metal_simdgroup_gemm_4bit(
                    reg.device.as_ref(),
                    a_gpu.buffer(),
                    w_gpu.buffer(),
                    s_gpu.buffer(),
                    b_gpu.buffer(),
                    out_metal.buffer(),
                    (TEST_M, TEST_N, TEST_K),
                )
                .expect("Hardware Metal simdgroup_matrix dispatch must succeed on MoltenVK");
                let metal_res = out_metal.read_f32().expect("read metal results");
                for (idx, (m_val, c_val)) in metal_res.iter().zip(cpu_out.iter()).enumerate() {
                    let diff = (m_val - c_val).abs();
                    assert!(
                        diff <= TOLERANCE_3WAY,
                        "hardware Metal simdgroup_matrix vs cpu diff at {idx}: |{m_val} - {c_val}| = {diff} > {TOLERANCE_3WAY}"
                    );
                }
            }
        }
        Err(_no_gpu) => {}
    }
}

#[test]
fn test_metal_simdgroup_hardware_honesty_on_unsupported_devices() {
    let caps = make_dummy_caps(false);
    assert!(!caps.has_metal_objects());

    match Context::new() {
        Ok(ctx) => {
            // On Linux / Vulkan without MoltenVK, caps.has_metal_objects must be false
            let is_supported = MetalSimdgroupGemmProvider::is_hardware_supported(&ctx);
            assert_eq!(
                is_supported,
                ctx.caps().has_metal_objects(),
                "hardware support must strictly match device capabilities (Gate H)"
            );

            if !is_supported {
                // Check that hardware dispatch cleanly returns Error::Compute
                let dummy_desc = gpu_compute::BufferDesc::storage(64);
                let dummy_buf = ctx.alloc(&dummy_desc).expect("alloc dummy buffer");

                let res = dispatch_metal_simdgroup_gemm_4bit(
                    &ctx,
                    &*dummy_buf,
                    &*dummy_buf,
                    &*dummy_buf,
                    &*dummy_buf,
                    &*dummy_buf,
                    (TEST_M, TEST_N, TEST_K),
                );
                assert!(
                    res.is_err(),
                    "hardware dispatch without VK_EXT_metal_objects must report error without faking execution"
                );
            }
        }
        Err(_no_gpu) => {}
    }
}
