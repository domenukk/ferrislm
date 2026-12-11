// verification-level: V2
//! Acceptance test suite for Vulkan `VK_KHR_cooperative_matrix` SPIR-V `qmm` variant (`L71.B.2`).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Shape;
use flm_ops::{
    COOP_MATRIX_PROVIDER_ID, COOP_MATRIX_QMM_GLSL_SOURCE, CoopMatrixQmmProvider, GpuTensor,
    OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, OP_TYPE_COOPERATIVE_MATRIX_KHR, QmmBackendVariant,
    SPIRV_MAGIC, SPIRV_VERSION_1_6, build_coop_matrix_qmm_spirv_words,
    dispatch_coop_matrix_or_fallback_qmm, execute_coop_matrix_tiled_qmm_4bit,
    kernels::gemm::{GemmCpuInputs, GemmTensors, gemm_cpu},
    registry::KernelRegistry,
    select_qmm_backend,
};
use gpu_compute::{
    DeviceCaps, DeviceKindHint, KernelProvider, KernelSource, KernelSpec, MailboxSupport,
    SubgroupSupport, UploadStrategy, vulkan::Context,
};

const TOLERANCE_PARITY: f32 = 1e-5;
const RNG_SEED: u64 = 718_202;
const NIBBLES_PER_WORD: usize = 8;
const SCALE_MIN: f32 = 0.01;
const SCALE_MAX: f32 = 0.05;
const BIAS_MIN: f32 = -0.4;
const BIAS_MAX: f32 = 0.4;
const ACTIVATION_MIN: f32 = -1.0;
const ACTIVATION_MAX: f32 = 1.0;

const fn make_dummy_caps(coop_matrix: bool) -> DeviceCaps {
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
        supports_cooperative_matrix: coop_matrix,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: false,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::DiscreteGpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

#[test]
fn test_coop_matrix_backend_selection_and_provider_contract() {
    let caps_no_coop = make_dummy_caps(false);
    assert!(!caps_no_coop.has_cooperative_matrix());
    assert_eq!(
        select_qmm_backend(&caps_no_coop),
        QmmBackendVariant::HandTiledWgsl,
        "absence of cooperative_matrix must select HandTiledWgsl"
    );

    let caps_coop = make_dummy_caps(true);
    assert!(caps_coop.has_cooperative_matrix());
    assert_eq!(
        select_qmm_backend(&caps_coop),
        QmmBackendVariant::VulkanCooperativeMatrix,
        "presence of cooperative_matrix must select VulkanCooperativeMatrix"
    );

    let provider = CoopMatrixQmmProvider::new();
    assert_eq!(provider.id(), COOP_MATRIX_PROVIDER_ID);

    // Claims contract
    assert_eq!(provider.claims(&caps_no_coop).len(), 0);
    let claims = provider.claims(&caps_coop);
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0], flm_ops::coop_matrix_qmm::ID_QMM);

    // Kernel compilation via provider
    let spirv_words = build_coop_matrix_qmm_spirv_words(32);
    let spec = KernelSpec {
        id: flm_ops::coop_matrix_qmm::ID_QMM,
        entry_point: "main",
        source: KernelSource::Spirv {
            words: &spirv_words,
            bindings: &[],
            workgroup_size: [32, 1, 1],
            push_constant_size: 16,
        },
    };
    let kernel = provider
        .compile(flm_ops::coop_matrix_qmm::ID_QMM, &spec)
        .expect("CoopMatrixQmmProvider compilation must succeed");
    assert_eq!(kernel.id(), flm_ops::coop_matrix_qmm::ID_QMM);
    assert_eq!(kernel.workgroup_size(), [32, 1, 1]);
}

#[test]
fn test_coop_matrix_spirv_words_and_glsl_source() {
    // GLSL source embeddings verification
    assert!(
        COOP_MATRIX_QMM_GLSL_SOURCE
            .contains("coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>"),
        "GLSL source must contain 16x16 float16 MatrixUseA cooperative matrix"
    );
    assert!(
        COOP_MATRIX_QMM_GLSL_SOURCE.contains("coopMatLoad"),
        "GLSL source must contain coopMatLoad"
    );
    assert!(
        COOP_MATRIX_QMM_GLSL_SOURCE.contains("coopMatMulAdd"),
        "GLSL source must contain coopMatMulAdd"
    );
    assert!(
        COOP_MATRIX_QMM_GLSL_SOURCE.contains("coopMatStore"),
        "GLSL source must contain coopMatStore"
    );

    // SPIR-V words validation
    let words = build_coop_matrix_qmm_spirv_words(32);
    assert!(
        words.len() >= 5,
        "SPIR-V must contain at least a 5-word header"
    );
    assert_eq!(
        words[0], SPIRV_MAGIC,
        "SPIR-V header word 0 must match magic 0x07230203"
    );
    assert_eq!(
        words[1], SPIRV_VERSION_1_6,
        "SPIR-V header word 1 must match version 1.6"
    );

    let mut has_op_type_coop_matrix = false;
    let mut has_op_coop_matrix_mul_add = false;
    let mut has_coop_matrix_capability = false;

    let mut idx = 5;
    while idx < words.len() {
        let header = words[idx];
        let word_count = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        assert!(word_count > 0, "instruction word count must be non-zero");

        if opcode == 17 && word_count >= 2 {
            let cap = words[idx + 1];
            if cap == 6022 {
                has_coop_matrix_capability = true;
            }
        }
        if opcode == OP_TYPE_COOPERATIVE_MATRIX_KHR {
            has_op_type_coop_matrix = true;
        }
        if opcode == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR {
            has_op_coop_matrix_mul_add = true;
        }

        idx += word_count;
    }

    assert!(
        has_coop_matrix_capability,
        "SPIR-V binary must declare OpCapability CooperativeMatrixKHR (6022)"
    );
    assert!(
        has_op_type_coop_matrix,
        "SPIR-V binary must contain OpTypeCooperativeMatrixKHR (4456)"
    );
    assert!(
        has_op_coop_matrix_mul_add,
        "SPIR-V binary must contain OpCooperativeMatrixMulAddKHR (4459)"
    );
}

#[test]
fn test_coop_matrix_numerical_parity_and_dispatch() {
    let test_cases = [
        (16, 16, 64, 64),
        (32, 16, 64, 64),
        (16, 32, 128, 64),
        (32, 32, 128, 64),
        (32, 64, 256, 64),
    ];

    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED);

    for (m, n, k, group_size) in test_cases {
        let a_len = m * k;
        let mut a = Vec::with_capacity(a_len);
        for _ in 0..a_len {
            let f = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            a.push(ACTIVATION_MIN + (ACTIVATION_MAX - ACTIVATION_MIN) * f);
        }

        let words_per_row = k.div_euclid(NIBBLES_PER_WORD);
        let total_words = n * words_per_row;
        let mut w_q = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            w_q.push(u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1));
        }

        let groups_per_row = k.div_euclid(group_size);
        let total_groups = n * groups_per_row;
        let mut scales = Vec::with_capacity(total_groups);
        let mut biases = Vec::with_capacity(total_groups);
        for _ in 0..total_groups {
            let fs = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            scales.push(SCALE_MIN + (SCALE_MAX - SCALE_MIN) * fs);
            let fb = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            biases.push(BIAS_MIN + (BIAS_MAX - BIAS_MIN) * fb);
        }

        // 1. Cooperative matrix 16x16x16 tiled reference execution
        let mut coop_out = vec![0.0f32; m * n];
        execute_coop_matrix_tiled_qmm_4bit(
            &a,
            &w_q,
            &scales,
            &biases,
            (m, n, k, group_size),
            &mut coop_out,
        )
        .expect("coop_matrix tiled execution must succeed");

        // 2. CPU reference execution (gemm_cpu)
        let mut cpu_out = vec![0.0f32; m * n];
        let mut cpu_inputs = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            m,
            n,
            k,
            out_c: &mut cpu_out,
        };
        flm_quant::set_force_scalar_float_matmul(true);
        gemm_cpu(&mut cpu_inputs).expect("CPU reference GEMM must succeed");
        flm_quant::set_force_scalar_float_matmul(false);

        // Verify Parity: coop_out vs cpu_out
        for (idx, (coop_val, cpu_val)) in coop_out.iter().zip(cpu_out.iter()).enumerate() {
            let diff = (coop_val - cpu_val).abs();
            assert!(
                diff <= TOLERANCE_PARITY,
                "coop vs cpu diff at {idx} for m={m} n={n} k={k} group={group_size}: |{coop_val} - {cpu_val}| = {diff} > {TOLERANCE_PARITY}"
            );
        }

        // 3. Fallback / physical GPU dispatch verification
        match Context::new() {
            Ok(ctx) => {
                let ctx = Arc::new(ctx);
                let reg = KernelRegistry::new(ctx.clone()).expect("compile kernel registry");
                let a_gpu =
                    GpuTensor::from_f32(ctx.clone(), Shape::from([m, k]), &a).expect("alloc a_gpu");
                let w_gpu = GpuTensor::from_u32(ctx.clone(), Shape::from([n, words_per_row]), &w_q)
                    .expect("alloc w_gpu");
                let s_gpu =
                    GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &scales)
                        .expect("alloc s_gpu");
                let b_gpu =
                    GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &biases)
                        .expect("alloc b_gpu");
                let out_gpu =
                    GpuTensor::alloc_f32(ctx.clone(), Shape::from([m, n])).expect("alloc out_gpu");

                let gemm_tensors = GemmTensors {
                    a: &a_gpu,
                    w_q: &w_gpu,
                    scales: &s_gpu,
                    biases: &b_gpu,
                    out_c: &out_gpu,
                    proj_bias: None,
                };

                let variant =
                    dispatch_coop_matrix_or_fallback_qmm(&*ctx, &reg, &gemm_tensors, m, n, k)
                        .expect("dispatch_coop_matrix_or_fallback_qmm must succeed");

                // Gate H hardware honesty check (requires supported subgroup_size in {16, 32, 64})
                if CoopMatrixQmmProvider::is_hardware_supported(&*ctx) {
                    assert_eq!(variant, QmmBackendVariant::VulkanCooperativeMatrix);
                } else {
                    assert_eq!(variant, QmmBackendVariant::HandTiledWgsl);
                }

                let gpu_res = out_gpu.read_f32().expect("read gpu results");
                for (idx, (coop_val, gpu_val)) in coop_out.iter().zip(gpu_res.iter()).enumerate() {
                    let diff = (coop_val - gpu_val).abs();
                    assert!(
                        diff <= TOLERANCE_PARITY,
                        "coop vs gpu diff at {idx}: |{coop_val} - {gpu_val}| = {diff} > {TOLERANCE_PARITY}"
                    );
                }
            }
            Err(_no_gpu) => {}
        }
    }
}

const fn make_caps_combo(coop_matrix: bool, metal_objects: bool, integer_dot: bool) -> DeviceCaps {
    let mut caps = make_dummy_caps(coop_matrix);
    caps.supports_metal_objects = metal_objects;
    caps.has_integer_dot_product = integer_dot;
    caps
}

#[test]
fn test_matmul_plan_selection_table() {
    use flm_common::WeightScheme;
    use flm_ops::registry::MatmulPlan;

    const AFFINE4: WeightScheme = WeightScheme::Affine4 { group: 64 };
    const AFFINE8: WeightScheme = WeightScheme::Affine8 { group: 64 };

    let m_values = [1usize, 4, 8, 16, 64];
    let schemes = [AFFINE4, WeightScheme::Q4K, WeightScheme::Iq4Nl, AFFINE8];

    // 1. Baseline fallback (all hardware accelerators false)
    let caps_baseline = make_caps_combo(false, false, false);
    for &scheme in &schemes {
        for &m in &m_values {
            let expected = if m == 1 {
                MatmulPlan::Mmv
            } else if m <= 8 {
                MatmulPlan::SmallMMmq
            } else {
                MatmulPlan::HandTiledWgsl
            };
            assert_eq!(
                MatmulPlan::resolve(m, scheme, &caps_baseline),
                expected,
                "baseline plan mismatch for m={m} scheme={scheme:?}"
            );
        }
    }

    // 2. Integer dot product only (`has_integer_dot_product = true`)
    let caps_int_dot = make_caps_combo(false, false, true);
    for &m in &m_values {
        let expected_4bit = if m == 1 {
            MatmulPlan::Mmv
        } else if m <= 8 {
            MatmulPlan::SmallMMmq
        } else {
            MatmulPlan::IntegerMmq
        };
        assert_eq!(
            MatmulPlan::resolve(m, AFFINE4, &caps_int_dot),
            expected_4bit,
            "integer_dot 4-bit plan mismatch for m={m}"
        );
        // Non-4-bit scheme falls back to HandTiledWgsl at M >= 9
        let expected_8bit = if m == 1 {
            MatmulPlan::Mmv
        } else if m <= 8 {
            MatmulPlan::SmallMMmq
        } else {
            MatmulPlan::HandTiledWgsl
        };
        assert_eq!(
            MatmulPlan::resolve(m, AFFINE8, &caps_int_dot),
            expected_8bit,
            "integer_dot 8-bit plan mismatch for m={m}"
        );
    }

    // 3. Metal simdgroup_matrix (`supports_metal_objects = true`)
    let caps_metal = make_caps_combo(false, true, false);
    for &m in &m_values {
        let expected = if m == 1 {
            MatmulPlan::Mmv
        } else if m <= 8 {
            MatmulPlan::SmallMMmq
        } else {
            MatmulPlan::SimdgroupMatrix8
        };
        assert_eq!(
            MatmulPlan::resolve(m, AFFINE4, &caps_metal),
            expected,
            "metal plan mismatch for m={m}"
        );
    }

    // 4. Vulkan cooperative matrix (`supports_cooperative_matrix = true`, with/without integer_dot)
    for int_dot in [false, true] {
        let caps_coop = make_caps_combo(true, false, int_dot);
        for &m in &m_values {
            let expected = if m == 1 {
                MatmulPlan::Mmv
            } else if m <= 8 {
                MatmulPlan::SmallMMmq
            } else if m >= 16 {
                MatmulPlan::CoopMat16
            } else if int_dot {
                MatmulPlan::IntegerMmq
            } else {
                MatmulPlan::HandTiledWgsl
            };
            assert_eq!(
                MatmulPlan::resolve(m, AFFINE4, &caps_coop),
                expected,
                "coop_matrix (int_dot={int_dot}) plan mismatch for m={m}"
            );
        }
        assert_eq!(
            MatmulPlan::resolve(12, AFFINE4, &caps_coop),
            if int_dot {
                MatmulPlan::IntegerMmq
            } else {
                MatmulPlan::HandTiledWgsl
            }
        );
    }

    // 5. Verify KernelRegistry::new_for_device auto-registration and disable_kernel cascade
    let cpu_dev = Arc::new(flm_ops::CpuDevice::new());
    let mut reg = KernelRegistry::new_for_device(cpu_dev).expect("compile CpuDevice registry");
    assert_eq!(reg.providers().len(), 2);
    assert_eq!(reg.matmul_plan(1, AFFINE4), MatmulPlan::Mmv);
    assert_eq!(reg.matmul_plan(4, AFFINE4), MatmulPlan::SmallMMmq);
    assert_eq!(reg.matmul_plan(8, AFFINE4), MatmulPlan::SmallMMmq);
    assert_eq!(reg.matmul_plan(16, AFFINE4), MatmulPlan::HandTiledWgsl);
    reg.disable_kernel("qmm_small_m");
    assert_eq!(reg.matmul_plan(4, AFFINE4), MatmulPlan::HandTiledWgsl);
}

#[test]
fn test_mmq_vs_gemm_f32() {
    use flm_ops::kernels::{
        gemm_f32::{GemmF32Spec, GemmLayout, gemm_f32_cpu, gemm_f32_gpu},
        qgemm::{MmqBlockFormat, mmq_cpu, mmq_gpu},
    };

    const M: usize = 32;
    const N: usize = 128;
    const K: usize = 256;
    const GROUP_SIZE: usize = 64;
    const MAX_ABS_TOL: f32 = 5e-2;
    const MIN_COSINE: f64 = 0.999;
    const IQ4_NL_LUT: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];

    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED ^ 0x137A_0001);
    let mut a = Vec::with_capacity(M * K);
    for _ in 0..(M * K) {
        let u = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
        a.push(-0.25 + 0.50 * u);
    }

    let words_per_row = K.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = K.div_euclid(GROUP_SIZE);
    let mut w_q = Vec::with_capacity(N * words_per_row);
    for _ in 0..(N * words_per_row) {
        w_q.push(u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1));
    }

    let formats = [
        MmqBlockFormat::Affine4,
        MmqBlockFormat::Q4K,
        MmqBlockFormat::Iq4Nl,
    ];

    let gpu_ctx = match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(_no_gpu) => None,
    };
    let gpu_reg = gpu_ctx
        .as_ref()
        .map(|ctx| KernelRegistry::new_for_device(ctx.clone()).expect("compile GPU registry"));

    for format in formats {
        let mut scales = Vec::with_capacity(N * groups_per_row);
        let mut biases = Vec::with_capacity(N * groups_per_row);
        for _ in 0..(N * groups_per_row) {
            let us = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            let ub = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            if format == MmqBlockFormat::Iq4Nl {
                scales.push(0.0002 + 0.0006 * us);
                biases.push(0.0);
            } else {
                scales.push(0.002 + 0.006 * us);
                biases.push(-0.02 + 0.04 * ub);
            }
        }

        // Dequantize weights to [N, K] f32 for gemm_f32 reference
        let mut w_deq = vec![0.0_f32; N * K];
        for row in 0..N {
            for col in 0..K {
                let g = col.div_euclid(GROUP_SIZE);
                let s = scales[row * groups_per_row + g];
                let b = biases[row * groups_per_row + g];
                let word = w_q[row * words_per_row + col.div_euclid(NIBBLES_PER_WORD)];
                let nib_u8 =
                    match u8::try_from((word >> ((col % NIBBLES_PER_WORD) * 4)) & 0xF).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                let nib = usize::from(nib_u8);
                w_deq[row * K + col] = if format == MmqBlockFormat::Iq4Nl {
                    IQ4_NL_LUT[nib] * s
                } else {
                    f32::from(nib_u8) * s + b
                };
            }
        }

        let spec = GemmF32Spec::new(M, N, K, GemmLayout::NT);
        let mut ref_out = vec![0.0_f32; M * N];
        gemm_f32_cpu(&a, &w_deq, &mut ref_out, spec).expect("gemm_f32_cpu must succeed");

        let mut cpu_mmq_out = vec![0.0_f32; M * N];
        let mut cpu_in = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            m: M,
            n: N,
            k: K,
            out_c: &mut cpu_mmq_out,
        };
        mmq_cpu(&mut cpu_in, format).expect("mmq_cpu must succeed");

        let check_parity = |candidate: &[f32], label: &str| {
            let mut max_err = 0.0_f32;
            let mut dot = 0.0_f64;
            let mut norm_a = 0.0_f64;
            let mut norm_b = 0.0_f64;
            for (&x, &y) in candidate.iter().zip(ref_out.iter()) {
                max_err = max_err.max((x - y).abs());
                let xf = f64::from(x);
                let yf = f64::from(y);
                dot += xf * yf;
                norm_a += xf * xf;
                norm_b += yf * yf;
            }
            let cosine = dot / (norm_a.sqrt() * norm_b.sqrt());
            assert!(
                max_err < MAX_ABS_TOL,
                "{label} ({format:?}) max_abs_err {max_err} >= {MAX_ABS_TOL}"
            );
            assert!(
                cosine > MIN_COSINE,
                "{label} ({format:?}) cosine {cosine} <= {MIN_COSINE}"
            );
        };

        check_parity(&cpu_mmq_out, "mmq_cpu");

        if let (Some(ctx), Some(reg)) = (&gpu_ctx, &gpu_reg) {
            let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([M, K]), &a).expect("a_gpu");
            let w_gpu =
                GpuTensor::from_u32(ctx.clone(), Shape::from([N, words_per_row]), &w_q).expect("w");
            let s_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([N, groups_per_row]), &scales)
                .expect("s");
            let b_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([N, groups_per_row]), &biases)
                .expect("b");
            let out_mmq_gpu =
                GpuTensor::alloc_f32(ctx.clone(), Shape::from([M, N])).expect("out_mmq");
            let w_deq_gpu =
                GpuTensor::from_f32(ctx.clone(), Shape::from([N, K]), &w_deq).expect("w_deq");
            let out_f32_gpu =
                GpuTensor::alloc_f32(ctx.clone(), Shape::from([M, N])).expect("out_f32");

            gemm_f32_gpu(
                reg.gemm_f32.as_ref(),
                &a_gpu,
                &w_deq_gpu,
                &out_f32_gpu,
                spec,
            )
            .expect("gemm_f32_gpu must succeed");
            let tensors = GemmTensors {
                a: &a_gpu,
                w_q: &w_gpu,
                scales: &s_gpu,
                biases: &b_gpu,
                out_c: &out_mmq_gpu,
                proj_bias: None,
            };
            mmq_gpu(
                reg.mmq_4bit.as_ref(),
                reg.quantize_q8_1.as_ref(),
                &tensors,
                M,
                N,
                K,
                format,
            )
            .expect("mmq_gpu must succeed");

            let mmq_vals = out_mmq_gpu.read_f32().expect("read out_mmq_gpu");
            let f32_vals = out_f32_gpu.read_f32().expect("read out_f32_gpu");
            check_parity(&mmq_vals, "mmq_gpu vs gemm_f32_cpu");

            let mut max_gpu_diff = 0.0_f32;
            for (&x, &y) in mmq_vals.iter().zip(f32_vals.iter()) {
                max_gpu_diff = max_gpu_diff.max((x - y).abs());
            }
            assert!(
                max_gpu_diff < MAX_ABS_TOL,
                "mmq_gpu vs gemm_f32_gpu ({format:?}) max_abs_err {max_gpu_diff} >= {MAX_ABS_TOL}"
            );
        }
    }

    // Verify CoopMatrixQmmProvider::execute_on_device / execute_coop_matrix_qmm_on_device (`L166.B.4`)
    let provider = CoopMatrixQmmProvider::new();
    let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let s_aff = vec![0.02_f32; N * groups_per_row];
    let b_aff = vec![-0.01_f32; N * groups_per_row];
    let mut out_dev = vec![0.0_f32; M * N];
    let variant = provider
        .execute_on_device(
            cpu_dev,
            &a,
            (&w_q, &s_aff, &b_aff),
            (M, N, K, GROUP_SIZE),
            &mut out_dev,
        )
        .expect("execute_on_device on CpuDevice must succeed");
    assert_eq!(variant, QmmBackendVariant::HandTiledWgsl);
    if let Some(ref ctx) = gpu_ctx {
        let mut out_gpu_dev = vec![0.0_f32; M * N];
        provider
            .execute_on_device(
                ctx.clone(),
                &a,
                (&w_q, &s_aff, &b_aff),
                (M, N, K, GROUP_SIZE),
                &mut out_gpu_dev,
            )
            .expect("execute_on_device on GPU must succeed");
        for (&c, &g) in out_dev.iter().zip(out_gpu_dev.iter()) {
            assert!((c - g).abs() <= TOLERANCE_PARITY);
        }
    }
}
