// verification-level: V5
//! Gate R verification for `PACKED_SB = true` (`bf16x2`) integer dot-product `MMQ`
//! (`mmq_4bit_packed`, `mmq_4bit_packed_bias`) and `KernelRegistry::matmul_plan` selection on
//! ARM `Mali` and discrete non-`CoopMat16` GPUs advertising `has_integer_dot_product`.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, Result, Shape, WeightScheme};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        gemm::{GemmCpuInputs, gemm_cpu},
        qgemm::{
            ID_MMQ_PACKED, ID_MMQ_PACKED_BIAS, MmqBlockFormat, MmqPackedTensors, QUANT_GROUP_SIZE,
            mmq_packed_cpu, mmq_packed_gpu, unpack_packed_bf16x2_sb,
        },
    },
    registry::{MatmulPlan, SMALL_M_MAX},
};
use flm_testkit::gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip};
use gpu_compute::{
    ComputeDevice, DeviceCaps, DeviceKindHint, MailboxSupport, SubgroupSupport, UploadStrategy,
    caps::{GpuArchitecture, MAX_EMULATED_PUSH_CONSTANT_SIZE},
    vulkan::Context,
};

const SEED_MMQ_PACKED: u64 = 0xB00B_4B17_0001;
const TEST_M: usize = 64;
const TEST_N: usize = 96;
const TEST_K: usize = 128;
const NIBBLES_PER_WORD: usize = 8;
const MMQ_CPU_GPU_PARITY_TOL: f32 = 2.0e-4;
const MMQ_VS_F32_MAX_REL_TOL: f32 = 5.0e-2;
const MMQ_VS_F32_MAX_ABS_TOL: f32 = 1.5e-1;
const KERNEL_ID_QMM_4BIT: &str = "qmm_4bit";
const KERNEL_ID_MMQ_4BIT: &str = "mmq_4bit";

fn synth_caps(
    architecture: GpuArchitecture,
    kind_hint: DeviceKindHint,
    supports_cooperative_matrix: bool,
    has_integer_dot_product: bool,
    subgroup_size: u32,
) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * 1024 * 1024,
        max_buffer_size: 128 * 1024 * 1024,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: MAX_EMULATED_PUSH_CONSTANT_SIZE,
        supports_f16: true,
        supports_timestamps: false,
        supports_cooperative_matrix,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: match kind_hint {
            DeviceKindHint::DiscreteGpu => UploadStrategy::StagingBufferCopy,
            _ => UploadStrategy::DirectUnified,
        },
        kind_hint,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture,
        kernel_tuning: architecture.kernel_tuning(),
    }
}

fn next_centered_f32(rng: &mut RomuDuoJrRand, scale: f32) -> f32 {
    let [b0, b1, ..] = rng.next().to_le_bytes();
    let raw = u16::from_le_bytes([b0, b1]);
    let centered = (f32::from(raw) / f32::from(u16::MAX)) * 2.0 - 1.0;
    centered * scale
}

fn next_u32(rng: &mut RomuDuoJrRand) -> u32 {
    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn pack_bf16x2(scale: f32, bias: f32) -> u32 {
    let s_bits = u32::from(half::bf16::from_f32(scale).to_bits());
    let b_bits = u32::from(half::bf16::from_f32(bias).to_bits());
    s_bits | (b_bits << 16)
}

#[test]
fn test_matmul_plan_selects_integer_mmq_on_mali_and_discrete_non_coopmat() {
    let affine4 = WeightScheme::Affine4 {
        group: QUANT_GROUP_SIZE,
    };

    let mali_caps = synth_caps(
        GpuArchitecture::Mali,
        DeviceKindHint::IntegratedGpu,
        false,
        true,
        16,
    );
    assert_eq!(MatmulPlan::resolve(1, affine4, &mali_caps), MatmulPlan::Mmv);
    assert_eq!(
        MatmulPlan::resolve(SMALL_M_MAX, affine4, &mali_caps),
        MatmulPlan::SmallMMmq
    );
    assert_eq!(
        MatmulPlan::resolve(SMALL_M_MAX + 1, affine4, &mali_caps),
        MatmulPlan::IntegerMmq
    );
    assert_eq!(
        MatmulPlan::resolve(64, affine4, &mali_caps),
        MatmulPlan::IntegerMmq
    );

    let discrete_no_coop_caps = synth_caps(
        GpuArchitecture::AmdRdna1,
        DeviceKindHint::DiscreteGpu,
        false,
        true,
        32,
    );
    assert_eq!(
        MatmulPlan::resolve(64, affine4, &discrete_no_coop_caps),
        MatmulPlan::IntegerMmq
    );

    let no_dot4_caps = synth_caps(
        GpuArchitecture::Mali,
        DeviceKindHint::IntegratedGpu,
        false,
        false,
        16,
    );
    assert_eq!(
        MatmulPlan::resolve(64, affine4, &no_dot4_caps),
        MatmulPlan::HandTiledWgsl
    );
}

#[test]
fn test_mmq_4bit_packed_gpu_parity_against_cpu_and_f32_reference() -> Result<()> {
    let _guard = serial_guard();
    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            if require_gpu_env() {
                return Err(flm_common::Error::Compute(format!(
                    "Vulkan context required: {err}"
                )));
            }
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            return Ok(());
        }
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let mut registry = KernelRegistry::new(Arc::clone(&dev))?;

    let affine4 = WeightScheme::Affine4 {
        group: QUANT_GROUP_SIZE,
    };
    if dev.caps().has_integer_dot_product {
        registry.disable_kernel(KERNEL_ID_QMM_4BIT);
        assert_eq!(
            registry.matmul_plan(TEST_M, affine4),
            MatmulPlan::IntegerMmq,
            "disabling CoopMat16 on a dot4I8Packed GPU must route Affine4 M=64 to IntegerMmq"
        );
        assert!(registry.has_kernel(KERNEL_ID_MMQ_4BIT));
        assert!(registry.has_kernel(ID_MMQ_PACKED.as_str()));
        assert!(registry.has_kernel(ID_MMQ_PACKED_BIAS.as_str()));
    }

    let mut rng = RomuDuoJrRand::with_seed(SEED_MMQ_PACKED);
    let a: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 1.5))
        .take(TEST_M * TEST_K)
        .collect();
    let words_per_row = TEST_K.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = TEST_K.div_euclid(QUANT_GROUP_SIZE);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(&mut rng))
        .take(TEST_N * words_per_row)
        .collect();
    let mut packed_sb = Vec::with_capacity(TEST_N * groups_per_row);
    let mut scales_f32 = Vec::with_capacity(TEST_N * groups_per_row);
    let mut biases_f32 = Vec::with_capacity(TEST_N * groups_per_row);
    for _ in 0..(TEST_N * groups_per_row) {
        let s = 0.02 + next_centered_f32(&mut rng, 0.015).abs();
        let b = -7.5 * s + next_centered_f32(&mut rng, 0.02);
        let word = pack_bf16x2(s, b);
        let (unpacked_s, unpacked_b) = unpack_packed_bf16x2_sb(word);
        packed_sb.push(word);
        scales_f32.push(unpacked_s);
        biases_f32.push(unpacked_b);
    }
    let proj_bias: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 0.5))
        .take(TEST_N)
        .collect();

    let a_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([TEST_M, TEST_K]), &a)?;
    let wq_gpu = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([TEST_N, words_per_row]), &w_q)?;
    let sb_gpu = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([TEST_N, groups_per_row]),
        &packed_sb,
    )?;
    let bias_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([TEST_N]), &proj_bias)?;

    for with_bias in [false, true] {
        let out_gpu = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([TEST_M, TEST_N]))?;
        let kernel = if with_bias {
            registry.mmq_4bit_packed_bias_kernel()?
        } else {
            registry.mmq_4bit_packed_kernel()?
        };
        assert_eq!(
            kernel.id(),
            if with_bias {
                ID_MMQ_PACKED_BIAS
            } else {
                ID_MMQ_PACKED
            }
        );
        let tensors = MmqPackedTensors {
            a: &a_gpu,
            w_q: &wq_gpu,
            packed_sb: &sb_gpu,
            out_c: &out_gpu,
            proj_bias: with_bias.then_some(&bias_gpu),
        };
        mmq_packed_gpu(
            kernel.as_ref(),
            registry.quantize_q8_1.as_ref(),
            &tensors,
            (TEST_M, TEST_N, TEST_K),
            MmqBlockFormat::Affine4,
        )?;
        let gpu_vals = out_gpu.read_f32()?;

        let mut cpu_mmq = vec![0.0_f32; TEST_M * TEST_N];
        mmq_packed_cpu(
            &a,
            &w_q,
            &packed_sb,
            with_bias.then_some(proj_bias.as_slice()),
            (TEST_M, TEST_N, TEST_K),
            &mut cpu_mmq,
            MmqBlockFormat::Affine4,
        )?;

        let mut cpu_f32 = vec![0.0_f32; TEST_M * TEST_N];
        let mut gemm_in = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales_f32,
            biases: &biases_f32,
            proj_bias: with_bias.then_some(proj_bias.as_slice()),
            m: TEST_M,
            n: TEST_N,
            k: TEST_K,
            out_c: &mut cpu_f32,
        };
        gemm_cpu(&mut gemm_in)?;

        let mut max_mmq_diff = 0.0_f32;
        let mut max_f32_diff = 0.0_f32;
        let mut max_f32_ref = 0.0_f32;
        for ((&got, &want_mmq), &want_f32) in gpu_vals.iter().zip(&cpu_mmq).zip(&cpu_f32) {
            assert!(
                got.is_finite(),
                "non-finite output in mmq_4bit_packed (with_bias={with_bias})"
            );
            max_mmq_diff = max_mmq_diff.max((got - want_mmq).abs());
            max_f32_diff = max_f32_diff.max((got - want_f32).abs());
            max_f32_ref = max_f32_ref.max(want_f32.abs());
        }
        assert!(
            max_mmq_diff < MMQ_CPU_GPU_PARITY_TOL,
            "with_bias={with_bias}: GPU mmq_4bit_packed diverged from CPU mmq_packed_cpu: max_diff={max_mmq_diff:.6e}"
        );
        let rel_f32 = max_f32_diff / max_f32_ref.max(1.0);
        assert!(
            max_f32_diff < MMQ_VS_F32_MAX_ABS_TOL && rel_f32 < MMQ_VS_F32_MAX_REL_TOL,
            "with_bias={with_bias}: GPU mmq_4bit_packed diverged from f32 gemm_cpu: max_diff={max_f32_diff:.6e}, rel={rel_f32:.6e}"
        );
    }

    assert_eq!(registry.dtype, DType::F32);
    Ok(())
}
