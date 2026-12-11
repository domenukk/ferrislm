// verification-level: V5
//! GPU vs CPU (`qmm_single_thread`) numerical parity tests for `qmm_small_m` and `gather_qmm_small_m` across `M in {2, 4, 8}` (`L80.E.1`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    CpuDevice, GpuTensor,
    embedded_spirv::resolve_kernel_spec,
    kernels::sampling::{
        ID_GATHER_QMM_SMALL_M, compile_gather_qmm_small_m_kernel, compile_qmm_small_m_kernel,
        gather_qmm_small_m_gpu, qmm_small_m_gpu,
    },
    shader::gather_qmm_small_m,
};
use flm_quant::{QuantizedMatrix, matmul::qmm_single_thread};
use flm_testkit::{max_abs_diff, rel_l2};
use gpu_compute::{ComputeDevice, vulkan::Context};

const IN_FEATURES: usize = 64;
const OUT_FEATURES: usize = 48;
const QUANT_GROUP_SIZE: usize = 32;
const MAX_M: u32 = 8;
const BATCH_SIZES: [usize; 3] = [2, 4, 8];
const NUM_EXPERTS: usize = 4;
const NUM_UNIQUE_EXPERTS: usize = 3;
const PARITY_TOL_MAX_ABS: f32 = 1e-4;
const PARITY_TOL_REL_L2: f64 = 1e-5;

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

#[test]
fn test_qmm_small_m_and_gather_qmm_small_m_gpu_parity_m_2_4_8() {
    let cpu_device = CpuDevice::new();
    let quant_group_u32 = u32::try_from(QUANT_GROUP_SIZE).unwrap_or(32);
    let cpu_qmm = compile_qmm_small_m_kernel(&cpu_device, MAX_M, quant_group_u32)
        .expect("qmm_small_m must compile on CpuDevice");
    let cpu_gather = compile_gather_qmm_small_m_kernel(&cpu_device, MAX_M, quant_group_u32)
        .expect("gather_qmm_small_m must compile on CpuDevice");
    assert_eq!(cpu_qmm.id().as_str(), "qmm_small_m");
    assert_eq!(cpu_gather.id().as_str(), "gather_qmm_small_m");

    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!(
                "Vulkan device unavailable in test environment ({err}); shader compilation verified"
            );
            return;
        }
    };

    let qmm_kernel = compile_qmm_small_m_kernel(device.as_ref(), MAX_M, quant_group_u32)
        .expect("qmm_small_m must compile on Vulkan");
    let gather_kernel = compile_gather_qmm_small_m_kernel(device.as_ref(), MAX_M, quant_group_u32)
        .expect("gather_qmm_small_m must compile on Vulkan");

    let words_per_row = IN_FEATURES.div_euclid(8);
    let groups_per_row = IN_FEATURES.div_euclid(QUANT_GROUP_SIZE);

    let w_q: Vec<u32> = (0..NUM_EXPERTS * OUT_FEATURES * words_per_row)
        .map(|i| {
            let idx_u32 = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            0x9B75_31EC_u32.wrapping_add(idx_u32.wrapping_mul(0x0305_0709))
        })
        .collect();
    let scales: Vec<f32> = (0..NUM_EXPERTS * OUT_FEATURES * groups_per_row)
        .map(|i| 0.03 + ((idx_to_f32(i) + 1.0) * 0.017).sin() * 0.01)
        .collect();
    let biases: Vec<f32> = (0..NUM_EXPERTS * OUT_FEATURES * groups_per_row)
        .map(|i| -0.12 + ((idx_to_f32(i) + 2.0) * 0.023).cos() * 0.03)
        .collect();

    let dense_wq = &w_q[..OUT_FEATURES * words_per_row];
    let dense_scales = &scales[..OUT_FEATURES * groups_per_row];
    let dense_biases = &biases[..OUT_FEATURES * groups_per_row];

    let dense_wq_gpu = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::new(&[OUT_FEATURES, words_per_row]).expect("shape"),
        dense_wq,
    )
    .expect("upload dense_wq");
    let dense_scales_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::new(&[OUT_FEATURES, groups_per_row]).expect("shape"),
        dense_scales,
    )
    .expect("upload dense_scales");
    let dense_biases_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::new(&[OUT_FEATURES, groups_per_row]).expect("shape"),
        dense_biases,
    )
    .expect("upload dense_biases");

    let moe_wq_gpu = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::new(&[NUM_EXPERTS, OUT_FEATURES, words_per_row]).expect("shape"),
        &w_q,
    )
    .expect("upload moe_wq");
    let moe_scales_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::new(&[NUM_EXPERTS, OUT_FEATURES, groups_per_row]).expect("shape"),
        &scales,
    )
    .expect("upload moe_scales");
    let moe_biases_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::new(&[NUM_EXPERTS, OUT_FEATURES, groups_per_row]).expect("shape"),
        &biases,
    )
    .expect("upload moe_biases");

    let unique_expert_slots = [0u32, 2, 3];
    let unique_slots_gpu = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::new(&[NUM_UNIQUE_EXPERTS]).expect("shape"),
        &unique_expert_slots,
    )
    .expect("upload unique_expert_slots");

    for m in BATCH_SIZES {
        let x_batch: Vec<f32> = (0..m * IN_FEATURES)
            .map(|i| ((idx_to_f32(i) + 5.0) * 0.031).sin() * 0.5 + 0.05)
            .collect();

        // 1. Dense qmm_small_m_gpu vs qmm_single_thread
        let mut ref_dense = vec![0.0f32; m * OUT_FEATURES];
        let dense_matrix = QuantizedMatrix::from_dims(
            dense_wq,
            dense_scales,
            dense_biases,
            OUT_FEATURES,
            IN_FEATURES,
            QUANT_GROUP_SIZE,
        );
        qmm_single_thread(&x_batch, &dense_matrix, m, &mut ref_dense)
            .expect("qmm_single_thread must succeed");

        let x_gpu = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::new(&[m, IN_FEATURES]).expect("shape"),
            &x_batch,
        )
        .expect("upload x_batch");
        let out_dense_gpu = GpuTensor::alloc_f32(
            Arc::clone(&device),
            Shape::new(&[m, OUT_FEATURES]).expect("shape"),
        )
        .expect("alloc out_dense");

        qmm_small_m_gpu(
            qmm_kernel.as_ref(),
            &x_gpu,
            (&dense_wq_gpu, &dense_scales_gpu, &dense_biases_gpu),
            &out_dense_gpu,
            (
                u32::try_from(m).expect("fits in u32"),
                u32::try_from(OUT_FEATURES).expect("fits in u32"),
                u32::try_from(IN_FEATURES).expect("fits in u32"),
            ),
        )
        .expect("qmm_small_m_gpu must succeed");

        let dense_gpu_slice = out_dense_gpu.read_f32().expect("readback out_dense_gpu");
        let max_abs = max_abs_diff(&dense_gpu_slice, &ref_dense);
        let l2 = rel_l2(&dense_gpu_slice, &ref_dense);
        assert!(
            max_abs <= PARITY_TOL_MAX_ABS && l2 <= PARITY_TOL_REL_L2,
            "qmm_small_m M={m} drift: max_abs={max_abs:.6e}, rel_l2={l2:.6e}"
        );

        // 2. MoE gather_qmm_small_m_gpu vs qmm_single_thread
        let all_tokens_mask = (1u32 << m) - 1;
        let token_masks = [
            all_tokens_mask,
            all_tokens_mask & 0b0101_0101,
            all_tokens_mask & 0b1010_1010,
        ];
        let mask_gpu = GpuTensor::from_u32(
            Arc::clone(&device),
            Shape::new(&[NUM_UNIQUE_EXPERTS]).expect("shape"),
            &token_masks,
        )
        .expect("upload token_masks");
        let out_gather_gpu = GpuTensor::alloc_f32(
            Arc::clone(&device),
            Shape::new(&[m, NUM_UNIQUE_EXPERTS, OUT_FEATURES]).expect("shape"),
        )
        .expect("alloc out_gather_gpu");

        gather_qmm_small_m_gpu(
            gather_kernel.as_ref(),
            &x_gpu,
            (&unique_slots_gpu, &mask_gpu),
            (&moe_wq_gpu, &moe_scales_gpu, &moe_biases_gpu),
            &out_gather_gpu,
            (
                u32::try_from(m).expect("fits in u32"),
                u32::try_from(OUT_FEATURES).expect("fits in u32"),
                u32::try_from(IN_FEATURES).expect("fits in u32"),
                u32::try_from(NUM_UNIQUE_EXPERTS).expect("fits in u32"),
            ),
        )
        .expect("gather_qmm_small_m_gpu must succeed");

        let gather_gpu_slice = out_gather_gpu.read_f32().expect("readback out_gather_gpu");

        for (u_idx, (&expert_slot, &mask)) in unique_expert_slots
            .iter()
            .zip(token_masks.iter())
            .enumerate()
        {
            let e = expert_slot as usize;
            let exp_wq =
                &w_q[e * OUT_FEATURES * words_per_row..(e + 1) * OUT_FEATURES * words_per_row];
            let exp_scales =
                &scales[e * OUT_FEATURES * groups_per_row..(e + 1) * OUT_FEATURES * groups_per_row];
            let exp_biases =
                &biases[e * OUT_FEATURES * groups_per_row..(e + 1) * OUT_FEATURES * groups_per_row];

            let mut ref_exp = vec![0.0f32; m * OUT_FEATURES];
            let exp_matrix = QuantizedMatrix::from_dims(
                exp_wq,
                exp_scales,
                exp_biases,
                OUT_FEATURES,
                IN_FEATURES,
                QUANT_GROUP_SIZE,
            );
            qmm_single_thread(&x_batch, &exp_matrix, m, &mut ref_exp)
                .expect("qmm_single_thread must succeed");

            for tok in 0..m {
                if (mask & (1u32 << tok)) != 0 {
                    let gpu_start = (tok * NUM_UNIQUE_EXPERTS + u_idx) * OUT_FEATURES;
                    let gpu_row = &gather_gpu_slice[gpu_start..gpu_start + OUT_FEATURES];
                    let ref_row = &ref_exp[tok * OUT_FEATURES..(tok + 1) * OUT_FEATURES];
                    let diff = max_abs_diff(gpu_row, ref_row);
                    assert!(
                        diff <= PARITY_TOL_MAX_ABS,
                        "gather_qmm_small_m M={m} u_idx={u_idx} tok={tok} max_abs={diff:.6e}"
                    );
                }
            }
        }
    }
}

/// `(WITH_SLOT_POOL, PACKED_SB, QUANT_GROUP_SIZE)` points the engine compiles for small-M MoE.
const SMALL_M_ENGINE_POINTS: [(bool, bool, u32); 6] = [
    (false, false, 32),
    (false, true, 64),
    (true, false, 32),
    (true, false, 64),
    (true, true, 32),
    (true, true, 64),
];

fn gather_small_m_params(
    with_slot_pool: bool,
    packed_sb: bool,
    quant_group_size: u32,
) -> gather_qmm_small_m::Params {
    gather_qmm_small_m::Params::builder()
        .scalar(gather_qmm_small_m::Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(quant_group_size)
        .max_m(MAX_M)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(with_slot_pool)
        .packed_sb(packed_sb)
        .build()
}

/// `L184.F` MoltenVK regression: the `SlotPool` `gather_qmm_small_m` specializations must
/// survive the driver's SPIR-V -> MSL conversion.
///
/// SPIRV-Cross aborts with "Unknown storage class used for copying arrays" when a helper returns
/// `array<f32, MAX_M>` by value and every call operand derives from push-constant or workgroup
/// loads, so the small-M family stages partials into `wg_acc` inside the helper instead.
#[test]
fn test_gather_qmm_small_m_slot_pool_points_compile_on_vulkan_without_by_value_arrays() {
    for (with_slot_pool, packed_sb, quant_group_size) in SMALL_M_ENGINE_POINTS {
        let wgsl = gather_small_m_params(with_slot_pool, packed_sb, quant_group_size)
            .expand()
            .expect("expand gather_qmm_small_m WGSL");
        assert!(
            !wgsl.contains("-> array<"),
            "gather_qmm_small_m (slot_pool={with_slot_pool}, packed_sb={packed_sb}) must not \
             return arrays by value"
        );
        assert!(
            wgsl.contains("fn small_m_stage_row_partials("),
            "gather_qmm_small_m must stage partials inside the shared core helper"
        );
    }

    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("Vulkan device unavailable in test environment ({err}); WGSL shape verified");
            return;
        }
    };
    for (with_slot_pool, packed_sb, quant_group_size) in SMALL_M_ENGINE_POINTS {
        let template =
            gather_small_m_params(with_slot_pool, packed_sb, quant_group_size).template();
        let spec = resolve_kernel_spec(
            device.as_ref(),
            ID_GATHER_QMM_SMALL_M,
            "gather_qmm_small_m_4bit_kernel",
            Some(&template),
            None,
        );
        let compiled = device.compile(&spec);
        assert!(
            compiled.is_ok(),
            "gather_qmm_small_m (slot_pool={with_slot_pool}, packed_sb={packed_sb}, \
             group={quant_group_size}) must compile on Vulkan: {:?}",
            compiled.err().map(|e| e.to_string())
        );
    }
}
