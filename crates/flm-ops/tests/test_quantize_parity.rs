// verification-level: V5
//! GPU vs CPU parity tests for `quantize_affine4` (`crates/flm-ops/shaders/quantize.tmpl.wgsl`
//! vs `flm_quant::quantize_affine4`, Track L74.A.2).
//!
//! Verifies at bounded shapes (`MAX_TEST_ROWS` / `MAX_TEST_COLS`) that:
//! 1. Packed 4-bit codes (`w_q`) match the canonical CPU reference bit-for-bit (`0` bit diffs).
//! 2. Per-group scales and biases match within `<= 1` ULP in both `f32` and `f16` representations.
//! 3. Both `Estimator::RoundToNearest` and `Estimator::MseSearch` are deterministic across dispatches.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{compile_quantize_affine4_kernel, quantize_affine4_cpu, quantize_affine4_gpu},
};
use flm_quant::{Estimator, GROUP_SIZE, f32_to_f16_bits, num_groups, packed_row_words};
use flm_testkit::{MAX_TEST_COLS, MAX_TEST_ROWS, is_within_test_bounds};
use gpu_compute::vulkan::Context;

const PARITY_SEED_RTN: u64 = 0x74A2_ABCD_0001_55AA;
const PARITY_SEED_MSE: u64 = 0x74A2_ABCD_0002_AA55;
const MAX_ALLOWED_ULP_DIFF: u32 = 1;

fn sample_f32(rng: &mut RomuDuoJrRand, amplitude: f32) -> f32 {
    let step = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let unit = (f32::from(step) / 32767.5_f32) - 1.0_f32;
    unit * amplitude
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a == 0.0_f32 && b == 0.0_f32 {
        return 0;
    }
    a.to_bits().abs_diff(b.to_bits())
}

const fn ulp_diff_f16(a_bits: u16, b_bits: u16) -> u16 {
    if a_bits.trailing_zeros() >= 15 && b_bits.trailing_zeros() >= 15 {
        return 0;
    }
    a_bits.abs_diff(b_bits)
}

#[test]
fn test_quantize_affine4_gpu_cpu_parity_rtn_and_mse() {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping GPU parity test (no Vulkan device): {err}");
            return;
        }
    };
    let kernel_f32 = match KernelRegistry::new(ctx.clone()) {
        Ok(registry) => registry.quantize_affine4,
        Err(err) => {
            tracing::warn!(
                "KernelRegistry::new failed on unrelated kernel ({err}); compiling quantize_affine4 directly"
            );
            compile_quantize_affine4_kernel(ctx.as_ref(), DType::F32)
                .expect("compile quantize_affine4_kernel f32")
        }
    };

    let shapes = [(8usize, 64usize), (16, 128), (24, 192), (32, 256)];
    let estimators = [
        (Estimator::RoundToNearest, PARITY_SEED_RTN),
        (Estimator::MseSearch, PARITY_SEED_MSE),
    ];

    for (estimator, seed) in estimators {
        let mut rng = RomuDuoJrRand::with_seed(seed);
        for (rows, cols) in shapes {
            assert!(
                is_within_test_bounds(rows, cols, size_of::<f32>()),
                "shape ({rows}, {cols}) exceeds MAX_TEST_ROWS={MAX_TEST_ROWS} / MAX_TEST_COLS={MAX_TEST_COLS}"
            );

            let total = rows * cols;
            let mut input = vec![0.0_f32; total];
            for (i, val) in input.iter_mut().enumerate() {
                let scale = 0.2_f32
                    + f32::from(match u8::try_from(i % 13).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 1,
                    }) * 0.35_f32;
                let base = sample_f32(&mut rng, scale);
                // Inject deterministic outliers every 32nd element to exercise MseSearch vs RTN.
                *val = if i % GROUP_SIZE == 0 {
                    base * 3.25_f32
                } else {
                    base
                };
            }

            let cpu_ref =
                quantize_affine4_cpu(&input, rows, cols, estimator).expect("CPU quantize_affine4");

            let words_per_row = packed_row_words(cols);
            let groups_per_row = num_groups(cols, GROUP_SIZE).expect("groups_per_row");
            let total_words = rows * words_per_row;
            let total_groups = rows * groups_per_row;

            let d_in = GpuTensor::from_f32(ctx.clone(), Shape::from([rows, cols]), &input)
                .expect("upload input weights");
            let d_wq = GpuTensor::from_u32(
                ctx.clone(),
                Shape::from([rows, words_per_row]),
                &vec![0u32; total_words],
            )
            .expect("alloc d_wq");
            let d_scales = GpuTensor::alloc_f32(ctx.clone(), Shape::from([rows, groups_per_row]))
                .expect("alloc d_scales");
            let d_biases = GpuTensor::alloc_f32(ctx.clone(), Shape::from([rows, groups_per_row]))
                .expect("alloc d_biases");

            quantize_affine4_gpu(
                kernel_f32.as_ref(),
                &d_in,
                &d_wq,
                &d_scales,
                &d_biases,
                (rows, cols),
                estimator,
            )
            .expect("dispatch quantize_affine4_gpu");

            let gpu_wq = d_wq.read_u32().expect("readback d_wq");
            let gpu_scales = d_scales.read_f32().expect("readback d_scales");
            let gpu_biases = d_biases.read_f32().expect("readback d_biases");

            // 1. Bit-for-bit parity on packed 4-bit codes.
            assert_eq!(gpu_wq.len(), cpu_ref.w_q.len());
            for (word_idx, (&got_w, &exp_w)) in gpu_wq.iter().zip(cpu_ref.w_q.iter()).enumerate() {
                assert_eq!(
                    got_w, exp_w,
                    "estimator={estimator} shape=({rows},{cols}) word={word_idx}: GPU packed word 0x{got_w:08X} != CPU 0x{exp_w:08X}"
                );
            }

            // 2. <= 1 ULP parity on scales and biases (both f32 and f16).
            for g in 0..total_groups {
                let s_ulp = ulp_diff_f32(gpu_scales[g], cpu_ref.scales[g]);
                assert!(
                    s_ulp <= MAX_ALLOWED_ULP_DIFF,
                    "estimator={estimator} shape=({rows},{cols}) group={g}: scale f32 ULP diff {s_ulp} > {MAX_ALLOWED_ULP_DIFF} (gpu={}, cpu={})",
                    gpu_scales[g],
                    cpu_ref.scales[g]
                );
                let b_ulp = ulp_diff_f32(gpu_biases[g], cpu_ref.biases[g]);
                assert!(
                    b_ulp <= MAX_ALLOWED_ULP_DIFF,
                    "estimator={estimator} shape=({rows},{cols}) group={g}: bias f32 ULP diff {b_ulp} > {MAX_ALLOWED_ULP_DIFF} (gpu={}, cpu={})",
                    gpu_biases[g],
                    cpu_ref.biases[g]
                );

                let scale_f16_bits = f32_to_f16_bits(gpu_scales[g]);
                let bias_f16_bits = f32_to_f16_bits(gpu_biases[g]);
                assert!(
                    u32::from(ulp_diff_f16(scale_f16_bits, cpu_ref.scales_f16[g]))
                        <= MAX_ALLOWED_ULP_DIFF,
                    "estimator={estimator} group={g}: scale f16 ULP diff > 1"
                );
                assert!(
                    u32::from(ulp_diff_f16(bias_f16_bits, cpu_ref.biases_f16[g]))
                        <= MAX_ALLOWED_ULP_DIFF,
                    "estimator={estimator} group={g}: bias f16 ULP diff > 1"
                );
            }

            // 3. Re-dispatch and verify determinism.
            quantize_affine4_gpu(
                kernel_f32.as_ref(),
                &d_in,
                &d_wq,
                &d_scales,
                &d_biases,
                (rows, cols),
                estimator,
            )
            .expect("second dispatch quantize_affine4_gpu");
            assert_eq!(d_wq.read_u32().expect("readback 2"), gpu_wq);
        }
    }
}

#[test]
fn test_quantize_affine4_f16_pipeline_parity() {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping GPU f16 parity test (no Vulkan device): {err}");
            return;
        }
    };
    if !ctx.caps().supports_f16 {
        tracing::warn!("Skipping f16 quantize test: device does not support f16");
        return;
    }

    let kernel_f16 = compile_quantize_affine4_kernel(ctx.as_ref(), DType::F16)
        .expect("compile f16 quantize_affine4 kernel");

    let rows = 16usize;
    let cols = 128usize;
    assert!(is_within_test_bounds(rows, cols, size_of::<f32>()));

    let mut rng = RomuDuoJrRand::with_seed(PARITY_SEED_RTN ^ 0x1234);
    let input: Vec<f32> = (0..rows * cols)
        .map(|_unused| sample_f32(&mut rng, 1.75_f32))
        .collect();

    let cpu_ref = quantize_affine4_cpu(&input, rows, cols, Estimator::MseSearch)
        .expect("CPU quantize_affine4 MseSearch");

    let words_per_row = packed_row_words(cols);
    let groups_per_row = num_groups(cols, GROUP_SIZE).expect("groups_per_row");
    let total_words = rows * words_per_row;
    let total_groups = rows * groups_per_row;

    let d_in =
        GpuTensor::from_f32(ctx.clone(), Shape::from([rows, cols]), &input).expect("upload input");
    let d_wq = GpuTensor::from_u32(
        ctx.clone(),
        Shape::from([rows, words_per_row]),
        &vec![0u32; total_words],
    )
    .expect("alloc d_wq");
    let d_scales =
        GpuTensor::alloc_dtype(ctx.clone(), Shape::from([rows, groups_per_row]), DType::F16)
            .expect("alloc f16 d_scales");
    let d_biases =
        GpuTensor::alloc_dtype(ctx.clone(), Shape::from([rows, groups_per_row]), DType::F16)
            .expect("alloc f16 d_biases");

    quantize_affine4_gpu(
        kernel_f16.as_ref(),
        &d_in,
        &d_wq,
        &d_scales,
        &d_biases,
        (rows, cols),
        Estimator::MseSearch,
    )
    .expect("dispatch f16 quantize_affine4_gpu");

    let gpu_wq = d_wq.read_u32().expect("readback w_q");
    assert_eq!(gpu_wq, cpu_ref.w_q);

    let mut gpu_scales_u16 = vec![0u16; total_groups];
    let mut gpu_biases_u16 = vec![0u16; total_groups];
    d_scales
        .device_buffer()
        .read_bytes(0, bytemuck::cast_slice_mut(&mut gpu_scales_u16))
        .expect("readback f16 scales");
    d_biases
        .device_buffer()
        .read_bytes(0, bytemuck::cast_slice_mut(&mut gpu_biases_u16))
        .expect("readback f16 biases");

    for (g, (&got_s, &exp_s)) in gpu_scales_u16
        .iter()
        .zip(cpu_ref.scales_f16.iter())
        .enumerate()
    {
        assert!(
            u32::from(ulp_diff_f16(got_s, exp_s)) <= MAX_ALLOWED_ULP_DIFF,
            "f16 scale group {g}: got 0x{got_s:04X}, expected 0x{exp_s:04X}"
        );
    }
    for (g, (&got_b, &exp_b)) in gpu_biases_u16
        .iter()
        .zip(cpu_ref.biases_f16.iter())
        .enumerate()
    {
        assert!(
            u32::from(ulp_diff_f16(got_b, exp_b)) <= MAX_ALLOWED_ULP_DIFF,
            "f16 bias group {g}: got 0x{got_b:04X}, expected 0x{exp_b:04X}"
        );
    }
}
