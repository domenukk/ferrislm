// verification-level: V5
//! GPU vs CPU parity tests for `Affine8` (`WeightScheme::Affine8` / `QuantScheme::Affine8Bit`):
//! `quantize_affine8`, `dequant_affine8`, `qmv_affine8`, and greedy token parity (`Track L74.A.3`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    DType, Result, Shape, config::QuantConfig, policy::WeightScheme, spec::QuantScheme,
};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        argmax_cpu, compile_dequant_affine8_kernel, compile_qmv_affine8_kernel,
        compile_quantize_affine8_kernel, dequant_affine8_cpu, dequant_affine8_gpu, qmv_affine8_cpu,
        qmv_affine8_gpu, quantize_affine8_cpu, quantize_affine8_gpu,
    },
};
use flm_quant::{Estimator, GROUP_SIZE, dequant_into, packed_affine8_row_words, quantize_affine4};
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_OUT_FEATURES: usize = 32;
const TEST_IN_FEATURES: usize = 128;
const MAX_DEQUANT_ABS_DIFF: f32 = 1e-5;
const MAX_QMV_ABS_DIFF: f32 = 1e-4;
const MIN_AFFINE8_OVER_AFFINE4_RMSE_GAIN: f32 = 10.0;

fn generate_weights(rows: usize, cols: usize, seed_offset: usize) -> Vec<f32> {
    let total = rows * cols;
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let phase = f32::from(u16::try_from(idx + seed_offset).expect("phase fits in u16"));
        let v = 0.85 * (phase * 0.173).sin() - 0.42 * (phase * 0.067).cos();
        out.push(v);
    }
    out
}

fn rmse(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    let len_f32 = f32::from(u16::try_from(lhs.len()).expect("len fits in u16"));
    let mse = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum::<f32>()
        / len_f32;
    mse.sqrt()
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_affine8_quant_config_roundtrip() {
    let q_cfg = QuantConfig {
        bits: 8,
        group_size: GROUP_SIZE,
        mode: String::from("affine"),
    };
    let q_scheme = QuantScheme::from(q_cfg);
    assert_eq!(
        q_scheme,
        QuantScheme::Affine8Bit {
            group_size: GROUP_SIZE
        }
    );
    assert_eq!(
        WeightScheme::from(q_scheme),
        WeightScheme::Affine8 { group: GROUP_SIZE }
    );
}

#[test]
fn test_affine8_parity() -> Result<()> {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping GPU parity test (no Vulkan device): {err}");
            return Ok(());
        }
    };
    let (quant_kernel, dequant_kernel, qmv_kernel, qmv_bias_kernel) =
        match KernelRegistry::new(Arc::clone(&device)) {
            Ok(reg) => (
                reg.quantize_affine8,
                reg.dequant_affine8,
                reg.qmv_affine8,
                reg.qmv_affine8_bias,
            ),
            Err(_err) => (
                compile_quantize_affine8_kernel(device.as_ref(), DType::F32)?,
                compile_dequant_affine8_kernel(device.as_ref(), DType::F32)?,
                compile_qmv_affine8_kernel(device.as_ref(), DType::F32, false)?,
                compile_qmv_affine8_kernel(device.as_ref(), DType::F32, true)?,
            ),
        };

    let weights = generate_weights(TEST_OUT_FEATURES, TEST_IN_FEATURES, 19);
    let in_x = generate_weights(1, TEST_IN_FEATURES, 73);
    let proj_bias = generate_weights(1, TEST_OUT_FEATURES, 101);

    let words_per_row = packed_affine8_row_words(TEST_IN_FEATURES);
    let groups_per_row = TEST_IN_FEATURES.div_euclid(GROUP_SIZE);

    for estimator in [Estimator::RoundToNearest, Estimator::MseSearch] {
        // 1. Quantize parity (CPU vs GPU)
        let cpu_q = quantize_affine8_cpu(&weights, TEST_OUT_FEATURES, TEST_IN_FEATURES, estimator)?;

        let gpu_in_w = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES, TEST_IN_FEATURES]),
            &weights,
        )?;
        let gpu_w_q = GpuTensor::alloc_u32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES, words_per_row]),
        )?;
        let gpu_scales = GpuTensor::alloc_f32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES, groups_per_row]),
        )?;
        let gpu_biases = GpuTensor::alloc_f32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES, groups_per_row]),
        )?;

        quantize_affine8_gpu(
            quant_kernel.as_ref(),
            &gpu_in_w,
            &gpu_w_q,
            &gpu_scales,
            &gpu_biases,
            (TEST_OUT_FEATURES, TEST_IN_FEATURES),
            estimator,
        )?;

        let gpu_wq_host = gpu_w_q.read_u32()?;
        let gpu_scales_host = gpu_scales.read_f32()?;
        let gpu_biases_host = gpu_biases.read_f32()?;

        assert_eq!(
            gpu_wq_host, cpu_q.w_q,
            "packed 8-bit w_q words must match CPU reference bit-for-bit ({estimator:?})"
        );
        assert!(
            max_abs_diff(&gpu_scales_host, &cpu_q.scales) < 1e-6,
            "scales mismatch for {estimator:?}"
        );
        assert!(
            max_abs_diff(&gpu_biases_host, &cpu_q.biases) < 1e-6,
            "biases mismatch for {estimator:?}"
        );

        // 2. Dequant parity (CPU vs GPU) & RMSE gain over Affine4
        let mut cpu_deq = vec![0.0_f32; TEST_OUT_FEATURES * TEST_IN_FEATURES];
        dequant_affine8_cpu(
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            &mut cpu_deq,
            TEST_OUT_FEATURES,
            TEST_IN_FEATURES,
        )?;

        let gpu_deq = GpuTensor::alloc_f32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES, TEST_IN_FEATURES]),
        )?;
        dequant_affine8_gpu(
            dequant_kernel.as_ref(),
            &gpu_w_q,
            &gpu_scales,
            &gpu_biases,
            &gpu_deq,
            TEST_OUT_FEATURES,
            TEST_IN_FEATURES,
        )?;
        let gpu_deq_host = gpu_deq.read_f32()?;
        let deq_diff = max_abs_diff(&cpu_deq, &gpu_deq_host);
        assert!(
            deq_diff < MAX_DEQUANT_ABS_DIFF,
            "dequant_affine8 max_abs_diff={deq_diff} >= {MAX_DEQUANT_ABS_DIFF}"
        );

        if estimator == Estimator::RoundToNearest {
            let q4 = quantize_affine4(
                &weights,
                TEST_OUT_FEATURES,
                TEST_IN_FEATURES,
                GROUP_SIZE,
                Estimator::RoundToNearest,
            )?;
            let mut deq4 = vec![0.0_f32; TEST_OUT_FEATURES * TEST_IN_FEATURES];
            dequant_into(
                &q4.w_q,
                &q4.scales,
                &q4.biases,
                TEST_OUT_FEATURES,
                TEST_IN_FEATURES,
                GROUP_SIZE,
                &mut deq4,
            )?;
            let rmse8 = rmse(&weights, &cpu_deq);
            let rmse4 = rmse(&weights, &deq4);
            assert!(
                rmse4 > rmse8 * MIN_AFFINE8_OVER_AFFINE4_RMSE_GAIN,
                "expected Affine8 RMSE ({rmse8}) to be >10x lower than Affine4 RMSE ({rmse4})"
            );
        }

        // 3. QMV parity without bias and with bias, plus greedy token argmax parity
        let mut cpu_y = vec![0.0_f32; TEST_OUT_FEATURES];
        qmv_affine8_cpu(
            &in_x,
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            &mut cpu_y,
            TEST_OUT_FEATURES,
            TEST_IN_FEATURES,
        )?;

        let gpu_x =
            GpuTensor::from_f32(Arc::clone(&device), Shape::from([TEST_IN_FEATURES]), &in_x)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([TEST_OUT_FEATURES]))?;
        qmv_affine8_gpu(
            qmv_kernel.as_ref(),
            &gpu_x,
            (&gpu_w_q, &gpu_scales, &gpu_biases),
            &gpu_y,
            None,
            (TEST_OUT_FEATURES, TEST_IN_FEATURES),
        )?;
        let gpu_output_host = gpu_y.read_f32()?;
        let qmv_diff = max_abs_diff(&cpu_y, &gpu_output_host);
        assert!(
            qmv_diff < MAX_QMV_ABS_DIFF,
            "qmv_affine8 max_abs_diff={qmv_diff} >= {MAX_QMV_ABS_DIFF}"
        );
        assert_eq!(
            argmax_cpu(&cpu_y)?,
            argmax_cpu(&gpu_output_host)?,
            "greedy token argmax from qmv_affine8 must match CPU reference"
        );

        // With bias
        let cpu_y_bias: Vec<f32> = cpu_y
            .iter()
            .zip(proj_bias.iter())
            .map(|(&y, &b)| y + b)
            .collect();
        let gpu_bias = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([TEST_OUT_FEATURES]),
            &proj_bias,
        )?;
        qmv_affine8_gpu(
            qmv_bias_kernel.as_ref(),
            &gpu_x,
            (&gpu_w_q, &gpu_scales, &gpu_biases),
            &gpu_y,
            Some(&gpu_bias),
            (TEST_OUT_FEATURES, TEST_IN_FEATURES),
        )?;
        let gpu_bias_output_host = gpu_y.read_f32()?;
        let qmv_bias_diff = max_abs_diff(&cpu_y_bias, &gpu_bias_output_host);
        assert!(
            qmv_bias_diff < MAX_QMV_ABS_DIFF,
            "qmv_affine8_bias max_abs_diff={qmv_bias_diff} >= {MAX_QMV_ABS_DIFF}"
        );
        assert_eq!(
            argmax_cpu(&cpu_y_bias)?,
            argmax_cpu(&gpu_bias_output_host)?,
            "greedy token argmax from qmv_affine8_bias must match CPU reference"
        );
    }
    Ok(())
}

#[test]
fn gate_r_b1_affine8_batched_prefill_non_multiple_of_4_k_vulkan_parity() -> Result<()> {
    let vk_ctx =
        Context::new().map_err(|e| flm_common::Error::Compute(format!("vulkan init: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    let m = 2usize;
    let k = 67usize;
    let group = 64usize;
    let words_per_row = packed_affine8_row_words(k);
    assert_eq!(words_per_row, 17, "k=67 requires ceiling-div 17 u32 words");
    let groups_per_row = flm_quant::num_groups(k, group)?;
    assert_eq!(groups_per_row, 2);

    for n in [5usize, 260usize] {
        let a_host = generate_weights(m, k, 11);
        let w_host = generate_weights(n, k, 37);
        let bias_host = generate_weights(1, n, 91);

        let q8 = flm_quant::quantize_affine8(&w_host, n, k, group, Estimator::RoundToNearest)?;
        assert_eq!(q8.w_q.len(), n * words_per_row);

        let shape_spec = flm_quant::QuantizedShape {
            out_features: n,
            in_features: k,
            group_size: group,
        };
        let mut cpu_out = vec![0.0_f32; m * n];
        for (a_row, c_row) in a_host.chunks_exact(k).zip(cpu_out.chunks_exact_mut(n)) {
            flm_quant::qmv_affine8(&q8.w_q, &q8.scales, &q8.biases, a_row, shape_spec, c_row)?;
        }

        let gpu_a = GpuTensor::from_f32(Arc::clone(&device), Shape::from([m, k]), &a_host)?;
        let gpu_wq = GpuTensor::from_u32(
            Arc::clone(&device),
            Shape::from([n, words_per_row]),
            &q8.w_q,
        )?;
        let gpu_scales = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([n, groups_per_row]),
            &q8.scales,
        )?;
        let gpu_biases = GpuTensor::from_f32(
            Arc::clone(&device),
            Shape::from([n, groups_per_row]),
            &q8.biases,
        )?;
        let gpu_out = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([m, n]))?;

        let tensors = flm_ops::kernels::GemmTensors {
            a: &gpu_a,
            w_q: &gpu_wq,
            scales: &gpu_scales,
            biases: &gpu_biases,
            proj_bias: None,
            out_c: &gpu_out,
        };
        registry.dispatch_matmul_plan(&tensors, m, n, k, WeightScheme::Affine8 { group })?;
        let gpu_out_host = gpu_out.read_f32()?;
        let diff = max_abs_diff(&cpu_out, &gpu_out_host);
        assert!(
            diff < MAX_QMV_ABS_DIFF,
            "Gate R [B-1]: batched Affine8 (m={m}, n={n}, k={k}, group={group}) diff={diff} >= {MAX_QMV_ABS_DIFF}"
        );

        // Also verify with projection bias
        let mut cpu_out_biased = cpu_out.clone();
        for c_row in cpu_out_biased.chunks_exact_mut(n) {
            for (dst, &b) in c_row.iter_mut().zip(bias_host.iter()) {
                *dst += b;
            }
        }
        let gpu_proj_bias = GpuTensor::from_f32(Arc::clone(&device), Shape::from([n]), &bias_host)?;
        let gpu_out_biased = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([m, n]))?;
        let tensors_biased = flm_ops::kernels::GemmTensors {
            a: &gpu_a,
            w_q: &gpu_wq,
            scales: &gpu_scales,
            biases: &gpu_biases,
            proj_bias: Some(&gpu_proj_bias),
            out_c: &gpu_out_biased,
        };
        registry.dispatch_matmul_plan(&tensors_biased, m, n, k, WeightScheme::Affine8 { group })?;
        let gpu_out_biased_host = gpu_out_biased.read_f32()?;
        let biased_diff = max_abs_diff(&cpu_out_biased, &gpu_out_biased_host);
        assert!(
            biased_diff < MAX_QMV_ABS_DIFF,
            "Gate R [B-1]: biased batched Affine8 (m={m}, n={n}, k={k}, group={group}) diff={biased_diff} >= {MAX_QMV_ABS_DIFF}"
        );
    }
    Ok(())
}

#[test]
fn gate_r_dequant_affine8_and_4bit_2d_grid_parity() -> Result<()> {
    const ROWS: usize = 8;
    const COLS: usize = 128;
    const TOTAL_ELEMS: usize = ROWS * COLS;
    const SENTINEL: f32 = -999.0;
    const AFFINE8_GRID_X: u32 = 3;
    const AFFINE8_GRID_Y: u32 = 6;
    const AFFINE4_GRID_X: u32 = 2;
    const AFFINE4_GRID_Y: u32 = 2;
    const LARGE_MATRIX_ELEMS: u32 = 104_857_600;
    const EXPECTED_LARGE_GRID_X: u32 = 65_535;
    const EXPECTED_LARGE_GRID_Y: u32 = 26;

    assert_eq!(
        flm_ops::kernels::affine8::dequant_affine8_dispatch(LARGE_MATRIX_ELEMS),
        gpu_compute::Dispatch::xy(EXPECTED_LARGE_GRID_X, EXPECTED_LARGE_GRID_Y)
    );

    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping 2D dequant GPU parity test (no Vulkan device): {err}");
            return Ok(());
        }
    };
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let weights = generate_weights(ROWS, COLS, 211);
    let groups_per_row = COLS.div_euclid(GROUP_SIZE);
    let sentinel_buf = vec![SENTINEL; TOTAL_ELEMS];

    // Affine8 2D grid (gid.y spans 0..5, exercising elements past gid.x = 3 * 64 = 192).
    let q8 = quantize_affine8_cpu(&weights, ROWS, COLS, Estimator::RoundToNearest)?;
    let mut cpu_deq8 = vec![0.0_f32; TOTAL_ELEMS];
    dequant_affine8_cpu(&q8.w_q, &q8.scales, &q8.biases, &mut cpu_deq8, ROWS, COLS)?;
    let words8_per_row = packed_affine8_row_words(COLS);
    let gpu_wq8 = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([ROWS, words8_per_row]),
        &q8.w_q,
    )?;
    let gpu_scales8 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, groups_per_row]),
        &q8.scales,
    )?;
    let gpu_biases8 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, groups_per_row]),
        &q8.biases,
    )?;
    let gpu_out8 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, COLS]),
        &sentinel_buf,
    )?;
    let params8 = flm_ops::kernels::affine8::DequantAffine8Params {
        total_elements: u32::try_from(TOTAL_ELEMS)
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        in_features: u32::try_from(COLS)
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
    };
    flm_ops::kernels::dispatch_kernel_sync(
        device.as_ref(),
        registry.dequant_affine8.as_ref(),
        gpu_compute::Dispatch::xy(AFFINE8_GRID_X, AFFINE8_GRID_Y),
        &[&gpu_wq8, &gpu_scales8, &gpu_biases8, &gpu_out8],
        &params8,
    )?;
    let gpu_deq8 = gpu_out8.read_f32()?;
    let diff8 = max_abs_diff(&cpu_deq8, &gpu_deq8);
    assert!(
        diff8 < MAX_DEQUANT_ABS_DIFF,
        "Gate R: 2D-grid dequant_affine8 max_abs_diff={diff8} >= {MAX_DEQUANT_ABS_DIFF}"
    );

    // Affine4 2D grid (gid.y spans 0..1, exercising elements past gid.x = 2 * 256 = 512).
    let q4 = quantize_affine4(&weights, ROWS, COLS, GROUP_SIZE, Estimator::RoundToNearest)?;
    let mut cpu_deq4 = vec![0.0_f32; TOTAL_ELEMS];
    dequant_into(
        &q4.w_q,
        &q4.scales,
        &q4.biases,
        ROWS,
        COLS,
        GROUP_SIZE,
        &mut cpu_deq4,
    )?;
    let words4_per_row = COLS.div_euclid(8);
    let gpu_wq4 = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([ROWS, words4_per_row]),
        &q4.w_q,
    )?;
    let gpu_scales4 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, groups_per_row]),
        &q4.scales,
    )?;
    let gpu_biases4 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, groups_per_row]),
        &q4.biases,
    )?;
    let gpu_out4 = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([ROWS, COLS]),
        &sentinel_buf,
    )?;
    let params4 = flm_ops::kernels::qgemm::DequantParams {
        total_elements: params8.total_elements,
        in_features: params8.in_features,
    };
    flm_ops::kernels::dispatch_kernel_sync(
        device.as_ref(),
        registry.dequant_4bit.as_ref(),
        gpu_compute::Dispatch::xy(AFFINE4_GRID_X, AFFINE4_GRID_Y),
        &[&gpu_wq4, &gpu_scales4, &gpu_biases4, &gpu_out4],
        &params4,
    )?;
    let gpu_deq4 = gpu_out4.read_f32()?;
    let diff4 = max_abs_diff(&cpu_deq4, &gpu_deq4);
    assert!(
        diff4 < MAX_DEQUANT_ABS_DIFF,
        "Gate R: 2D-grid dequant_4bit max_abs_diff={diff4} >= {MAX_DEQUANT_ABS_DIFF}"
    );
    Ok(())
}
