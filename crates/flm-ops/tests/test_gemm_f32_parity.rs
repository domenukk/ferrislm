// verification-level: V5
//! GPU vs CPU parity tests for `gemm_f32` (`NN`, `NT`, `TN` layouts) across prime `(M, N, K)`
//! shapes (`M=17, N=31, K=67`) (`Track L74.C.2`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{DType, Result, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{GemmF32Spec, GemmLayout, compile_gemm_f32_kernel, gemm_f32_cpu, gemm_f32_gpu},
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const PRIME_M: usize = 17;
const PRIME_N: usize = 31;
const PRIME_K: usize = 67;
const MAX_ABS_DIFF_TOLERANCE: f32 = 1e-4;

fn generate_matrix(rows: usize, cols: usize, seed_offset: usize) -> Vec<f32> {
    let total = rows * cols;
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let combined = idx + seed_offset;
        let hi = match u16::try_from(combined.div_euclid(1024)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let lo = match u16::try_from(combined.rem_euclid(1024)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let phase = f32::from(hi) * 1024.0 + f32::from(lo);
        let val = 0.65 * (phase * 0.137).sin() - 0.35 * (phase * 0.053).cos();
        out.push(val);
    }
    out
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn run_gemm_f32_case(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn gpu_compute::kernel::ComputeKernel,
    spec: GemmF32Spec,
) -> Result<()> {
    let mat_a = generate_matrix(spec.m, spec.k, 11);
    let mat_b = generate_matrix(spec.k, spec.n, 29);
    let init_c = generate_matrix(spec.m, spec.n, 47);

    let mut cpu_c = init_c.clone();
    gemm_f32_cpu(&mat_a, &mat_b, &mut cpu_c, spec)?;

    let a_dims = match spec.layout {
        GemmLayout::NN | GemmLayout::NT => [spec.m, spec.k],
        GemmLayout::TN => [spec.k, spec.m],
    };
    let b_dims = match spec.layout {
        GemmLayout::NN | GemmLayout::TN => [spec.k, spec.n],
        GemmLayout::NT => [spec.n, spec.k],
    };

    let gpu_a = GpuTensor::from_f32(Arc::clone(device), Shape::from(a_dims), &mat_a)?;
    let gpu_b = GpuTensor::from_f32(Arc::clone(device), Shape::from(b_dims), &mat_b)?;
    let gpu_c = GpuTensor::from_f32(Arc::clone(device), Shape::from([spec.m, spec.n]), &init_c)?;

    gemm_f32_gpu(kernel, &gpu_a, &gpu_b, &gpu_c, spec)?;
    let gpu_out = gpu_c.read_f32()?;

    let diff = max_abs_diff(&cpu_c, &gpu_out);
    assert!(
        diff < MAX_ABS_DIFF_TOLERANCE,
        "gemm_f32 parity mismatch for spec {spec:?}: max_abs_diff={diff} >= {MAX_ABS_DIFF_TOLERANCE}"
    );
    Ok(())
}

#[test]
fn test_gemm_f32_parity() -> Result<()> {
    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping GPU parity test (no Vulkan device): {err}");
            return Ok(());
        }
    };
    let kernel = match KernelRegistry::new(Arc::clone(&ctx)) {
        Ok(reg) => reg.gemm_f32,
        Err(_err) => compile_gemm_f32_kernel(ctx.as_ref(), DType::F32)?,
    };

    for layout in [GemmLayout::NN, GemmLayout::NT, GemmLayout::TN] {
        // Canonical prime shape from TODO L74.C.2: (M=17, N=31, K=67)
        let prime_spec = GemmF32Spec::new(PRIME_M, PRIME_N, PRIME_K, layout);
        run_gemm_f32_case(&ctx, kernel.as_ref(), prime_spec)?;

        // Scaled accumulation with non-unit alpha and non-zero beta
        let scaled_spec =
            GemmF32Spec::new(PRIME_M, PRIME_N, PRIME_K, layout).with_alpha_beta(0.75, -0.25);
        run_gemm_f32_case(&ctx, kernel.as_ref(), scaled_spec)?;

        // Single-row decode / small adapter shape (M=1, N=53, K=79)
        let decode_spec = GemmF32Spec::new(1, 53, 79, layout);
        run_gemm_f32_case(&ctx, kernel.as_ref(), decode_spec)?;
    }
    Ok(())
}
