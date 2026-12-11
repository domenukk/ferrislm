//! Root-mean-square normalization and gated variant parity tests.

use flm_ops::{
    kernels::norm::{rmsnorm_cpu, rmsnorm_gated_cpu, rmsnorm_gated_gpu, rmsnorm_gpu},
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_rmsnorm_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let dim = 1536;
    let eps = 1e-6f32;
    let mut rng = FastRng::new(777);
    let mut x = Vec::with_capacity(dim);
    let mut weight = Vec::with_capacity(dim);
    for _ in 0..dim {
        x.push(rng.next_f32_range(-3.0, 3.0));
        weight.push(rng.next_f32_range(0.5, 1.5));
    }

    let mut cpu_out = vec![0.0f32; dim];
    rmsnorm_cpu(&x, &weight, eps, &mut cpu_out);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &x).unwrap();
    let w_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &weight).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(dim)).unwrap();

    rmsnorm_gpu(&reg.rmsnorm, &x_gpu, &w_gpu, &out_gpu, eps).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "RMSNorm rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_rmsnorm_gated_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let dim = 128;
    let eps = 1e-6f32;
    let mut rng = FastRng::new(888);
    let mut x = Vec::with_capacity(dim);
    let mut weight = Vec::with_capacity(dim);
    let mut gate = Vec::with_capacity(dim);
    for _ in 0..dim {
        x.push(rng.next_f32_range(-2.0, 2.0));
        weight.push(rng.next_f32_range(0.5, 1.5));
        gate.push(rng.next_f32_range(-3.0, 3.0));
    }

    let mut cpu_out = vec![0.0f32; dim];
    rmsnorm_gated_cpu(&x, &weight, &gate, eps, &mut cpu_out);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &x).unwrap();
    let w_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &weight).unwrap();
    let g_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &gate).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(dim)).unwrap();

    rmsnorm_gated_gpu(&reg.rmsnorm_gated, &x_gpu, &w_gpu, &g_gpu, &out_gpu, eps).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Gated RMSNorm rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_fuzz_rmsnorm_dimensions() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let mut rng = FastRng::new(998_877);

    // RMSNorm dimension fuzzing: test varied non-standard dimensions across workgroup boundaries
    let norm_dims = [64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072];
    for &dim in &norm_dims {
        let eps = 1e-5f32;
        let mut x = Vec::with_capacity(dim);
        let mut weight = Vec::with_capacity(dim);
        for _ in 0..dim {
            x.push(rng.next_f32_range(-2.5, 2.5));
            weight.push(rng.next_f32_range(0.2, 1.8));
        }

        let mut cpu_out = vec![0.0f32; dim];
        rmsnorm_cpu(&x, &weight, eps, &mut cpu_out);

        let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &x).unwrap();
        let w_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &weight).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(dim)).unwrap();

        rmsnorm_gpu(&reg.rmsnorm, &x_gpu, &w_gpu, &out_gpu, eps).unwrap();
        let gpu_res = out_gpu.read_f32().unwrap();

        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_CPU_GPU_F32,
            "RMSNorm fuzzing failed at dim {dim}: rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
        );
    }
}

#[test]
fn test_rmsnorm_gemma_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let dim = 1024;
    let eps = 1e-6f32;
    let mut rng = FastRng::new(432_100);
    let mut x = Vec::with_capacity(dim);
    let mut weight = Vec::with_capacity(dim);
    for _ in 0..dim {
        x.push(rng.next_f32_range(-2.0, 2.0));
        weight.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; dim];
    flm_ops::kernels::norm::rmsnorm_gemma_cpu(&x, &weight, eps, &mut cpu_out);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &x).unwrap();
    let w_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &weight).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(dim)).unwrap();

    flm_ops::kernels::norm::rmsnorm_gemma_gpu(&reg.rmsnorm_gemma, &x_gpu, &w_gpu, &out_gpu, eps)
        .unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Gemma RMSNorm rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_layernorm_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let dim = 768;
    let eps = 1e-5f32;
    let mut rng = FastRng::new(654_321);
    let mut x = Vec::with_capacity(dim);
    let mut weight = Vec::with_capacity(dim);
    let mut bias = Vec::with_capacity(dim);
    for _ in 0..dim {
        x.push(rng.next_f32_range(-3.0, 3.0));
        weight.push(rng.next_f32_range(0.5, 1.5));
        bias.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; dim];
    flm_ops::kernels::norm::layernorm_cpu(&x, &weight, &bias, eps, &mut cpu_out);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &x).unwrap();
    let w_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &weight).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(dim), &bias).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(dim)).unwrap();

    flm_ops::kernels::norm::layernorm_gpu(&reg.layernorm, &x_gpu, &w_gpu, &b_gpu, &out_gpu, eps)
        .unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "LayerNorm rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}
