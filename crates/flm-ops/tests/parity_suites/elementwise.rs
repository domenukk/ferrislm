//! Elementwise activation and clamping parity tests.

use flm_ops::{
    kernels::elementwise::{
        clip_nan_guard_cpu, clip_nan_guard_gpu, gelu_erf_cpu, gelu_erf_gpu, gelu_tanh_cpu,
        gelu_tanh_gpu, silu_cpu, silu_gpu, swiglu_cpu, swiglu_gpu,
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_silu_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let n = 1024;
    let mut rng = FastRng::new(42);
    let mut input = Vec::with_capacity(n);
    for _ in 0..n {
        input.push(rng.next_f32_range(-8.0, 8.0));
    }

    let mut cpu_out = vec![0.0f32; n];
    for i in 0..n {
        cpu_out[i] = silu_cpu(input[i]);
    }

    let in_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &input).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(n)).unwrap();

    silu_gpu(&reg.silu, &in_gpu, &out_gpu).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "SiLU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gelu_erf_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let n = 1024;
    let mut rng = FastRng::new(12345);
    let mut input = Vec::with_capacity(n);
    for _ in 0..n {
        input.push(rng.next_f32_range(-5.0, 5.0));
    }

    let mut cpu_out = vec![0.0f32; n];
    for i in 0..n {
        cpu_out[i] = gelu_erf_cpu(input[i]);
    }

    let in_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &input).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(n)).unwrap();

    gelu_erf_gpu(&reg.gelu_erf, &in_gpu, &out_gpu).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GELU_erf rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_clip_nan_guard_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let input = vec![
        -2000.0,
        -1000.0,
        -500.0,
        0.0,
        500.0,
        1000.0,
        2500.0,
        f32::NAN,
        -f32::NAN,
    ];
    let n = input.len();

    let mut cpu_out = input.clone();
    clip_nan_guard_cpu(&mut cpu_out, 1000.0);

    // Verify CPU expectations (Trap T1)
    assert!((cpu_out[0] - (-1000.0)).abs() <= f32::EPSILON);
    assert!((cpu_out[6] - 1000.0).abs() <= f32::EPSILON);
    assert!(cpu_out[7].abs() <= f32::EPSILON);
    assert!(cpu_out[8].abs() <= f32::EPSILON);

    let in_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &input).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(n)).unwrap();
    let counter_gpu = GpuTensor::from_u32(ctx, shape1(1), &[0u32]).unwrap();

    clip_nan_guard_gpu(&reg.clip_nan_guard, &in_gpu, &out_gpu, &counter_gpu, 1000.0).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();
    let counter_res = counter_gpu.read_u32().unwrap();
    assert_eq!(counter_res[0], 4);

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Clip_nan_guard rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
    assert!(gpu_res[7].abs() <= f32::EPSILON);
    assert!(gpu_res[8].abs() <= f32::EPSILON);
}

#[test]
fn test_swiglu_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let n = 1024;
    let mut rng = FastRng::new(999);
    let mut gate = Vec::with_capacity(n);
    let mut up = Vec::with_capacity(n);
    for _ in 0..n {
        gate.push(rng.next_f32_range(-4.0, 4.0));
        up.push(rng.next_f32_range(-4.0, 4.0));
    }

    let mut cpu_out = vec![0.0f32; n];
    swiglu_cpu(&gate, &up, &mut cpu_out);

    let gate_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &gate).unwrap();
    let up_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &up).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(n)).unwrap();

    swiglu_gpu(&reg.swiglu, &gate_gpu, &up_gpu, &out_gpu).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "SwiGLU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gelu_tanh_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let n = 1024;
    let mut rng = FastRng::new(54321);
    let mut input = Vec::with_capacity(n);
    for _ in 0..n {
        input.push(rng.next_f32_range(-5.0, 5.0));
    }

    let mut cpu_out = vec![0.0f32; n];
    for i in 0..n {
        cpu_out[i] = gelu_tanh_cpu(input[i]);
    }

    let in_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &input).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(n)).unwrap();

    gelu_tanh_gpu(&reg.gelu_tanh, &in_gpu, &out_gpu).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GELU_tanh rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}
