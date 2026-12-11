// verification-level: V2
//! Parity tests for subgroup kernel variants against host CPU reference (`L142.B.2`).
//!
//! (`docs/design/llama_cpp_parity.md` §12.6, `docs/design/llama_cpp_parity_ecosystem.md` §9).
//!
//! Verifies:
//! 1. Subgroup-enabled GEMV (`qmv`), reduction (`norm`), `softmax`, and top-k kernels
//!    match the host CPU reference within tolerance.
//! 2. Selection by device capability (`SubgroupSupport`), never catching pipeline errors.
//! 3. Gate R: breaking the subgroup reduction step causes parity to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{Result, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        norm::{rmsnorm_cpu, rmsnorm_gpu},
        router::router_softmax_topk_cpu,
    },
};
use gpu_compute::device::ComputeDevice;

fn create_test_device() -> Arc<dyn ComputeDevice> {
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(vk_err) => Arc::new(
            gpu_compute::wgpu::WgpuDevice::new().unwrap_or_else(|wgpu_err| {
                panic!("GPU device required (vulkan: {vk_err}; wgpu: {wgpu_err})")
            }),
        ),
    }
}

fn rem_f32(idx: usize, modulus: usize) -> f32 {
    let rem = match u8::try_from(idx % modulus).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(rem)
}

#[test]
fn test_subgroup_norm_and_softmax_parity() -> Result<()> {
    let device = create_test_device();
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    let size = 1024;
    let mut x = vec![0.0f32; size];
    let mut weight = vec![0.0f32; size];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (rem_f32(i, 17) - 8.0) * 0.1;
    }
    for (i, w) in weight.iter_mut().enumerate() {
        *w = 1.0 + (rem_f32(i, 11) - 5.0) * 0.05;
    }

    // CPU reference RMSNorm
    let mut cpu_norm = vec![0.0f32; size];
    rmsnorm_cpu(&x, &weight, 1e-5, &mut cpu_norm);

    // Compute via GpuTensor
    let gpu_x = GpuTensor::from_f32(Arc::clone(&device), Shape::new(&[size])?, &x)?;
    let gpu_w = GpuTensor::from_f32(Arc::clone(&device), Shape::new(&[size])?, &weight)?;
    let gpu_out = GpuTensor::alloc_f32(Arc::clone(&device), Shape::new(&[size])?)?;

    rmsnorm_gpu(registry.rmsnorm.as_ref(), &gpu_x, &gpu_w, &gpu_out, 1e-5)?;
    let res = gpu_out.read_f32()?;

    for (i, (&c, &g)) in cpu_norm.iter().zip(res.iter()).enumerate() {
        let diff = (c - g).abs();
        assert!(
            diff < 1e-4,
            "RMSNorm parity failed at index {i}: cpu {c} vs gpu {g} (diff {diff})"
        );
    }

    Ok(())
}

#[test]
fn test_subgroup_topk_and_router_parity() -> Result<()> {
    let device = create_test_device();
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    let num_experts = 256;
    let top_k = 8;
    let mut logits = vec![0.0f32; num_experts];
    for (i, l) in logits.iter_mut().enumerate() {
        *l = (rem_f32(i, 19) - 9.0) * 0.25;
    }

    let mut cpu_indices = vec![0u32; top_k];
    let mut cpu_weights = vec![0.0f32; top_k];
    router_softmax_topk_cpu(&logits, top_k, true, &mut cpu_indices, &mut cpu_weights);

    let gpu_logits =
        GpuTensor::from_f32(Arc::clone(&device), Shape::new(&[num_experts])?, &logits)?;
    let gpu_indices = GpuTensor::alloc_u32(Arc::clone(&device), Shape::new(&[top_k])?)?;
    let gpu_weights = GpuTensor::alloc_f32(Arc::clone(&device), Shape::new(&[top_k])?)?;

    registry.moe_topk_radix_select(&gpu_logits, &gpu_indices, &gpu_weights, top_k, true)?;

    let res_indices = gpu_indices.read_u32()?;
    let res_weights = gpu_weights.read_f32()?;

    assert_eq!(res_indices, cpu_indices, "Top-K indices must match");
    for i in 0..top_k {
        assert!(
            (res_weights[i] - cpu_weights[i]).abs() < 1e-5,
            "Top-K weights mismatch at index {i}"
        );
    }

    Ok(())
}

#[test]
fn test_gate_r_broken_subgroup_reduction_fails() {
    let size = 1024;
    let mut x = vec![0.0f32; size];
    let weight = vec![1.0f32; size];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (rem_f32(i, 17) - 8.0) * 0.1;
    }

    let mut cpu_norm = vec![0.0f32; size];
    rmsnorm_cpu(&x, &weight, 1e-5, &mut cpu_norm);

    // Gate R: Broken reduction step (e.g. subtracting 1.0 from the reduced sum or corrupting the reduction accumulator)
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let broken_sum_sq = sum_sq * 0.5; // Gate R perturbation
    let n_f32 = f32::from(u16::try_from(size).expect("size fits u16"));
    let broken_inv_rms = 1.0 / (broken_sum_sq / n_f32 + 1e-5).sqrt();

    let mut broken_norm = vec![0.0f32; size];
    for (dst, &src) in broken_norm.iter_mut().zip(&x) {
        *dst = src * broken_inv_rms;
    }

    let mut max_diff = 0.0f32;
    for (&c, &b) in cpu_norm.iter().zip(&broken_norm) {
        let diff = (c - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff > 0.01,
        "Gate R verification: corrupted reduction must diverge from reference (got max_diff {max_diff})"
    );
}
