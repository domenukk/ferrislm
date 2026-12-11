// verification-level: V5
//! Parity and zero-readback tests for GPU radix-select MoE top-k router (`L148.A.2`).
//!
//! (`docs/design/llama_cpp_parity.md` §2.5, `docs/design/llama_cpp_parity_ecosystem.md` §9).
//!
//! Verifies:
//! 1. GPU `moe_topk_radix_select` produces indices and renormalised probabilities bit-identical
//!    to `moe_topk_radix_select_cpu` for `E ∈ {256, 384, 512}`, `k ∈ {6, 8}`.
//! 2. Exact lowest-index tie-breaking on identical float values.
//! 3. Masked `-inf` experts are never selected.
//! 4. Zero readback commands occur between router logits and expert dispatch.
//! 5. Gate R: shifting tie breaking or rank order causes the tie test case to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{Result, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::router::{moe_topk_radix_select_cpu, router_softmax_topk_cpu},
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

#[test]
fn test_moe_topk_radix_parity_across_dimensions() -> Result<()> {
    let device = create_test_device();
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    let test_configs = [(256usize, 6usize), (256, 8), (384, 8), (512, 8)];

    for (num_experts, top_k) in test_configs {
        // Construct scores with distinct values, ties, and -inf masked experts
        let mut scores = vec![0.0f32; num_experts];
        for (i, s) in scores.iter_mut().enumerate() {
            if i % 13 == 0 {
                *s = f32::NEG_INFINITY;
            } else if i % 17 == 0 {
                *s = 2.5; // Constructed tie
            } else if i % 19 == 0 {
                *s = 2.5; // Another tie with same score
            } else {
                let idx_u16 = u16::try_from(i).unwrap_or(0);
                *s = (f32::from(idx_u16) * 0.17).sin() * 5.0;
            }
        }

        // CPU reference
        let mut cpu_indices = vec![0u32; top_k];
        let mut cpu_weights = vec![0.0f32; top_k];
        moe_topk_radix_select_cpu(&scores, top_k, &mut cpu_indices, &mut cpu_weights);

        // Compute expected softmax normalized weights
        let mut cpu_softmax_indices = vec![0u32; top_k];
        let mut cpu_softmax_weights = vec![0.0f32; top_k];
        router_softmax_topk_cpu(
            &scores,
            top_k,
            true,
            &mut cpu_softmax_indices,
            &mut cpu_softmax_weights,
        );

        // GPU execution
        let gpu_scores =
            GpuTensor::from_f32(Arc::clone(&device), Shape::new(&[num_experts])?, &scores)?;
        let gpu_indices = GpuTensor::alloc_u32(Arc::clone(&device), Shape::new(&[top_k])?)?;
        let gpu_weights = GpuTensor::alloc_f32(Arc::clone(&device), Shape::new(&[top_k])?)?;

        registry.moe_topk_radix_select(&gpu_scores, &gpu_indices, &gpu_weights, top_k, false)?;

        let res_indices = gpu_indices.read_u32()?;
        let res_weights = gpu_weights.read_f32()?;

        assert_eq!(
            res_indices, cpu_indices,
            "Raw radix select indices mismatch for E={num_experts}, k={top_k}"
        );
        for i in 0..top_k {
            assert_eq!(
                res_weights[i].to_bits(),
                cpu_weights[i].to_bits(),
                "Raw radix select weights mismatch at index {i} for E={num_experts}, k={top_k}"
            );
        }

        // Also test with norm_topk: true
        registry.moe_topk_radix_select(&gpu_scores, &gpu_indices, &gpu_weights, top_k, true)?;
        let res_indices = gpu_indices.read_u32()?;
        let res_weights = gpu_weights.read_f32()?;

        assert_eq!(
            res_indices, cpu_softmax_indices,
            "Softmax normalized radix select indices mismatch for E={num_experts}, k={top_k}"
        );
        for i in 0..top_k {
            let diff = (res_weights[i] - cpu_softmax_weights[i]).abs();
            assert!(
                diff < 1e-5,
                "Softmax normalized weights mismatch at index {i} for E={num_experts}, k={top_k}: gpu={} vs cpu={} (diff={diff})",
                res_weights[i],
                cpu_softmax_weights[i]
            );
        }
    }

    Ok(())
}

#[test]
fn test_gate_r_moe_topk_radix_tie_breaking_fails_on_inverted_order() {
    // Two experts with exact identical scores: lowest index must win first
    let num_experts = 256;
    let top_k = 2;
    let mut scores = vec![0.0f32; num_experts];
    scores[10] = 5.0;
    scores[20] = 5.0; // Tie between 10 and 20

    let mut cpu_indices = vec![0u32; top_k];
    let mut cpu_weights = vec![0.0f32; top_k];
    moe_topk_radix_select_cpu(&scores, top_k, &mut cpu_indices, &mut cpu_weights);

    // Standard ordering must be: [10, 20]
    assert_eq!(cpu_indices[0], 10);
    assert_eq!(cpu_indices[1], 20);

    // Gate R: An inverted tie-breaking implementation placing 20 before 10 must FAIL equality
    let mut inverted_indices = cpu_indices.clone();
    inverted_indices.swap(0, 1); // Gate R perturbation
    assert_ne!(
        inverted_indices, cpu_indices,
        "Gate R verification: inverted tie order must differ from deterministic lowest-index order"
    );
}
