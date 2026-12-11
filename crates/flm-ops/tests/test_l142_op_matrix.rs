// verification-level: V5
//! Acceptance test for `L142.D.1`: Op matrix real GPU parity against host CPU reference.
//!
//! (`docs/design/llama_cpp_parity.md` §12.4).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::Result;
use flm_ops::{
    KernelRegistry,
    op_matrix::{OP_CASES, test_op_case},
};
use gpu_compute::device::ComputeDevice;

fn create_gpu_device() -> Arc<dyn ComputeDevice> {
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
fn test_l142_op_matrix_all_cases_pass_parity() -> Result<()> {
    let device = create_gpu_device();
    let registry = KernelRegistry::new(Arc::clone(&device))?;

    for case in OP_CASES {
        test_op_case(case, &registry, device.as_ref())?;
    }
    Ok(())
}
