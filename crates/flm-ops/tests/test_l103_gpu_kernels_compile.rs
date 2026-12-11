// verification-level: V2
//! `L111.A.1`: the four active `L103` shader templates compile on a real [`WgpuDevice`].
#![cfg(test)]

use std::sync::Arc;

use flm_ops::{
    kernels::{
        kda::{ID_KDA_COMPRESSED_STATE, compile_kda_compressed_state_kernel},
        mla::{ID_MLA_DECODE_SPLITK_FP8_BF16, compile_mla_decode_splitk_fp8_bf16_kernel},
        prerouter::{
            ID_PREROUTER_TOPK_PACK, ID_RESIDUAL_GATE_LOOKAHEAD, compile_prerouter_topk_pack_kernel,
            compile_residual_gate_lookahead_kernel,
        },
    },
    shader,
};
use gpu_compute::{
    device::ComputeDevice,
    kernel::{ComputeKernel, KernelId},
    wgpu::WgpuDevice,
};

type CompileKernelFn = fn(&dyn ComputeDevice) -> flm_common::Result<Arc<dyn ComputeKernel>>;

const L103_KERNELS: [(KernelId, CompileKernelFn); 4] = [
    (ID_KDA_COMPRESSED_STATE, compile_kda_compressed_state_kernel),
    (
        ID_MLA_DECODE_SPLITK_FP8_BF16,
        compile_mla_decode_splitk_fp8_bf16_kernel,
    ),
    (ID_PREROUTER_TOPK_PACK, compile_prerouter_topk_pack_kernel),
    (
        ID_RESIDUAL_GATE_LOOKAHEAD,
        compile_residual_gate_lookahead_kernel,
    ),
];

fn expand_all<P: Copy>(
    matrix: &[P],
    expand: fn(P) -> wgsl_tmpl::Result<String>,
) -> Vec<wgsl_tmpl::Result<String>> {
    matrix.iter().copied().map(expand).collect()
}

#[test]
fn every_l103_kernel_compiles_on_a_real_device() {
    let _serial = flm_testkit::gpu::serial_guard();
    let device = WgpuDevice::new().expect("wgpu compute device initialization");
    for (expected_id, compile) in L103_KERNELS {
        let kernel = compile(&device).unwrap_or_else(|e| panic!("{expected_id}: {e}"));
        assert_eq!(kernel.id(), expected_id);
    }
}

#[test]
fn every_l103_template_variant_expands() {
    let per_template: [(&str, Vec<wgsl_tmpl::Result<String>>); 4] = [
        (
            shader::kda_compressed_state::NAME,
            expand_all(
                shader::kda_compressed_state::TEST_MATRIX,
                shader::kda_compressed_state::Params::expand,
            ),
        ),
        (
            shader::mla_decode_splitk_fp8_bf16::NAME,
            expand_all(
                shader::mla_decode_splitk_fp8_bf16::TEST_MATRIX,
                shader::mla_decode_splitk_fp8_bf16::Params::expand,
            ),
        ),
        (
            shader::prerouter_topk_pack::NAME,
            expand_all(
                shader::prerouter_topk_pack::TEST_MATRIX,
                shader::prerouter_topk_pack::Params::expand,
            ),
        ),
        (
            shader::residual_gate_lookahead::NAME,
            expand_all(
                shader::residual_gate_lookahead::TEST_MATRIX,
                shader::residual_gate_lookahead::Params::expand,
            ),
        ),
    ];
    for (name, results) in per_template {
        assert!(
            !results.is_empty(),
            "{name}: TEST_MATRIX must declare at least one variant"
        );
        for (index, result) in results.into_iter().enumerate() {
            let wgsl =
                result.unwrap_or_else(|e| panic!("{name}: variant {index} failed to expand: {e}"));
            assert!(
                !wgsl.trim().is_empty(),
                "{name}: variant {index} expanded to nothing"
            );
        }
    }
}
