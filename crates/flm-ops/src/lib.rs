#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/shader.rs"));

pub mod coop_matrix_qmm;
pub mod device;
pub mod graph;
pub mod image;
pub mod kernels;
pub mod metal_decode;
pub mod metal_simdgroup;
pub mod op_matrix;
pub mod registry;
pub mod tensor;
pub mod upload;

pub use coop_matrix_qmm::{
    COOP_MAT_MIN_BATCH_M, COOP_MATRIX_PROVIDER_ID, COOP_MATRIX_QMM_GLSL_SOURCE,
    CoopMatrixQmmProvider, ID_QMM, OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
    OP_TYPE_COOPERATIVE_MATRIX_KHR, QmmBackendVariant, SPIRV_MAGIC, SPIRV_VERSION_1_6,
    build_coop_matrix_qmm_spirv_words, dispatch_coop_matrix_or_fallback_qmm,
    execute_coop_matrix_tiled_qmm_4bit, record_coop_matrix_or_fallback_qmm,
    record_coop_matrix_spirv_gemm_4bit, select_qmm_backend,
};
pub use device::cpu::CpuDevice;
pub use flm_common::{DType, Error, Result};
pub use gpu_compute::{KernelProvider, KernelProviderRegistry, ProviderId};
pub use kernels::SelfHostedKernelSuite;
pub use metal_simdgroup::{
    METAL_SIMDGROUP_QMM_MSL_SOURCE, MetalSimdgroupGemmProvider, execute_simdgroup_tiled_qmm_4bit,
    record_metal_simdgroup_gemm_4bit, record_metal_simdgroup_or_fallback,
};
pub use op_matrix::{OP_CASES, OpCase, OpPerfResult, filter_op_cases, test_op_case};
pub use registry::{KernelRegistry, LAZY_NAMED_PIPELINE_COUNT, LazyComputeKernel, dispatch_with};
pub use tensor::{GpuTensor, TensorStorage};
#[cfg(feature = "f16")]
pub use upload::upload_f16;
pub use upload::{upload_bf16_as_f32, upload_f16_as_f32, upload_f32, upload_u32};

pub mod embedded_spirv;
pub use embedded_spirv::{
    GATE_R_DISABLE_EMBEDDED_SPIRV, is_embedded_spirv_enabled, resolve_kernel_spec,
};

/// Computes the BLAKE3 digest across all bundled WGSL shader templates (`L83.G.1`).
#[must_use]
pub fn shader_bundle_blake3() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for kernel in shader::ALL_KERNELS {
        hasher.update(kernel.name.as_bytes());
        for idx in 0..kernel.point_count {
            match (kernel.render_point)(idx) {
                Ok(rendered) => {
                    hasher.update(rendered.as_bytes());
                }
                Err(err) => {
                    tracing::warn!(kernel = kernel.name, idx, error = %err, "Failed to render kernel point");
                }
            }
        }
    }
    *hasher.finalize().as_bytes()
}
