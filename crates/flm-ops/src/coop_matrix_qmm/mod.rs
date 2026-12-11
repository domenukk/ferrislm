//! Vulkan `VK_KHR_cooperative_matrix` SPIR-V `qmm` variant and provider (`L71.B.2` / `L168.A.6` / `L172.A.2`).
//!
//! Provides the `VK_KHR_cooperative_matrix` GLSL/SPIR-V compute kernel with $K$-tile looping,
//! 4-bit affine weight dequantization (`w_q`, `scales`, `biases`), subgroup cooperative matrix
//! accumulation (`OpCooperativeMatrixMulAddKHR`), deterministic 16x16x16 reference execution,
//! structural SPIR-V 1.6 validation, and accurate backend variant telemetry.

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, ComputeDevice, DeviceCaps, DeviceError, KernelId, KernelProvider, KernelSource,
    KernelSpec, ProviderId, kernel::ComputeKernel,
};

use crate::kernels::gemm::GemmTensors;

/// Target execution backend variant for 4-bit quantized matrix multiplication (`qmm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmmBackendVariant {
    /// Accelerated Vulkan cooperative matrix subgroup execution (`VK_KHR_cooperative_matrix`).
    VulkanCooperativeMatrix,
    /// Accelerated Apple Metal `simdgroup_matrix` execution (`VK_EXT_metal_objects`).
    MetalSimdgroupMatrix,
    /// Portable hand-tiled WebGPU/Vulkan compute shader fallback (`gemm_4bit.tmpl.wgsl`).
    HandTiledWgsl,
}

/// Checks whether `sg_size` is a supported subgroup width (`{16, 32, 64}`) for `VK_KHR_cooperative_matrix` QMM.
#[must_use]
pub const fn is_supported_coop_matrix_subgroup_size(sg_size: u32) -> bool {
    matches!(sg_size, 16 | 32 | 64)
}

/// Dynamically selects the preferred QMM execution backend variant based on hardware capabilities.
#[must_use]
pub const fn select_qmm_backend(caps: &DeviceCaps) -> QmmBackendVariant {
    if caps.has_cooperative_matrix()
        && caps.supports_f16
        && is_supported_coop_matrix_subgroup_size(caps.subgroup.subgroup_size)
    {
        QmmBackendVariant::VulkanCooperativeMatrix
    } else if caps.has_metal_objects() {
        QmmBackendVariant::MetalSimdgroupMatrix
    } else {
        QmmBackendVariant::HandTiledWgsl
    }
}

/// Cooperative matrix tile dimension along M (rows).
pub const COOP_MATRIX_TILE_M: usize = 16;
/// Cooperative matrix tile dimension along N (columns).
pub const COOP_MATRIX_TILE_N: usize = 16;
/// Cooperative matrix tile dimension along K (reduction).
pub const COOP_MATRIX_TILE_K: usize = 16;
/// Number of 4-bit nibbles packed into a single 32-bit integer word.
pub const NIBBLES_PER_U32: usize = 8;
/// Mask isolating a 4-bit nibble value.
pub const NIBBLE_MASK: u32 = 0x0F;
/// Bit width of a 4-bit integer nibble.
pub const BITS_PER_NIBBLE: usize = 4;
/// Default quantization group size for 4-bit affine QMM.
pub const DEFAULT_QMM_GROUP_SIZE: usize = 64;
/// Default subgroup workgroup size for cooperative matrix compute shaders.
pub const COOP_MATRIX_WORKGROUP_SIZE_X: u32 = 32;
/// Push constant byte size (`m`, `n`, `k`, `group_size` as `4 x u32`).
pub const COOP_MATRIX_PUSH_CONSTANT_BYTES: u32 = 16;

/// SPIR-V 32-bit binary magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V version 1.6 specification word (`0x00010600`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
/// SPIR-V generator identifier for the ferrisLM cooperative matrix compiler.
pub const SPIRV_GENERATOR_ID: u32 = 0x0014_0001;

/// SPIR-V opcode for `OpEntryPoint` (`15`).
pub const OP_ENTRY_POINT: u32 = 15;
/// SPIR-V opcode for `OpLoopMerge` (`246`).
pub const OP_LOOP_MERGE: u32 = 246;
/// SPIR-V opcode for `OpBranchConditional` (`250`).
pub const OP_BRANCH_CONDITIONAL: u32 = 250;
/// SPIR-V opcode for `OpTypeCooperativeMatrixKHR` (`4456`).
pub const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
/// SPIR-V opcode for `OpCooperativeMatrixLoadKHR` (`4457`).
pub const OP_COOPERATIVE_MATRIX_LOAD_KHR: u32 = 4457;
/// SPIR-V opcode for `OpCooperativeMatrixStoreKHR` (`4458`).
pub const OP_COOPERATIVE_MATRIX_STORE_KHR: u32 = 4458;
/// SPIR-V opcode for `OpCooperativeMatrixMulAddKHR` (`4459`).
pub const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u32 = 4459;

macro_rules! def_u32_consts {
    ( $( $name:ident = $val:expr ),+ $(,)? ) => { $( const $name: u32 = $val; )+ };
}

def_u32_consts! {
    OP_EXTENSION = 10, OP_MEMORY_MODEL = 14, OP_EXECUTION_MODE = 16, OP_CAPABILITY = 17, OP_TYPE_VOID = 19,
    OP_TYPE_BOOL = 20, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22, OP_TYPE_VECTOR = 23, OP_TYPE_ARRAY = 28,
    OP_TYPE_RUNTIME_ARRAY = 29, OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_TYPE_FUNCTION = 33, OP_CONSTANT = 43,
    OP_CONSTANT_NULL = 46, OP_FUNCTION = 54, OP_FUNCTION_END = 56, OP_VARIABLE = 59, OP_LOAD = 61, OP_STORE = 62,
    OP_ACCESS_CHAIN = 65, OP_DECORATE = 71, OP_MEMBER_DECORATE = 72, OP_COMPOSITE_EXTRACT = 81, OP_CONVERT_U_TO_F = 112, OP_F_CONVERT = 115,
    OP_I_ADD = 128, OP_F_ADD = 129, OP_I_MUL = 132, OP_F_MUL = 133, OP_U_DIV = 134, OP_U_MOD = 137,
    OP_LOGICAL_AND = 167, OP_U_LESS_THAN = 176, OP_SHIFT_RIGHT_LOGICAL = 194, OP_BITWISE_AND = 199, OP_CONTROL_BARRIER = 224,
    OP_PHI = 245, OP_SELECTION_MERGE = 247, OP_LABEL = 248, OP_BRANCH = 249, OP_RETURN = 253, SPIRV_ID_BOUND = 138,
    SPIRV_CAP_FLOAT16 = 9, SPIRV_CAP_VULKAN_MEMORY_MODEL = 5345, SPIRV_CAP_COOPERATIVE_MATRIX_KHR = 6022,
    SPIRV_MEM_MODEL_VULKAN = 3, SPIRV_EXEC_MODEL_GLCOMPUTE = 5, SPIRV_EXEC_MODE_LOCAL_SIZE = 17,
    SPIRV_DEC_BLOCK = 2, SPIRV_DEC_ARRAY_STRIDE = 6, SPIRV_DEC_BUILTIN = 11, SPIRV_DEC_NON_WRITABLE = 24,
    SPIRV_DEC_NON_READABLE = 25, SPIRV_DEC_BINDING = 33, SPIRV_DEC_DESCRIPTOR_SET = 34, SPIRV_DEC_OFFSET = 35,
    SPIRV_SC_INPUT = 1, SPIRV_SC_WORKGROUP = 4, SPIRV_SC_PUSH_CONSTANT = 9, SPIRV_SC_STORAGE_BUFFER = 12,
    SPIRV_REQUIRED_BINDING_MASK = 0b1_1111, SPIRV_REQUIRED_PUSH_MEMBER_MASK = 0b1111, SPIRV_REQUIRED_SECTION_FLAGS = 0x3FFF,
}

/// Provider identifier for [`CoopMatrixQmmProvider`].
pub const COOP_MATRIX_PROVIDER_ID: ProviderId = ProviderId::new("coop_matrix_qmm");
/// Canonical entry point name for cooperative matrix SPIR-V shaders.
pub const COOP_MATRIX_ENTRY_POINT: &str = "main";

const ERR_INVALID_DIMS: &str = "invalid or unaligned cooperative matrix dimensions or buffer sizes";
const ERR_UNSUPPORTED_KERNEL_ID: &str = "unsupported kernel id for CoopMatrixQmmProvider";
const ERR_COOP_MATRIX_UNSUPPORTED: &str =
    "VK_KHR_cooperative_matrix not supported on compute device";
const ERR_EXPECTED_SPIRV_SOURCE: &str = "CoopMatrixQmmProvider requires KernelSource::Spirv words";

const CLAIMED_KERNELS: [KernelId; 1] = [ID_QMM];
const NO_KERNELS: [KernelId; 0] = [];
const COOP_MATRIX_GEMM_BINDINGS: [gpu_compute::BindingType; 5] = [
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::StorageReadOnly,
    gpu_compute::BindingType::Storage,
];

/// GLSL shader source specification for `VK_KHR_cooperative_matrix` 4-bit affine GEMM.
pub const COOP_MATRIX_QMM_GLSL_SOURCE: &str = r"#version 450
#extension GL_KHR_cooperative_matrix : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_KHR_shader_subgroup_basic : enable
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform GemmPushConstants { uint m; uint n; uint k; uint group_size; } params;
layout(std430, set = 0, binding = 0) readonly buffer MatrixA { float a_data[]; };
layout(std430, set = 0, binding = 1) readonly buffer MatrixWq { uint w_q_data[]; };
layout(std430, set = 0, binding = 2) readonly buffer ScalesBuf { float scales_data[]; };
layout(std430, set = 0, binding = 3) readonly buffer BiasesBuf { float biases_data[]; };
layout(std430, set = 0, binding = 4) writeonly buffer MatrixC { float c_data[]; };
shared float16_t sh_a[16 * 16];
shared float16_t sh_b[16 * 16];
void main() {
    uint tile_row = gl_WorkGroupID.y * 16u, tile_col = gl_WorkGroupID.x * 16u;
    if (tile_row >= params.m || tile_col >= params.n) { return; }
    coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc =
        coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> mat_a;
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> mat_b;
    uint u32_per_row = params.k / 8u, groups_per_row = params.k / params.group_size;
    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        for (uint step = 0u; step < 8u; ++step) {
            uint idx = gl_LocalInvocationID.x + step * 32u;
            sh_a[idx] = float16_t(a_data[(tile_row + idx / 16u) * params.k + k_base + idx % 16u]);
            uint gk = k_base + idx / 16u, gn = tile_col + idx % 16u, g = gk / params.group_size;
            float s = scales_data[gn * groups_per_row + g], b = biases_data[gn * groups_per_row + g];
            uint nib = (w_q_data[gn * u32_per_row + gk / 8u] >> ((gk % 8u) * 4u)) & 0xFu;
            sh_b[idx] = float16_t(float(nib) * s + b);
        }
        barrier();
        coopMatLoad(mat_a, sh_a, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(mat_b, sh_b, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        acc = coopMatMulAdd(mat_a, mat_b, acc);
        barrier();
    }
    coopMatStore(acc, c_data, tile_row * params.n + tile_col, params.n, gl_CooperativeMatrixLayoutRowMajor);
}
";

pub(super) fn push_spv(words: &mut Vec<u32>, op: u32, args: &[u32]) {
    let wc = match u32::try_from(args.len().saturating_add(1)) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(
                op,
                arg_count = args.len(),
                error = %err,
                "SPIR-V instruction word count overflows u32"
            );
            1
        }
    };
    words.push((wc << 16) | (op & 0xFFFF));
    words.extend_from_slice(args);
}

macro_rules! emit_spv {
    ($w:expr; $( ($op:expr $(, $arg:expr)*) ),+ $(,)?) => {{
        $( push_spv($w, $op, &[$($arg),*]); )+
    }};
}

/// Builds a complete SPIR-V 1.6 binary word vector for `VK_KHR_cooperative_matrix` 4-bit QMM
/// parameterized by subgroup size `sg_size` (`16`, `32`, or `64`) (`L172.A.2`).
#[must_use]
pub fn build_coop_matrix_qmm_spirv_words(sg_size: u32) -> Vec<u32> {
    let coop_load_steps = match sg_size {
        16 => 16u32,
        32 => 8u32,
        64 => 4u32,
        _ => 0u32,
    };
    let mut w = Vec::with_capacity(516);
    w.extend([
        SPIRV_MAGIC,
        SPIRV_VERSION_1_6,
        SPIRV_GENERATOR_ID,
        SPIRV_ID_BOUND,
        0,
    ]);
    emit_spv!(&mut w;
        (OP_CAPABILITY, 1), (OP_CAPABILITY, SPIRV_CAP_FLOAT16), (OP_CAPABILITY, SPIRV_CAP_VULKAN_MEMORY_MODEL), (OP_CAPABILITY, SPIRV_CAP_COOPERATIVE_MATRIX_KHR),
        (OP_EXTENSION, u32::from_le_bytes(*b"SPV_"), u32::from_le_bytes(*b"KHR_"), u32::from_le_bytes(*b"coop"), u32::from_le_bytes(*b"erat"), u32::from_le_bytes(*b"ive_"), u32::from_le_bytes(*b"matr"), u32::from_le_bytes([b'i', b'x', 0, 0])),
        (OP_MEMORY_MODEL, 0, SPIRV_MEM_MODEL_VULKAN), (OP_ENTRY_POINT, SPIRV_EXEC_MODEL_GLCOMPUTE, 54, u32::from_le_bytes(*b"main"), 0, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53),
        (OP_EXECUTION_MODE, 54, SPIRV_EXEC_MODE_LOCAL_SIZE, sg_size, 1, 1),
        (OP_DECORATE, 44, SPIRV_DEC_BUILTIN, 26), (OP_DECORATE, 45, SPIRV_DEC_BUILTIN, 27), (OP_DECORATE, 24, SPIRV_DEC_ARRAY_STRIDE, 4), (OP_DECORATE, 25, SPIRV_DEC_ARRAY_STRIDE, 4),
        (OP_DECORATE, 31, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 31, 0, SPIRV_DEC_OFFSET, 0), (OP_MEMBER_DECORATE, 31, 1, SPIRV_DEC_OFFSET, 4), (OP_MEMBER_DECORATE, 31, 2, SPIRV_DEC_OFFSET, 8), (OP_MEMBER_DECORATE, 31, 3, SPIRV_DEC_OFFSET, 12),
        (OP_DECORATE, 26, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 26, 0, SPIRV_DEC_OFFSET, 0), (OP_DECORATE, 46, SPIRV_DEC_DESCRIPTOR_SET, 0), (OP_DECORATE, 46, SPIRV_DEC_BINDING, 0), (OP_DECORATE, 46, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 27, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 27, 0, SPIRV_DEC_OFFSET, 0), (OP_DECORATE, 47, SPIRV_DEC_DESCRIPTOR_SET, 0), (OP_DECORATE, 47, SPIRV_DEC_BINDING, 1), (OP_DECORATE, 47, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 28, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 28, 0, SPIRV_DEC_OFFSET, 0), (OP_DECORATE, 48, SPIRV_DEC_DESCRIPTOR_SET, 0), (OP_DECORATE, 48, SPIRV_DEC_BINDING, 2), (OP_DECORATE, 48, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 29, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 29, 0, SPIRV_DEC_OFFSET, 0), (OP_DECORATE, 49, SPIRV_DEC_DESCRIPTOR_SET, 0), (OP_DECORATE, 49, SPIRV_DEC_BINDING, 3), (OP_DECORATE, 49, SPIRV_DEC_NON_WRITABLE),
        (OP_DECORATE, 30, SPIRV_DEC_BLOCK), (OP_MEMBER_DECORATE, 30, 0, SPIRV_DEC_OFFSET, 0), (OP_DECORATE, 50, SPIRV_DEC_DESCRIPTOR_SET, 0), (OP_DECORATE, 50, SPIRV_DEC_BINDING, 4), (OP_DECORATE, 50, SPIRV_DEC_NON_READABLE),
        (OP_TYPE_VOID, 1), (OP_TYPE_FUNCTION, 2, 1), (OP_TYPE_BOOL, 3), (OP_TYPE_INT, 4, 32, 0), (OP_TYPE_FLOAT, 5, 16), (OP_TYPE_FLOAT, 6, 32), (OP_TYPE_VECTOR, 7, 4, 3),
        (OP_CONSTANT, 4, 8, 0), (OP_CONSTANT, 4, 9, 1), (OP_CONSTANT, 4, 10, 2), (OP_CONSTANT, 4, 11, 3), (OP_CONSTANT, 4, 12, 4), (OP_CONSTANT, 4, 13, 8), (OP_CONSTANT, 4, 14, NIBBLE_MASK), (OP_CONSTANT, 4, 15, 16), (OP_CONSTANT, 4, 16, sg_size), (OP_CONSTANT, 4, 17, 256), (OP_CONSTANT, 4, 18, 264), (OP_CONSTANT, 4, 137, coop_load_steps),
        (OP_TYPE_COOPERATIVE_MATRIX_KHR, 19, 5, 11, 15, 15, 8), (OP_TYPE_COOPERATIVE_MATRIX_KHR, 20, 5, 11, 15, 15, 9), (OP_TYPE_COOPERATIVE_MATRIX_KHR, 21, 6, 11, 15, 15, 10), (OP_CONSTANT_NULL, 21, 22), (OP_TYPE_ARRAY, 23, 5, 17), (OP_TYPE_RUNTIME_ARRAY, 24, 6), (OP_TYPE_RUNTIME_ARRAY, 25, 4),
        (OP_TYPE_STRUCT, 26, 24), (OP_TYPE_STRUCT, 27, 25), (OP_TYPE_STRUCT, 28, 24), (OP_TYPE_STRUCT, 29, 24), (OP_TYPE_STRUCT, 30, 24), (OP_TYPE_STRUCT, 31, 4, 4, 4, 4),
        (OP_TYPE_POINTER, 32, SPIRV_SC_INPUT, 7), (OP_TYPE_POINTER, 33, SPIRV_SC_STORAGE_BUFFER, 26), (OP_TYPE_POINTER, 34, SPIRV_SC_STORAGE_BUFFER, 27), (OP_TYPE_POINTER, 35, SPIRV_SC_STORAGE_BUFFER, 28), (OP_TYPE_POINTER, 36, SPIRV_SC_STORAGE_BUFFER, 29), (OP_TYPE_POINTER, 37, SPIRV_SC_STORAGE_BUFFER, 30),
        (OP_TYPE_POINTER, 38, SPIRV_SC_STORAGE_BUFFER, 6), (OP_TYPE_POINTER, 39, SPIRV_SC_STORAGE_BUFFER, 4), (OP_TYPE_POINTER, 40, SPIRV_SC_PUSH_CONSTANT, 31), (OP_TYPE_POINTER, 41, SPIRV_SC_PUSH_CONSTANT, 4), (OP_TYPE_POINTER, 42, SPIRV_SC_WORKGROUP, 23), (OP_TYPE_POINTER, 43, SPIRV_SC_WORKGROUP, 5),
        (OP_VARIABLE, 32, 44, SPIRV_SC_INPUT), (OP_VARIABLE, 32, 45, SPIRV_SC_INPUT), (OP_VARIABLE, 33, 46, SPIRV_SC_STORAGE_BUFFER), (OP_VARIABLE, 34, 47, SPIRV_SC_STORAGE_BUFFER), (OP_VARIABLE, 35, 48, SPIRV_SC_STORAGE_BUFFER), (OP_VARIABLE, 36, 49, SPIRV_SC_STORAGE_BUFFER), (OP_VARIABLE, 37, 50, SPIRV_SC_STORAGE_BUFFER), (OP_VARIABLE, 40, 51, SPIRV_SC_PUSH_CONSTANT), (OP_VARIABLE, 42, 52, SPIRV_SC_WORKGROUP), (OP_VARIABLE, 42, 53, SPIRV_SC_WORKGROUP),
        (OP_FUNCTION, 1, 54, 0, 2), (OP_LABEL, 55), (OP_LOAD, 7, 67, 44), (OP_COMPOSITE_EXTRACT, 4, 68, 67, 0), (OP_COMPOSITE_EXTRACT, 4, 69, 67, 1), (OP_LOAD, 7, 70, 45), (OP_COMPOSITE_EXTRACT, 4, 71, 70, 0),
        (OP_ACCESS_CHAIN, 41, 72, 51, 8), (OP_ACCESS_CHAIN, 41, 73, 51, 9), (OP_ACCESS_CHAIN, 41, 74, 51, 10), (OP_ACCESS_CHAIN, 41, 75, 51, 11), (OP_LOAD, 4, 76, 72), (OP_LOAD, 4, 77, 73), (OP_LOAD, 4, 78, 74), (OP_LOAD, 4, 79, 75),
        (OP_I_MUL, 4, 80, 69, 15), (OP_I_MUL, 4, 81, 68, 15), (OP_U_DIV, 4, 82, 78, 13), (OP_U_DIV, 4, 83, 78, 79), (OP_U_LESS_THAN, 3, 84, 80, 76), (OP_U_LESS_THAN, 3, 85, 81, 77), (OP_LOGICAL_AND, 3, 86, 84, 85), (OP_SELECTION_MERGE, 66, 0), (OP_BRANCH_CONDITIONAL, 86, 56, 66),
        (OP_LABEL, 56), (OP_BRANCH, 57), (OP_LABEL, 57), (OP_PHI, 4, 87, 8, 56, 90, 64), (OP_PHI, 21, 88, 22, 56, 91, 64), (OP_U_LESS_THAN, 3, 89, 87, 78), (OP_LOOP_MERGE, 65, 64, 0), (OP_BRANCH_CONDITIONAL, 89, 58, 65),
        (OP_LABEL, 58), (OP_BRANCH, 59), (OP_LABEL, 59), (OP_BRANCH, 60), (OP_LABEL, 60), (OP_PHI, 4, 92, 8, 59, 129, 62), (OP_U_LESS_THAN, 3, 93, 92, 137), (OP_LOOP_MERGE, 63, 62, 0), (OP_BRANCH_CONDITIONAL, 93, 61, 63),
        (OP_LABEL, 61), (OP_I_MUL, 4, 94, 92, 16), (OP_I_ADD, 4, 95, 71, 94), (OP_U_DIV, 4, 96, 95, 15), (OP_U_MOD, 4, 97, 95, 15), (OP_I_ADD, 4, 98, 80, 96), (OP_I_ADD, 4, 99, 87, 97), (OP_I_MUL, 4, 100, 98, 78), (OP_I_ADD, 4, 101, 100, 99),
        (OP_ACCESS_CHAIN, 38, 102, 46, 8, 101), (OP_LOAD, 6, 103, 102), (OP_F_CONVERT, 5, 104, 103), (OP_ACCESS_CHAIN, 43, 105, 52, 95), (OP_STORE, 105, 104),
        (OP_I_ADD, 4, 106, 87, 96), (OP_I_ADD, 4, 107, 81, 97), (OP_U_DIV, 4, 108, 106, 79), (OP_I_MUL, 4, 109, 107, 83), (OP_I_ADD, 4, 110, 109, 108), (OP_ACCESS_CHAIN, 38, 111, 48, 8, 110), (OP_LOAD, 6, 112, 111), (OP_ACCESS_CHAIN, 38, 113, 49, 8, 110), (OP_LOAD, 6, 114, 113),
        (OP_U_DIV, 4, 115, 106, 13), (OP_I_MUL, 4, 116, 107, 82), (OP_I_ADD, 4, 117, 116, 115), (OP_ACCESS_CHAIN, 39, 118, 47, 8, 117), (OP_LOAD, 4, 119, 118), (OP_U_MOD, 4, 120, 106, 13), (OP_I_MUL, 4, 121, 120, 12), (OP_SHIFT_RIGHT_LOGICAL, 4, 122, 119, 121), (OP_BITWISE_AND, 4, 123, 122, 14),
        (OP_CONVERT_U_TO_F, 6, 124, 123), (OP_F_MUL, 6, 125, 124, 112), (OP_F_ADD, 6, 126, 125, 114), (OP_F_CONVERT, 5, 127, 126), (OP_ACCESS_CHAIN, 43, 128, 53, 95), (OP_STORE, 128, 127), (OP_BRANCH, 62), (OP_LABEL, 62), (OP_I_ADD, 4, 129, 92, 9), (OP_BRANCH, 60),
        (OP_LABEL, 63), (OP_CONTROL_BARRIER, 10, 10, 18), (OP_ACCESS_CHAIN, 43, 130, 52, 8), (OP_ACCESS_CHAIN, 43, 131, 53, 8), (OP_COOPERATIVE_MATRIX_LOAD_KHR, 19, 132, 130, 8, 15), (OP_COOPERATIVE_MATRIX_LOAD_KHR, 20, 133, 131, 8, 15), (OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, 21, 91, 132, 133, 88), (OP_CONTROL_BARRIER, 10, 10, 18), (OP_BRANCH, 64),
        (OP_LABEL, 64), (OP_I_ADD, 4, 90, 87, 15), (OP_BRANCH, 57), (OP_LABEL, 65), (OP_I_MUL, 4, 134, 80, 77), (OP_I_ADD, 4, 135, 134, 81), (OP_ACCESS_CHAIN, 38, 136, 50, 8, 135), (OP_COOPERATIVE_MATRIX_STORE_KHR, 136, 88, 8, 77), (OP_BRANCH, 66), (OP_LABEL, 66), (OP_RETURN), (OP_FUNCTION_END),
    );
    w
}

/// Validates that `words` is a complete $K$-looping `VK_KHR_cooperative_matrix` SPIR-V 1.6 module
/// matching subgroup size `expected_sg_size` (`16`, `32`, or `64`) (`L172.A.2`).
///
/// # Errors
/// Returns a descriptive error string if `expected_sg_size` is unsupported or any required SPIR-V section is malformed.
pub fn validate_coop_matrix_spirv_words(
    words: &[u32],
    expected_sg_size: u32,
) -> std::result::Result<(), String> {
    if !is_supported_coop_matrix_subgroup_size(expected_sg_size) {
        return Err(format!(
            "unsupported cooperative matrix subgroup size {expected_sg_size} (expected 16, 32, or 64)"
        ));
    }
    let &[magic, version, _generator, bound, _schema, ref body @ ..] = words else {
        return Err("SPIR-V binary shorter than 5-word header".to_owned());
    };
    if magic != SPIRV_MAGIC || version != SPIRV_VERSION_1_6 || bound == 0 {
        return Err(format!(
            "invalid SPIR-V header: 0x{magic:08x}/0x{version:08x}/{bound}"
        ));
    }
    let bound_usize = usize::try_from(bound).map_err(|e| e.to_string())?;
    let mut const_vals = vec![None::<u32>; bound_usize];
    let (mut local_size, mut step_bound_id, mut step_stride_id) = (None, 0u32, 0u32);
    let (mut flags, mut bind_m, mut acc_m, mut push_m) = (0u32, 0u32, 0u32, 0u32);
    let (mut bind_vars, mut null_ids, mut load_ids) = ([0u32; 5], Vec::new(), Vec::new());
    let (mut f16_type_id, mut u32_zero_id, mut u32_one_id) = (0u32, 0u32, 0u32);
    let mut coop_ab_ok = 0u32;
    let (mut mma_ops, mut idx) = (None, 0usize);
    while let Some(&header) = body.get(idx) {
        let wc = usize::try_from(header >> 16)
            .map_err(|err| format!("SPIR-V wc overflow at {idx}: {err}"))?;
        let Some(inst) = body
            .get(idx..idx.saturating_add(wc))
            .filter(|s| !s.is_empty())
        else {
            return Err(format!("malformed SPIR-V instruction at {idx}"));
        };
        match (header & 0xFFFF, inst) {
            (OP_CAPABILITY, &[_, SPIRV_CAP_COOPERATIVE_MATRIX_KHR, ..]) => flags |= 1,
            (OP_CAPABILITY, &[_, SPIRV_CAP_VULKAN_MEMORY_MODEL, ..]) => flags |= 2048,
            (OP_EXTENSION, &[_, v, ..]) if wc >= 8 && v == u32::from_le_bytes(*b"SPV_") => {
                flags |= 2;
            }
            (OP_MEMORY_MODEL, &[_, 0, SPIRV_MEM_MODEL_VULKAN, ..]) => flags |= 4096,
            (OP_ENTRY_POINT, &[_, SPIRV_EXEC_MODEL_GLCOMPUTE, ..]) if wc >= 4 => flags |= 4,
            (OP_EXECUTION_MODE, &[_, _, SPIRV_EXEC_MODE_LOCAL_SIZE, lx, ly, lz, ..]) if wc >= 6 => {
                flags |= 8;
                local_size = Some((lx, ly, lz));
            }
            (OP_DECORATE, &[_, v, SPIRV_DEC_BINDING, bi, ..]) if bi < 5 => {
                let si = usize::try_from(bi).map_err(|e| e.to_string())?;
                if let Some(s) = bind_vars.get_mut(si) {
                    *s = v;
                    bind_m |= 1u32 << bi;
                }
            }
            (OP_MEMBER_DECORATE, &[_, _, mi, SPIRV_DEC_OFFSET, ..]) if mi < 4 => {
                push_m |= 1u32 << mi;
            }
            (OP_TYPE_FLOAT, &[_, id, 16, ..]) => f16_type_id = id,
            (OP_CONSTANT, &[_, _, id, val, ..]) => {
                if val == 0 && u32_zero_id == 0 {
                    u32_zero_id = id;
                }
                if val == 1 && u32_one_id == 0 {
                    u32_one_id = id;
                }
                match usize::try_from(id) {
                    Ok(cid) => {
                        if let Some(slot) = const_vals.get_mut(cid) {
                            *slot = Some(val);
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, id, "SPIR-V constant id overflowed usize");
                    }
                }
            }
            (OP_CONSTANT_NULL, &[_, _, id, ..]) => null_ids.push(id),
            (OP_U_LESS_THAN, &[_, _, 93, 92, bound_id, ..]) => step_bound_id = bound_id,
            (OP_I_MUL, &[_, _, 94, 92, stride_id, ..]) => step_stride_id = stride_id,
            (OP_ACCESS_CHAIN, &[_, _, _, base, ..]) => {
                for (bi, &v) in bind_vars.iter().enumerate() {
                    if v != 0 && base == v {
                        acc_m |= 1u32 << bi;
                    }
                }
            }
            (OP_TYPE_COOPERATIVE_MATRIX_KHR, &[_, _, comp, _, _, _, use_id, ..]) => {
                flags |= 16;
                if f16_type_id != 0
                    && comp == f16_type_id
                    && (use_id == u32_zero_id || use_id == u32_one_id)
                {
                    coop_ab_ok += 1;
                }
            }
            (OP_COOPERATIVE_MATRIX_LOAD_KHR, &[_, _, id, ..]) => {
                flags |= 32;
                load_ids.push(id);
            }
            (OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, &[_, _, _, a, b, ..]) => {
                flags |= 64;
                mma_ops = Some((a, b));
            }
            (OP_COOPERATIVE_MATRIX_STORE_KHR, _) => flags |= 128,
            (OP_FUNCTION_END, _) => flags |= 256,
            (OP_LOOP_MERGE, _) => flags |= 512,
            (OP_BRANCH_CONDITIONAL, _) => flags |= 1024,
            _ => {}
        }
        idx = idx.saturating_add(wc);
    }
    if coop_ab_ok == 2 {
        flags |= 8192;
    }
    if local_size != Some((expected_sg_size, 1, 1)) {
        return Err(format!(
            "LocalSize {local_size:?} does not match expected ({expected_sg_size}, 1, 1)"
        ));
    }
    let expected_steps = 256u32
        .checked_div(expected_sg_size)
        .ok_or_else(|| "expected_sg_size must be non-zero".to_owned())?;
    let lookup_const = |raw_id: u32| -> Option<u32> {
        match usize::try_from(raw_id) {
            Ok(i) => const_vals.get(i).copied().flatten(),
            Err(err) => {
                tracing::trace!(error = %err, raw_id, "SPIR-V constant id overflowed usize");
                None
            }
        }
    };
    let (bound_val, stride_val) = (lookup_const(step_bound_id), lookup_const(step_stride_id));
    if bound_val != Some(expected_steps) || stride_val != Some(expected_sg_size) {
        return Err(format!(
            "cooperative load loop mismatch: steps={bound_val:?} (expected {expected_steps}), stride={stride_val:?} (expected {expected_sg_size})"
        ));
    }
    if flags != SPIRV_REQUIRED_SECTION_FLAGS
        || bind_m != SPIRV_REQUIRED_BINDING_MASK
        || acc_m != SPIRV_REQUIRED_BINDING_MASK
        || push_m != SPIRV_REQUIRED_PUSH_MEMBER_MASK
    {
        return Err(format!(
            "incomplete SPIR-V (flags=0x{flags:03x}, bind=0b{bind_m:05b})"
        ));
    }
    let Some((ma, mb)) = mma_ops else {
        return Err("missing MMA operands".to_owned());
    };
    if null_ids.contains(&ma)
        || null_ids.contains(&mb)
        || !load_ids.contains(&ma)
        || !load_ids.contains(&mb)
    {
        return Err("MMA A/B operands must be non-null loaded cooperative matrices".to_owned());
    }
    Ok(())
}

fn validate_qmm_dims((m, n, k, gs): (usize, usize, usize, usize)) -> Result<(usize, usize)> {
    if m == 0
        || n == 0
        || k == 0
        || gs == 0
        || !k.is_multiple_of(COOP_MATRIX_TILE_K)
        || !k.is_multiple_of(gs)
    {
        return Err(Error::InvalidShape(format!(
            "{ERR_INVALID_DIMS}: ({m}, {n}, {k}, {gs})"
        )));
    }
    Ok((k.div_euclid(NIBBLES_PER_U32), k.div_euclid(gs)))
}

/// Executes deterministic host/reference 16x16x16 cooperative matrix subgroup tile accumulation for 4-bit GEMM.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions are zero, not tile-aligned, or buffer lengths mismatch.
pub fn execute_coop_matrix_tiled_qmm_4bit(
    activations: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    dims: (usize, usize, usize, usize),
    out_c: &mut [f32],
) -> Result<()> {
    let (rows_m, cols_n, depth_k, group_size) = dims;
    let (u32_per_row, groups_per_row) = validate_qmm_dims(dims)?;
    if activations.len() != rows_m.saturating_mul(depth_k)
        || w_q.len() != cols_n.saturating_mul(u32_per_row)
        || scales.len() != cols_n.saturating_mul(groups_per_row)
        || biases.len() != cols_n.saturating_mul(groups_per_row)
        || out_c.len() != rows_m.saturating_mul(cols_n)
    {
        return Err(Error::InvalidShape(ERR_INVALID_DIMS.to_owned()));
    }
    out_c.fill(0.0);
    for m_tile in (0..rows_m).step_by(COOP_MATRIX_TILE_M) {
        for n_tile in (0..cols_n).step_by(COOP_MATRIX_TILE_N) {
            let mut acc = [[0.0f32; COOP_MATRIX_TILE_N]; COOP_MATRIX_TILE_M];
            for k_tile in (0..depth_k).step_by(COOP_MATRIX_TILE_K) {
                for d_off in 0..COOP_MATRIX_TILE_K {
                    let gk = k_tile + d_off;
                    let (g_idx, w_off, shift) = (
                        gk.div_euclid(group_size),
                        gk.div_euclid(NIBBLES_PER_U32),
                        (gk % NIBBLES_PER_U32) * BITS_PER_NIBBLE,
                    );
                    for (c_off, col) in
                        (n_tile..(n_tile + COOP_MATRIX_TILE_N).min(cols_n)).enumerate()
                    {
                        let (sb_i, w_i) = (col * groups_per_row + g_idx, col * u32_per_row + w_off);
                        let (Some(&sc), Some(&bi), Some(&w)) =
                            (scales.get(sb_i), biases.get(sb_i), w_q.get(w_i))
                        else {
                            continue;
                        };
                        let nib = u8::try_from((w >> shift) & NIBBLE_MASK)
                            .map_err(|e| Error::InvalidShape(e.to_string()))?;
                        let bv = sc * f32::from(nib) + bi;
                        for (r_off, acc_row) in acc.iter_mut().enumerate() {
                            if m_tile + r_off < rows_m
                                && let Some(&av) = activations.get((m_tile + r_off) * depth_k + gk)
                                && let Some(cell) = acc_row.get_mut(c_off)
                            {
                                *cell += av * bv;
                            }
                        }
                    }
                }
            }
            for (r_off, acc_row) in acc.iter().enumerate() {
                if m_tile + r_off < rows_m {
                    for (c_off, &val) in acc_row.iter().enumerate() {
                        if n_tile + c_off < cols_n
                            && let Some(dst) =
                                out_c.get_mut((m_tile + r_off) * cols_n + n_tile + c_off)
                        {
                            *dst = val;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

const COOP_MATRIX_TILE_M_U32: u32 = 16;
const COOP_MATRIX_TILE_N_U32: u32 = 16;

fn prepare_coop_matrix_spirv_dispatch(
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(gpu_compute::Dispatch, [u32; 4])> {
    let sc_len = tensors.scales.numel();
    let g_row = if n > 0 && sc_len >= n && sc_len.is_multiple_of(n) {
        sc_len.div_euclid(n)
    } else {
        0
    };
    let gs = if g_row > 0 && k.is_multiple_of(g_row) {
        k.div_euclid(g_row)
    } else {
        0
    };
    let (w_row, _) = validate_qmm_dims((m, n, k, gs))?;
    if !m.is_multiple_of(COOP_MATRIX_TILE_M)
        || !n.is_multiple_of(COOP_MATRIX_TILE_N)
        || tensors.a.numel() < m.saturating_mul(k)
        || tensors.w_q.numel() < n.saturating_mul(w_row)
        || tensors.biases.numel() < sc_len
        || tensors.out_c.numel() < m.saturating_mul(n)
    {
        return Err(Error::InvalidShape(ERR_INVALID_DIMS.to_owned()));
    }
    let conv = |v: usize| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()));
    let params = [conv(m)?, conv(n)?, conv(k)?, conv(gs)?];
    let grid = gpu_compute::Dispatch::xy(
        gpu_compute::workgroups_for(params[1], COOP_MATRIX_TILE_N_U32),
        gpu_compute::workgroups_for(params[0], COOP_MATRIX_TILE_M_U32),
    );
    Ok((grid, params))
}

/// Records the SPIR-V `OpCooperativeMatrixMulAddKHR` 4-bit GEMM kernel onto `stream` without
/// allocating a temporary command buffer or blocking on host fence wait (`L180.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions are invalid or recording fails.
pub fn record_coop_matrix_spirv_gemm_4bit(
    stream: &mut gpu_compute::CommandStream,
    compiled: &dyn ComputeKernel,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid, params) = prepare_coop_matrix_spirv_dispatch(tensors, m, n, k)?;
    stream
        .dispatch_with(
            compiled,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
            ],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| crate::kernels::device_error(&e))
}

/// Compiles and dispatches the SPIR-V `OpCooperativeMatrixMulAddKHR` pipeline on `device` (`L172.A.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if hardware support is absent or execution fails.
pub fn dispatch_coop_matrix_spirv_gemm_4bit(
    device: &dyn ComputeDevice,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let compiled = CoopMatrixQmmProvider::new().compile_for_device(device)?;
    let (grid, params) = prepare_coop_matrix_spirv_dispatch(tensors, m, n, k)?;
    let mut rec = device
        .recorder()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let bufs = [
        tensors.a,
        tensors.w_q,
        tensors.scales,
        tensors.biases,
        tensors.out_c,
    ]
    .map(|t| gpu_compute::BufferRef::entire(t.buffer()));
    rec.dispatch(compiled.as_ref(), grid, &bufs, bytemuck::bytes_of(&params))
        .map_err(|e| Error::Compute(e.to_string()))?;
    rec.submit()
        .and_then(|mut s| s.wait())
        .map_err(|e| Error::Compute(e.to_string()))
}

fn can_use_coop_matrix_qmm(
    device: &dyn ComputeDevice,
    registry: &crate::registry::KernelRegistry,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    CoopMatrixQmmProvider::is_hardware_supported(device)
        && device.caps().supports_f16
        && tensors.proj_bias.is_none()
        && registry.has_kernel(ID_QMM.as_str())
        && m.is_multiple_of(COOP_MATRIX_TILE_M)
        && n.is_multiple_of(COOP_MATRIX_TILE_N)
        && k.is_multiple_of(COOP_MATRIX_TILE_K)
}

struct CachedCoopMatrixKernel {
    device: std::sync::Weak<dyn ComputeDevice>,
    sg_size: u32,
    kernel: Arc<dyn ComputeKernel>,
}

const ERR_COOP_CACHE_POISONED: &str = "coop_matrix_qmm kernel cache lock poisoned";

fn get_or_compile_coop_matrix_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedCoopMatrixKernel>>> =
        std::sync::OnceLock::new();
    let sg_size = device.caps().subgroup.subgroup_size;
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("{ERR_COOP_CACHE_POISONED}: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    if let Some(existing) = entries.iter().find_map(|entry| {
        (entry.sg_size == sg_size
            && entry
                .device
                .upgrade()
                .is_some_and(|live| Arc::ptr_eq(&live, device)))
        .then(|| Arc::clone(&entry.kernel))
    }) {
        return Ok(existing);
    }
    let compiled = CoopMatrixQmmProvider::new().compile_for_device(device.as_ref())?;
    entries.push(CachedCoopMatrixKernel {
        device: Arc::downgrade(device),
        sg_size,
        kernel: Arc::clone(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Records 4-bit QMM via `VK_KHR_cooperative_matrix` or fallback WGSL `gemm_4bit` directly onto
/// `stream` with zero temporary command buffers and zero `submit_and_wait` stalls (`L180.C`).
///
/// # Errors
/// Returns [`Error::Compute`] or [`Error::InvalidShape`] if dimension validation or recording fails.
pub fn record_coop_matrix_or_fallback_qmm(
    stream: &mut gpu_compute::CommandStream,
    registry: &crate::registry::KernelRegistry,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<QmmBackendVariant> {
    let device = registry.device.as_ref();
    if can_use_coop_matrix_qmm(device, registry, tensors, m, n, k) {
        let compiled = get_or_compile_coop_matrix_kernel(&registry.device)?;
        record_coop_matrix_spirv_gemm_4bit(stream, compiled.as_ref(), tensors, m, n, k)?;
        return Ok(QmmBackendVariant::VulkanCooperativeMatrix);
    }
    let gemm_kernel = if tensors.proj_bias.is_some() {
        &registry.gemm_4bit_bias
    } else {
        &registry.gemm_4bit
    };
    crate::kernels::gemm::record_gemm_gpu(stream, gemm_kernel.as_ref(), tensors, m, n, k)?;
    Ok(QmmBackendVariant::HandTiledWgsl)
}

/// Dispatches 4-bit QMM via `VK_KHR_cooperative_matrix` or falls back to WGSL `gemm_4bit`.
///
/// # Errors
/// Returns [`Error::Compute`] or [`Error::InvalidShape`] if kernel execution or dimension validation fails.
pub fn dispatch_coop_matrix_or_fallback_qmm(
    device: &dyn ComputeDevice,
    registry: &crate::registry::KernelRegistry,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<QmmBackendVariant> {
    if !std::ptr::addr_eq(device, registry.device.as_ref())
        && can_use_coop_matrix_qmm(device, registry, tensors, m, n, k)
    {
        dispatch_coop_matrix_spirv_gemm_4bit(device, tensors, m, n, k)?;
        return Ok(QmmBackendVariant::VulkanCooperativeMatrix);
    }
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(&registry.device))
        .map_err(|e| crate::kernels::device_error(&e))?;
    let variant = record_coop_matrix_or_fallback_qmm(&mut stream, registry, tensors, m, n, k)?;
    stream
        .submit_and_wait()
        .map_err(|e| crate::kernels::device_error(&e))?;
    Ok(variant)
}

/// Uploads tensors to `device`, dispatches 4-bit QMM on `device`, and reads back `out_c` (`L168.A.6` / `L172.A.2`).
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid or device buffer allocation/dispatch fails.
pub fn execute_coop_matrix_qmm_on_device(
    device: Arc<dyn ComputeDevice>,
    activations: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    dims: (usize, usize, usize, usize),
    out_c: &mut [f32],
) -> Result<QmmBackendVariant> {
    let (m, n, k, _) = dims;
    let (w_row, g_row) = validate_qmm_dims(dims)?;
    if device.as_any().is::<crate::CpuDevice>() && !device.caps().has_cooperative_matrix() {
        execute_coop_matrix_tiled_qmm_4bit(activations, w_q, scales, biases, dims, out_c)?;
        return Ok(QmmBackendVariant::HandTiledWgsl);
    }
    let reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&device))?;
    let mk = |sh: [usize; 2], s: &[f32]| {
        crate::tensor::GpuTensor::from_f32(Arc::clone(&device), flm_common::Shape::from(sh), s)
    };
    let (a_g, s_g, b_g) = (
        mk([m, k], activations)?,
        mk([n, g_row], scales)?,
        mk([n, g_row], biases)?,
    );
    let w_g = crate::tensor::GpuTensor::from_u32(
        Arc::clone(&device),
        flm_common::Shape::from([n, w_row]),
        w_q,
    )?;
    let out_g = crate::tensor::GpuTensor::alloc_f32(device, flm_common::Shape::from([m, n]))?;
    let tensors = GemmTensors {
        a: &a_g,
        w_q: &w_g,
        scales: &s_g,
        biases: &b_g,
        out_c: &out_g,
        proj_bias: None,
    };
    let variant =
        dispatch_coop_matrix_or_fallback_qmm(reg.device.as_ref(), &reg, &tensors, m, n, k)?;
    out_c.copy_from_slice(&out_g.read_f32()?);
    Ok(variant)
}

/// Compiled compute kernel handle produced by [`CoopMatrixQmmProvider`].
#[derive(Debug)]
pub struct CoopMatrixKernel {
    id: KernelId,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    spirv_words: Vec<u32>,
}

impl CoopMatrixKernel {
    /// Returns the validated SPIR-V 1.6 words of this cooperative matrix kernel.
    #[must_use]
    pub fn spirv_words(&self) -> &[u32] {
        &self.spirv_words
    }
    /// Returns the push constant size in bytes.
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }
}

impl ComputeKernel for CoopMatrixKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn id(&self) -> KernelId {
        self.id
    }
    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
}

fn compile_spirv_spec(
    id: KernelId,
    spec: &KernelSpec<'_>,
) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
    let KernelSource::Spirv {
        words,
        workgroup_size: ws,
        push_constant_size: pcs,
        ..
    } = &spec.source
    else {
        return Err(DeviceError::CompilationFailed {
            id,
            reason: ERR_EXPECTED_SPIRV_SOURCE.to_owned(),
        });
    };
    validate_coop_matrix_spirv_words(words, ws[0])
        .map_err(|reason| DeviceError::CompilationFailed { id, reason })?;
    Ok(Arc::new(CoopMatrixKernel {
        id,
        workgroup_size: *ws,
        push_constant_size: *pcs,
        spirv_words: (*words).to_vec(),
    }))
}

/// Kernel provider accelerating 4-bit QMM via `VK_KHR_cooperative_matrix`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoopMatrixQmmProvider;

impl CoopMatrixQmmProvider {
    /// Creates a new [`CoopMatrixQmmProvider`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
    /// Checks whether `device` natively supports cooperative matrix instructions (`VK_KHR_cooperative_matrix`)
    /// with `f16` storage/arithmetic (`supports_f16`) and a supported subgroup size (`16`, `32`, or `64`).
    #[must_use]
    pub fn is_hardware_supported(device: &dyn ComputeDevice) -> bool {
        let caps = device.caps();
        caps.has_cooperative_matrix()
            && caps.supports_f16
            && is_supported_coop_matrix_subgroup_size(caps.subgroup.subgroup_size)
    }
    /// Validates capability and compiles the SPIR-V cooperative matrix pipeline on `device` (`L172.A.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if `VK_KHR_cooperative_matrix` or subgroup size is unsupported or compilation fails.
    pub fn compile_for_device(&self, device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
        if !Self::is_hardware_supported(device) {
            return Err(Error::Compute(ERR_COOP_MATRIX_UNSUPPORTED.to_owned()));
        }
        let sg_size = device.caps().subgroup.subgroup_size;
        let words = build_coop_matrix_qmm_spirv_words(sg_size);
        let wg = [sg_size, 1, 1];
        let spec = KernelSpec::from_spirv(ID_QMM, &words, &COOP_MATRIX_GEMM_BINDINGS, wg)
            .with_entry_point(COOP_MATRIX_ENTRY_POINT)
            .with_push_constant_size(COOP_MATRIX_PUSH_CONSTANT_BYTES);
        debug_assert_eq!(
            self.compile(ID_QMM, &spec)
                .map_err(|e| Error::Compute(e.to_string()))?
                .id(),
            ID_QMM
        );
        device
            .compile(&spec)
            .map_err(|e| Error::Compute(e.to_string()))
    }
    /// Executes 4-bit QMM on `device` via [`execute_coop_matrix_qmm_on_device`] (`L168.A.6`).
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions are invalid or device execution fails.
    pub fn execute_on_device(
        &self,
        device: Arc<dyn ComputeDevice>,
        activations: &[f32],
        (w_q, scales, biases): (&[u32], &[f32], &[f32]),
        dims: (usize, usize, usize, usize),
        out_c: &mut [f32],
    ) -> Result<QmmBackendVariant> {
        execute_coop_matrix_qmm_on_device(device, activations, w_q, scales, biases, dims, out_c)
    }
}

impl KernelProvider for CoopMatrixQmmProvider {
    fn id(&self) -> ProviderId {
        COOP_MATRIX_PROVIDER_ID
    }
    fn claims(&self, caps: &DeviceCaps) -> &[KernelId] {
        if caps.has_cooperative_matrix()
            && caps.supports_f16
            && is_supported_coop_matrix_subgroup_size(caps.subgroup.subgroup_size)
        {
            &CLAIMED_KERNELS
        } else {
            &NO_KERNELS
        }
    }
    fn compile(
        &self,
        id: KernelId,
        spec: &KernelSpec<'_>,
    ) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        if id == ID_QMM {
            compile_spirv_spec(id, spec)
        } else {
            Err(DeviceError::CompilationFailed {
                id,
                reason: format!("{ERR_UNSUPPORTED_KERNEL_ID}: {id}"),
            })
        }
    }
}

/// Canonical kernel identifier for cooperative-matrix QMM (`L115.C.3`).
pub const ID_QMM: KernelId = KernelId::new("qmm_4bit");
/// Minimum batch token count (`M >= 8`) at which hardware matrix-core prefill is selected (`L115.C.3`).
pub const COOP_MAT_MIN_BATCH_M: usize = 8;

mod packed;
pub use packed::{
    COOP_MATRIX_ACCUM_FLAG_BIT, ID_QMM_PACKED, build_coop_matrix_qmm_packed_spirv_words,
    can_record_coop_matrix_packed, record_coop_matrix_packed_bindings,
    record_coop_matrix_separate_bindings, validate_coop_matrix_packed_spirv_words,
};

mod fast_paths;
pub use fast_paths::{
    CoopMatrixPrecision, GpuFamilyFastPath, HotKernelOp, ID_QMM_BF16_PACKED, KdaChunkFastStrategy,
    MlaPrefillFastStrategy, SPIRV_CAP_BFLOAT16_COOPMAT_KHR, SPIRV_CAP_BFLOAT16_TYPE_KHR,
    SPIRV_FP_ENCODING_BFLOAT16_KHR, build_coop_matrix_qmm_bf16_packed_spirv_words,
    expand_coop_matrix_glsl, record_coop_matrix_fast_packed_bindings,
    record_coop_matrix_fast_separate_bindings, resolve_hot_kernel_fast_path,
    select_coop_matrix_precision, select_kda_chunk_fast_strategy, select_mla_prefill_fast_strategy,
    supports_any_coop_matrix_fast_path, validate_coop_matrix_bf16_packed_spirv_words,
};

#[cfg(test)]
mod tests;
