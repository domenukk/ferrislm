/*! ---
name: coop_matrix_qmm
description: "Vulkan VK_KHR_cooperative_matrix (FP16/BF16) 4-bit affine GEMM template (L188.K)."
types:
  - CoopScalar = enum(f16, bf16) := f16
params:
  - SUBGROUP_SIZE = u32 enum(16, 32, 64) := 32
  - PACKED_SB = bool := true
test-matrix:
  - { CoopScalar: f16, SUBGROUP_SIZE: 16, PACKED_SB: true }
  - { CoopScalar: f16, SUBGROUP_SIZE: 32, PACKED_SB: true }
  - { CoopScalar: f16, SUBGROUP_SIZE: 64, PACKED_SB: true }
  - { CoopScalar: bf16, SUBGROUP_SIZE: 16, PACKED_SB: true }
  - { CoopScalar: bf16, SUBGROUP_SIZE: 32, PACKED_SB: true }
  - { CoopScalar: bf16, SUBGROUP_SIZE: 64, PACKED_SB: true }
  - { CoopScalar: f16, SUBGROUP_SIZE: 32, PACKED_SB: false }
  - { CoopScalar: bf16, SUBGROUP_SIZE: 32, PACKED_SB: false }
--- */
#version 460
#extension GL_KHR_cooperative_matrix : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_KHR_shader_subgroup_basic : enable
//!match CoopScalar
//!case f16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
//!case bf16
#extension GL_EXT_bfloat16 : enable
//!endmatch

//!assert 256 % SUBGROUP_SIZE == 0 : "16x16 tile element count (256) must be divisible by SUBGROUP_SIZE"

layout(local_size_x = SUBGROUP_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform GemmPushConstants {
    uint m;
    uint n;
    uint k;
    uint group_size;
} params;

layout(std430, set = 0, binding = 0) readonly buffer MatrixA { float a_data[]; };
layout(std430, set = 0, binding = 1) readonly buffer MatrixWq { uint w_q_data[]; };
//!if PACKED_SB
layout(std430, set = 0, binding = 2) readonly buffer PackedSb { uint packed_sb[]; };
layout(std430, set = 0, binding = 3) buffer MatrixC { float c_data[]; };
//!else
layout(std430, set = 0, binding = 2) readonly buffer ScalesBuf { float scales_data[]; };
layout(std430, set = 0, binding = 3) readonly buffer BiasesBuf { float biases_data[]; };
layout(std430, set = 0, binding = 4) buffer MatrixC { float c_data[]; };
//!endif

shared CoopScalar sh_a[256];
shared CoopScalar sh_b[256];

const uint COOP_LOAD_STEPS = 256u / SUBGROUP_SIZE;

void main() {
    uint n_dim = params.n & 0x7FFFFFFFu;
    bool accum = (params.n & 0x80000000u) != 0u;
    uint tile_row = gl_WorkGroupID.y * 16u;
    uint tile_col = gl_WorkGroupID.x * 16u;
    if (tile_row >= params.m || tile_col >= n_dim) {
        return;
    }

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    if (accum) {
        coopMatLoad(acc, c_data, tile_row * n_dim + tile_col, n_dim, gl_CooperativeMatrixLayoutRowMajor);
    }

    coopmat<CoopScalar, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> mat_a;
    coopmat<CoopScalar, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> mat_b;

    uint u32_per_row = params.k / 8u;
    uint groups_per_row = params.k / params.group_size;

    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        for (uint step = 0u; step < COOP_LOAD_STEPS; ++step) {
            uint idx = gl_LocalInvocationID.x + step * SUBGROUP_SIZE;
            uint lr = idx / 16u;
            uint lc = idx % 16u;
            sh_a[idx] = CoopScalar(a_data[(tile_row + lr) * params.k + k_base + lc]);
            uint gk = k_base + lr;
            uint gn = tile_col + lc;
            uint g = gk / params.group_size;
//!if PACKED_SB
            uint sb = packed_sb[gn * groups_per_row + g];
            float s = uintBitsToFloat(sb << 16u);
            float b = uintBitsToFloat(sb & 0xFFFF0000u);
//!else
            float s = scales_data[gn * groups_per_row + g];
            float b = biases_data[gn * groups_per_row + g];
//!endif
            uint nib = (w_q_data[gn * u32_per_row + gk / 8u] >> ((gk % 8u) * 4u)) & 0xFu;
            sh_b[idx] = CoopScalar(float(nib) * s + b);
        }
        barrier();
        coopMatLoad(mat_a, sh_a, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(mat_b, sh_b, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        acc = coopMatMulAdd(mat_a, mat_b, acc);
        barrier();
    }

    coopMatStore(acc, c_data, tile_row * n_dim + tile_col, n_dim, gl_CooperativeMatrixLayoutRowMajor);
}
