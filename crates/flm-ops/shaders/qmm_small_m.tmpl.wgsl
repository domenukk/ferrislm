/*! ---
name: qmm_small_m
description: "Regime A small-batch (M in 2..=8) quantized 4-bit matrix-matrix multiplication with register-array accumulation (L75.I.1)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - MAX_M = u32
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 8 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 8 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, PACKED_SB: true }
  - { Scalar: f16, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, PACKED_SB: true }
--- */

//!include "./include/qmm_small_m_core.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, MAX_M = MAX_M, IS_MOE = false, USE_Q8_1_ACTIVATION = false, HAS_PACKED_DOT4 = false, PACKED_SB = PACKED_SB

struct QmmSmallMParams {
    m_tokens: u32,
    out_features: u32,
    in_features: u32,
    _pad: u32,
}

var<push_constant> params: QmmSmallMParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(2) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;
//!else
@group(0) @binding(2) var<storage, read> scales: array<Scalar>;
@group(0) @binding(3) var<storage, read> biases: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmm_small_m_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let out_row = wid.x + wid.y * 65535u;
    if (out_row >= params.out_features) {
        return;
    }

    let tid = lid.x;
    let m_count = min(params.m_tokens, MAX_M);
    small_m_stage_row_partials(out_row, tid, m_count);
    workgroupBarrier();

    if (tid == 0u) {
        for (var m = 0u; m < m_count; m = m + 1u) {
            out_y[m * params.out_features + out_row] = Scalar(small_m_token_sum(m));
        }
    }
}
