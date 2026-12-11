/*! ---
name: qmv
description: "Quantized 4-bit matrix-vector multiplication for ferrisLM (MLX affine format) Computes y = x @ W^T for 1 token"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - SUBGROUP = bool
  - WITH_BIAS = bool
  - ENABLE_LORA_EPILOGUE = bool
  - LORA_RANK = u32
  - USE_Q8_1_ACTIVATION = bool
  - HAS_PACKED_DOT4 = bool
  - USE_TEXEL_BUFFER = bool
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false, PACKED_SB: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, WITH_BIAS: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 32, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 32, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f16, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, WITH_BIAS: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: true, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 4, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: true, HAS_PACKED_DOT4: true, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 4, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: true, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 4, SUBGROUP: false, WITH_BIAS: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, USE_TEXEL_BUFFER: true }
--- */


//!if !USE_Q8_1_ACTIVATION
//!include "./include/quant4_in_x.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!endif
//!if ENABLE_LORA_EPILOGUE
//!include "./include/lora_epilogue.tmpl.wgsl" with LORA_RANK = LORA_RANK
//!endif

struct QmvParams {
    out_features: u32,
    in_features: u32,
//!if ENABLE_LORA_EPILOGUE
    lora_scale: f32,
    lora_offset: u32,
//!endif
}

var<push_constant> params: QmvParams;

//!if USE_Q8_1_ACTIVATION
@group(0) @binding(0) var<storage, read> in_q8: array<u32>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
//!endif
//!if USE_TEXEL_BUFFER
@group(0) @binding(1) var w_q_tex: texture_1d<u32>;
//!else
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
//!endif
//!if PACKED_SB
@group(0) @binding(2) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;
//!if USE_Q8_1_ACTIVATION
@group(0) @binding(4) var<storage, read_write> out_i32: array<i32>;
//!else
//!if WITH_BIAS
@group(0) @binding(4) var<storage, read> proj_bias: array<Scalar>;
//!else
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(4) var<storage, read> proj_bias: array<Scalar>;
//!endif
//!endif
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(5) var<storage, read> lora_z: array<f32>;
@group(0) @binding(6) var<storage, read> lora_b: array<Scalar>;
//!endif
//!endif
//!else
@group(0) @binding(2) var<storage, read> scales: array<Scalar>;
@group(0) @binding(3) var<storage, read> biases: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!if USE_Q8_1_ACTIVATION
@group(0) @binding(5) var<storage, read_write> out_i32: array<i32>;
//!else
//!if WITH_BIAS
@group(0) @binding(5) var<storage, read> proj_bias: array<Scalar>;
//!else
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(5) var<storage, read> proj_bias: array<Scalar>;
//!endif
//!endif
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(6) var<storage, read> lora_z: array<f32>;
@group(0) @binding(7) var<storage, read> lora_b: array<Scalar>;
//!endif
//!endif
//!endif

//!if !USE_Q8_1_ACTIVATION
fn load_act8(col: u32) -> Act8 {
    return q4_load_x8(col);
}
//!endif

//!include "./include/qgemv_row_prologue.tmpl.wgsl" with QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, CODES_PER_WORD = NIBBLES_PER_WORD
//!include "./include/qgemv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP, SUBGROUP = SUBGROUP, IS_MOE = false, USE_Q8_1_ACTIVATION = USE_Q8_1_ACTIVATION, HAS_PACKED_DOT4 = HAS_PACKED_DOT4, USE_TEXEL_BUFFER = USE_TEXEL_BUFFER, PACKED_SB = PACKED_SB
//!if !USE_Q8_1_ACTIVATION && !WITH_BIAS && !ENABLE_LORA_EPILOGUE && !USE_TEXEL_BUFFER && SUBGROUP && WORKGROUP_SIZE == 128 && WORDS_PER_GROUP == 8
//!include "./include/qmv_2row_fast.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmv_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
//!if !USE_Q8_1_ACTIVATION && !WITH_BIAS && !ENABLE_LORA_EPILOGUE && !USE_TEXEL_BUFFER && SUBGROUP && WORKGROUP_SIZE == 128 && WORDS_PER_GROUP == 8
    run_qmv_2row_fast(wid, lid, sg_size);
    return;
//!else
    let row = evaluate_qgemv_row(wid, lid);

//!if USE_Q8_1_ACTIVATION
    let red = qgemv_reduce_dense_row_q8_1(row.out_row, row.num_groups, row.u32_per_row, row.tid);
    if (row.tid == 0u && row.valid_row) {
        out_y[row.out_row] = Scalar(red.f32_sum);
        out_i32[row.out_row] = red.i32_sum;
    }
//!else
//!if SUBGROUP
    let total = qgemv_reduce_dense_row(row.out_row, row.num_groups, row.u32_per_row, row.tid, lane_id, sg_size);
//!else
    let total = qgemv_reduce_dense_row(row.out_row, row.num_groups, row.u32_per_row, row.tid);
//!endif

    if (row.tid == 0u && row.valid_row) {
        var final_val = f32(total);
//!if WITH_BIAS
        final_val = final_val + f32(proj_bias[row.out_row]);
//!else
//!if ENABLE_LORA_EPILOGUE
        let _unused_bias_len = arrayLength(&proj_bias);
//!endif
//!endif
//!if ENABLE_LORA_EPILOGUE
        final_val = lora_epilogue(row.out_row, final_val);
//!endif
        if ((params.out_features & 0x80000000u) != 0u) {
            final_val = final_val + f32(out_y[row.out_row]);
        }
        out_y[row.out_row] = Scalar(final_val);
    }
//!endif
//!endif
}
