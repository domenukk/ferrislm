/*! ---
name: quantize_q8_1
description: "Quantizes an f32 activation vector into packed BlockQ8_1 records (8 u32 of i8x4 + f32 d + f32 sum = 10 u32 words per 32 elements) (L110.A.2)"
params:
  - WORKGROUP_SIZE = u32
  - BLOCK_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, BLOCK_SIZE: 32 }
--- */

struct QuantizeQ8_1Params {
    num_elements: u32,
    num_blocks: u32,
}

var<push_constant> params: QuantizeQ8_1Params;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_q8: array<u32>;

const Q8_WORDS_PER_BLOCK: u32 = 10u;
const Q8_MAX_INT: f32 = 127.0;
const Q8_INV_MAX_INT: f32 = 0.007874015748031496;

fn round_away_from_zero(val: f32) -> f32 {
    return select(ceil(val - 0.5), floor(val + 0.5), val >= 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn quantize_q8_1_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let blk_idx = wid.x * WORKGROUP_SIZE + lid.x;
    if (blk_idx >= params.num_blocks) {
        return;
    }

    let col_base = blk_idx * BLOCK_SIZE;
    var max_abs: f32 = 0.0;

    for (var i: u32 = 0u; i < BLOCK_SIZE; i = i + 1u) {
        let col = col_base + i;
        if (col < params.num_elements) {
            let a = abs(in_x[col]);
            if (a > max_abs) {
                max_abs = a;
            }
        }
    }

    var d: f32 = 0.0;
    var inv_d: f32 = 0.0;
    if (max_abs > 0.0) {
        d = max_abs * Q8_INV_MAX_INT;
        inv_d = Q8_MAX_INT / max_abs;
    }

    let out_base = blk_idx * Q8_WORDS_PER_BLOCK;
    var sum_q: i32 = 0;

    for (var w: u32 = 0u; w < 8u; w = w + 1u) {
        var packed: u32 = 0u;
        let elem_base = col_base + w * 4u;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let col = elem_base + k;
            var q: i32 = 0;
            if (col < params.num_elements && max_abs > 0.0) {
                let v = in_x[col];
                let scaled = v * inv_d;
                let rounded = round_away_from_zero(scaled);
                q = clamp(i32(rounded), -127, 127);
            }
            sum_q = sum_q + q;
            let byte_u32 = u32(q) & 0xFFu;
            packed = packed | (byte_u32 << (k * 8u));
        }
        out_q8[out_base + w] = packed;
    }

    let sum_f32 = d * f32(sum_q);
    out_q8[out_base + 8u] = bitcast<u32>(d);
    out_q8[out_base + 9u] = bitcast<u32>(sum_f32);
}
