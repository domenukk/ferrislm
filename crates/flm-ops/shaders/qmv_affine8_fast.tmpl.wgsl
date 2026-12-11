/*! ---
name: qmv_affine8_fast
description: "Multi-row zero-barrier subgroup-tiled 8-bit affine QMV fast path (4 subgroups/WG: 8 rows/WG on SG16 Mali-G710 under 32 VGPRs, 16 rows/WG on SG32/SG64 with 128-bit vec4<u32> loads, 4x hoisted scale/bias, and 4x register in_x reuse)."
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, SG16: true, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16 }
  - { WORKGROUP_SIZE: 128, SG16: false, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16 }
  - { WORKGROUP_SIZE: 64, SG16: true, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 8 }
  - { WORKGROUP_SIZE: 128, SG16: false, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 8 }
  - { WORKGROUP_SIZE: 64, SG16: true, QUANT_GROUP_SIZE: 128, WORDS_PER_GROUP: 32 }
  - { WORKGROUP_SIZE: 128, SG16: false, QUANT_GROUP_SIZE: 128, WORDS_PER_GROUP: 32 }
--- */

enable subgroups;

struct QmvAffine8Params {
    out_features: u32,
    in_features: u32,
}

var<push_constant> params: QmvAffine8Params;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> biases: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

const A8F_ROW_LANES: u32 = WORKGROUP_SIZE >> 2u;
const A8F_MAX_GRID_X: u32 = 65535u;
const A8F_OUT_MASK: u32 = 0x7FFFFFFFu;
const A8F_ACCUM_FLAG: u32 = 0x80000000u;

fn a8f_unpack_u8x4(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu),
        f32((packed >> 8u) & 0xFFu),
        f32((packed >> 16u) & 0xFFu),
        f32((packed >> 24u) & 0xFFu),
    );
}

fn a8f_load_x4_aligned(x_base: u32, col0: u32) -> vec4<f32> {
    let idx = x_base + col0;
    return vec4<f32>(in_x[idx], in_x[idx + 1u], in_x[idx + 2u], in_x[idx + 3u]);
}

fn a8f_load_x4_masked(x_base: u32, col0: u32, in_feat: u32) -> vec4<f32> {
    let x0 = select(0.0, in_x[x_base + col0], col0 < in_feat);
    let x1 = select(0.0, in_x[x_base + col0 + 1u], col0 + 1u < in_feat);
    let x2 = select(0.0, in_x[x_base + col0 + 2u], col0 + 2u < in_feat);
    let x3 = select(0.0, in_x[x_base + col0 + 3u], col0 + 3u < in_feat);
    return vec4<f32>(x0, x1, x2, x3);
}

fn a8f_row_word(row_u32: u32, row_sb: u32, w_idx: u32, g: u32, x4: vec4<f32>, x_sum: f32) -> f32 {
    let q_dot = dot(a8f_unpack_u8x4(w_q[row_u32 + w_idx]), x4);
    return fma(scales[row_sb + g], q_dot, biases[row_sb + g] * x_sum);
}

//!if !SG16
fn a8f_row_w4(
    row_u32: u32,
    row_sb: u32,
    w_base: u32,
    g: u32,
    x0: vec4<f32>,
    x1: vec4<f32>,
    x2: vec4<f32>,
    x3: vec4<f32>,
    x_sum16: f32,
) -> f32 {
    let base = row_u32 + w_base;
    let q01 = dot(a8f_unpack_u8x4(w_q[base]), x0) + dot(a8f_unpack_u8x4(w_q[base + 1u]), x1);
    let q23 = dot(a8f_unpack_u8x4(w_q[base + 2u]), x2) + dot(a8f_unpack_u8x4(w_q[base + 3u]), x3);
    let q_sum = q01 + q23;
    return fma(scales[row_sb + g], q_sum, biases[row_sb + g] * x_sum16);
}
//!endif

/// Guarded intra-subgroup butterfly (`offset < sg_size` safe on SG16, SG32, SG64, and MoltenVK).
fn a8f_reduce_row(val: f32, sg_size: u32) -> f32 {
    var s = val;
//!if !SG16
    if (16u < sg_size) {
        s = s + subgroupShuffleXor(s, 16u);
    }
//!endif
    if (8u < sg_size) {
        s = s + subgroupShuffleXor(s, 8u);
    }
    if (4u < sg_size) {
        s = s + subgroupShuffleXor(s, 4u);
    }
    if (2u < sg_size) {
        s = s + subgroupShuffleXor(s, 2u);
    }
    if (1u < sg_size) {
        s = s + subgroupShuffleXor(s, 1u);
    }
    return s;
}

fn a8f_store_row(row: u32, val: f32, accumulate: bool) {
    if (accumulate) {
        out_y[row] = out_y[row] + val;
    } else {
        out_y[row] = val;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn qmv_affine8_fast_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let wg_linear = wid.x + wid.y * A8F_MAX_GRID_X;
    let unit_id = tid / A8F_ROW_LANES;
    let lane = tid & (A8F_ROW_LANES - 1u);
    let in_feat = params.in_features;
    let out_feat = params.out_features & A8F_OUT_MASK;
    let accumulate = (params.out_features & A8F_ACCUM_FLAG) != 0u;
    let batch_row = wid.z;
    let x_base = batch_row * in_feat;
    let y_base = batch_row * out_feat;
    let u32_per_row = (in_feat + 3u) >> 2u;
    let num_groups = (in_feat + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE;

//!if SG16
    // ARM Mali Valhall (SG16, 64-byte cache line, 32-VGPR full-occupancy ceiling): 4 subgroups x
    // 2 rows = 8 rows/WG with strictly one vec4<f32> live at a time (zero register spills, 0 barriers).
    let row0 = (wg_linear * 4u + unit_id) * 2u;
    let valid0 = row0 < out_feat;
    let valid1 = (row0 + 1u) < out_feat;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (valid0) {
        let r0_u32 = row0 * u32_per_row;
        let r0_sb = row0 * num_groups;
        let aligned4 = (in_feat & 3u) == 0u;
        for (var w_idx = lane; w_idx < u32_per_row; w_idx = w_idx + A8F_ROW_LANES) {
            let g = w_idx / WORDS_PER_GROUP;
            let col0 = w_idx << 2u;
            var x4: vec4<f32>;
            if (aligned4) {
                x4 = a8f_load_x4_aligned(x_base, col0);
            } else {
                x4 = a8f_load_x4_masked(x_base, col0, in_feat);
            }
            let x_sum = (x4.x + x4.y) + (x4.z + x4.w);
            acc0 = acc0 + a8f_row_word(r0_u32, r0_sb, w_idx, g, x4, x_sum);
            if (valid1) {
                acc1 = acc1 + a8f_row_word(r0_u32 + u32_per_row, r0_sb + num_groups, w_idx, g, x4, x_sum);
            }
        }
    }
    acc0 = a8f_reduce_row(acc0, sg_size);
    acc1 = a8f_reduce_row(acc1, sg_size);
    if (lane == 0u) {
        if (valid0) {
            a8f_store_row(y_base + row0, acc0, accumulate);
        }
        if (valid1) {
            a8f_store_row(y_base + row0 + 1u, acc1, accumulate);
        }
    }
//!else
    // SG32 / SG64 (RDNA, NVIDIA, Apple, Adreno): 4 32-lane units x 4 rows = 16 rows/WG with
    // 128-bit 4-word weight strips, 4x hoisted scale/bias, 4x register in_x reuse, and 0 barriers.
    let row0 = (wg_linear * 4u + unit_id) * 4u;
    let valid0 = row0 < out_feat;
    let valid1 = (row0 + 1u) < out_feat;
    let valid2 = (row0 + 2u) < out_feat;
    let valid3 = (row0 + 3u) < out_feat;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (valid0) {
        let r0_u32 = row0 * u32_per_row;
        let r0_sb = row0 * num_groups;
        let use_vec4_strip = (WORDS_PER_GROUP >= 4u) && ((in_feat & 15u) == 0u);
        if (use_vec4_strip) {
            let total_v4 = u32_per_row >> 2u;
            let v4_per_group = WORDS_PER_GROUP >> 2u;
            for (var v4 = lane; v4 < total_v4; v4 = v4 + A8F_ROW_LANES) {
                let g = v4 / v4_per_group;
                let w_base = v4 << 2u;
                let col0 = w_base << 2u;
                let x0 = a8f_load_x4_aligned(x_base, col0);
                let x1 = a8f_load_x4_aligned(x_base, col0 + 4u);
                let x2 = a8f_load_x4_aligned(x_base, col0 + 8u);
                let x3 = a8f_load_x4_aligned(x_base, col0 + 12u);
                let sum4 = (x0 + x1) + (x2 + x3);
                let x_sum16 = (sum4.x + sum4.y) + (sum4.z + sum4.w);
                acc0 = acc0 + a8f_row_w4(r0_u32, r0_sb, w_base, g, x0, x1, x2, x3, x_sum16);
                if (valid1) {
                    acc1 = acc1 + a8f_row_w4(
                        r0_u32 + u32_per_row,
                        r0_sb + num_groups,
                        w_base,
                        g,
                        x0,
                        x1,
                        x2,
                        x3,
                        x_sum16,
                    );
                }
                if (valid2) {
                    acc2 = acc2 + a8f_row_w4(
                        r0_u32 + 2u * u32_per_row,
                        r0_sb + 2u * num_groups,
                        w_base,
                        g,
                        x0,
                        x1,
                        x2,
                        x3,
                        x_sum16,
                    );
                }
                if (valid3) {
                    acc3 = acc3 + a8f_row_w4(
                        r0_u32 + 3u * u32_per_row,
                        r0_sb + 3u * num_groups,
                        w_base,
                        g,
                        x0,
                        x1,
                        x2,
                        x3,
                        x_sum16,
                    );
                }
            }
        } else {
            let aligned4 = (in_feat & 3u) == 0u;
            for (var w_idx = lane; w_idx < u32_per_row; w_idx = w_idx + A8F_ROW_LANES) {
                let g = w_idx / WORDS_PER_GROUP;
                let col0 = w_idx << 2u;
                var x4: vec4<f32>;
                if (aligned4) {
                    x4 = a8f_load_x4_aligned(x_base, col0);
                } else {
                    x4 = a8f_load_x4_masked(x_base, col0, in_feat);
                }
                let x_sum = (x4.x + x4.y) + (x4.z + x4.w);
                acc0 = acc0 + a8f_row_word(r0_u32, r0_sb, w_idx, g, x4, x_sum);
                if (valid1) {
                    acc1 = acc1 + a8f_row_word(
                        r0_u32 + u32_per_row,
                        r0_sb + num_groups,
                        w_idx,
                        g,
                        x4,
                        x_sum,
                    );
                }
                if (valid2) {
                    acc2 = acc2 + a8f_row_word(
                        r0_u32 + 2u * u32_per_row,
                        r0_sb + 2u * num_groups,
                        w_idx,
                        g,
                        x4,
                        x_sum,
                    );
                }
                if (valid3) {
                    acc3 = acc3 + a8f_row_word(
                        r0_u32 + 3u * u32_per_row,
                        r0_sb + 3u * num_groups,
                        w_idx,
                        g,
                        x4,
                        x_sum,
                    );
                }
            }
        }
    }
    acc0 = a8f_reduce_row(acc0, sg_size);
    acc1 = a8f_reduce_row(acc1, sg_size);
    acc2 = a8f_reduce_row(acc2, sg_size);
    acc3 = a8f_reduce_row(acc3, sg_size);
    if (lane == 0u) {
        if (valid0) {
            a8f_store_row(y_base + row0, acc0, accumulate);
        }
        if (valid1) {
            a8f_store_row(y_base + row0 + 1u, acc1, accumulate);
        }
        if (valid2) {
            a8f_store_row(y_base + row0 + 2u, acc2, accumulate);
        }
        if (valid3) {
            a8f_store_row(y_base + row0 + 3u, acc3, accumulate);
        }
    }
//!endif
}
