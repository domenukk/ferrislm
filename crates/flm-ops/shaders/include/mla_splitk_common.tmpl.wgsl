/*! ---
name: mla_splitk_common
description: "Shared TILE_KV portable dot-product reduction and online softmax tile update helpers for MLA split-K decode kernels."
params:
  - WORKGROUP_SIZE = u32
--- */

const NEG_INF: f32 = -1e30;
const TILE_KV: u32 = 8u;
const SH_DOTS_LEN: u32 = TILE_KV * WORKGROUP_SIZE;
const PORTABLE_LANES_PER_TOK: u32 = 16u;
const PORTABLE_ELEMS_PER_LANE: u32 = WORKGROUP_SIZE / PORTABLE_LANES_PER_TOK;

fn mla_splitk_reduce_tile_dots_portable(
    tid: u32,
    tile_len: u32,
    score_base: u32,
    scale_attn: f32,
) {
    let r_j = tid / PORTABLE_LANES_PER_TOK;
    let r_lane = tid % PORTABLE_LANES_PER_TOK;
    var lane_sum = 0.0f;
    if (r_j < tile_len) {
        let base = r_j * WORKGROUP_SIZE + r_lane * PORTABLE_ELEMS_PER_LANE;
        for (var k = 0u; k < PORTABLE_ELEMS_PER_LANE; k = k + 1u) {
            lane_sum = lane_sum + sh_sg_dots[base + k];
        }
    }
    workgroupBarrier();
    sh_sg_dots[tid] = lane_sum;
    workgroupBarrier();
    if (tid < tile_len) {
        let base = tid * PORTABLE_LANES_PER_TOK;
        var total = 0.0f;
        for (var k = 0u; k < PORTABLE_LANES_PER_TOK; k = k + 1u) {
            total = total + sh_sg_dots[base + k];
        }
        sh_scores[score_base + tid] = total * scale_attn;
    }
    workgroupBarrier();
}

fn mla_splitk_softmax_tile_weights(
    score_base: u32,
    tile_len: u32,
    old_m: f32,
    old_l: f32,
) -> vec3<f32> {
    var tile_m = NEG_INF;
    for (var j = 0u; j < tile_len; j = j + 1u) {
        tile_m = max(tile_m, sh_scores[score_base + j]);
    }
    let new_m = max(old_m, tile_m);
    var alpha = 0.0f;
    if (old_m > NEG_INF) {
        alpha = exp(old_m - new_m);
    }
    var tile_l = 0.0f;
    for (var j = 0u; j < tile_len; j = j + 1u) {
        let w = exp(sh_scores[score_base + j] - new_m);
        sh_scores[score_base + j] = w;
        tile_l = tile_l + w;
    }
    return vec3<f32>(new_m, old_l * alpha + tile_l, alpha);
}
