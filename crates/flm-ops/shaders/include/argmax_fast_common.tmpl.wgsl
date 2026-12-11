/*! ---
name: argmax_fast_common
description: "Shared candidate tie-breaking and 256-lane subgroup/workgroup reduction helpers for two-stage fast argmax."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
--- */

var<workgroup> wg_val: array<f32, WORKGROUP_SIZE>;
var<workgroup> wg_idx: array<u32, WORKGROUP_SIZE>;

const NEG_INF: f32 = -3.402823466e+38;
const INVALID_IDX: u32 = 0xFFFFFFFFu;

fn is_nan_scalar(v: Scalar) -> bool {
    let u = bitcast<u32>(f32(v));
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}

fn prefers_candidate(cur_val: f32, cur_idx: u32, cand_val: f32, cand_idx: u32) -> bool {
    if (cand_idx == INVALID_IDX) {
        return false;
    }
    if (cur_idx == INVALID_IDX) {
        return true;
    }
    return (cand_val > cur_val) || ((cand_val == cur_val) && (cand_idx < cur_idx));
}

fn reduce_workgroup_argmax(tid: u32, sg_size: u32, best_val_in: f32, best_idx_in: u32) {
    if ((sg_size == 16u || sg_size == 32u || sg_size == 64u) && WORKGROUP_SIZE >= sg_size) {
        let warp_max = subgroupMax(best_val_in);
        let tie_idx = select(
            INVALID_IDX,
            best_idx_in,
            best_idx_in != INVALID_IDX && best_val_in == warp_max,
        );
        let warp_idx = subgroupMin(tie_idx);
        if ((tid & (sg_size - 1u)) == 0u) {
            let warp = tid / sg_size;
            wg_val[warp] = select(NEG_INF, warp_max, warp_idx != INVALID_IDX);
            wg_idx[warp] = warp_idx;
        }
        workgroupBarrier();
        if (tid == 0u) {
            let num_warps = WORKGROUP_SIZE / sg_size;
            var fv = wg_val[0u];
            var fi = wg_idx[0u];
            for (var w = 1u; w < num_warps; w += 1u) {
                if (prefers_candidate(fv, fi, wg_val[w], wg_idx[w])) {
                    fv = wg_val[w];
                    fi = wg_idx[w];
                }
            }
            wg_val[0u] = fv;
            wg_idx[0u] = fi;
        }
        return;
    }

    wg_val[tid] = best_val_in;
    wg_idx[tid] = best_idx_in;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (prefers_candidate(wg_val[tid], wg_idx[tid], wg_val[tid + s], wg_idx[tid + s])) {
                wg_val[tid] = wg_val[tid + s];
                wg_idx[tid] = wg_idx[tid + s];
            }
        }
        workgroupBarrier();
    }
}
