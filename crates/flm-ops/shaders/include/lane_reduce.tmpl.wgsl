/*! ---
name: lane_reduce
description: "One-value-per-lane sum, with a portable fallback. Extracted from qmv, gather_qmv and swiglu_down_proj, which each carried an identical copy of the subgroup/shared-memory pair and differed only in the name of the workgroup scratch array and in how the winning lane indexed its output. The `SUBGROUP_ARITHMETIC` branch is selected from queried device capabilities, never from a target triple (AGENTS.md Golden Rule 19(c)); both branches are covered by the same parity test."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!if SUBGROUP
/// Sums one value per lane and returns the total.
///
/// The result is only guaranteed on `lane_id == 0`, which is the only lane that writes
/// in every caller.
fn lane_reduce_sum(value: Scalar, lane_id: u32) -> Scalar {
    return subgroupAdd(value);
}
//!else
var<workgroup> wg_lane_reduce: array<Scalar, WORKGROUP_SIZE>;

/// Sums one value per thread across the workgroup and returns the total.
fn lane_reduce_sum(value: Scalar, tid: u32) -> Scalar {
    wg_lane_reduce[tid] = value;
    workgroupBarrier();
    for (var s = WORKGROUP_SIZE / 2u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_lane_reduce[tid] += wg_lane_reduce[tid + s];
        }
        workgroupBarrier();
    }
    return wg_lane_reduce[0];
}
//!endif
