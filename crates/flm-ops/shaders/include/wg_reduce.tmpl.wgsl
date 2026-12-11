/*! ---
name: wg_reduce
description: "Two-stage workgroup sum and max reductions for ferrisLM. wg_reduce_sum, wg_reduce_sum_f32, and wg_reduce_max_f32 are free of bindings and may be used on their own."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!if SUBGROUP
/// Per-subgroup partial sums.
///
/// Sized to the full workgroup rather than a guessed constant: with a subgroup size of
/// one -- which the spec permits and which no amount of Apple-specific knowledge rules
/// out on other vendors -- there are exactly `WORKGROUP_SIZE` subgroups. The
/// previous hand-written `64` silently under-allocated below a subgroup size of four.
var<workgroup> wg_subgroup_acc: array<Scalar, WORKGROUP_SIZE>;

/// Sums `value` across the whole workgroup and broadcasts the total to every thread.
///
/// Safe to call more than once per dispatch: the leading barrier guarantees that every
/// thread has finished reading the previous result before the scratch is overwritten.
fn wg_reduce_sum(value: Scalar, tid: u32, lane_id: u32, sg_size: u32) -> Scalar {
    let sg_sum = subgroupAdd(value);
    if (sg_size >= WORKGROUP_SIZE) {
        return sg_sum;
    }
    let sg_id = tid / sg_size;

    workgroupBarrier();
    if (lane_id == 0u) {
        wg_subgroup_acc[sg_id] = sg_sum;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
        var total = Scalar(0.0);
        for (var s = 0u; s < num_subgroups; s = s + 1u) {
            total += wg_subgroup_acc[s];
        }
        wg_subgroup_acc[0] = total;
    }
    workgroupBarrier();

    return wg_subgroup_acc[0];
}

var<workgroup> wg_subgroup_acc_f32: array<f32, WORKGROUP_SIZE>;

fn wg_reduce_sum_f32(value: f32, tid: u32, lane_id: u32, sg_size: u32) -> f32 {
    let sg_sum = subgroupAdd(value);
    if (sg_size >= WORKGROUP_SIZE) {
        return sg_sum;
    }
    let sg_id = tid / sg_size;

    workgroupBarrier();
    if (lane_id == 0u) {
        wg_subgroup_acc_f32[sg_id] = sg_sum;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
        var total = 0.0f;
        for (var s = 0u; s < num_subgroups; s = s + 1u) {
            total += wg_subgroup_acc_f32[s];
        }
        wg_subgroup_acc_f32[0] = total;
    }
    workgroupBarrier();

    return wg_subgroup_acc_f32[0];
}

fn wg_reduce_max_f32(value: f32, tid: u32, lane_id: u32, sg_size: u32) -> f32 {
    let sg_max = subgroupMax(value);
    if (sg_size >= WORKGROUP_SIZE) {
        return sg_max;
    }
    let sg_id = tid / sg_size;

    workgroupBarrier();
    if (lane_id == 0u) {
        wg_subgroup_acc_f32[sg_id] = sg_max;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
        var row_m = wg_subgroup_acc_f32[0];
        for (var s = 1u; s < num_subgroups; s = s + 1u) {
            row_m = max(row_m, wg_subgroup_acc_f32[s]);
        }
        wg_subgroup_acc_f32[0] = row_m;
    }
    workgroupBarrier();

    return wg_subgroup_acc_f32[0];
}
//!else
var<workgroup> wg_scratch: array<Scalar, WORKGROUP_SIZE>;

/// Sums `value` across the whole workgroup and broadcasts the total to every thread.
fn wg_reduce_sum(value: Scalar, tid: u32) -> Scalar {
    workgroupBarrier();
    wg_scratch[tid] = value;
    workgroupBarrier();

    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            wg_scratch[tid] = wg_scratch[tid] + wg_scratch[tid + stride];
        }
        workgroupBarrier();
    }

    return wg_scratch[0];
}

var<workgroup> wg_scratch_f32: array<f32, WORKGROUP_SIZE>;

fn wg_reduce_sum_f32(value: f32, tid: u32) -> f32 {
    workgroupBarrier();
    wg_scratch_f32[tid] = value;
    workgroupBarrier();

    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            wg_scratch_f32[tid] = wg_scratch_f32[tid] + wg_scratch_f32[tid + stride];
        }
        workgroupBarrier();
    }

    return wg_scratch_f32[0];
}

fn wg_reduce_max_f32(value: f32, tid: u32) -> f32 {
    workgroupBarrier();
    wg_scratch_f32[tid] = value;
    workgroupBarrier();

    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            wg_scratch_f32[tid] = max(wg_scratch_f32[tid], wg_scratch_f32[tid + stride]);
        }
        workgroupBarrier();
    }

    return wg_scratch_f32[0];
}
//!endif
