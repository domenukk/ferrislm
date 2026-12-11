/*! ---
name: reduce
description: "Shared reduction library for ferrisLM kernels Wraps subgroupAdd and workgroup scratch tree reduction behind row_reduce_add."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!include "./lane_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

/// Reduces a partial sum across lanes/threads in a workgroup.
fn row_reduce_add(value: Scalar, thread_id: u32) -> Scalar {
    return lane_reduce_sum(value, thread_id);
}
