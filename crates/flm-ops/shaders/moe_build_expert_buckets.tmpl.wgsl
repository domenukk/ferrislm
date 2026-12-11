/*! ---
name: moe_build_expert_buckets
description: "MoE Compact Token-Bucket Compaction Kernel (L110.B.2)"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

@group(0) @binding(0) var<storage, read> selected_indices: array<u32>;

//!include "./include/moe_gather_params.tmpl.wgsl"

/// Groups `(token_idx, slot_idx)` routes (`0..num_tokens * top_k`) by unique selected `expert_id`,
/// writing `unique_experts[U]`, `bucket_offsets[U + 1]`, and `token_slot_indices[T * top_k]`.
@compute @workgroup_size(WORKGROUP_SIZE)
fn moe_build_expert_buckets_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x != 0u) {
        return;
    }
    let total_routes = params.num_tokens * params.top_k;
    var u: u32 = 0u;
    var write_pos: u32 = 0u;
    bucket_offsets[0] = 0u;

    for (var e = 0u; e < params.num_experts; e = e + 1u) {
        var count: u32 = 0u;
        for (var s = 0u; s < total_routes; s = s + 1u) {
            if (selected_indices[s] == e) {
                token_slot_indices[write_pos] = s;
                write_pos = write_pos + 1u;
                count = count + 1u;
            }
        }
        if (count > 0u) {
            unique_experts[u] = e;
            bucket_offsets[u + 1u] = write_pos;
            u = u + 1u;
        }
    }
}
