/*! ---
name: moe_window_guard
description: "Window guard and output store helpers for MoE kernels, handling slot-pool vs stacked layout at module scope."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
--- */

struct MoeWindowGuard {
    expert_id: u32,
    valid_row: bool,
    is_slot_pool: bool,
    is_duplicate_padding: bool,
    in_bound_range: bool,
    in_feat: u32,
    num_groups: u32,
    u32_per_row: u32,
    offsets: SlotOffsets,
    moe_base_u32: u32,
    moe_base_sb: u32,
}

fn evaluate_moe_window(out_row: u32, k_idx: u32, valid_row: bool) -> MoeWindowGuard {
    var expert_id = 0u;
    var first_expert = 0u;
    if (valid_row && k_idx < arrayLength(&expert_indices)) {
        expert_id = expert_indices[k_idx];
        first_expert = expert_indices[0u];
    }
    let is_slot_pool = params.slot_stride_words > 0u;
    let is_windowed = is_slot_pool || (params.window_slot_count > 0u);
    let window_end = params.window_base_slot + params.window_slot_count;
    let slot_idx = select(0u, expert_id - params.window_base_slot, expert_id >= params.window_base_slot);
    let safe_slot = min(slot_idx, params.overflow_slot_idx);
    let is_duplicate_padding = valid_row && (k_idx > 0u) && (expert_id == first_expert);
    let within_window = (expert_id >= params.window_base_slot) && (expert_id < window_end) && (expert_id < params.overflow_slot_idx);
    let within_stack = expert_id < params.num_experts;
    let in_bound_range = valid_row && (!is_duplicate_padding) && select(within_stack, within_window, is_windowed);
    let local_slot = select(safe_slot, slot_idx, within_window);

    let in_feat = params.in_features;
    let num_groups = select(0u, in_feat / QUANT_GROUP_SIZE, in_bound_range);
    let u32_per_row = in_feat / NIBBLES_PER_WORD;

    let offsets = compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.proj_w_offset_words,
        params.proj_s_offset_bytes,
        params.proj_b_offset_bytes,
        out_row,
        u32_per_row,
        num_groups,
    );
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let flat_local_expert = select(
        select(0u, expert_id, within_stack),
        select(0u, slot_idx, within_window),
        params.window_slot_count > 0u,
    );
    let moe_base_u32 = flat_local_expert * out_feat * u32_per_row;
    let moe_base_sb = flat_local_expert * out_feat * num_groups;

    return MoeWindowGuard(
        expert_id,
        valid_row,
        is_slot_pool,
        is_duplicate_padding,
        in_bound_range,
        in_feat,
        num_groups,
        u32_per_row,
        offsets,
        moe_base_u32,
        moe_base_sb,
    );
}

fn store_moe_row_output(guard: MoeWindowGuard, out_idx: u32, total: Scalar) {
    if (guard.valid_row && out_idx < arrayLength(&out_y)) {
        let accumulate = (params.out_features & 0x80000000u) != 0u;
        if (guard.in_bound_range) {
            if (accumulate) {
                out_y[out_idx] = Scalar(f32(out_y[out_idx]) + f32(total));
            } else {
                out_y[out_idx] = total;
            }
        } else if (!accumulate && (guard.is_duplicate_padding || guard.expert_id >= params.overflow_slot_idx)) {
            out_y[out_idx] = Scalar(0.0);
        }
    }
}
