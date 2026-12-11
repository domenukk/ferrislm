/*! ---
name: moe_slot_resolve
description: "Shared MoE expert bank/SlotPool bounds resolver and subgroup 16/32-lane cluster reduction helper shared by moe_affine8_core and moe_mxfp4."
params:
  - SUBGROUP = bool := false
  - SG16 = bool := false
--- */

struct ResolvedMoeSlot {
    in_bound_range: bool,
    should_zero: bool,
    local_exp: u32,
}

fn resolve_moe_slot_bounds(
    exp_idx: u32,
    first_exp: u32,
    k_idx: u32,
    num_experts: u32,
    slot_stride_words: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
) -> ResolvedMoeSlot {
    let is_duplicate_padding = (k_idx > 0u) && (exp_idx == first_exp);
    let is_slot_pool = slot_stride_words > 0u;
    let is_windowed = is_slot_pool || (window_slot_count > 0u);
    let window_end = window_base_slot + window_slot_count;
    let within_window = (exp_idx >= window_base_slot)
        && (exp_idx < window_end)
        && (exp_idx < overflow_slot_idx);
    let within_stack = exp_idx < num_experts;
    let in_bound_range = (!is_duplicate_padding) && select(within_stack, within_window, is_windowed);
    let should_zero = is_duplicate_padding || (exp_idx >= overflow_slot_idx);
    let local_exp = select(
        exp_idx,
        select(0u, exp_idx - window_base_slot, exp_idx >= window_base_slot),
        is_windowed,
    );
    return ResolvedMoeSlot(in_bound_range, should_zero, local_exp);
}

//!if SUBGROUP
fn moe_sg_reduce_cluster(val: f32, sg_size: u32) -> f32 {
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
//!endif
