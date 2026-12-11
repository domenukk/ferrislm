/*! ---
name: slot_addressing
description: "Shared slot addressing logic for bounded arena."
types:
  - Scalar = enum(f32, f16)
--- */

/// Reads a bf16 value stored at `slot_base_word` + `local_byte_offset` inside the u32-addressed weight buffer.
///
/// The slot arena keeps scales and biases interleaved with the packed weights, so they
/// are addressed in bytes local to the slot and widened in-register rather than being uploaded as f32
/// (DESIGN 6.8.5).
fn slot_bf16(slot_base_word: u32, local_byte_offset: u32) -> Scalar {
    return unpack_bf16_from_u32(w_q[slot_base_word + (local_byte_offset >> 2u)], local_byte_offset);
}

/// Compute base offsets for reading weights, scales, and biases from a windowed slot pool.
struct SlotOffsets {
    base_u32: u32,
    local_s_byte: u32,
    local_b_byte: u32,
    slot_base_word: u32,
}

fn compute_slot_offsets(
    local_slot: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    out_row: u32,
    u32_per_row: u32,
    num_groups: u32,
) -> SlotOffsets {
    let slot_base_word = local_slot * slot_stride_words;
    let base_u32 = slot_base_word + proj_w_offset_words + out_row * u32_per_row;
    let local_s_byte = proj_s_offset_bytes + out_row * num_groups * 2u;
    let local_b_byte = proj_b_offset_bytes + out_row * num_groups * 2u;
    return SlotOffsets(base_u32, local_s_byte, local_b_byte, slot_base_word);
}
