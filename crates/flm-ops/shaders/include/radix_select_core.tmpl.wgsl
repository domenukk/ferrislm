/*! ---
name: radix_select_core
description: "Core radix selection and ranking logic for GPU MoE router (L148.A.2)"
--- */

fn float_to_sortable_u32(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (u & 0x80000000u) != 0u);
    return u ^ mask;
}

fn candidate_better(score_a: f32, idx_a: u32, score_b: f32, idx_b: u32) -> bool {
    let key_a = float_to_sortable_u32(score_a);
    let key_b = float_to_sortable_u32(score_b);
    if (key_a != key_b) {
        return key_a > key_b;
    }
    return idx_a < idx_b;
}
