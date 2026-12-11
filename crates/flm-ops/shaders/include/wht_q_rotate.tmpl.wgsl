/*! ---
name: wht_q_rotate
description: "Shared cooperative block-wise forward WHT query rotation from `in_q` into workgroup `sh_q_rot` via `sh_wht` (`wht_kv_attn`, `wht_page_score`)."
params:
  - WHT_BLOCK = u32
  - SUBGROUP = bool
--- */

/// Rotates `num_blocks` contiguous `WHT_BLOCK`-element query blocks from `in_q[q_base..]` into `sh_q_rot`.
fn wht_rotate_q_blocks(
    q_base: u32,
    num_blocks: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    for (var b = 0u; b < num_blocks; b = b + 1u) {
        let b_off = b * WHT_BLOCK;
        if (tid < WHT_BLOCK) {
            sh_wht[tid] = in_q[q_base + b_off + tid];
        }
        workgroupBarrier();
//!if SUBGROUP
        wht_rotate_sh(tid, lane_id, sg_size);
//!else
        wht_rotate_sh(tid);
//!endif
        if (tid < WHT_BLOCK) {
            sh_q_rot[b_off + tid] = sh_wht[tid];
        }
        workgroupBarrier();
    }
}
