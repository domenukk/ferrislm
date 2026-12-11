/*! ---
name: qmv_2row_fast
description: "Shared 2-row-per-warp (8-row-per-workgroup) single-token Q4 GEMV fast-path body for qmv and rmsnorm_qmv."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WORDS_PER_GROUP = u32
--- */

fn run_qmv_2row_fast(wid: vec3<u32>, lid: vec3<u32>, sg_size: u32) {
    let wg_linear = wid.x + wid.y * 65535u;
    let tid = lid.x;
    let in_feat = params.in_features;
    let warp_id = tid >> 5u;
    let lane32 = tid & 31u;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
    let two_rows = out_feat > 2048u;
    let row0 = select(wg_linear * 4u + warp_id, wg_linear * 8u + warp_id * 2u, two_rows);
    let row1 = row0 + 1u;
    let valid0 = row0 < out_feat;
    let valid1 = two_rows && (row1 < out_feat);
    let num_groups = in_feat / QUANT_GROUP_SIZE;
    let u32_per_row = in_feat / NIBBLES_PER_WORD;
    let active_u32_per_row = num_groups * WORDS_PER_GROUP;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (valid0) {
        let row0_u32 = row0 * u32_per_row;
        let row0_sb = row0 * num_groups;
        let row1_u32 = row1 * u32_per_row;
        let row1_sb = row1 * num_groups;

        for (var w_idx = lane32; w_idx < active_u32_per_row; w_idx += 32u) {
            let g = w_idx / WORDS_PER_GROUP;
            let act = load_act8(w_idx * NIBBLES_PER_WORD);
            let x_sum = q4_x_sum(act);
            let q0 = q4_word_q_dot(load_w_q_word(row0_u32 + w_idx), act);
            let sb0 = qgemv_load_sb_f32(row0_sb + g);
            acc0 += f32(Scalar(sb0.x) * q0 + Scalar(sb0.y) * x_sum);
            if (valid1) {
                let q1 = q4_word_q_dot(load_w_q_word(row1_u32 + w_idx), act);
                let sb1 = qgemv_load_sb_f32(row1_sb + g);
                acc1 += f32(Scalar(sb1.x) * q1 + Scalar(sb1.y) * x_sum);
            }
        }
    }

    if (sg_size == 32u) {
        acc0 = subgroupAdd(acc0);
        acc1 = subgroupAdd(acc1);
    } else {
        for (var offset = 16u; offset > 0u; offset >>= 1u) {
            if (offset < sg_size) {
                acc0 += subgroupShuffleXor(acc0, offset);
                acc1 += subgroupShuffleXor(acc1, offset);
            } else {
                wg_subgroup_acc_f32[tid] = acc0;
                workgroupBarrier();
                acc0 += wg_subgroup_acc_f32[tid ^ offset];
                workgroupBarrier();
                wg_subgroup_acc_f32[tid] = acc1;
                workgroupBarrier();
                acc1 += wg_subgroup_acc_f32[tid ^ offset];
                workgroupBarrier();
            }
        }
    }

    if (lane32 == 0u) {
        if (valid0) {
            out_y[row0] = select(Scalar(acc0), Scalar(f32(out_y[row0]) + acc0), accumulate);
        }
        if (valid1) {
            out_y[row1] = select(Scalar(acc1), Scalar(f32(out_y[row1]) + acc1), accumulate);
        }
    }
}
