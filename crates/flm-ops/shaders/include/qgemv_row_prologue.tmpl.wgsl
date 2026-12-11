/*! ---
name: qgemv_row_prologue
description: "Entry prologue helper shared by the one-output-row-per-workgroup quantised GEMVs (qmv, qmv_affine8). Maps the 2-D dispatch grid back to an output row (rows past 65535 spill into wid.y because that is the per-dimension workgroup limit) and derives the per-row group and word counts."
params:
  - QUANT_GROUP_SIZE = u32
  - CODES_PER_WORD = u32
--- */

struct QGemvRow {
    out_row: u32,
    valid_row: bool,
    in_feat: u32,
    num_groups: u32,
    u32_per_row: u32,
    tid: u32,
}

fn evaluate_qgemv_row(wid: vec3<u32>, lid: vec3<u32>) -> QGemvRow {
    // Rows beyond the 65535 per-dimension dispatch limit continue in the second grid dimension.
    let out_row = wid.x + wid.y * 65535u;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let valid_row = out_row < out_feat;
    let in_feat = params.in_features;
    let num_groups = select(0u, (in_feat + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE, valid_row);
    let u32_per_row = (in_feat + CODES_PER_WORD - 1u) / CODES_PER_WORD;
    let tid = lid.x;
    return QGemvRow(out_row, valid_row, in_feat, num_groups, u32_per_row, tid);
}
