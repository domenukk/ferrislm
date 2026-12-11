/*! ---
name: kquant_gemv_core
description: "Shared multi-row K-quant / GGUF block-quant GEMV chunk dot product, strided sub-block accumulation, and uniform workgroup/subgroup row reduction (`qmv_kquant`, `moe_kquant`). Contract: caller includes `quant4` (`Act8`), `wg_reduce`, `kquant_common`, and `kquant_block`, and declares `fn load_act8(col: u32) -> Act8`."
params:
  - WORKGROUP_SIZE = u32
  - ROWS_PER_WG = u32
  - SUBGROUP = bool
--- */

/// Unscaled integer-code dot product of chunk `c` of sub-block `j` (super-block at `sb_byte`) with
/// a register-shared 8-element activation `act`. Sub-block `scale` and `min` are factored out to
/// once per sub-block by the callers.
fn kq_chunk_raw_dot_with_act(sb_byte: u32, j: u32, c: u32, act: Act8) -> f32 {
    let codes = kq_chunk_codes(sb_byte, j, c);
    let w_lo = vec4<f32>(
        f32(kq_code_to_int(codes.lo.x)),
        f32(kq_code_to_int(codes.lo.y)),
        f32(kq_code_to_int(codes.lo.z)),
        f32(kq_code_to_int(codes.lo.w)),
    );
    let w_hi = vec4<f32>(
        f32(kq_code_to_int(codes.hi.x)),
        f32(kq_code_to_int(codes.hi.y)),
        f32(kq_code_to_int(codes.hi.z)),
        f32(kq_code_to_int(codes.hi.w)),
    );
    return dot(w_lo, vec4<f32>(act.lo)) + dot(w_hi, vec4<f32>(act.hi));
}

/// Sum of the 8 `f32` activation lanes in `act` (used only when `KQ_HAS_MIN` is true).
fn kq_act8_sum_f32(act: Act8) -> f32 {
    let s = vec4<f32>(act.lo) + vec4<f32>(act.hi);
    return (s.x + s.y) + (s.z + s.w);
}

//!if SUBGROUP
/// Accumulates one 8-weight chunk `c` into `(wx0, wx1, sx)` for two consecutive rows.
fn kq_accum_2rows_chunk(
    sb_byte0: u32,
    sb_byte1: u32,
    active1: bool,
    j: u32,
    col0: u32,
    c: u32,
    wx0: ptr<function, f32>,
    wx1: ptr<function, f32>,
    sx: ptr<function, f32>,
) {
    let act = load_act8(col0 + c * KQ_CHUNK_ELEMS);
    if (KQ_HAS_MIN) {
        *sx = *sx + kq_act8_sum_f32(act);
    }
    *wx0 = *wx0 + kq_chunk_raw_dot_with_act(sb_byte0, j, c, act);
    if (active1) {
        *wx1 = *wx1 + kq_chunk_raw_dot_with_act(sb_byte1, j, c, act);
    }
}

/// Zero-barrier two-rows-per-subgroup accumulation and reduction (`sg_size * ROWS_PER_WG == WORKGROUP_SIZE * 2u`,
/// e.g. Wave32 with `WORKGROUP_SIZE = 64`, `ROWS_PER_WG = 4`), sharing activation loads across both rows.
/// Must be called in workgroup-uniform control flow.
fn kq_gemv_reduce_2rows_sg(
    row0: u32,
    out_feat: u32,
    in_features: u32,
    is_active: bool,
    lane_id: u32,
    sg_size: u32,
) -> vec2<f32> {
    let row1 = row0 + 1u;
    let active0 = is_active && (row0 < out_feat);
    let active1 = is_active && (row1 < out_feat);
    let num_superblocks = select(0u, in_features / KQ_SUPER_BLOCK_ELEMS, active0);
    let row_stride_bytes = num_superblocks * KQ_BYTES_PER_BLOCK;
    let row0_base = row0 * row_stride_bytes;
    let row1_base = row1 * row_stride_bytes;
    let total_subblocks = num_superblocks * KQ_SUBBLOCKS;

    var partial0: f32 = 0.0;
    var partial1: f32 = 0.0;
    var unit = lane_id;
    while (unit < total_subblocks) {
        let sb_idx = unit / KQ_SUBBLOCKS;
        let j = unit % KQ_SUBBLOCKS;
        let sb_rel_byte = sb_idx * KQ_BYTES_PER_BLOCK;
        let col0 = sb_idx * KQ_SUPER_BLOCK_ELEMS + j * KQ_SUB_ELEMS;
        let sb_byte0 = row0_base + sb_rel_byte;
        let sb_byte1 = row1_base + sb_rel_byte;

        var wx0: f32 = 0.0;
        var wx1: f32 = 0.0;
        var sx: f32 = 0.0;
        // Explicit unroll over KQ_CHUNKS_PER_SUB (2 or 4): constant-folds chunk offsets/shifts
        // across all K-quant layouts and keeps the outer sub-block loop flat for all Vulkan JITs.
        kq_accum_2rows_chunk(sb_byte0, sb_byte1, active1, j, col0, 0u, &wx0, &wx1, &sx);
        kq_accum_2rows_chunk(sb_byte0, sb_byte1, active1, j, col0, 1u, &wx0, &wx1, &sx);
        if (KQ_CHUNKS_PER_SUB > 2u) {
            kq_accum_2rows_chunk(sb_byte0, sb_byte1, active1, j, col0, 2u, &wx0, &wx1, &sx);
            kq_accum_2rows_chunk(sb_byte0, sb_byte1, active1, j, col0, 3u, &wx0, &wx1, &sx);
        }
        let sm0 = kq_scale_min(sb_byte0, j);
        if (KQ_HAS_MIN) {
            partial0 = partial0 + (sm0.scale * wx0 - sm0.min * sx);
        } else {
            partial0 = partial0 + sm0.scale * wx0;
        }
        if (active1) {
            let sm1 = kq_scale_min(sb_byte1, j);
            if (KQ_HAS_MIN) {
                partial1 = partial1 + (sm1.scale * wx1 - sm1.min * sx);
            } else {
                partial1 = partial1 + sm1.scale * wx1;
            }
        }
        unit = unit + sg_size;
    }
    return vec2<f32>(subgroupAdd(partial0), subgroupAdd(partial1));
}
//!endif

/// Accumulates one 8-weight chunk `c` into `sub_wx[0..ROWS_PER_WG]` and `sub_x`.
fn kq_accum_rows_chunk(
    base_row: u32,
    out_feat: u32,
    row_stride_bytes: u32,
    sb_rel_byte: u32,
    j: u32,
    col0: u32,
    c: u32,
    sub_wx: ptr<function, array<f32, ROWS_PER_WG>>,
    sub_x: ptr<function, f32>,
) {
    let act = load_act8(col0 + c * KQ_CHUNK_ELEMS);
    if (KQ_HAS_MIN) {
        *sub_x = *sub_x + kq_act8_sum_f32(act);
    }
    for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
        let out_row = base_row + r;
        if (out_row < out_feat) {
            let sb_byte = out_row * row_stride_bytes + sb_rel_byte;
            (*sub_wx)[r] = (*sub_wx)[r] + kq_chunk_raw_dot_with_act(sb_byte, j, c, act);
        }
    }
}

/// Accumulates and uniformly reduces `ROWS_PER_WG` consecutive K-quant output rows starting at
/// `base_row`. When `is_active` is false, zero sub-blocks are fetched while every lane still enters
/// the uniform workgroup/subgroup reductions.
fn kq_gemv_reduce_rows(
    base_row: u32,
    out_feat: u32,
    in_features: u32,
    is_active: bool,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> array<f32, ROWS_PER_WG> {
    let num_superblocks = select(0u, in_features / KQ_SUPER_BLOCK_ELEMS, is_active);
    let row_stride_bytes = num_superblocks * KQ_BYTES_PER_BLOCK;
    let total_subblocks = num_superblocks * KQ_SUBBLOCKS;

    var partials: array<f32, ROWS_PER_WG>;
    for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
        partials[r] = 0.0;
    }

    var unit = tid;
    while (unit < total_subblocks) {
        let sb_idx = unit / KQ_SUBBLOCKS;
        let j = unit % KQ_SUBBLOCKS;
        let sb_rel_byte = sb_idx * KQ_BYTES_PER_BLOCK;
        let col0 = sb_idx * KQ_SUPER_BLOCK_ELEMS + j * KQ_SUB_ELEMS;

        var sub_wx: array<f32, ROWS_PER_WG>;
        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            sub_wx[r] = 0.0;
        }
        var sub_x: f32 = 0.0;

        // Explicit unroll over KQ_CHUNKS_PER_SUB (2 or 4): constant-folds chunk offsets/shifts
        // across all K-quant layouts and keeps the outer sub-block loop flat for all Vulkan JITs.
        kq_accum_rows_chunk(base_row, out_feat, row_stride_bytes, sb_rel_byte, j, col0, 0u, &sub_wx, &sub_x);
        kq_accum_rows_chunk(base_row, out_feat, row_stride_bytes, sb_rel_byte, j, col0, 1u, &sub_wx, &sub_x);
        if (KQ_CHUNKS_PER_SUB > 2u) {
            kq_accum_rows_chunk(base_row, out_feat, row_stride_bytes, sb_rel_byte, j, col0, 2u, &sub_wx, &sub_x);
            kq_accum_rows_chunk(base_row, out_feat, row_stride_bytes, sb_rel_byte, j, col0, 3u, &sub_wx, &sub_x);
        }
        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            let out_row = base_row + r;
            if (out_row < out_feat) {
                let sm = kq_scale_min(out_row * row_stride_bytes + sb_rel_byte, j);
                if (KQ_HAS_MIN) {
                    partials[r] = partials[r] + (sm.scale * sub_wx[r] - sm.min * sub_x);
                } else {
                    partials[r] = partials[r] + sm.scale * sub_wx[r];
                }
            }
        }
        unit = unit + WORKGROUP_SIZE;
    }

    var totals: array<f32, ROWS_PER_WG>;
    for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
//!if SUBGROUP
        totals[r] = wg_reduce_sum_f32(partials[r], tid, lane_id, sg_size);
//!else
        totals[r] = wg_reduce_sum_f32(partials[r], tid);
//!endif
    }
    return totals;
}
