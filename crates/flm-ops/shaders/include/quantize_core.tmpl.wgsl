/*! ---
name: quantize_core
description: "Per-group affine quantisation search shared by quantize (4-bit) and qmv_affine8 (8-bit): round-to-nearest scale from the group min/max, the optional MSE grid search over shrunken scales (estimator == 1), and packing of the winning codes. Every arithmetic step is routed through barrier_f32 so the GPU result matches the scalar flm_quant reference bit-for-bit. Contract: the including module declares params.out_features, params.in_features, params.estimator and params.total_groups, in_weights: array<f32>, out_w_q: array<u32>, out_scales and out_biases: array<Scalar>, and fn quantize_element_code(x: f32, scale: f32, bias: f32) -> u32 returning the code in 0..=MAX_CODE whose reconstruction is nearest to x."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - CODES_PER_WORD = u32
  - CODE_BITS = u32
  - MAX_CODE = u32
--- */

/// Largest code as f32 and its reciprocal: the round-to-nearest step for a group spanning `[min, max]`.
const MAX_CODE_F32: f32 = f32(MAX_CODE);
const INV_MAX_CODE_F32: f32 = 1.0 / MAX_CODE_F32;
/// Mask selecting one `CODE_BITS`-wide lane of a packed word.
const QUANT_CODE_MASK: u32 = (1u << CODE_BITS) - 1u;
const MSE_SEARCH_GRID_STEPS: u32 = 16u;
const MSE_SEARCH_SHRINK_STEP: f32 = 0.015625;

/// Optimisation barrier: keeps every rounding step in f32 exactly as written by defeating
/// FMA contraction and reassociation. `params.out_features` is never zero for a live
/// invocation (zero rows means zero groups, so every invocation takes the early return in
/// `quantize_affine_group`), so the mask is always zero and the value passes through unchanged.
///
/// The predicate MUST read a push constant that the shader never constrains elsewhere. It
/// used to test `params.total_groups == 0u`, but `quantize_affine_group` returns early when
/// `group_global_idx >= params.total_groups`, so after inlining the driver compiler (Metal via
/// MoltenVK) proved `total_groups != 0`, folded the mask to zero, deleted the barrier and fused
/// `scale * MAX_CODE + min_val` into an FMA. That skipped the one-ULP round-to-nearest nudge in
/// `rtn_scale_from_bounds` and drifted GPU scales off `flm_quant` by 1-2 ULP.
fn barrier_f32(v: f32) -> f32 {
    let zero_mask: u32 = select(0u, 1u, params.out_features == 0u);
    return bitcast<f32>(bitcast<u32>(v) ^ zero_mask);
}

/// Round-to-nearest scale for a group spanning `[min_val, max_val]`, nudged up one ULP when
/// `scale * MAX_CODE + min_val` would otherwise fall short of `max_val`.
fn rtn_scale_from_bounds(min_val: f32, max_val: f32) -> f32 {
    let range: f32 = barrier_f32(max_val - min_val);
    if (range <= 0.0) {
        return 0.0;
    }
    var scale: f32 = barrier_f32(range * INV_MAX_CODE_F32);
    let covered_max: f32 = barrier_f32(barrier_f32(scale * MAX_CODE_F32) + min_val);
    if (covered_max < max_val) {
        scale = bitcast<f32>(bitcast<u32>(scale) + 1u);
    }
    return scale;
}

/// Sum of squared reconstruction errors over one group for a candidate `(scale, bias)`.
fn group_sq_err(elem_start: u32, group_len: u32, scale: f32, bias: f32) -> f32 {
    var acc: f32 = 0.0;
    var i: u32 = 0u;
    loop {
        if (i >= group_len) {
            break;
        }
        let x: f32 = in_weights[elem_start + i];
        let q: u32 = quantize_element_code(x, scale, bias);
        let scaled: f32 = barrier_f32(scale * f32(q));
        let recon: f32 = barrier_f32(scaled + bias);
        let diff: f32 = barrier_f32(x - recon);
        let sq: f32 = barrier_f32(diff * diff);
        acc = barrier_f32(acc + sq);
        i = i + 1u;
    }
    return acc;
}

/// Quantises group `group_global_idx` (row-major over rows x groups-per-row): writes its
/// scale and bias and packs its codes LSB-first, `CODES_PER_WORD` per u32.
fn quantize_affine_group(group_global_idx: u32) {
    if (group_global_idx >= params.total_groups) {
        return;
    }

    let in_feat: u32 = params.in_features;
    let groups_per_row: u32 = (in_feat + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE;
    let row: u32 = group_global_idx / groups_per_row;
    let group_in_row: u32 = group_global_idx % groups_per_row;

    let elem_offset: u32 = group_in_row * QUANT_GROUP_SIZE;
    let elem_start: u32 = row * in_feat + elem_offset;
    let group_len: u32 = min(QUANT_GROUP_SIZE, in_feat - elem_offset);

    let first_val: f32 = in_weights[elem_start];
    var min_val: f32 = first_val;
    var max_val: f32 = first_val;
    var i: u32 = 1u;
    loop {
        if (i >= group_len) {
            break;
        }
        let v: f32 = in_weights[elem_start + i];
        min_val = min(min_val, v);
        max_val = max(max_val, v);
        i = i + 1u;
    }

    let rtn_scale: f32 = rtn_scale_from_bounds(min_val, max_val);
    let rtn_bias: f32 = min_val;

    var best_scale: f32 = rtn_scale;
    var best_bias: f32 = rtn_bias;

    if (params.estimator == 1u && rtn_scale > 0.0) {
        var best_sq_err: f32 = group_sq_err(elem_start, group_len, rtn_scale, rtn_bias);

        var step: u32 = 1u;
        loop {
            if (step > MSE_SEARCH_GRID_STEPS) {
                break;
            }
            let shrink: f32 = barrier_f32((64.0 - f32(step)) * MSE_SEARCH_SHRINK_STEP);
            let cand_scale: f32 = barrier_f32(rtn_scale * shrink);

            let prop_bias: f32 = barrier_f32(min_val * shrink);
            let prop_err: f32 = group_sq_err(elem_start, group_len, cand_scale, prop_bias);
            if (prop_err < best_sq_err) {
                best_sq_err = prop_err;
                best_scale = cand_scale;
                best_bias = prop_bias;
            }

            let up_err: f32 = group_sq_err(elem_start, group_len, cand_scale, min_val);
            if (up_err < best_sq_err) {
                best_sq_err = up_err;
                best_scale = cand_scale;
                best_bias = min_val;
            }

            step = step + 1u;
        }
    }

    out_scales[group_global_idx] = Scalar(best_scale);
    out_biases[group_global_idx] = Scalar(best_bias);

    let words_per_row: u32 = (in_feat + CODES_PER_WORD - 1u) / CODES_PER_WORD;
    let group_word_start: u32 = row * words_per_row + group_in_row * WORDS_PER_GROUP;
    let group_words: u32 = min(WORDS_PER_GROUP, (group_len + CODES_PER_WORD - 1u) / CODES_PER_WORD);

    var w: u32 = 0u;
    loop {
        if (w >= group_words) {
            break;
        }
        var packed_word: u32 = 0u;
        let base_in_group: u32 = w * CODES_PER_WORD;
        var lane: u32 = 0u;
        loop {
            if (lane >= CODES_PER_WORD) {
                break;
            }
            let idx_in_group: u32 = base_in_group + lane;
            if (idx_in_group < group_len) {
                let val: f32 = in_weights[elem_start + idx_in_group];
                let code: u32 = quantize_element_code(val, best_scale, best_bias);
                packed_word = packed_word | ((code & QUANT_CODE_MASK) << (lane * CODE_BITS));
            }
            lane = lane + 1u;
        }
        out_w_q[group_word_start + w] = packed_word;
        w = w + 1u;
    }
}
