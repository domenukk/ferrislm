/*! ---
name: split_proj_core
description: "Shared batched KDA in_proj and GQA QKV projection deinterleaving core."
params:
  - IS_GQA = bool
--- */

//!if IS_GQA
fn run_split_proj_f32(idx: u32) {
    let total_cols = params.q_out + 2u * params.kv_dim;
    let total = params.rows * total_cols;
    if (idx >= total) {
        return;
    }
    let r = idx / total_cols;
    let c = idx - r * total_cols;
    let val = src[idx];
    if (c < params.q_dim) {
        qg[r * params.q_dim + c] = val;
    } else if (params.gated != 0u && c < params.q_out) {
        qg[params.gate_offset + r * params.q_dim + (c - params.q_dim)] = val;
    } else if (c < params.q_out + params.kv_dim) {
        k_out[r * params.kv_dim + (c - params.q_out)] = val;
    } else {
        v_out[r * params.kv_dim + (c - params.q_out - params.kv_dim)] = val;
    }
}
//!else
fn run_split_proj_f32(idx: u32) {
    let p = params.proj;
    let total_cols = 5u * p + params.heads;
    let total = params.rows * total_cols;
    if (idx >= total) {
        return;
    }
    let r = idx / total_cols;
    let c = idx - r * total_cols;
    if (params.compact_f != 0u) {
        let src_base = r * (4u * p + 2u * params.heads);
        if (c < p) {
            q_raw[r * p + c] = src[src_base + c];
        } else if (c < 2u * p) {
            k_raw[r * p + (c - p)] = src[src_base + c];
        } else if (c < 3u * p) {
            v_raw[r * p + (c - 2u * p)] = src[src_base + c];
        } else if (c < 4u * p) {
            let ch = c - 3u * p;
            let head_dim = p / params.heads;
            let head = ch / head_dim;
            f_raw[r * p + ch] = src[src_base + 4u * p + head];
        } else if (c < 5u * p) {
            let ch = c - 4u * p;
            g_raw[r * p + ch] = src[src_base + 3u * p + ch];
        } else {
            let h = c - 5u * p;
            b_raw[r * params.heads + h] = src[src_base + 4u * p + params.heads + h];
        }
        return;
    }
    let val = src[idx];
    if (c < p) {
        q_raw[r * p + c] = val;
    } else if (c < 2u * p) {
        k_raw[r * p + (c - p)] = val;
    } else if (c < 3u * p) {
        v_raw[r * p + (c - 2u * p)] = val;
    } else if (c < 4u * p) {
        f_raw[r * p + (c - 3u * p)] = val;
    } else if (c < 5u * p) {
        g_raw[r * p + (c - 4u * p)] = val;
    } else {
        b_raw[r * params.heads + (c - 5u * p)] = val;
    }
}
//!endif
