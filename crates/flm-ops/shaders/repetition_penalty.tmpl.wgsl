/*! ---
name: repetition_penalty
description: "Repetition penalty logit scaling kernel"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

struct RepetitionParams {
    num_tokens: u32,
    penalty: f32,
    inv_penalty: f32,
    // 0 = repetition penalty (may contain duplicates),
    // 1 = repetition penalty (deduplicated),
    // 2 = logit_bias ([tok_id, f32_bits] pairs),
    // 3 = dry_penalty ([tok_id, f32_bits] pairs),
    // 4 = top_n_sigma (penalty = logit threshold across vocab).
    deduplicated: u32,
}

var<push_constant> rep_params: RepetitionParams;

@group(0) @binding(0) var<storage, read_write> logits: array<Scalar>;
@group(0) @binding(1) var<storage, read> context_tokens: array<TokenId>;

//!match Scalar
//!case f16
const NEG_INF: f16 = -65504.0h;
//!case f32
const NEG_INF: f32 = -3.402823466e+38;
//!endmatch

@compute @workgroup_size(WORKGROUP_SIZE)
fn repetition_penalty_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= rep_params.num_tokens) {
        return;
    }

    if (rep_params.deduplicated == 2u) {
        let pair_base = idx * 2u;
        if (pair_base + 1u >= arrayLength(&context_tokens)) {
            return;
        }
        let tok = context_tokens[pair_base];
        if (tok < arrayLength(&logits)) {
            let bias = bitcast<f32>(context_tokens[pair_base + 1u]);
            logits[tok] = Scalar(f32(logits[tok]) + bias);
        }
        return;
    }

    if (rep_params.deduplicated == 3u) {
        let pair_base = idx * 2u;
        if (pair_base + 1u >= arrayLength(&context_tokens)) {
            return;
        }
        let tok = context_tokens[pair_base];
        if (tok < arrayLength(&logits)) {
            let delta = bitcast<f32>(context_tokens[pair_base + 1u]);
            logits[tok] = Scalar(f32(logits[tok]) - delta);
        }
        return;
    }

    if (rep_params.deduplicated == 4u) {
        if (idx < arrayLength(&logits)) {
            let cur = f32(logits[idx]);
            if (cur < rep_params.penalty) {
                logits[idx] = NEG_INF;
            }
        }
        return;
    }

    let tok = context_tokens[idx];
    if (tok >= arrayLength(&logits)) {
        return;
    }

    if (rep_params.deduplicated == 0u) {
        var is_first = true;
        for (var j = 0u; j < idx; j = j + 1u) {
            if (context_tokens[j] == tok) {
                is_first = false;
                break;
            }
        }
        if (!is_first) {
            return;
        }
    }

    let v = logits[tok];
    let p = Scalar(rep_params.penalty);
    let inv_p = Scalar(rep_params.inv_penalty);
    if (v > Scalar(0.0)) {
        logits[tok] = v * inv_p;
    } else {
        logits[tok] = v * p;
    }
}

