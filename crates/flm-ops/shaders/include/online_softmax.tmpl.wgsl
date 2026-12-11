/*! ---
name: online_softmax
description: "Online softmax reduction for GQA, MLA and attention kernels. Computes numerically stable online softmax (FlashDecoding style) across tokens: score = dot_total * scale score = tanh(score / softcap) * softcap (if softcap > 0) new_max = max(old_max, score) alpha = exp(old_max - new_max) beta = exp(score - new_max) new_sum = old_sum * alpha + beta"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!include "./wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

const NEG_INF: f32 = -1e30;
const EPS_SUM: f32 = 1e-20;

var<workgroup> max_score: f32;
var<workgroup> sum_exp: f32;
var<workgroup> wg_alpha: f32;
var<workgroup> wg_beta: f32;

struct SoftmaxStep {
    new_max: f32,
    new_sum: f32,
    alpha: f32,
    beta: f32,
}

fn online_softmax_step(
    dot_total: Scalar,
    scale: f32,
    softcap: f32,
    cur_max: f32,
    cur_sum: f32,
) -> SoftmaxStep {
    var score = f32(dot_total) * scale;
    if (softcap > 0.0) {
        let sc = score / softcap;
        let cx = clamp(sc, -10.0, 10.0);
        let exp2x = exp(2.0 * cx);
        score = softcap * (exp2x - 1.0) / (exp2x + 1.0);
    }
    let old_max = cur_max;
    let new_max = max(old_max, score);
    var alpha: f32 = 0.0;
    if (old_max > NEG_INF) {
        alpha = exp(old_max - new_max);
    }
    let beta = exp(score - new_max);
    let new_sum = cur_sum * alpha + beta;
    return SoftmaxStep(new_max, new_sum, alpha, beta);
}

fn apply_softmax_step(step: SoftmaxStep, tid: u32) {
    workgroupBarrier();
    if (tid == 0u) {
        max_score = step.new_max;
        sum_exp = step.new_sum;
        wg_alpha = step.alpha;
        wg_beta = step.beta;
    }
    workgroupBarrier();
}

fn apply_valid_softmax_step(dot_total: Scalar, scale: f32, valid_step: bool, tid: u32) {
    workgroupBarrier();
    if (valid_step && tid == 0u) {
        let step = online_softmax_step(dot_total, scale, 0.0, max_score, sum_exp);
        max_score = step.new_max;
        sum_exp = step.new_sum;
        wg_alpha = step.alpha;
        wg_beta = step.beta;
    }
    workgroupBarrier();
}

fn attention_dot_reduce(
    thread_dot: Scalar,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> Scalar {
//!if SUBGROUP
    return wg_reduce_sum(thread_dot, tid, lane_id, sg_size);
//!else
    return wg_reduce_sum(thread_dot, tid);
//!endif
}
