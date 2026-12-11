/*! ---
name: kda_core
description: "Shared KDA math primitives (short_conv1d step, Q/K norm scale computation, safe decay/beta gating, and gated RMSNorm epilogue) included by standalone and fused KDA kernels (L115.A.3)."
types:
  - Scalar = enum(f32, f16)
--- */

struct ShortConvStepResult {
    out_val: Scalar,
    next_s0: Scalar,
    next_s1: Scalar,
    next_s2: Scalar,
}

fn eval_short_conv1d_step(
    s0: Scalar,
    s1: Scalar,
    s2: Scalar,
    cur: Scalar,
    w0: Scalar,
    w1: Scalar,
    w2: Scalar,
    w3: Scalar,
) -> ShortConvStepResult {
    let dot = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
    return ShortConvStepResult(silu(dot), s1, s2, cur);
}

fn compute_kda_qk_scales(
    total_q_sq: f32,
    total_k_sq: f32,
    head_dim: u32,
    scale: f32,
    eps: f32,
    use_rms_norm: u32,
) -> vec2<Scalar> {
    if (use_rms_norm != 0u) {
        let dim_f32 = f32(head_dim);
        let q_rms = sqrt(total_q_sq / dim_f32 + eps);
        let k_rms = sqrt(total_k_sq / dim_f32 + eps);
        return vec2<Scalar>(
            Scalar((scale * scale) / q_rms),
            Scalar(scale / k_rms),
        );
    }
    let q_norm = sqrt(total_q_sq);
    let k_norm = sqrt(total_k_sq);
    return vec2<Scalar>(
        Scalar(scale / (q_norm + eps)),
        Scalar(1.0 / (k_norm + eps)),
    );
}

fn eval_kda_gate_decay(
    head_a_log: Scalar,
    f_val: Scalar,
    bias_val: Scalar,
    lower_bound: f32,
    use_softplus: u32,
) -> Scalar {
    let a = exp(f32(head_a_log));
    let g_pre = f32(f_val) + f32(bias_val);
    var g_log: f32;
    if (use_softplus != 0u) {
        let sp = select(log(1.0f + exp(g_pre)), g_pre, g_pre > 20.0f);
        g_log = -a * sp;
    } else {
        let sig = 1.0f / (1.0f + exp(-a * g_pre));
        g_log = lower_bound * sig;
    }
    return Scalar(exp(g_log));
}

fn eval_rmsnorm_gated_elem(
    val: Scalar,
    inv_rms: Scalar,
    weight: Scalar,
    gate: Scalar,
    use_silu: u32,
) -> Scalar {
    let normed = val * inv_rms * weight;
    let sig = sigmoid(gate);
    let gate_act = select(sig, gate * sig, use_silu != 0u);
    return normed * gate_act;
}
