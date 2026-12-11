/*! ---
name: swiglu_clamp
description: "Shared NaN-preserving clamped SwiGLU scalar and vec4 helpers (immune to SPIR-V NMin/NClamp so Trap T1 NaN guards always fire)."
--- */

const SWIGLU_CLAMP_SIGMOID_LIMIT: f32 = 80.0;
const SWIGLU_CLAMP_ABS_MASK: u32 = 0x7FFFFFFFu;
const SWIGLU_CLAMP_INF_BITS: u32 = 0x7F800000u;

fn swiglu_clamp_is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & SWIGLU_CLAMP_ABS_MASK) > SWIGLU_CLAMP_INF_BITS;
}

fn swiglu_clamp_min(v: f32, hi: f32) -> f32 {
    return select(min(v, hi), v, swiglu_clamp_is_nan(v));
}

fn swiglu_clamp_range(v: f32, lo: f32, hi: f32) -> f32 {
    return select(clamp(v, lo, hi), v, swiglu_clamp_is_nan(v));
}

/// Evaluates NaN-preserving clamped `SwiGLU`: when `lim > 0.0`, clamps `gate <= lim` (with
/// `-80.0` sigmoid exponent guard) and `up in [-lim, lim]`, then computes `(gate * sigmoid(gate)) * up`.
fn clamped_swiglu_eval_f32(raw_gate: f32, raw_up: f32, lim: f32) -> f32 {
    let clamp_on = lim > 0.0;
    let safe_lim = max(lim, 0.0);
    let gv = select(raw_gate, swiglu_clamp_min(raw_gate, safe_lim), clamp_on);
    let uv = select(raw_up, swiglu_clamp_range(raw_up, -safe_lim, safe_lim), clamp_on);
    let sig_in = swiglu_clamp_range(gv, -SWIGLU_CLAMP_SIGMOID_LIMIT, SWIGLU_CLAMP_SIGMOID_LIMIT);
    return (gv / (1.0 + exp(-sig_in))) * uv;
}

/// Evaluates OpenAI `gpt-oss` SwiGLU: NaN-preserving upper-only gate clamp `g = min(gate, lim)`,
/// symmetric up clamp `u = clamp(up, -lim, lim)`, `glu = g * sigmoid(alpha * g)` (guarded at
/// `-80.0` so large negative `g` approaches `0.0` cleanly), and `glu * (u + 1.0)`.
fn oai_swiglu_eval_f32(raw_gate: f32, raw_up: f32, alpha: f32, lim: f32) -> f32 {
    let clamp_on = lim > 0.0;
    let safe_lim = max(lim, 0.0);
    let gv = select(raw_gate, swiglu_clamp_min(raw_gate, safe_lim), clamp_on);
    let uv = select(raw_up, swiglu_clamp_range(raw_up, -safe_lim, safe_lim), clamp_on);
    let ag = alpha * gv;
    let sig_in = swiglu_clamp_range(ag, -SWIGLU_CLAMP_SIGMOID_LIMIT, SWIGLU_CLAMP_SIGMOID_LIMIT);
    let glu = select(gv / (1.0 + exp(-sig_in)), 0.0, ag < -SWIGLU_CLAMP_SIGMOID_LIMIT);
    return glu * (uv + 1.0);
}

/// Dispatches `SwigluVariant` by integer discriminant (`0 = Standard`, `1 = Clamped`, `2 = OaiSwiglu`).
fn eval_swiglu_variant_f32(raw_gate: f32, raw_up: f32, mode: u32, alpha: f32, lim: f32) -> f32 {
    if (mode == 2u) {
        return oai_swiglu_eval_f32(raw_gate, raw_up, alpha, lim);
    }
    if (mode == 1u) {
        return clamped_swiglu_eval_f32(raw_gate, raw_up, lim);
    }
    return (raw_gate / (1.0 + exp(-raw_gate))) * raw_up;
}

fn clamped_swiglu_eval_vec4(raw_gate: vec4<f32>, raw_up: vec4<f32>, lim: f32) -> vec4<f32> {
    return vec4<f32>(
        clamped_swiglu_eval_f32(raw_gate.x, raw_up.x, lim),
        clamped_swiglu_eval_f32(raw_gate.y, raw_up.y, lim),
        clamped_swiglu_eval_f32(raw_gate.z, raw_up.z, lim),
        clamped_swiglu_eval_f32(raw_gate.w, raw_up.w, lim),
    );
}
