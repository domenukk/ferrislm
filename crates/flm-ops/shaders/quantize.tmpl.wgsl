/*! ---
name: quantize
description: "4-bit affine quantization (RoundToNearest and MseSearch) for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - NIBBLES_PER_WORD = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, NIBBLES_PER_WORD: 8 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, NIBBLES_PER_WORD: 8 }
--- */

struct QuantizeParams {
    out_features: u32,
    in_features: u32,
    estimator: u32,
    total_groups: u32,
}

var<push_constant> params: QuantizeParams;

@group(0) @binding(0) var<storage, read> in_weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_w_q: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_scales: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_biases: array<Scalar>;

// The group search, MSE grid and nibble packing are shared with the 8-bit path; only the
// per-element nearest-code search below is specific to 4-bit.
//!include "./include/quantize_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, WORDS_PER_GROUP = WORDS_PER_GROUP, CODES_PER_WORD = NIBBLES_PER_WORD, CODE_BITS = 4, MAX_CODE = 15

const MAX_NIBBLE_U32: u32 = 15u;

/// Exhaustive nearest-code search over the sixteen 4-bit codes, matching
/// `flm_quant::quantize_element_nibble`: ties resolve to the lower code.
fn quantize_element_code(x: f32, scale: f32, bias: f32) -> u32 {
    if (scale <= 0.0) {
        return 0u;
    }
    var best_q: u32 = 0u;
    var best_err: f32 = abs(barrier_f32(x - bias));
    var q: u32 = 1u;
    loop {
        if (q > MAX_NIBBLE_U32) {
            break;
        }
        let scaled: f32 = barrier_f32(scale * f32(q));
        let recon: f32 = barrier_f32(scaled + bias);
        let err: f32 = abs(barrier_f32(x - recon));
        if (err < best_err) {
            best_err = err;
            best_q = q;
        }
        q = q + 1u;
    }
    return best_q;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn quantize_affine4_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    quantize_affine_group(gid.x);
}
