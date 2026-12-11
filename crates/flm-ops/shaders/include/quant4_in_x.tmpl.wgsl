/*! ---
name: quant4_in_x
description: "Activation gather for quantised GEMVs that read `in_x`. Split out of quant4.tmpl.wgsl because it is the one part that touches a binding. Kernels whose activations are computed rather than loaded (swiglu_down_proj) or transformed in flight (rmsnorm_qmv) build their own vector and use quant4.tmpl.wgsl directly. Contract: the including module MUST declare @group(0) @binding(N) var<storage, read> in_x: array<Scalar>;"
types:
  - Scalar = enum(f32, f16)
--- */

//!include "./quant4.tmpl.wgsl" with Scalar = Scalar

/// Loads the eight activations backing one packed weight word.
fn q4_load_x8(col: u32) -> Act8 {
    return Act8(
        vec4<Scalar>(in_x[col], in_x[col + 1u], in_x[col + 2u], in_x[col + 3u]),
        vec4<Scalar>(in_x[col + 4u], in_x[col + 5u], in_x[col + 6u], in_x[col + 7u]),
    );
}
