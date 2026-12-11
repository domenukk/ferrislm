/*! ---
name: kda_recurrent_bindings
description: "Shared group-0 bindings 0..5 (`in_q`, `in_k`, `in_v`, `decay`, `beta`, `state_s`) for KDA recurrent scan kernels (`kda`, `kda_recurrent_rmsnorm_gated`)."
types:
  - Scalar = enum(f32, f16)
--- */
@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_k: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_v: array<Scalar>;
@group(0) @binding(3) var<storage, read> decay: array<Scalar>;
@group(0) @binding(4) var<storage, read> beta: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> state_s: array<Scalar>;
