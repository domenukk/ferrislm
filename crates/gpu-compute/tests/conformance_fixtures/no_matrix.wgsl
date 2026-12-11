/*! ---
name: no_matrix
description: "Parameterized kernel intentionally missing test-matrix."
params:
  - WG = u32
--- */
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    out[lid.x] = lid.x;
}
