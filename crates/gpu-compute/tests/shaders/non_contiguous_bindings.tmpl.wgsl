/*! ---
name: non_contiguous_bindings
description: "Bindings 0 and 2, with 1 missing. Descriptor sets are built densely, so a gap must be reported as `Error::NonContiguousBindings` rather than shifting binding 2 into slot 1 and silently mismatching the host's argument order."
--- */

@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;

@compute @workgroup_size(1)
fn main() { a[0] = b[0]; }
