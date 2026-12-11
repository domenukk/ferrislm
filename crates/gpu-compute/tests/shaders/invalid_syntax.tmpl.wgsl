/*! ---
name: invalid_syntax
description: "Deliberately malformed: the function body is not WGSL at all. Used to assert that compilation fails with `Error::ShaderCompilation` and useful source context, rather than panicking or miscompiling."
--- */

@compute @workgroup_size(1)
fn main() { this is not wgsl }
