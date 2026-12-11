/*! ---
name: texture_binding
description: "Tests 2D texture reflection (`CUBE = false`) and `Error::UnsupportedResource` for unsupported texture dimensions (`CUBE = true`)."
params:
  - CUBE = bool
test-matrix:
  - { CUBE: false }
  - { CUBE: true }
--- */

//!if CUBE
@group(0) @binding(0) var tex: texture_cube<f32>;
//!else
@group(0) @binding(0) var tex: texture_2d<f32>;
//!endif

@compute @workgroup_size(1)
fn main() {
//!if CUBE
    _ = textureDimensions(tex);
//!else
    _ = textureLoad(tex, vec2<i32>(0, 0), 0);
//!endif
}
