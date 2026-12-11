/*! ---
name: mandelbrot
description: "Escape counts for a rectangle of the complex plane, one invocation per cell."
params:
  - LEFT = f32
  - SPAN_X = f32
  - SPAN_Y = f32
  - TILE = u32
  - TOP = f32
  - BOUNDS_CHECK = bool
test-matrix:
  - { LEFT: -2.0, SPAN_X: 3.0, SPAN_Y: 3.0, TILE: 16, TOP: -1.5, BOUNDS_CHECK: false }
  - { LEFT: -2.0, SPAN_X: 3.0, SPAN_Y: 3.0, TILE: 16, TOP: -1.5, BOUNDS_CHECK: true }
--- */

//!include "./complex.tmpl.wgsl"

struct View {
    width: u32,
    height: u32,
    limit: u32,
}
var<push_constant> view: View;

@group(0) @binding(0) var<storage, read_write> escape: array<u32>;

@compute @workgroup_size(TILE, TILE, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    //!if BOUNDS_CHECK
    // The grid is rounded up to whole tiles, so the edges overhang.
    if (id.x >= view.width || id.y >= view.height) { return; }
    //!endif

    let c = vec2<f32>(
        LEFT + (f32(id.x) / f32(view.width)) * SPAN_X,
        TOP + (f32(id.y) / f32(view.height)) * SPAN_Y,
    );
    escape[id.y * view.width + id.x] = iterate(c, view.limit);
}
