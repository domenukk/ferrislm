/*! ---
name: particles
description: "A storage buffer of structs, so a `#[derive(ShaderType)]` type has to line up field for field. `pad` is spelled `array<u32, 3>` rather than `vec3<u32>` so the struct stays expressible in plain `#[repr(C)]` Rust."
--- */

struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
    id: u32,
    pad: array<u32, 3>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&particles)) { return; }
    particles[gid.x].position += particles[gid.x].velocity;
    particles[gid.x].id = gid.x;
}
