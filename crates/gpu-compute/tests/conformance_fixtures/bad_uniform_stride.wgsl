struct BadUniform {
    weights: array<f32, 4>,
}
@group(1) @binding(0) var<uniform> u: BadUniform;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    out[gid.x] = u.weights[0u];
}
