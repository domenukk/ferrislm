@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(512)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    out[lid.x] = lid.x;
}
