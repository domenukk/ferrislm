const BAD_MIN: i32 = -2147483648i;
@group(0) @binding(0) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    out[lid.x] = BAD_MIN;
}
