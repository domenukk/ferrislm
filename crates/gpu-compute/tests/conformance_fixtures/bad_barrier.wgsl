@group(0) @binding(0) var<storage, read_write> out: array<u32>;
var<workgroup> sh: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    sh[lid.x] = lid.x;
    if (lid.x < 32u) {
        workgroupBarrier();
    }
    out[lid.x] = sh[lid.x];
}
