@group(0) @binding(0) var<storage, read_write> out: array<u32>;
var<workgroup> sh: array<u32, 64>;
fn helper_sync(tid: u32) {
    sh[tid] = tid;
    if (tid < 32u) {
        workgroupBarrier();
    }
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    helper_sync(lid.x);
    out[lid.x] = sh[lid.x];
}
