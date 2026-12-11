/*! ---
name: test_l196b_replay_mix
description: "Replay kernel C (dispatched indirectly): out[i] = (a[i] ^ b[i]) + step_cfg[3] + const_bias + shift_add."
--- */

struct MixParams {
    len: u32,
    const_bias: u32,
    shift_add: u32,
    pad0: u32,
}

var<push_constant> params: MixParams;

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read> step_cfg: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.len) {
        out_buf[idx] = (a[idx] ^ b[idx]) + step_cfg[3] + params.const_bias + params.shift_add;
    }
}
