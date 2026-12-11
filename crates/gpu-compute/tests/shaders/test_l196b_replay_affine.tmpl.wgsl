/*! ---
name: test_l196b_replay_affine
description: "Replay kernel A: mid[i] = src[i] * step_cfg[0] + const_bias * i + step_cfg[1] + shift_add."
--- */

struct AffineParams {
    len: u32,
    const_bias: u32,
    shift_add: u32,
    pad0: u32,
}

var<push_constant> params: AffineParams;

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> step_cfg: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.len) {
        let scale = step_cfg[0];
        let delta = step_cfg[1];
        dst[idx] = src[idx] * scale + idx * params.const_bias + delta + params.shift_add;
    }
}
