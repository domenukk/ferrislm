/*! ---
name: kda_state_vec4
description: "Coalesced 4-element vector (vec4<Scalar>) loads and stores over the KDA recurrent state_s buffer."
types:
  - Scalar = enum(f32, f16)
--- */

fn load_state_vec4(cell: u32) -> vec4<Scalar> {
    return vec4<Scalar>(
        state_s[cell],
        state_s[cell + 1u],
        state_s[cell + 2u],
        state_s[cell + 3u],
    );
}

fn store_state_vec4(cell: u32, val: vec4<Scalar>) {
    state_s[cell] = val.x;
    state_s[cell + 1u] = val.y;
    state_s[cell + 2u] = val.z;
    state_s[cell + 3u] = val.w;
}
