/*! ---
name: mrope_positions
description: "M-RoPE 3D position (temporal, height, width) coordinate generation for ferrisLM multimodal prefill"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 256 }
--- */

struct MropeParams {
    total_tokens: u32,
    num_segments: u32,
}

struct MropeSegment {
    token_start: u32,
    token_count: u32,
    base_pos: u32,
    kind: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    _pad: u32,
}

var<push_constant> params: MropeParams;

@group(0) @binding(0) var<storage, read> segments: array<MropeSegment>;
@group(0) @binding(1) var<storage, read_write> out_positions: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mrope_positions_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>
) {
    let token_idx = gid.x;
    if (token_idx >= params.total_tokens) {
        return;
    }

    var seg_idx = 0u;
    for (var i = 0u; i < params.num_segments; i = i + 1u) {
        let seg = segments[i];
        if (token_idx >= seg.token_start && token_idx < seg.token_start + seg.token_count) {
            seg_idx = i;
            break;
        }
    }

    let seg = segments[seg_idx];
    let local_idx = token_idx - seg.token_start;
    let out_idx = token_idx * 3u;

    if (seg.kind == 0u) {
        let pos = seg.base_pos + local_idx;
        out_positions[out_idx + 0u] = pos;
        out_positions[out_idx + 1u] = pos;
        out_positions[out_idx + 2u] = pos;
    } else {
        let grid_w = max(seg.grid_w, 1u);
        let grid_h = max(seg.grid_h, 1u);
        let w = local_idx % grid_w;
        let rem = local_idx / grid_w;
        let h = rem % grid_h;
        let t = rem / grid_h;

        out_positions[out_idx + 0u] = seg.base_pos + t;
        out_positions[out_idx + 1u] = seg.base_pos + h;
        out_positions[out_idx + 2u] = seg.base_pos + w;
    }
}
