/*! ---
name: hadamard_rotate
description: "PrismML normalized Sylvester Walsh-Hadamard rotation (block_size 64..=1024 via Kronecker H_{CHUNKS} x H_{WHT_BLOCK}) with optional explicit +-1 sign diagonal, reusing wht_core.tmpl.wgsl (Track L207.C)."
params:
  - WHT_BLOCK = u32
  - CHUNKS = u32
  - SUBGROUP = bool
  - HAS_SIGNS = bool
  - INVERSE = bool
test-matrix:
  - { WHT_BLOCK: 128, CHUNKS: 8, SUBGROUP: false, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 8, SUBGROUP: true, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 8, SUBGROUP: true, HAS_SIGNS: true, INVERSE: true }
  - { WHT_BLOCK: 128, CHUNKS: 8, SUBGROUP: false, HAS_SIGNS: true, INVERSE: true }
  - { WHT_BLOCK: 128, CHUNKS: 8, SUBGROUP: true, HAS_SIGNS: false, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 4, SUBGROUP: false, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 4, SUBGROUP: true, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 4, SUBGROUP: true, HAS_SIGNS: true, INVERSE: true }
  - { WHT_BLOCK: 128, CHUNKS: 4, SUBGROUP: false, HAS_SIGNS: false, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 2, SUBGROUP: false, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 128, CHUNKS: 1, SUBGROUP: false, HAS_SIGNS: true, INVERSE: false }
  - { WHT_BLOCK: 64, CHUNKS: 1, SUBGROUP: false, HAS_SIGNS: true, INVERSE: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/wht_core.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

/// 16-byte WebGPU-aligned push constants matching `flm_ops::kernels::bonsai::HadamardRotateParams`.
struct HadamardRotateParams {
    num_rows: u32,
    row_dim: u32,
    blocks_per_row: u32,
    inv_sqrt_block: f32,
}

var<push_constant> params: HadamardRotateParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
//!if HAS_SIGNS
@group(0) @binding(1) var<storage, read> in_signs: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;
//!else
@group(0) @binding(1) var<storage, read_write> out_y: array<f32>;
//!endif

const PRISM_BLOCK_SIZE: u32 = WHT_BLOCK * CHUNKS;

// Shared tile holding the CHUNKS inner WHT outputs (<= 4 KiB at block_size = 1024).
var<workgroup> sh_prism_tile: array<f32, PRISM_BLOCK_SIZE>;

@compute @workgroup_size(WHT_BLOCK, 1, 1)
fn hadamard_rotate_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let blk_idx = wid.x;
    let row_idx = wid.y;
    let tid = lid.x;
    let in_bounds = row_idx < params.num_rows && blk_idx < params.blocks_per_row;
    let row_base = row_idx * params.row_dim;
    let blk_base = blk_idx * PRISM_BLOCK_SIZE;

    // Stage 1: CHUNKS independent WHT_BLOCK-point Sylvester FWHTs via shared wht_butterfly_inplace.
    for (var c = 0u; c < CHUNKS; c = c + 1u) {
        let local_idx = c * WHT_BLOCK + tid;
        let col = blk_base + local_idx;
        var val = 0.0;
        if (in_bounds && col < params.row_dim) {
            val = in_x[row_base + col];
//!if HAS_SIGNS && !INVERSE
            val = val * in_signs[col];
//!endif
        }
        sh_wht[tid] = val;
        workgroupBarrier();
//!if SUBGROUP
        wht_butterfly_inplace(tid, lane_id, sg_size);
//!else
        wht_butterfly_inplace(tid);
//!endif
        sh_prism_tile[local_idx] = sh_wht[tid];
        workgroupBarrier();
    }

    // Stage 2: outer Kronecker H_{CHUNKS} per lane in registers (0 extra workgroup barriers).
    var lanes: array<f32, CHUNKS>;
    for (var c = 0u; c < CHUNKS; c = c + 1u) {
        lanes[c] = sh_prism_tile[c * WHT_BLOCK + tid];
    }

    var step = 1u;
    loop {
        if (step >= CHUNKS) {
            break;
        }
        let stride = step << 1u;
        for (var base = 0u; base < CHUNKS; base = base + stride) {
            for (var k = 0u; k < step; k = k + 1u) {
                let lo = lanes[base + k];
                let hi = lanes[base + k + step];
                lanes[base + k] = lo + hi;
                lanes[base + k + step] = lo - hi;
            }
        }
        step = stride;
    }

    let inv_sqrt = params.inv_sqrt_block;
    if (in_bounds) {
        for (var c = 0u; c < CHUNKS; c = c + 1u) {
            let local_idx = c * WHT_BLOCK + tid;
            let col = blk_base + local_idx;
            if (col < params.row_dim) {
                var out_val = lanes[c] * inv_sqrt;
//!if HAS_SIGNS && INVERSE
                out_val = out_val * in_signs[col];
//!endif
                out_y[row_base + col] = out_val;
            }
        }
    }
}
