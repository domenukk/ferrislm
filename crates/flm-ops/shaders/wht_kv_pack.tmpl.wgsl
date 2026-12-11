/*! ---
name: wht_kv_pack
description: "Fused forward FWHT rotation + 1-step LSQ N(0,1) Lloyd-Max WHT-KV4 packing + optional WHT-2bit sketch emission (Track L197)."
params:
  - WORKGROUP_SIZE = u32
  - WHT_BLOCK = u32
  - SUBGROUP = bool
  - USE_DC_MEAN = bool := false
  - EMIT_SKETCH = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, USE_DC_MEAN: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, USE_DC_MEAN: true, EMIT_SKETCH: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, USE_DC_MEAN: true, EMIT_SKETCH: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false, USE_DC_MEAN: true, EMIT_SKETCH: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: false, USE_DC_MEAN: true, EMIT_SKETCH: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: true, USE_DC_MEAN: true, EMIT_SKETCH: true, INDIRECT_POS: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/bf16_pack.tmpl.wgsl"
//!include "./include/wht_core.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

/// 32-byte (2 x 16-byte) uniform-aligned push constants matching `flm_ops::kernels::wht_kv::WhtKvPackParams`.
struct WhtKvPackParams {
    num_tokens: u32,
    row_dim: u32,
    kv4_base_word_offset: u32,
    kv4_words_per_token: u32,
    sketch_base_word_offset: u32,
    sketch_words_per_token: u32,
    cap_tokens: u32,
    dc_mean_dim: u32,
}

var<push_constant> params: WhtKvPackParams;

@group(0) @binding(0) var<storage, read> in_f32: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_kv4_words: array<u32>;
//!if USE_DC_MEAN && EMIT_SKETCH && INDIRECT_POS
@group(0) @binding(2) var<storage, read> dc_mean: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sketch_words: array<u32>;
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif
//!if USE_DC_MEAN && EMIT_SKETCH && !INDIRECT_POS
@group(0) @binding(2) var<storage, read> dc_mean: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sketch_words: array<u32>;
//!endif
//!if USE_DC_MEAN && !EMIT_SKETCH && INDIRECT_POS
@group(0) @binding(2) var<storage, read> dc_mean: array<f32>;
@group(0) @binding(3) var<storage, read> step_words: array<u32>;
//!endif
//!if USE_DC_MEAN && !EMIT_SKETCH && !INDIRECT_POS
@group(0) @binding(2) var<storage, read> dc_mean: array<f32>;
//!endif
//!if !USE_DC_MEAN && EMIT_SKETCH && INDIRECT_POS
@group(0) @binding(2) var<storage, read_write> out_sketch_words: array<u32>;
@group(0) @binding(3) var<storage, read> step_words: array<u32>;
//!endif
//!if !USE_DC_MEAN && EMIT_SKETCH && !INDIRECT_POS
@group(0) @binding(2) var<storage, read_write> out_sketch_words: array<u32>;
//!endif
//!if !USE_DC_MEAN && !EMIT_SKETCH && INDIRECT_POS
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif

const WHT_PACK_MAX_SUBBLOCKS: u32 = 4u;
const INV_KV4_SUBBLOCK_ELEMS: f32 = 0.03125;
const INV_SKETCH_SUBBLOCK_ELEMS: f32 = 0.015625;

// Scratch for up to 4 bf16 sub-block scale codes (16 B). Total workgroup memory <= 528 B.
var<workgroup> sh_scale_bf16: array<u32, WHT_PACK_MAX_SUBBLOCKS>;

fn resolve_token_slot(tok_idx: u32) -> u32 {
//!if INDIRECT_POS
    let abs_pos = step_words[0u] + tok_idx;
//!else
    let abs_pos = tok_idx;
//!endif
    return select(abs_pos, abs_pos % params.cap_tokens, params.cap_tokens > 0u);
}

/// Computes the 1-step least-squares refined `bf16` scale code for `sh_wht[sub_base..sub_base + 32]`.
fn compute_kv4_subblock_scale_bf16(sub_base: u32) -> u32 {
    var sum_sq = 0.0;
    for (var i = 0u; i < WHT_KV4_SUBBLOCK_ELEMS; i = i + 1u) {
        let x = sh_wht[sub_base + i];
        sum_sq = sum_sq + x * x;
    }
    let sigma_0 = sqrt(sum_sq * INV_KV4_SUBBLOCK_ELEMS);
    if (sigma_0 <= 0.0) {
        return 0u;
    }
    let inv_sigma_0 = 1.0 / sigma_0;
    var numer = 0.0;
    var denom = 0.0;
    for (var i = 0u; i < WHT_KV4_SUBBLOCK_ELEMS; i = i + 1u) {
        let x = sh_wht[sub_base + i];
        let code = quantize_gauss4_unit(x * inv_sigma_0);
        let g = decode_gauss4(code);
        numer = numer + x * g;
        denom = denom + g * g;
    }
    let sigma_1 = select(0.0, max(numer / denom, 0.0), denom > 0.0);
    return f32_to_bf16_rne_u16(sigma_1);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn wht_kv_pack_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let block_idx = wid.x;
    let tok_idx = wid.y;
    let tid = lid.x;
    let elem_base = block_idx * WHT_BLOCK;
    if (tok_idx >= params.num_tokens || elem_base + WHT_BLOCK > params.row_dim) {
        return;
    }

    let in_row_base = tok_idx * params.row_dim + elem_base;
    if (tid < WHT_BLOCK) {
        let col = elem_base + tid;
        var v = in_f32[in_row_base + tid];
//!if USE_DC_MEAN
        let mu_idx = select(col, col % params.dc_mean_dim, params.dc_mean_dim > 0u);
        v = v - dc_mean[mu_idx];
//!endif
        sh_wht[tid] = v;
    }
    workgroupBarrier();

//!if SUBGROUP
    wht_rotate_sh(tid, lane_id, sg_size);
//!else
    wht_rotate_sh(tid);
//!endif

    let slot = resolve_token_slot(tok_idx);
    let num_subs = WHT_BLOCK / WHT_KV4_SUBBLOCK_ELEMS;
    if (tid < num_subs) {
        sh_scale_bf16[tid] = compute_kv4_subblock_scale_bf16(tid * WHT_KV4_SUBBLOCK_ELEMS);
    }
    workgroupBarrier();

    let num_sbs = WHT_BLOCK / WHT_KV4_SUPERBLOCK_ELEMS;
    let kv4_block_base = params.kv4_base_word_offset
        + slot * params.kv4_words_per_token
        + (block_idx * num_sbs) * WHT_KV4_WORDS_PER_SUPERBLOCK;

    if (tid < num_sbs) {
        let s0 = sh_scale_bf16[tid * 2u];
        let s1 = sh_scale_bf16[tid * 2u + 1u];
        out_kv4_words[kv4_block_base + tid * WHT_KV4_WORDS_PER_SUPERBLOCK] = s0 | (s1 << 16u);
    }

    let num_code_words = WHT_BLOCK / WHT_KV4_LANES_PER_WORD;
    if (tid < num_code_words) {
        let sub_idx = tid >> 2u;
        let sb_local = tid >> 3u;
        let w_in_sb = tid & 7u;
        let scale_f32 = bitcast<f32>(sh_scale_bf16[sub_idx] << 16u);
        let inv_scale = select(0.0, 1.0 / scale_f32, scale_f32 > 0.0);
        var packed = 0u;
        if (scale_f32 > 0.0) {
            let lane_base = tid * WHT_KV4_LANES_PER_WORD;
            for (var lane = 0u; lane < WHT_KV4_LANES_PER_WORD; lane = lane + 1u) {
                let code = quantize_gauss4_unit(sh_wht[lane_base + lane] * inv_scale);
                packed = packed | (code << (lane * 4u));
            }
        }
        out_kv4_words[kv4_block_base + sb_local * WHT_KV4_WORDS_PER_SUPERBLOCK + 1u + w_in_sb] = packed;
    }

//!if EMIT_SKETCH
    workgroupBarrier();
    let num_sk_subs = WHT_BLOCK / WHT_SKETCH_SUBBLOCK_ELEMS;
    if (tid < num_sk_subs) {
        let sk_base = tid * WHT_SKETCH_SUBBLOCK_ELEMS;
        var sum_sq = 0.0;
        for (var i = 0u; i < WHT_SKETCH_SUBBLOCK_ELEMS; i = i + 1u) {
            let x = sh_wht[sk_base + i];
            sum_sq = sum_sq + x * x;
        }
        let sigma = sqrt(sum_sq * INV_SKETCH_SUBBLOCK_ELEMS);
        sh_scale_bf16[tid] = f32_to_bf16_rne_u16(sigma);
    }
    workgroupBarrier();

    let sk_words_per_block = select(
        WHT_SKETCH_HALF_SUPERBLOCK_WORDS,
        WHT_SKETCH_WORDS_PER_SUPERBLOCK,
        WHT_BLOCK == WHT_SKETCH_SUPERBLOCK_ELEMS,
    );
    let sk_out_base = params.sketch_base_word_offset
        + slot * params.sketch_words_per_token
        + block_idx * sk_words_per_block;

    if (tid == 0u) {
        let s0 = sh_scale_bf16[0u];
        let s1 = select(0u, sh_scale_bf16[1u], WHT_BLOCK == WHT_SKETCH_SUPERBLOCK_ELEMS);
        out_sketch_words[sk_out_base] = s0 | (s1 << 16u);
    }

    let num_sk_words = WHT_BLOCK / WHT_SKETCH_LANES_PER_WORD;
    if (tid < num_sk_words) {
        let sk_sub = tid >> 2u;
        let sk_scale = bitcast<f32>(sh_scale_bf16[sk_sub] << 16u);
        let sk_inv = select(0.0, 1.0 / sk_scale, sk_scale > 0.0);
        var sk_packed = 0u;
        if (sk_scale > 0.0) {
            let lane_base = tid * WHT_SKETCH_LANES_PER_WORD;
            for (var lane = 0u; lane < WHT_SKETCH_LANES_PER_WORD; lane = lane + 1u) {
                let c2 = quantize_gauss2_unit(sh_wht[lane_base + lane] * sk_inv);
                sk_packed = sk_packed | (c2 << (lane * 2u));
            }
        }
        out_sketch_words[sk_out_base + 1u + tid] = sk_packed;
    }
//!endif
}
