/*! ---
name: moe_csr
description: "GPU CSR-bucketed MoE prefill with zero-host-sync non-empty M-tile compaction, indirect dispatch, and low-workgroup-memory register-dequantized fused Gate+Up+SwiGLU + Down kernels (L192.A)"
types:
  - Scalar = enum(f32, f16)
params:
  - MODE = u32
  - QUANT_GROUP_SIZE = u32 := 64
  - MAX_EXPERTS = u32 := 512
  - WITH_SLOT_POOL = bool := false
  - PACKED_SB = bool := true
test-matrix:
  - { Scalar: f32, MODE: 1, MAX_EXPERTS: 128 }
  - { Scalar: f32, MODE: 1, MAX_EXPERTS: 256 }
  - { Scalar: f32, MODE: 1, MAX_EXPERTS: 512 }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: true, PACKED_SB: true }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: false }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: true, PACKED_SB: false }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: false, PACKED_SB: true }
  - { Scalar: f32, MODE: 2, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: true, PACKED_SB: true }
  - { Scalar: f32, MODE: 3, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true }
  - { Scalar: f32, MODE: 3, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: true, PACKED_SB: true }
  - { Scalar: f32, MODE: 3, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: false, PACKED_SB: true }
  - { Scalar: f32, MODE: 3, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: true, PACKED_SB: true }
  - { Scalar: f32, MODE: 4, MAX_EXPERTS: 512 }
--- */

const CSR_TILE_M: u32 = 16u;
const CSR_TILE_N: u32 = 32u;
const CSR_TILE_K: u32 = 32u;
const CSR_MAX_WG_DIM: u32 = 65535u;
const CSR_TILE_EXPERT_MASK: u32 = 0xFFFFu;
const CSR_TILE_COUNT_SHIFT: u32 = 16u;
const CSR_SLOT_UNMAPPED: u32 = 0xFFFFFFFFu;
const CSR_LUT_MISS_BIT: u32 = 0x80000000u;
const CSR_LUT_SLOT_MASK: u32 = 0x7FFFFFFFu;

//!if MODE == 1
const CSR_BUCKET_WG: u32 = 256u;

struct MoeCsrBuildBucketsParams {
    num_tokens: u32,
    top_k: u32,
    num_experts: u32,
    router_tok_stride: u32,
    gate_up_n_blocks: u32,
    down_n_blocks: u32,
    max_active_tiles: u32,
    pad0: u32,
}

var<push_constant> params: MoeCsrBuildBucketsParams;

@group(0) @binding(0) var<storage, read> selected_indices: array<u32>;
@group(0) @binding(1) var<storage, read_write> bucket_offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> token_slot_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> active_tiles: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect_args: array<u32>;

// Single in-place atomic array reused first as per-expert token histogram and then as
// per-expert CSR scatter cursor (512 B @ E=128, 1024 B @ E=256, 2048 B @ E=512; L192.A).
var<workgroup> sh_csr_cursor: array<atomic<u32>, MAX_EXPERTS>;

/// Parallel 256-thread GPU CSR bucket + compacted non-empty M-tile list + indirect dispatch
/// argument builder (`0` host readback, `0` empty expert workgroups launched; `L192.A`).
@compute @workgroup_size(256, 1, 1)
fn moe_csr_build_buckets_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_exp = min(params.num_experts, MAX_EXPERTS);
    let has_routes = (params.num_tokens > 0u) && (params.top_k > 0u) && (n_exp > 0u);
    let top_k = max(params.top_k, 1u);
    let stride = max(params.router_tok_stride, top_k);
    let total_routes = select(0u, params.num_tokens * top_k, has_routes);

    for (var e = tid; e < n_exp; e = e + CSR_BUCKET_WG) {
        atomicStore(&sh_csr_cursor[e], 0u);
    }
    workgroupBarrier();

    for (var r = tid; r < total_routes; r = r + CSR_BUCKET_WG) {
        let tok = r / top_k;
        let slot = r % top_k;
        let exp_id = selected_indices[tok * stride + slot];
        if (exp_id < n_exp) {
            atomicAdd(&sh_csr_cursor[exp_id], 1u);
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        let word_cap = arrayLength(&active_tiles) / 2u;
        let tile_cap = min(params.max_active_tiles, word_cap);
        var running: u32 = 0u;
        var tile_write: u32 = 0u;
        var active_experts: u32 = 0u;
        for (var e = 0u; e < n_exp; e = e + 1u) {
            let count = atomicLoad(&sh_csr_cursor[e]);
            bucket_offsets[e] = running;
            atomicStore(&sh_csr_cursor[e], running);
            if (count > 0u) {
                active_experts = active_experts + 1u;
                var off: u32 = 0u;
                while (off < count) {
                    let valid_m = min(CSR_TILE_M, count - off);
                    if (tile_write < tile_cap) {
                        let dst_pair = tile_write * 2u;
                        active_tiles[dst_pair] =
                            (e & CSR_TILE_EXPERT_MASK) | (valid_m << CSR_TILE_COUNT_SHIFT);
                        active_tiles[dst_pair + 1u] = running + off;
                        tile_write = tile_write + 1u;
                    }
                    off = off + CSR_TILE_M;
                }
            }
            running = running + count;
        }
        bucket_offsets[n_exp] = running;

        if (tile_write == 0u) {
            indirect_args[0] = 0u;
            indirect_args[1] = 0u;
            indirect_args[2] = 0u;
            indirect_args[3] = 0u;
            indirect_args[4] = 0u;
            indirect_args[5] = 0u;
        } else {
            let grid_y = min(tile_write, CSR_MAX_WG_DIM);
            let grid_z = (tile_write + CSR_MAX_WG_DIM - 1u) / CSR_MAX_WG_DIM;
            let gu_on = params.gate_up_n_blocks > 0u;
            let dn_on = params.down_n_blocks > 0u;
            indirect_args[0] = select(0u, params.gate_up_n_blocks, gu_on);
            indirect_args[1] = select(0u, grid_y, gu_on);
            indirect_args[2] = select(0u, grid_z, gu_on);
            indirect_args[3] = select(0u, params.down_n_blocks, dn_on);
            indirect_args[4] = select(0u, grid_y, dn_on);
            indirect_args[5] = select(0u, grid_z, dn_on);
        }
        indirect_args[6] = tile_write;
        indirect_args[7] = active_experts;
    }
    workgroupBarrier();
    storageBarrier();

    // When tile_write exceeds WebGPU's 65535 per-axis ceiling (grid_z > 1), zero the wrapped tail
    // entries so out-of-range (wid.y, wid.z) coordinates observe valid_m == 0.
    let total_tiles = indirect_args[6];
    if (total_tiles > CSR_MAX_WG_DIM) {
        let grid_z = (total_tiles + CSR_MAX_WG_DIM - 1u) / CSR_MAX_WG_DIM;
        let padded = min(grid_z * CSR_MAX_WG_DIM, arrayLength(&active_tiles) / 2u);
        for (var t = total_tiles + tid; t < padded; t = t + CSR_BUCKET_WG) {
            active_tiles[t * 2u] = 0u;
            active_tiles[t * 2u + 1u] = 0u;
        }
    }

    for (var r = tid; r < total_routes; r = r + CSR_BUCKET_WG) {
        let tok = r / top_k;
        let slot = r % top_k;
        let exp_id = selected_indices[tok * stride + slot];
        if (exp_id < n_exp) {
            let dst = atomicAdd(&sh_csr_cursor[exp_id], 1u);
            token_slot_indices[dst] = r;
        }
    }
}
//!elif MODE == 2
//!if WITH_SLOT_POOL
//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!endif

const CSR_K_VEC4S: u32 = 8u;
const CSR_K_LANES: u32 = 4u;
const CSR_NIBBLES_PER_WORD: u32 = 8u;
const CSR_NIBBLE_MASK: u32 = 0xFu;

//!include "./include/slot_pool_params_fields.tmpl.wgsl" with LAYOUT = GatherCsr

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> active_tiles: array<u32>;
@group(0) @binding(2) var<storage, read> token_slot_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(4) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!if WITH_SLOT_POOL
@group(0) @binding(6) var<storage, read> expert_to_slot_buf: array<u32>;
//!endif
//!else
@group(0) @binding(4) var<storage, read> scales: array<Scalar>;
@group(0) @binding(5) var<storage, read> biases: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;
//!if WITH_SLOT_POOL
@group(0) @binding(7) var<storage, read> expert_to_slot_buf: array<u32>;
//!endif
//!endif

//!if WITH_SLOT_POOL
//!include "./include/slot_addressing.tmpl.wgsl" with Scalar = Scalar
//!endif

// Total workgroup storage: 2,048 + 64 + 16 = 2,128 bytes (down 5.93x from 12,624 bytes; L192.A).
var<workgroup> sh_csr_x: array<vec4<f32>, 128>;
var<workgroup> sh_csr_slots: array<u32, CSR_TILE_M>;
var<workgroup> sh_csr_meta: vec4<u32>;

fn csr_load_flat_sb(g_idx: u32) -> vec2<f32> {
//!if PACKED_SB
    let sb = packed_sb[g_idx];
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
//!else
    return vec2<f32>(f32(scales[g_idx]), f32(biases[g_idx]));
//!endif
}

fn csr_dequant_lo(packed: u32, sc: f32, bi: f32) -> vec4<f32> {
    let q = vec4<f32>(
        f32(packed & CSR_NIBBLE_MASK),
        f32((packed >> 4u) & CSR_NIBBLE_MASK),
        f32((packed >> 8u) & CSR_NIBBLE_MASK),
        f32((packed >> 12u) & CSR_NIBBLE_MASK),
    );
    return fma(q, vec4<f32>(sc), vec4<f32>(bi));
}

fn csr_dequant_hi(packed: u32, sc: f32, bi: f32) -> vec4<f32> {
    let q = vec4<f32>(
        f32((packed >> 16u) & CSR_NIBBLE_MASK),
        f32((packed >> 20u) & CSR_NIBBLE_MASK),
        f32((packed >> 24u) & CSR_NIBBLE_MASK),
        f32((packed >> 28u) & CSR_NIBBLE_MASK),
    );
    return fma(q, vec4<f32>(sc), vec4<f32>(bi));
}

fn csr_dot_quartet(m_base: u32, kx: u32, w_lo: vec4<f32>, w_hi: vec4<f32>) -> vec4<f32> {
    let r0 = (m_base + 0u) * CSR_K_VEC4S + kx;
    let r1 = (m_base + 1u) * CSR_K_VEC4S + kx;
    let r2 = (m_base + 2u) * CSR_K_VEC4S + kx;
    let r3 = (m_base + 3u) * CSR_K_VEC4S + kx;
    return vec4<f32>(
        dot(sh_csr_x[r0], w_lo) + dot(sh_csr_x[r0 + 1u], w_hi),
        dot(sh_csr_x[r1], w_lo) + dot(sh_csr_x[r1 + 1u], w_hi),
        dot(sh_csr_x[r2], w_lo) + dot(sh_csr_x[r2 + 1u], w_hi),
        dot(sh_csr_x[r3], w_lo) + dot(sh_csr_x[r3 + 1u], w_hi),
    );
}

fn csr_pick_lane(v: vec4<f32>, lane: u32) -> f32 {
    return select(select(v.x, v.y, lane == 1u), select(v.z, v.w, lane == 3u), lane >= 2u);
}

/// Compacted indirect-dispatched 16x32x32 CSR 4-bit MoE GEMM with register-resident weight
/// dequantization (`0` B weight LDS, `2,128` B total workgroup memory, `0` empty workgroups; `L192.A`).
@compute @workgroup_size(128, 1, 1)
fn gather_qmm_csr_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n_base = wid.x * CSR_TILE_N;
    if (n_base >= params.out_features) {
        return;
    }
    let tile_idx = wid.z * CSR_MAX_WG_DIM + wid.y;
    let tid = lid.x;
    if (tid == 0u) {
        var tile_meta = vec4<u32>(0u, 0u, CSR_SLOT_UNMAPPED, 0u);
        let pair = tile_idx * 2u;
        if (pair + 1u < arrayLength(&active_tiles)) {
            let desc0 = active_tiles[pair];
            let t_start = active_tiles[pair + 1u];
            let exp_id = desc0 & CSR_TILE_EXPERT_MASK;
            let raw_m = desc0 >> CSR_TILE_COUNT_SHIFT;
            if (raw_m > 0u && exp_id < params.num_experts) {
                var slot = exp_id;
//!if WITH_SLOT_POOL
                if (params.lut_stride > 0u) {
                    let lut_idx = params.layer_idx * params.lut_stride + exp_id;
                    if (lut_idx < arrayLength(&expert_to_slot_buf)) {
                        let entry = expert_to_slot_buf[lut_idx];
                        slot = select(
                            entry & CSR_LUT_SLOT_MASK,
                            CSR_SLOT_UNMAPPED,
                            (entry & CSR_LUT_MISS_BIT) != 0u,
                        );
                    } else {
                        slot = CSR_SLOT_UNMAPPED;
                    }
                }
//!endif
                tile_meta = vec4<u32>(t_start, min(raw_m, CSR_TILE_M), slot, 0u);
            }
        }
        sh_csr_meta = tile_meta;
    }
    let csr_meta = workgroupUniformLoad(&sh_csr_meta);
    let tile_start = csr_meta.x;
    let m_count = csr_meta.y;
    let resolved_slot = csr_meta.z;
    if (m_count == 0u) {
        return;
    }

    let in_feat = params.in_features;
    let out_feat = params.out_features;
    let is_slot_pool = params.slot_stride_words > 0u;
//!if WITH_SLOT_POOL
    let within_window = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (resolved_slot >= params.window_base_slot)
        && (resolved_slot < params.window_base_slot + params.window_slot_count)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    let within_flat = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    let is_in_chunk = select(within_flat, within_window, is_slot_pool);
    let is_globally_unmapped = (resolved_slot == CSR_SLOT_UNMAPPED)
        || (params.overflow_slot_idx > 0u && resolved_slot >= params.overflow_slot_idx);
    if (!is_in_chunk) {
        if (is_globally_unmapped && params.zero_unmapped != 0u) {
            let valid_cols = min(CSR_TILE_N, out_feat - n_base);
            if (tid < valid_cols) {
                for (var dm = 0u; dm < m_count; dm = dm + 1u) {
                    let tok_slot = token_slot_indices[tile_start + dm];
                    out_y[tok_slot * out_feat + n_base + tid] = Scalar(0.0);
                }
            }
        }
        return;
    }
//!endif

    if (tid < CSR_TILE_M) {
        sh_csr_slots[tid] = select(0u, token_slot_indices[tile_start + tid], tid < m_count);
    }
    workgroupBarrier();

    let local_slot = select(resolved_slot, resolved_slot - params.window_base_slot, is_slot_pool);
    let top_k = max(params.top_k, 1u);
    let words_per_row = in_feat / CSR_NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;

    let x_row = tid >> 3u;
    let x_col_base = (tid & 7u) * 4u;
    let x_active = x_row < m_count;
    let x_slot = sh_csr_slots[x_row];
    let x_in_row = select(x_slot, x_slot / top_k, params.input_is_token != 0u);
    let x_row_off = select(0u, x_in_row * in_feat, x_active);

    let n_local = tid >> 2u;
    let k_lane = tid & 3u;
    let gn = n_base + n_local;
    let n_valid = gn < out_feat;
    let flat_row = local_slot * out_feat + select(0u, gn, n_valid);
    let flat_w_base = flat_row * words_per_row;
    let flat_g_base = flat_row * groups_per_row;
//!if WITH_SLOT_POOL
    let sp_offsets = compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.proj_w_offset_words,
        params.proj_s_offset_bytes,
        params.proj_b_offset_bytes,
        select(0u, gn, n_valid),
        words_per_row,
        groups_per_row,
    );
//!endif

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let kx = k_lane * 2u;

    for (var k_base = 0u; k_base < in_feat; k_base = k_base + CSR_TILE_K) {
        let kc = k_base + x_col_base;
        var xv = vec4<f32>(0.0);
        if (x_active && kc + 3u < in_feat) {
            let xb = x_row_off + kc;
            xv = vec4<f32>(
                f32(in_x[xb + 0u]),
                f32(in_x[xb + 1u]),
                f32(in_x[xb + 2u]),
                f32(in_x[xb + 3u]),
            );
        } else if (x_active) {
            if (kc + 0u < in_feat) { xv.x = f32(in_x[x_row_off + kc + 0u]); }
            if (kc + 1u < in_feat) { xv.y = f32(in_x[x_row_off + kc + 1u]); }
            if (kc + 2u < in_feat) { xv.z = f32(in_x[x_row_off + kc + 2u]); }
            if (kc + 3u < in_feat) { xv.w = f32(in_x[x_row_off + kc + 3u]); }
        }
        sh_csr_x[tid] = xv;

        let w_word = (k_base / CSR_NIBBLES_PER_WORD) + k_lane;
        let g_in_row = k_base / QUANT_GROUP_SIZE;
        var w_lo = vec4<f32>(0.0);
        var w_hi = vec4<f32>(0.0);
        if (n_valid && w_word < words_per_row) {
            var packed_w: u32 = 0u;
            var sc: f32 = 0.0;
            var bi: f32 = 0.0;
//!if WITH_SLOT_POOL
            if (is_slot_pool) {
                packed_w = w_q[sp_offsets.base_u32 + w_word];
                sc = f32(slot_bf16(sp_offsets.slot_base_word, sp_offsets.local_s_byte + g_in_row * 2u));
                bi = f32(slot_bf16(sp_offsets.slot_base_word, sp_offsets.local_b_byte + g_in_row * 2u));
            } else {
                packed_w = w_q[flat_w_base + w_word];
                let sb = csr_load_flat_sb(flat_g_base + g_in_row);
                sc = sb.x;
                bi = sb.y;
            }
//!else
            packed_w = w_q[flat_w_base + w_word];
            let sb = csr_load_flat_sb(flat_g_base + g_in_row);
            sc = sb.x;
            bi = sb.y;
//!endif
            w_lo = csr_dequant_lo(packed_w, sc, bi);
            w_hi = csr_dequant_hi(packed_w, sc, bi);
        }
        workgroupBarrier();

        acc0 = acc0 + csr_dot_quartet(0u, kx, w_lo, w_hi);
        if (m_count > 4u) {
            acc1 = acc1 + csr_dot_quartet(4u, kx, w_lo, w_hi);
        }
        if (m_count > 8u) {
            acc2 = acc2 + csr_dot_quartet(8u, kx, w_lo, w_hi);
        }
        if (m_count > 12u) {
            acc3 = acc3 + csr_dot_quartet(12u, kx, w_lo, w_hi);
        }
        workgroupBarrier();
    }

    let red_base = n_local * CSR_K_LANES;
    for (var q = 0u; q < 4u; q = q + 1u) {
        let m_base = q * 4u;
        if (m_base < m_count) {
            let aq = select(select(acc0, acc1, q == 1u), select(acc2, acc3, q == 3u), q >= 2u);
            sh_csr_x[tid] = aq;
            workgroupBarrier();
            let row_m = m_base + k_lane;
            if (n_valid && row_m < m_count) {
                let sum4 = (sh_csr_x[red_base + 0u] + sh_csr_x[red_base + 1u])
                    + (sh_csr_x[red_base + 2u] + sh_csr_x[red_base + 3u]);
                let dst_slot = sh_csr_slots[row_m];
                out_y[dst_slot * out_feat + gn] = Scalar(csr_pick_lane(sum4, k_lane));
            }
            workgroupBarrier();
        }
    }
}
//!elif MODE == 3
//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!if WITH_SLOT_POOL
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!endif

const CSR_K_VEC4S: u32 = 8u;
const CSR_K_LANES: u32 = 4u;
const CSR_NIBBLES_PER_WORD: u32 = 8u;
const CSR_NIBBLE_MASK: u32 = 0xFu;

struct GatherQmmCsrSwigluParams {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    overflow_slot_idx: u32,
    layer_idx: u32,
    lut_stride: u32,
    slot_stride_words: u32,
    gate_w_offset_words: u32,
    gate_s_offset_bytes: u32,
    gate_b_offset_bytes: u32,
    up_w_offset_words: u32,
    up_s_offset_bytes: u32,
    up_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    zero_unmapped: u32,
    pad0: u32,
}

var<push_constant> params: GatherQmmCsrSwigluParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> active_tiles: array<u32>;
@group(0) @binding(2) var<storage, read> token_slot_indices: array<u32>;
//!if WITH_SLOT_POOL
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_act: array<Scalar>;
@group(0) @binding(5) var<storage, read> expert_to_slot_buf: array<u32>;
//!include "./include/slot_addressing.tmpl.wgsl" with Scalar = Scalar
//!else
@group(0) @binding(3) var<storage, read> gate_w_q: array<u32>;
@group(0) @binding(4) var<storage, read> gate_packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read> up_w_q: array<u32>;
@group(0) @binding(6) var<storage, read> up_packed_sb: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_act: array<Scalar>;
//!endif

// Total workgroup storage: 2,048 + 64 + 16 = 2,128 bytes (<= 8 bindings, 0 swiglu pass; L192.A).
var<workgroup> sh_csr_x: array<vec4<f32>, 128>;
var<workgroup> sh_csr_slots: array<u32, CSR_TILE_M>;
var<workgroup> sh_csr_meta: vec4<u32>;

fn csr_unpack_bf16x2(sb: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
}

fn csr_swiglu_dequant_lo(packed: u32, sc: f32, bi: f32) -> vec4<f32> {
    let q = vec4<f32>(
        f32(packed & CSR_NIBBLE_MASK),
        f32((packed >> 4u) & CSR_NIBBLE_MASK),
        f32((packed >> 8u) & CSR_NIBBLE_MASK),
        f32((packed >> 12u) & CSR_NIBBLE_MASK),
    );
    return fma(q, vec4<f32>(sc), vec4<f32>(bi));
}

fn csr_swiglu_dequant_hi(packed: u32, sc: f32, bi: f32) -> vec4<f32> {
    let q = vec4<f32>(
        f32((packed >> 16u) & CSR_NIBBLE_MASK),
        f32((packed >> 20u) & CSR_NIBBLE_MASK),
        f32((packed >> 24u) & CSR_NIBBLE_MASK),
        f32((packed >> 28u) & CSR_NIBBLE_MASK),
    );
    return fma(q, vec4<f32>(sc), vec4<f32>(bi));
}

fn csr_swiglu_pick_lane(v: vec4<f32>, lane: u32) -> f32 {
    return select(select(v.x, v.y, lane == 1u), select(v.z, v.w, lane == 3u), lane >= 2u);
}

/// Fused compacted indirect-dispatched `SiLU(x @ W_gate^T) * (x @ W_up^T)` CSR 4-bit MoE kernel.
/// Stages `in_x` once per active non-empty M-tile, eliminates both the separate `Up` GEMM and
/// standalone `swiglu` dispatches, and keeps `var<workgroup>` at `2,128` bytes (`L192.A`).
@compute @workgroup_size(128, 1, 1)
fn gather_qmm_csr_swiglu_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n_base = wid.x * CSR_TILE_N;
    if (n_base >= params.out_features) {
        return;
    }
    let tile_idx = wid.z * CSR_MAX_WG_DIM + wid.y;
    let tid = lid.x;
    if (tid == 0u) {
        var tile_meta = vec4<u32>(0u, 0u, CSR_SLOT_UNMAPPED, 0u);
        let pair = tile_idx * 2u;
        if (pair + 1u < arrayLength(&active_tiles)) {
            let desc0 = active_tiles[pair];
            let t_start = active_tiles[pair + 1u];
            let exp_id = desc0 & CSR_TILE_EXPERT_MASK;
            let raw_m = desc0 >> CSR_TILE_COUNT_SHIFT;
            if (raw_m > 0u && exp_id < params.num_experts) {
                var slot = exp_id;
//!if WITH_SLOT_POOL
                if (params.lut_stride > 0u) {
                    let lut_idx = params.layer_idx * params.lut_stride + exp_id;
                    if (lut_idx < arrayLength(&expert_to_slot_buf)) {
                        let entry = expert_to_slot_buf[lut_idx];
                        slot = select(
                            entry & CSR_LUT_SLOT_MASK,
                            CSR_SLOT_UNMAPPED,
                            (entry & CSR_LUT_MISS_BIT) != 0u,
                        );
                    } else {
                        slot = CSR_SLOT_UNMAPPED;
                    }
                }
//!endif
                tile_meta = vec4<u32>(t_start, min(raw_m, CSR_TILE_M), slot, 0u);
            }
        }
        sh_csr_meta = tile_meta;
    }
    let csr_meta = workgroupUniformLoad(&sh_csr_meta);
    let tile_start = csr_meta.x;
    let m_count = csr_meta.y;
    let resolved_slot = csr_meta.z;
    if (m_count == 0u) {
        return;
    }

    let in_feat = params.in_features;
    let out_feat = params.out_features;
//!if WITH_SLOT_POOL
    let in_chunk = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (resolved_slot >= params.window_base_slot)
        && (resolved_slot < params.window_base_slot + params.window_slot_count)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    let is_globally_unmapped = (resolved_slot == CSR_SLOT_UNMAPPED)
        || (params.overflow_slot_idx > 0u && resolved_slot >= params.overflow_slot_idx);
    if (!in_chunk) {
        if (is_globally_unmapped && params.zero_unmapped != 0u) {
            let valid_cols = min(CSR_TILE_N, out_feat - n_base);
            if (tid < valid_cols) {
                for (var dm = 0u; dm < m_count; dm = dm + 1u) {
                    let tok_slot = token_slot_indices[tile_start + dm];
                    out_act[tok_slot * out_feat + n_base + tid] = Scalar(0.0);
                }
            }
        }
        return;
    }
    let local_slot = resolved_slot - params.window_base_slot;
//!else
    let local_slot = resolved_slot;
//!endif

    if (tid < CSR_TILE_M) {
        sh_csr_slots[tid] = select(0u, token_slot_indices[tile_start + tid], tid < m_count);
    }
    workgroupBarrier();

    let top_k = max(params.top_k, 1u);
    let words_per_row = in_feat / CSR_NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;

    let x_row = tid >> 3u;
    let x_col_base = (tid & 7u) * 4u;
    let x_active = x_row < m_count;
    let x_tok = sh_csr_slots[x_row] / top_k;
    let x_row_off = select(0u, x_tok * in_feat, x_active);

    let n_local = tid >> 2u;
    let k_lane = tid & 3u;
    let gn = n_base + n_local;
    let n_valid = gn < out_feat;
    let safe_gn = select(0u, gn, n_valid);
//!if WITH_SLOT_POOL
    let gate_off = compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.gate_w_offset_words,
        params.gate_s_offset_bytes,
        params.gate_b_offset_bytes,
        safe_gn,
        words_per_row,
        groups_per_row,
    );
    let up_off = compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.up_w_offset_words,
        params.up_s_offset_bytes,
        params.up_b_offset_bytes,
        safe_gn,
        words_per_row,
        groups_per_row,
    );
//!else
    let flat_row = local_slot * out_feat + safe_gn;
    let flat_w_base = flat_row * words_per_row;
    let flat_g_base = flat_row * groups_per_row;
//!endif

    var g0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0);
    var g2 = vec4<f32>(0.0);
    var g3 = vec4<f32>(0.0);
    var u0 = vec4<f32>(0.0);
    var u1 = vec4<f32>(0.0);
    var u2 = vec4<f32>(0.0);
    var u3 = vec4<f32>(0.0);
    let kx = k_lane * 2u;

    for (var k_base = 0u; k_base < in_feat; k_base = k_base + CSR_TILE_K) {
        let kc = k_base + x_col_base;
        var xv = vec4<f32>(0.0);
        if (x_active && kc + 3u < in_feat) {
            let xb = x_row_off + kc;
            xv = vec4<f32>(
                f32(in_x[xb + 0u]),
                f32(in_x[xb + 1u]),
                f32(in_x[xb + 2u]),
                f32(in_x[xb + 3u]),
            );
        } else if (x_active) {
            if (kc + 0u < in_feat) { xv.x = f32(in_x[x_row_off + kc + 0u]); }
            if (kc + 1u < in_feat) { xv.y = f32(in_x[x_row_off + kc + 1u]); }
            if (kc + 2u < in_feat) { xv.z = f32(in_x[x_row_off + kc + 2u]); }
            if (kc + 3u < in_feat) { xv.w = f32(in_x[x_row_off + kc + 3u]); }
        }
        sh_csr_x[tid] = xv;

        let w_word = (k_base / CSR_NIBBLES_PER_WORD) + k_lane;
        let g_in_row = k_base / QUANT_GROUP_SIZE;
        var gw_lo = vec4<f32>(0.0);
        var gw_hi = vec4<f32>(0.0);
        var uw_lo = vec4<f32>(0.0);
        var uw_hi = vec4<f32>(0.0);
        if (n_valid && w_word < words_per_row) {
//!if WITH_SLOT_POOL
            let gp = w_q[gate_off.base_u32 + w_word];
            let gs = f32(slot_bf16(gate_off.slot_base_word, gate_off.local_s_byte + g_in_row * 2u));
            let gb = f32(slot_bf16(gate_off.slot_base_word, gate_off.local_b_byte + g_in_row * 2u));
            let up = w_q[up_off.base_u32 + w_word];
            let us = f32(slot_bf16(up_off.slot_base_word, up_off.local_s_byte + g_in_row * 2u));
            let ub = f32(slot_bf16(up_off.slot_base_word, up_off.local_b_byte + g_in_row * 2u));
//!else
            let gp = gate_w_q[flat_w_base + w_word];
            let g_sb = csr_unpack_bf16x2(gate_packed_sb[flat_g_base + g_in_row]);
            let gs = g_sb.x;
            let gb = g_sb.y;
            let up = up_w_q[flat_w_base + w_word];
            let u_sb = csr_unpack_bf16x2(up_packed_sb[flat_g_base + g_in_row]);
            let us = u_sb.x;
            let ub = u_sb.y;
//!endif
            gw_lo = csr_swiglu_dequant_lo(gp, gs, gb);
            gw_hi = csr_swiglu_dequant_hi(gp, gs, gb);
            uw_lo = csr_swiglu_dequant_lo(up, us, ub);
            uw_hi = csr_swiglu_dequant_hi(up, us, ub);
        }
        workgroupBarrier();

        for (var q = 0u; q < 4u; q = q + 1u) {
            let m_base = q * 4u;
            if (m_base < m_count) {
                let r0 = (m_base + 0u) * CSR_K_VEC4S + kx;
                let r1 = (m_base + 1u) * CSR_K_VEC4S + kx;
                let r2 = (m_base + 2u) * CSR_K_VEC4S + kx;
                let r3 = (m_base + 3u) * CSR_K_VEC4S + kx;
                let x0a = sh_csr_x[r0];
                let x0b = sh_csr_x[r0 + 1u];
                let x1a = sh_csr_x[r1];
                let x1b = sh_csr_x[r1 + 1u];
                let x2a = sh_csr_x[r2];
                let x2b = sh_csr_x[r2 + 1u];
                let x3a = sh_csr_x[r3];
                let x3b = sh_csr_x[r3 + 1u];
                let dg = vec4<f32>(
                    dot(x0a, gw_lo) + dot(x0b, gw_hi),
                    dot(x1a, gw_lo) + dot(x1b, gw_hi),
                    dot(x2a, gw_lo) + dot(x2b, gw_hi),
                    dot(x3a, gw_lo) + dot(x3b, gw_hi),
                );
                let du = vec4<f32>(
                    dot(x0a, uw_lo) + dot(x0b, uw_hi),
                    dot(x1a, uw_lo) + dot(x1b, uw_hi),
                    dot(x2a, uw_lo) + dot(x2b, uw_hi),
                    dot(x3a, uw_lo) + dot(x3b, uw_hi),
                );
                if (q == 0u) {
                    g0 = g0 + dg;
                    u0 = u0 + du;
                } else if (q == 1u) {
                    g1 = g1 + dg;
                    u1 = u1 + du;
                } else if (q == 2u) {
                    g2 = g2 + dg;
                    u2 = u2 + du;
                } else {
                    g3 = g3 + dg;
                    u3 = u3 + du;
                }
            }
        }
        workgroupBarrier();
    }

    let red_base = n_local * CSR_K_LANES;
    for (var q = 0u; q < 4u; q = q + 1u) {
        let m_base = q * 4u;
        if (m_base < m_count) {
            let gq = select(select(g0, g1, q == 1u), select(g2, g3, q == 3u), q >= 2u);
            let uq = select(select(u0, u1, q == 1u), select(u2, u3, q == 3u), q >= 2u);
            let row_m = m_base + k_lane;
            let write_active = n_valid && row_m < m_count;

            sh_csr_x[tid] = gq;
            workgroupBarrier();
            var gate_sum: f32 = 0.0;
            if (write_active) {
                let gs4 = (sh_csr_x[red_base + 0u] + sh_csr_x[red_base + 1u])
                    + (sh_csr_x[red_base + 2u] + sh_csr_x[red_base + 3u]);
                gate_sum = csr_swiglu_pick_lane(gs4, k_lane);
            }
            workgroupBarrier();

            sh_csr_x[tid] = uq;
            workgroupBarrier();
            if (write_active) {
                let us4 = (sh_csr_x[red_base + 0u] + sh_csr_x[red_base + 1u])
                    + (sh_csr_x[red_base + 2u] + sh_csr_x[red_base + 3u]);
                let up_sum = csr_swiglu_pick_lane(us4, k_lane);
                let dst_slot = sh_csr_slots[row_m];
                out_act[dst_slot * out_feat + gn] = Scalar(silu_f32(gate_sum) * up_sum);
            }
            workgroupBarrier();
        }
    }
}
//!else
struct MoeCsrFilterChunkParams {
    num_experts: u32,
    gate_up_n_blocks: u32,
    down_n_blocks: u32,
    max_active_tiles: u32,
    layer_idx: u32,
    lut_stride: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
    zero_unmapped: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: MoeCsrFilterChunkParams;

@group(0) @binding(0) var<storage, read> bucket_offsets: array<u32>;
@group(0) @binding(1) var<storage, read> expert_to_slot_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> active_tiles: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<u32>;

/// Zero-workgroup-memory (`0` B `var<workgroup>`) per-chunk active-tile compactor for
/// `MultiChunkSlotPool` CSR MoE prefill: emits only non-empty M-tiles mapped into
/// `[window_base_slot, window_base_slot + window_slot_count)` plus exact indirect grids (`L192.A`).
@compute @workgroup_size(1, 1, 1)
fn moe_csr_filter_chunk_tiles_kernel() {
    let n_exp = min(params.num_experts, MAX_EXPERTS);
    let word_cap = arrayLength(&active_tiles) / 2u;
    let tile_cap = min(params.max_active_tiles, word_cap);
    var tile_write: u32 = 0u;
    var active_experts: u32 = 0u;

    for (var e = 0u; e < n_exp; e = e + 1u) {
        let bs = bucket_offsets[e];
        let be = bucket_offsets[e + 1u];
        if (bs >= be) {
            continue;
        }
        var slot = e;
        if (params.lut_stride > 0u) {
            let lut_idx = params.layer_idx * params.lut_stride + e;
            if (lut_idx < arrayLength(&expert_to_slot_buf)) {
                let entry = expert_to_slot_buf[lut_idx];
                slot = select(
                    entry & CSR_LUT_SLOT_MASK,
                    CSR_SLOT_UNMAPPED,
                    (entry & CSR_LUT_MISS_BIT) != 0u,
                );
            } else {
                slot = CSR_SLOT_UNMAPPED;
            }
        }
        let in_window = (slot != CSR_SLOT_UNMAPPED)
            && (slot >= params.window_base_slot)
            && (slot < params.window_base_slot + params.window_slot_count)
            && (params.overflow_slot_idx == 0u || slot < params.overflow_slot_idx);
        let globally_unmapped = (slot == CSR_SLOT_UNMAPPED)
            || (params.overflow_slot_idx > 0u && slot >= params.overflow_slot_idx);
        if (!in_window && !(globally_unmapped && params.zero_unmapped != 0u)) {
            continue;
        }

        let count = be - bs;
        active_experts = active_experts + 1u;
        var off: u32 = 0u;
        while (off < count) {
            let valid_m = min(CSR_TILE_M, count - off);
            if (tile_write < tile_cap) {
                let dst_pair = tile_write * 2u;
                active_tiles[dst_pair] =
                    (e & CSR_TILE_EXPERT_MASK) | (valid_m << CSR_TILE_COUNT_SHIFT);
                active_tiles[dst_pair + 1u] = bs + off;
                tile_write = tile_write + 1u;
            }
            off = off + CSR_TILE_M;
        }
    }

    if (tile_write == 0u) {
        indirect_args[0] = 0u;
        indirect_args[1] = 0u;
        indirect_args[2] = 0u;
        indirect_args[3] = 0u;
        indirect_args[4] = 0u;
        indirect_args[5] = 0u;
    } else {
        let grid_y = min(tile_write, CSR_MAX_WG_DIM);
        let grid_z = (tile_write + CSR_MAX_WG_DIM - 1u) / CSR_MAX_WG_DIM;
        let gu_on = params.gate_up_n_blocks > 0u;
        let dn_on = params.down_n_blocks > 0u;
        indirect_args[0] = select(0u, params.gate_up_n_blocks, gu_on);
        indirect_args[1] = select(0u, grid_y, gu_on);
        indirect_args[2] = select(0u, grid_z, gu_on);
        indirect_args[3] = select(0u, params.down_n_blocks, dn_on);
        indirect_args[4] = select(0u, grid_y, dn_on);
        indirect_args[5] = select(0u, grid_z, dn_on);
        if (grid_z > 1u) {
            let padded = min(grid_z * CSR_MAX_WG_DIM, word_cap);
            for (var t = tile_write; t < padded; t = t + 1u) {
                active_tiles[t * 2u] = 0u;
                active_tiles[t * 2u + 1u] = 0u;
            }
        }
    }
    indirect_args[6] = tile_write;
    indirect_args[7] = active_experts;
}
//!endif
