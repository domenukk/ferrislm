/*! ---
name: mla_decode_splitk
description: "Stage-1 Split-K flash-decoding partial attention over the KV-cache time axis for Multi-Head Latent Attention (MLA)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NUM_HEADS = u32
  - QK_ROPE_DIM = u32
  - KV_LORA_RANK = u32
  - LATENT_CACHE_DIM = u32
  - TOKENS_PER_SPLIT = u32
  - SUBGROUP = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, QK_ROPE_DIM: 64, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, TOKENS_PER_SPLIT: 256, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, QK_ROPE_DIM: 64, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, TOKENS_PER_SPLIT: 256, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, QK_ROPE_DIM: 64, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, TOKENS_PER_SPLIT: 256, SUBGROUP: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, QK_ROPE_DIM: 64, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, TOKENS_PER_SPLIT: 256, SUBGROUP: true, INDIRECT_POS: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, NUM_HEADS: 16, QK_ROPE_DIM: 64, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, TOKENS_PER_SPLIT: 256, SUBGROUP: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/mla_splitk_common.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE

const DEFAULT_TOKENS_PER_SPLIT: u32 = TOKENS_PER_SPLIT;
const KV_LORA_RANK_V4: u32 = KV_LORA_RANK / 4u;
const QK_ROPE_DIM_V4: u32 = QK_ROPE_DIM / 4u;
const LATENT_CACHE_DIM_V4: u32 = LATENT_CACHE_DIM / 4u;
const SH_ROPE_LEN: u32 = TILE_KV * QK_ROPE_DIM_V4;
const SH_SCORES_LEN: u32 = NUM_HEADS * TILE_KV;

struct MlaSplitKParams {
    seq_len: u32,
    num_splits: u32,
    scale: f32,
    pad0: u32,
}

var<push_constant> params: MlaSplitKParams;

@group(0) @binding(0) var<storage, read> q_absorbed: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> kv_cache: array<vec4<Scalar>>;
@group(0) @binding(2) var<storage, read_write> partial_lse: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_latent: array<vec4<f32>>;
//!if INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif

var<workgroup> sh_kv_rope: array<vec4<f32>, SH_ROPE_LEN>;
var<workgroup> sh_sg_dots: array<f32, SH_DOTS_LEN>;
var<workgroup> sh_scores: array<f32, SH_SCORES_LEN>;
var<workgroup> sh_m: array<f32, NUM_HEADS>;
var<workgroup> sh_l: array<f32, NUM_HEADS>;
var<workgroup> sh_alpha: array<f32, NUM_HEADS>;

fn mla_splitk_tile_scores_portable(
    tid: u32,
    tile_len: u32,
    valid_lat_lane: bool,
    valid_rope_lane: bool,
    kv_lat: ptr<function, array<vec4<f32>, TILE_KV>>,
) {
    for (var h = 0u; h < NUM_HEADS; h = h + 1u) {
        let q_base_v4 = h * LATENT_CACHE_DIM_V4;
        var qc4 = vec4<f32>(0.0);
        if (valid_lat_lane) {
            qc4 = vec4<f32>(q_absorbed[q_base_v4 + tid]);
        }
        var qr4 = vec4<f32>(0.0);
        if (valid_rope_lane) {
            qr4 = vec4<f32>(q_absorbed[q_base_v4 + KV_LORA_RANK_V4 + tid]);
        }
        for (var j = 0u; j < tile_len; j = j + 1u) {
            var p = dot(qc4, (*kv_lat)[j]);
            if (valid_rope_lane) {
                p = p + dot(qr4, sh_kv_rope[j * QK_ROPE_DIM_V4 + tid]);
            }
            sh_sg_dots[j * WORKGROUP_SIZE + tid] = p;
        }
        workgroupBarrier();
        mla_splitk_reduce_tile_dots_portable(tid, tile_len, h * TILE_KV, params.scale);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_decode_splitk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let split_idx = wid.x;
    let tid = lid.x;
//!if INDIRECT_POS
    let seq_len = step_words[1u];
    let tok_per_split = select(DEFAULT_TOKENS_PER_SPLIT, params.pad0, params.pad0 > 0u);
    let num_splits = clamp(
        (seq_len + tok_per_split - 1u) / tok_per_split,
        1u,
        max(params.num_splits, 1u),
    );
//!else
    let seq_len = params.seq_len;
    let num_splits = max(params.num_splits, 1u);
//!endif
    if (split_idx >= num_splits) {
        return;
    }
    let chunk_size = (seq_len + num_splits - 1u) / num_splits;
    let split_start = min(split_idx * chunk_size, seq_len);
    let split_end = min(split_start + chunk_size, seq_len);

    if (tid < NUM_HEADS) {
        sh_m[tid] = NEG_INF;
        sh_l[tid] = 0.0;
        sh_alpha[tid] = 0.0;
    }
    var lat_acc: array<vec4<f32>, NUM_HEADS>;
    for (var h = 0u; h < NUM_HEADS; h = h + 1u) {
        lat_acc[h] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    let valid_lat_lane = tid < KV_LORA_RANK_V4;
    let valid_rope_lane = tid < QK_ROPE_DIM_V4;
//!if SUBGROUP
    let can_fast_sg = sg_size >= 16u
        && (sg_size >= WORKGROUP_SIZE || (WORKGROUP_SIZE % sg_size) == 0u)
        && ((WORKGROUP_SIZE + sg_size - 1u) / sg_size) * SH_SCORES_LEN <= SH_DOTS_LEN;
    let num_sgs = max(WORKGROUP_SIZE / sg_size, 1u);
    let sg_id = tid / sg_size;
//!endif

    var kv_lat: array<vec4<f32>, TILE_KV>;
    for (var t0 = split_start; t0 < split_end; t0 = t0 + TILE_KV) {
        let tile_len = min(TILE_KV, split_end - t0);
        // Load each KV latent + rope token strictly once per split and share across all 16 heads.
        for (var j = 0u; j < tile_len; j = j + 1u) {
            let row_v4 = (t0 + j) * LATENT_CACHE_DIM_V4;
            if (valid_lat_lane) {
                kv_lat[j] = vec4<f32>(kv_cache[row_v4 + tid]);
            } else {
                kv_lat[j] = vec4<f32>(0.0);
            }
            if (valid_rope_lane) {
                sh_kv_rope[j * QK_ROPE_DIM_V4 + tid] =
                    vec4<f32>(kv_cache[row_v4 + KV_LORA_RANK_V4 + tid]);
            }
        }

//!if SUBGROUP
        if (can_fast_sg) {
            for (var h = 0u; h < NUM_HEADS; h = h + 1u) {
                let q_base_v4 = h * LATENT_CACHE_DIM_V4;
                var qc4 = vec4<f32>(0.0);
                if (valid_lat_lane) {
                    qc4 = vec4<f32>(q_absorbed[q_base_v4 + tid]);
                }
                var qr4 = vec4<f32>(0.0);
                if (valid_rope_lane) {
                    qr4 = vec4<f32>(q_absorbed[q_base_v4 + KV_LORA_RANK_V4 + tid]);
                }
                for (var j = 0u; j < tile_len; j = j + 1u) {
                    var p = dot(qc4, kv_lat[j]);
                    if (valid_rope_lane) {
                        p = p + dot(qr4, sh_kv_rope[j * QK_ROPE_DIM_V4 + tid]);
                    }
                    let sg_sum = subgroupAdd(p);
                    if (lane_id == 0u) {
                        sh_sg_dots[(h * TILE_KV + j) * num_sgs + sg_id] = sg_sum;
                    }
                }
            }
            workgroupBarrier();

            for (var pair = tid; pair < SH_SCORES_LEN; pair = pair + WORKGROUP_SIZE) {
                let pair_j = pair % TILE_KV;
                if (pair_j < tile_len) {
                    let base = pair * num_sgs;
                    var total = 0.0f;
                    for (var s = 0u; s < num_sgs; s = s + 1u) {
                        total = total + sh_sg_dots[base + s];
                    }
                    sh_scores[pair] = total * params.scale;
                }
            }
            workgroupBarrier();
        } else {
            mla_splitk_tile_scores_portable(tid, tile_len, valid_lat_lane, valid_rope_lane, &kv_lat);
        }
//!else
        mla_splitk_tile_scores_portable(tid, tile_len, valid_lat_lane, valid_rope_lane, &kv_lat);
//!endif

        if (tid < NUM_HEADS) {
            let h = tid;
            let st = mla_splitk_softmax_tile_weights(h * TILE_KV, tile_len, sh_m[h], sh_l[h]);
            sh_m[h] = st.x;
            sh_l[h] = st.y;
            sh_alpha[h] = st.z;
        }
        workgroupBarrier();

        for (var h = 0u; h < NUM_HEADS; h = h + 1u) {
            var acc = lat_acc[h] * sh_alpha[h];
            let score_base = h * TILE_KV;
            for (var j = 0u; j < tile_len; j = j + 1u) {
                acc = acc + sh_scores[score_base + j] * kv_lat[j];
            }
            lat_acc[h] = acc;
        }
    }

    for (var h = 0u; h < NUM_HEADS; h = h + 1u) {
        if (valid_lat_lane) {
            let lat_v4_idx = (split_idx * NUM_HEADS + h) * KV_LORA_RANK_V4 + tid;
            partial_latent[lat_v4_idx] = lat_acc[h];
        }
        if (tid == 0u) {
            let lse_base = (split_idx * NUM_HEADS + h) * 2u;
            partial_lse[lse_base] = sh_m[h];
            partial_lse[lse_base + 1u] = sh_l[h];
        }
    }
}
