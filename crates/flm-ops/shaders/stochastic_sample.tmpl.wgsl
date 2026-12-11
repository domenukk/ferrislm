/*! ---
name: stochastic_sample
description: "stochastic_sample WGSL compute shader template: host-chain-exact top-k -> top-p -> temperature -> Gumbel-max sampling in legacy 1-WG (STAGE == 0) and 256-WG parallel 2-stage (STAGE == 1, 2) modes (L164.C.1, L195.A)"
params:
  - WORKGROUP_SIZE = u32
  - INDIRECT_SEED = bool := false
  - STAGE = u32 := 0
test-matrix:
  - { WORKGROUP_SIZE: 256 }
  - { WORKGROUP_SIZE: 256, INDIRECT_SEED: true }
  - { WORKGROUP_SIZE: 256, STAGE: 1 }
  - { WORKGROUP_SIZE: 256, STAGE: 2 }
  - { WORKGROUP_SIZE: 256, STAGE: 2, INDIRECT_SEED: true }
--- */

struct StochasticSampleParams {
    size: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    seed_lo: u32,
    seed_hi: u32,
}

var<push_constant> stoch_params: StochasticSampleParams;

//!if STAGE == 0
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
//!if INDIRECT_SEED
@group(0) @binding(1) var<storage, read> step_words: array<u32>;
//!endif
//!else
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> stage1_scratch: array<u32>;
//!if INDIRECT_SEED
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif
//!endif

const STEP_WORD_SEED_LO: u32 = 3u;
const STEP_WORD_SEED_HI: u32 = 4u;

const STAGE1_WGS: u32 = 256u;
const STAGE1_MAX_TOPK: u32 = 64u;
const LDS_CHUNK_CAP: u32 = 1024u;
const SCRATCH_CHUNK_META_BASE: u32 = 0u;
const SCRATCH_CHUNK_MAX_BASE: u32 = 256u;
const SCRATCH_CHUNK_EXPSUM_BASE: u32 = 512u;
const SCRATCH_OUT_VALS_BASE: u32 = 768u;
const SCRATCH_OUT_IDXS_BASE: u32 = 1024u;
const SCRATCH_CAND_PAIRS_BASE: u32 = 1280u;
const INVALID_TOKEN_IDX: u32 = 0xFFFFFFFFu;
const TOP_P_SAFETY_MARGIN: f32 = 1.00001;

var<workgroup> wg_f32: array<f32, WORKGROUP_SIZE>;
var<workgroup> wg_u32: array<u32, WORKGROUP_SIZE>;
var<workgroup> wg_uniform_f32: f32;
var<workgroup> wg_uniform_u32: u32;
//!if STAGE == 1
var<workgroup> wg_chunk: array<f32, 1024>;
//!endif

// Masked-logit sentinel shared with the rest of the sampling kernels (-FLT_MAX).
const NEG_INF: f32 = -3.402823466e+38;
// Smallest temperature divisor; the host routes temperature <= 0 to argmax instead.
const MIN_TEMPERATURE: f32 = 1e-6;
// Bits in one order key; the radix select resolves one bit per step.
const KEY_BITS: u32 = 32u;
// Highest key bit, the first one the radix select resolves.
const KEY_TOP_BIT: u32 = 31u;
// IEEE-754 sign bit of an f32 bit pattern.
const SIGN_BIT: u32 = 0x80000000u;
// Golden-ratio constant decorrelating the two hash rounds of the Gumbel noise.
const GUMBEL_HASH_SALT: u32 = 0x9e3779b9u;
// Multiplier of the 32-bit integer hash used for Gumbel noise.
const HASH_MUL: u32 = 0x45d9f3bu;
// Xor-shift distance of the 32-bit integer hash.
const HASH_SHIFT: u32 = 16u;
// Low bits dropped so the uniform draw keeps the 24 bits an f32 mantissa represents exactly.
const UNIFORM_DISCARD_BITS: u32 = 8u;
// 2^24: number of distinct 24-bit uniform draws.
const UNIFORM_GRID: f32 = 16777216.0;
// Clamp keeping the uniform draw strictly inside (0, 1) so both logarithms stay finite.
const UNIFORM_EPS: f32 = 1e-6;

fn is_nan_f32(v: f32) -> bool {
    return !(v == v);
}

fn is_candidate(v: f32) -> bool {
    return !is_nan_f32(v) && v > NEG_INF;
}

// Order-preserving map from f32 to u32: a < b (non-NaN) <=> order_key(a) < order_key(b).
fn order_key(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits | SIGN_BIT, ~bits, (bits & SIGN_BIT) != 0u);
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> HASH_SHIFT) ^ x) * HASH_MUL;
    x = ((x >> HASH_SHIFT) ^ x) * HASH_MUL;
    x = (x >> HASH_SHIFT) ^ x;
    return x;
}

fn gumbel_noise(seed_lo: u32, seed_hi: u32, idx: u32) -> f32 {
    let h0 = hash_u32(idx ^ seed_lo);
    let h1 = hash_u32(h0 ^ seed_hi ^ GUMBEL_HASH_SALT);
    let u = clamp((f32(h1 >> UNIFORM_DISCARD_BITS) + 0.5) / UNIFORM_GRID, UNIFORM_EPS, 1.0 - UNIFORM_EPS);
    return -log(-log(u));
}

fn reduce_max_f32(tid: u32, value: f32) -> f32 {
    wg_f32[tid] = value;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_f32[tid] = max(wg_f32[tid], wg_f32[tid + stride]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        wg_uniform_f32 = wg_f32[0];
    }
    return workgroupUniformLoad(&wg_uniform_f32);
}

fn reduce_sum_f32(tid: u32, value: f32) -> f32 {
    wg_f32[tid] = value;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_f32[tid] = wg_f32[tid] + wg_f32[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        wg_uniform_f32 = wg_f32[0];
    }
    return workgroupUniformLoad(&wg_uniform_f32);
}

fn reduce_sum_u32(tid: u32, value: u32) -> u32 {
    wg_u32[tid] = value;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_u32[tid] = wg_u32[tid] + wg_u32[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        wg_uniform_u32 = wg_u32[0];
    }
    return workgroupUniformLoad(&wg_uniform_u32);
}

//!if STAGE != 0
fn reduce_max_u32(tid: u32, value: u32) -> u32 {
    wg_u32[tid] = value;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_u32[tid] = max(wg_u32[tid], wg_u32[tid + stride]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        wg_uniform_u32 = wg_u32[0];
    }
    return workgroupUniformLoad(&wg_uniform_u32);
}
//!endif

//!if STAGE != 1
fn count_at_or_above(tid: u32, size: u32, threshold_key: u32) -> u32 {
    var local_count = 0u;
    for (var i = tid; i < size; i += WORKGROUP_SIZE) {
        let v = logits[i];
        if (is_candidate(v) && order_key(v) >= threshold_key) {
            local_count += 1u;
        }
    }
    return reduce_sum_u32(tid, local_count);
}

fn mass_at_or_above(tid: u32, size: u32, max_val: f32, floor_key: u32, threshold_key: u32) -> f32 {
    var local_mass = 0.0;
    for (var i = tid; i < size; i += WORKGROUP_SIZE) {
        let v = logits[i];
        let key = order_key(v);
        if (is_candidate(v) && key >= floor_key && key >= threshold_key) {
            local_mass += exp(v - max_val);
        }
    }
    return reduce_sum_f32(tid, local_mass);
}
//!endif

//!if STAGE == 0
@compute @workgroup_size(WORKGROUP_SIZE)
fn stochastic_sample_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let size = stoch_params.size;
    let temp = max(stoch_params.temperature, MIN_TEMPERATURE);

    var local_max = NEG_INF;
    for (var i = tid; i < size; i += WORKGROUP_SIZE) {
        let v = logits[i];
        if (is_candidate(v)) {
            local_max = max(local_max, v);
        }
    }
    let max_val = reduce_max_f32(tid, local_max);

    var top_k_key = 0u;
    if (stoch_params.top_k > 0u && stoch_params.top_k < size) {
        for (var step = 0u; step < KEY_BITS; step += 1u) {
            let probe = top_k_key | (1u << (KEY_TOP_BIT - step));
            let count = count_at_or_above(tid, size, probe);
            top_k_key = select(top_k_key, probe, count >= stoch_params.top_k);
        }
    }

    var top_p_key = 0u;
    if (stoch_params.top_p > 0.0 && stoch_params.top_p < 1.0) {
        let total_mass = mass_at_or_above(tid, size, max_val, top_k_key, 0u);
        let target_mass = stoch_params.top_p * total_mass;
        for (var step = 0u; step < KEY_BITS; step += 1u) {
            let probe = top_p_key | (1u << (KEY_TOP_BIT - step));
            let mass = mass_at_or_above(tid, size, max_val, top_k_key, probe);
            top_p_key = select(top_p_key, probe, mass >= target_mass);
        }
    }

//!if INDIRECT_SEED
    let seed_lo = step_words[STEP_WORD_SEED_LO];
    let seed_hi = step_words[STEP_WORD_SEED_HI];
//!else
    let seed_lo = stoch_params.seed_lo;
    let seed_hi = stoch_params.seed_hi;
//!endif
    for (var m = tid; m < size; m += WORKGROUP_SIZE) {
        let v = logits[m];
        let key = order_key(v);
        if (is_candidate(v) && key >= top_k_key && key >= top_p_key) {
            logits[m] = (v - max_val) / temp + gumbel_noise(seed_lo, seed_hi, m);
        } else {
            logits[m] = NEG_INF;
        }
    }
}
//!endif

//!if STAGE == 1
fn load_stage1_logit(start: u32, off: u32, use_lds: bool) -> f32 {
    if (use_lds) {
        return wg_chunk[off];
    }
    return logits[start + off];
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn stochastic_sample_stage1_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let wid_x = wid.x;
    let size = stoch_params.size;
    let raw_top_k = stoch_params.top_k;
    let top_p = stoch_params.top_p;

    let chunk_size = (size + STAGE1_WGS - 1u) / STAGE1_WGS;
    let start = min(wid_x * chunk_size, size);
    let end = min(start + chunk_size, size);
    let chunk_len = end - start;
    let use_lds = chunk_len <= LDS_CHUNK_CAP;

    if (use_lds) {
        for (var off = tid; off < chunk_len; off += WORKGROUP_SIZE) {
            wg_chunk[off] = logits[start + off];
        }
        workgroupBarrier();
    }

    var my_max = NEG_INF;
    var my_valid = 0u;
    for (var off = tid; off < chunk_len; off += WORKGROUP_SIZE) {
        let v = load_stage1_logit(start, off, use_lds);
        if (is_candidate(v)) {
            my_max = max(my_max, v);
            my_valid += 1u;
        }
    }
    let chunk_max = reduce_max_f32(tid, my_max);
    let chunk_valid = reduce_sum_u32(tid, my_valid);

    if (tid == 0u) {
        stage1_scratch[SCRATCH_CHUNK_MAX_BASE + wid_x] = bitcast<u32>(chunk_max);
    }

    let is_pure_gumbel = (raw_top_k == 0u || raw_top_k >= size) && (top_p <= 0.0 || top_p >= 1.0);
    let use_chunk_topk = !is_pure_gumbel
        && ((raw_top_k >= 1u && raw_top_k <= STAGE1_MAX_TOPK)
            || (raw_top_k == 0u && top_p > 0.0 && top_p < 1.0));
    if (!use_chunk_topk) {
        if (tid == 0u) {
            stage1_scratch[SCRATCH_CHUNK_META_BASE + wid_x] = 0u;
            stage1_scratch[SCRATCH_CHUNK_EXPSUM_BASE + wid_x] = 0u;
        }
        return;
    }

    let eff_k = select(STAGE1_MAX_TOPK, raw_top_k, raw_top_k >= 1u && raw_top_k <= STAGE1_MAX_TOPK);
    var chunk_exp_sum = 0.0;
    if (raw_top_k == 0u && chunk_valid > 0u) {
        var my_exp = 0.0;
        for (var off = tid; off < chunk_len; off += WORKGROUP_SIZE) {
            let v = load_stage1_logit(start, off, use_lds);
            if (is_candidate(v)) {
                my_exp += exp(v - chunk_max);
            }
        }
        chunk_exp_sum = reduce_sum_f32(tid, my_exp);
    }
    if (tid == 0u) {
        stage1_scratch[SCRATCH_CHUNK_EXPSUM_BASE + wid_x] = bitcast<u32>(chunk_exp_sum);
    }

    var local_k_key = 0u;
    if (chunk_valid > eff_k) {
        for (var step = 0u; step < KEY_BITS; step += 1u) {
            let probe = local_k_key | (1u << (KEY_TOP_BIT - step));
            var lc = 0u;
            for (var off = tid; off < chunk_len; off += WORKGROUP_SIZE) {
                let v = load_stage1_logit(start, off, use_lds);
                if (is_candidate(v) && order_key(v) >= probe) {
                    lc += 1u;
                }
            }
            let cnt = reduce_sum_u32(tid, lc);
            local_k_key = select(local_k_key, probe, cnt >= eff_k);
        }
    }

    var my_surv = 0u;
    var my_unemitted_key = 0u;
    if (chunk_valid > 0u) {
        for (var off = tid; off < chunk_len; off += WORKGROUP_SIZE) {
            let v = load_stage1_logit(start, off, use_lds);
            if (is_candidate(v)) {
                let k = order_key(v);
                if (k >= local_k_key) {
                    my_surv += 1u;
                } else {
                    my_unemitted_key = max(my_unemitted_key, k);
                }
            }
        }
    }
    let total_surv = reduce_sum_u32(tid, my_surv);
    let max_unemitted_key = reduce_max_u32(tid, my_unemitted_key);

    let num_tiles = (chunk_len + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let cand_base = SCRATCH_CAND_PAIRS_BASE + (wid_x * eff_k) * 2u;
    var emitted = 0u;
    for (var tile = 0u; tile < num_tiles; tile += 1u) {
        let off = tile * WORKGROUP_SIZE + tid;
        var keep = false;
        var v = NEG_INF;
        if (off < chunk_len) {
            v = load_stage1_logit(start, off, use_lds);
            keep = is_candidate(v) && (order_key(v) >= local_k_key);
        }
        wg_u32[tid] = select(0u, 1u, keep);
        workgroupBarrier();
        for (var stride = 1u; stride < WORKGROUP_SIZE; stride = stride << 1u) {
            var addend = 0u;
            if (tid >= stride) {
                addend = wg_u32[tid - stride];
            }
            workgroupBarrier();
            wg_u32[tid] += addend;
            workgroupBarrier();
        }
        if (keep) {
            let slot = emitted + wg_u32[tid] - 1u;
            if (slot < eff_k) {
                let pair_off = cand_base + slot * 2u;
                stage1_scratch[pair_off] = bitcast<u32>(v);
                stage1_scratch[pair_off + 1u] = start + off;
            }
        }
        let tile_total = wg_u32[WORKGROUP_SIZE - 1u];
        workgroupBarrier();
        emitted += tile_total;
    }

    let written = min(emitted, eff_k);
    for (var pad_slot = written + tid; pad_slot < eff_k; pad_slot += WORKGROUP_SIZE) {
        let pair_off = cand_base + pad_slot * 2u;
        stage1_scratch[pair_off] = bitcast<u32>(NEG_INF);
        stage1_scratch[pair_off + 1u] = INVALID_TOKEN_IDX;
    }
    if (tid == 0u) {
        let tie_overflow = total_surv > eff_k;
        if (raw_top_k == 0u) {
            let bound_key = select(max_unemitted_key, local_k_key, tie_overflow);
            stage1_scratch[SCRATCH_CHUNK_META_BASE + wid_x] = bound_key;
        } else {
            stage1_scratch[SCRATCH_CHUNK_META_BASE + wid_x] =
                written | select(0u, SIGN_BIT, tie_overflow);
        }
    }
}
//!endif

//!if STAGE == 2
fn count_compacted_at_or_above(tid: u32, num_cands: u32, threshold_key: u32) -> u32 {
    var local_count = 0u;
    for (var i = tid; i < num_cands; i += WORKGROUP_SIZE) {
        let pair_off = SCRATCH_CAND_PAIRS_BASE + i * 2u;
        let v = bitcast<f32>(stage1_scratch[pair_off]);
        let idx = stage1_scratch[pair_off + 1u];
        if (idx != INVALID_TOKEN_IDX && is_candidate(v) && order_key(v) >= threshold_key) {
            local_count += 1u;
        }
    }
    return reduce_sum_u32(tid, local_count);
}

fn mass_compacted_at_or_above(
    tid: u32,
    num_cands: u32,
    max_val: f32,
    floor_key: u32,
    threshold_key: u32,
) -> f32 {
    var local_mass = 0.0;
    for (var i = tid; i < num_cands; i += WORKGROUP_SIZE) {
        let pair_off = SCRATCH_CAND_PAIRS_BASE + i * 2u;
        let v = bitcast<f32>(stage1_scratch[pair_off]);
        let idx = stage1_scratch[pair_off + 1u];
        let key = order_key(v);
        if (idx != INVALID_TOKEN_IDX && is_candidate(v) && key >= floor_key && key >= threshold_key) {
            local_mass += exp(v - max_val);
        }
    }
    return reduce_sum_f32(tid, local_mass);
}

fn reduce_best_pair_and_store(tid: u32, out_slot: u32, local_val: f32, local_idx: u32) {
    wg_f32[tid] = local_val;
    wg_u32[tid] = local_idx;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let ov = wg_f32[tid + stride];
            let oi = wg_u32[tid + stride];
            let cv = wg_f32[tid];
            let ci = wg_u32[tid];
            let take_other = (ci == INVALID_TOKEN_IDX && oi != INVALID_TOKEN_IDX)
                || (oi != INVALID_TOKEN_IDX && (ov > cv || (ov == cv && oi < ci)));
            if (take_other) {
                wg_f32[tid] = ov;
                wg_u32[tid] = oi;
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        stage1_scratch[SCRATCH_OUT_VALS_BASE + out_slot] = bitcast<u32>(wg_f32[0]);
        stage1_scratch[SCRATCH_OUT_IDXS_BASE + out_slot] = wg_u32[0];
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn stochastic_sample_stage2_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let wid_x = wid.x;
    let size = stoch_params.size;
    let temp = max(stoch_params.temperature, MIN_TEMPERATURE);
    let raw_top_k = stoch_params.top_k;
    let top_p = stoch_params.top_p;

//!if INDIRECT_SEED
    let seed_lo = step_words[STEP_WORD_SEED_LO];
    let seed_hi = step_words[STEP_WORD_SEED_HI];
//!else
    let seed_lo = stoch_params.seed_lo;
    let seed_hi = stoch_params.seed_hi;
//!endif

    var cmax = NEG_INF;
    for (var w = tid; w < STAGE1_WGS; w += WORKGROUP_SIZE) {
        let v = bitcast<f32>(stage1_scratch[SCRATCH_CHUNK_MAX_BASE + w]);
        if (is_candidate(v)) {
            cmax = max(cmax, v);
        }
    }
    let max_val = reduce_max_f32(tid, cmax);

    let is_pure_gumbel = (raw_top_k == 0u || raw_top_k >= size) && (top_p <= 0.0 || top_p >= 1.0);
    if (is_pure_gumbel) {
        let chunk_size = (size + STAGE1_WGS - 1u) / STAGE1_WGS;
        let start = min(wid_x * chunk_size, size);
        let end = min(start + chunk_size, size);
        var best_val = NEG_INF;
        var best_idx = INVALID_TOKEN_IDX;
        for (var m = start + tid; m < end; m += WORKGROUP_SIZE) {
            let v = logits[m];
            if (is_candidate(v)) {
                let p = (v - max_val) / temp + gumbel_noise(seed_lo, seed_hi, m);
                if (best_idx == INVALID_TOKEN_IDX || p > best_val || (p == best_val && m < best_idx)) {
                    best_val = p;
                    best_idx = m;
                }
            }
        }
        reduce_best_pair_and_store(tid, wid_x, best_val, best_idx);
        return;
    }

    if (raw_top_k >= 1u && raw_top_k <= STAGE1_MAX_TOPK && raw_top_k < size) {
        var my_ovf = 0u;
        for (var w = tid; w < STAGE1_WGS; w += WORKGROUP_SIZE) {
            if ((stage1_scratch[SCRATCH_CHUNK_META_BASE + w] & SIGN_BIT) != 0u) {
                my_ovf += 1u;
            }
        }
        let any_overflow = reduce_sum_u32(tid, my_ovf) > 0u;
        if (!any_overflow) {
            let num_cands = STAGE1_WGS * raw_top_k;
            var top_k_key = 0u;
            for (var step = 0u; step < KEY_BITS; step += 1u) {
                let probe = top_k_key | (1u << (KEY_TOP_BIT - step));
                let count = count_compacted_at_or_above(tid, num_cands, probe);
                top_k_key = select(top_k_key, probe, count >= raw_top_k);
            }
            var top_p_key = 0u;
            if (top_p > 0.0 && top_p < 1.0) {
                let total_mass = mass_compacted_at_or_above(tid, num_cands, max_val, top_k_key, 0u);
                let target_mass = top_p * total_mass;
                for (var step = 0u; step < KEY_BITS; step += 1u) {
                    let probe = top_p_key | (1u << (KEY_TOP_BIT - step));
                    let mass = mass_compacted_at_or_above(tid, num_cands, max_val, top_k_key, probe);
                    top_p_key = select(top_p_key, probe, mass >= target_mass);
                }
            }
            var best_val = NEG_INF;
            var best_idx = INVALID_TOKEN_IDX;
            for (var i = tid; i < num_cands; i += WORKGROUP_SIZE) {
                let pair_off = SCRATCH_CAND_PAIRS_BASE + i * 2u;
                let v = bitcast<f32>(stage1_scratch[pair_off]);
                let orig_idx = stage1_scratch[pair_off + 1u];
                let key = order_key(v);
                if (orig_idx != INVALID_TOKEN_IDX && is_candidate(v) && key >= top_k_key && key >= top_p_key) {
                    let p = (v - max_val) / temp + gumbel_noise(seed_lo, seed_hi, orig_idx);
                    if (best_idx == INVALID_TOKEN_IDX || p > best_val || (p == best_val && orig_idx < best_idx)) {
                        best_val = p;
                        best_idx = orig_idx;
                    }
                }
            }
            reduce_best_pair_and_store(tid, 0u, best_val, best_idx);
            return;
        }
    }

    if (raw_top_k == 0u && top_p > 0.0 && top_p < 1.0) {
        var my_bound = 0u;
        var my_mass = 0.0;
        for (var w = tid; w < STAGE1_WGS; w += WORKGROUP_SIZE) {
            my_bound = max(my_bound, stage1_scratch[SCRATCH_CHUNK_META_BASE + w]);
            let cm = bitcast<f32>(stage1_scratch[SCRATCH_CHUNK_MAX_BASE + w]);
            let ce = bitcast<f32>(stage1_scratch[SCRATCH_CHUNK_EXPSUM_BASE + w]);
            if (is_candidate(cm) && ce > 0.0) {
                my_mass += ce * exp(cm - max_val);
            }
        }
        let max_bound_key = reduce_max_u32(tid, my_bound);
        let total_mass = reduce_sum_f32(tid, my_mass);
        let target_mass = top_p * total_mass;
        let num_cands = STAGE1_WGS * STAGE1_MAX_TOPK;
        let safe_floor = select(max_bound_key + 1u, 0u, max_bound_key == 0u || max_bound_key == INVALID_TOKEN_IDX);
        let safe_mass = mass_compacted_at_or_above(tid, num_cands, max_val, safe_floor, safe_floor);
        let compacted_p_safe = (max_bound_key == 0u)
            || (max_bound_key < INVALID_TOKEN_IDX && safe_mass >= target_mass * TOP_P_SAFETY_MARGIN);
        if (compacted_p_safe) {
            var top_p_key = 0u;
            for (var step = 0u; step < KEY_BITS; step += 1u) {
                let probe = top_p_key | (1u << (KEY_TOP_BIT - step));
                let mass = mass_compacted_at_or_above(tid, num_cands, max_val, 0u, probe);
                top_p_key = select(top_p_key, probe, mass >= target_mass);
            }
            var best_val = NEG_INF;
            var best_idx = INVALID_TOKEN_IDX;
            for (var i = tid; i < num_cands; i += WORKGROUP_SIZE) {
                let pair_off = SCRATCH_CAND_PAIRS_BASE + i * 2u;
                let v = bitcast<f32>(stage1_scratch[pair_off]);
                let orig_idx = stage1_scratch[pair_off + 1u];
                let key = order_key(v);
                if (orig_idx != INVALID_TOKEN_IDX && is_candidate(v) && key >= top_p_key) {
                    let p = (v - max_val) / temp + gumbel_noise(seed_lo, seed_hi, orig_idx);
                    if (best_idx == INVALID_TOKEN_IDX || p > best_val || (p == best_val && orig_idx < best_idx)) {
                        best_val = p;
                        best_idx = orig_idx;
                    }
                }
            }
            reduce_best_pair_and_store(tid, 0u, best_val, best_idx);
            return;
        }
    }

    var fb_top_k_key = 0u;
    if (raw_top_k > 0u && raw_top_k < size) {
        for (var step = 0u; step < KEY_BITS; step += 1u) {
            let probe = fb_top_k_key | (1u << (KEY_TOP_BIT - step));
            let count = count_at_or_above(tid, size, probe);
            fb_top_k_key = select(fb_top_k_key, probe, count >= raw_top_k);
        }
    }
    var fb_top_p_key = 0u;
    if (top_p > 0.0 && top_p < 1.0) {
        let total_mass = mass_at_or_above(tid, size, max_val, fb_top_k_key, 0u);
        let target_mass = top_p * total_mass;
        for (var step = 0u; step < KEY_BITS; step += 1u) {
            let probe = fb_top_p_key | (1u << (KEY_TOP_BIT - step));
            let mass = mass_at_or_above(tid, size, max_val, fb_top_k_key, probe);
            fb_top_p_key = select(fb_top_p_key, probe, mass >= target_mass);
        }
    }
    var fb_best_val = NEG_INF;
    var fb_best_idx = INVALID_TOKEN_IDX;
    for (var m = tid; m < size; m += WORKGROUP_SIZE) {
        let v = logits[m];
        let key = order_key(v);
        if (is_candidate(v) && key >= fb_top_k_key && key >= fb_top_p_key) {
            let p = (v - max_val) / temp + gumbel_noise(seed_lo, seed_hi, m);
            if (fb_best_idx == INVALID_TOKEN_IDX || p > fb_best_val || (p == fb_best_val && m < fb_best_idx)) {
                fb_best_val = p;
                fb_best_idx = m;
            }
        }
    }
    reduce_best_pair_and_store(tid, 0u, fb_best_val, fb_best_idx);
}
//!endif
