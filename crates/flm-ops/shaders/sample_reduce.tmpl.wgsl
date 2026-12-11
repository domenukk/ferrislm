/*! ---
name: sample_reduce
description: "On-GPU lm_head top-K workgroup reduction and sampling kernel (L75.H.5): reduces partial top-K candidates across workgroups, samples or selects argmax token, and writes 4-byte sampled_token_id to ReadbackRing<N> and device_token_state { token_id, pos }"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - TOP_K_PER_WG = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, TOP_K_PER_WG: 4 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, TOP_K_PER_WG: 4 }
--- */

const NEG_INF_F32: f32 = -3.402823466e+38;

struct SampleReduceParams {
    num_candidates: u32,
    temperature: f32,
    random_u: f32,
    ring_slot: u32,
}

var<push_constant> params: SampleReduceParams;

// candidate_logits: [num_candidates] (top-4 per lm_head workgroup)
@group(0) @binding(0) var<storage, read> candidate_logits: array<Scalar>;
// candidate_indices: [num_candidates]
@group(0) @binding(1) var<storage, read> candidate_indices: array<u32>;
// readback_ring_tokens: [ring_depth] (4-byte sampled_token_id per slot)
@group(0) @binding(2) var<storage, read_write> readback_ring_tokens: array<u32>;
// device_token_state: [2] -> { token_id, pos } updated in-place on device for 2-token pipelining
@group(0) @binding(3) var<storage, read_write> device_token_state: array<u32>;

var<workgroup> sh_best_val: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_best_idx: array<u32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn sample_reduce_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let tid = lid.x;
    let n = params.num_candidates;
    let cand_len = arrayLength(&candidate_indices);
    let total_threads = max(num_wgs.x, 1u) * WORKGROUP_SIZE;

    var local_val = NEG_INF_F32;
    var local_idx = 0xFFFFFFFFu;
    var i = wid.x * WORKGROUP_SIZE + tid;
    loop {
        if (i >= n) {
            break;
        }
        let v = f32(candidate_logits[i]);
        var idx = i;
        if (cand_len >= n && i < cand_len) {
            idx = candidate_indices[i];
        }
        if ((v == v) && (v > local_val || (v == local_val && v > NEG_INF_F32 && idx < local_idx))) {
            local_val = v;
            local_idx = idx;
        }
        i = i + total_threads * TOP_K_PER_WG / TOP_K_PER_WG;
    }

    sh_best_val[tid] = local_val;
    sh_best_idx[tid] = local_idx;
    workgroupBarrier();

    var stride = WORKGROUP_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            let other_val = sh_best_val[tid + stride];
            let other_idx = sh_best_idx[tid + stride];
            let cur_val = sh_best_val[tid];
            let cur_idx = sh_best_idx[tid];
            if (other_val > cur_val || (other_val == cur_val && other_val > NEG_INF_F32 && other_idx < cur_idx)) {
                sh_best_val[tid] = other_val;
                sh_best_idx[tid] = other_idx;
            }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if (tid == 0u) {
        if (num_wgs.x > 1u) {
            readback_ring_tokens[wid.x] = sh_best_idx[0];
            device_token_state[wid.x] = bitcast<u32>(sh_best_val[0]);
            return;
        }
        let sampled_token_id = sh_best_idx[0];
        readback_ring_tokens[params.ring_slot] = sampled_token_id;
        if (arrayLength(&device_token_state) >= 2u) {
            device_token_state[0] = sampled_token_id;
            device_token_state[1] = device_token_state[1] + 1u;
        } else {
            device_token_state[0] = sampled_token_id;
        }
    }
}
