/*! ---
name: router_resolve_slots
description: "On-device Two-Tier DeviceResidencyLut resolution of router.indices[0..top_k] -> router.slots[0..top_k], miss_mask, and chunk_mask (L75.H.1)"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 32 }
--- */

struct RouterResolveParams {
    layer_idx: u32,
    top_k: u32,
    lut_stride: u32,
    slots_per_chunk: u32,
}

var<push_constant> params: RouterResolveParams;

@group(0) @binding(0) var<storage, read> router_indices: array<u32>;
@group(0) @binding(1) var<storage, read> residency_lut: array<u32>;
@group(0) @binding(2) var<storage, read_write> router_slots: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_masks: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> router_weights: array<f32>;

const DEVICE_LUT_MISS_BIT: u32 = 0x80000000u;

const SOFT_MISS_ENERGY_EPS: f32 = 1e-6;

fn compute_soft_miss_beta_hit(e_full: f32, e_hit: f32) -> f32 {
    if (e_hit <= 0.0) {
        return 0.0;
    }
    return sqrt(e_full / (e_hit + SOFT_MISS_ENERGY_EPS));
}

fn compute_shared_expert_scale(alpha_shared_comp: f32, m_miss: u32) -> f32 {
    return 1.0 + alpha_shared_comp * f32(m_miss);
}

const DEVICE_LUT_SLOT_MASK: u32 = 0x7FFFFFFFu;
const SOFT_MISS_RENORM_BIT: u32 = 0x80000000u;

var<workgroup> wg_masks: array<atomic<u32>, 3>;
var<workgroup> wg_weights: array<f32, WORKGROUP_SIZE>;
var<workgroup> wg_hit: array<u32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn router_resolve_slots_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let top_k = params.top_k & DEVICE_LUT_SLOT_MASK;
    let renormalize_weights = (params.top_k & SOFT_MISS_RENORM_BIT) != 0u;
    if (tid == 0u) {
        atomicStore(&wg_masks[0], 0u);
        atomicStore(&wg_masks[1], 0u);
        atomicStore(&wg_masks[2], 0u);
    }
    wg_weights[tid] = 0.0;
    wg_hit[tid] = 0u;
    workgroupBarrier();

    if (tid < top_k) {
        let expert_id = router_indices[tid];
        let lut_idx = params.layer_idx * params.lut_stride + expert_id;
        let entry = residency_lut[lut_idx];
        wg_weights[tid] = router_weights[tid];
        if ((entry & DEVICE_LUT_MISS_BIT) != 0u) {
            router_slots[tid] = DEVICE_LUT_MISS_BIT;
            if (tid < 32u) {
                atomicOr(&wg_masks[0], 1u << tid);
            }
        } else {
            let slot_id = entry & DEVICE_LUT_SLOT_MASK;
            router_slots[tid] = slot_id;
            wg_hit[tid] = 1u;
            if (params.slots_per_chunk > 0u) {
                let chunk_idx = slot_id / params.slots_per_chunk;
                if (chunk_idx < 32u) {
                    atomicOr(&wg_masks[1], 1u << chunk_idx);
                } else if (chunk_idx < 64u) {
                    atomicOr(&wg_masks[2], 1u << (chunk_idx - 32u));
                }
            }
        }
    }
    workgroupBarrier();
    let miss_mask = atomicLoad(&wg_masks[0]);
    if (renormalize_weights && miss_mask != 0u && tid < top_k) {
        var total_w = 0.0;
        var hit_w = 0.0;
        let bound_k = min(top_k, WORKGROUP_SIZE);
        for (var k = 0u; k < bound_k; k = k + 1u) {
            let wk = wg_weights[k];
            total_w = total_w + wk;
            if (wg_hit[k] != 0u) {
                hit_w = hit_w + wk;
            }
        }
        if (wg_hit[tid] == 0u) {
            router_weights[tid] = 0.0;
        } else if (hit_w > SOFT_MISS_ENERGY_EPS) {
            router_weights[tid] = wg_weights[tid] * (total_w / hit_w);
        }
    }
    if (tid == 0u) {
        atomicStore(&out_masks[1], atomicLoad(&wg_masks[1]));
        atomicStore(&out_masks[2], atomicLoad(&wg_masks[2]));
    }
    storageBarrier();
    if (tid == 0u) {
        atomicStore(&out_masks[0], miss_mask);
    }
}
