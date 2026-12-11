// verification-level: V5
//! Integration test for `L110.D.1`: Hybrid CPU/GPU Cold-Expert MoE Execution (`op_offload_min_batch_size`)
//! Over Unpinned `MAP_SHARED` + `MADV_RANDOM` `.flm` `mmap`.
#![cfg(test)]

use flm_common::{ExpertId, LayerIdx};
use flm_quant::f32_to_bf16_bits;
use flm_stream::{
    COLD_EXPERT_OUTPUT_UPLOAD_BYTES, EwmaPromotionTracker, ExpertBundleRef,
    FULL_SLOT_BUNDLE_UPLOAD_BYTES, HybridMoeDims, HybridMoeExecutionPolicy, HybridMoeLayerView,
    ResidencyManager, advise_unpinned_cold_expert_slice, execute_hybrid_moe_step,
    read_proc_self_vm_pin_kb,
};

const NUM_EXPERTS: usize = 16;
const HOT_SLOT_POOL_CAPACITY: usize = 4;
const TOP_K: usize = 6;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 64;
const GROUP_SIZE: usize = 64;
const DECODE_STEPS_VMPIN_CHECK: usize = 64;

struct SyntheticExpertBuffers {
    gate_w: Vec<u8>,
    gate_s: Vec<u8>,
    gate_b: Vec<u8>,
    up_w: Vec<u8>,
    up_s: Vec<u8>,
    up_b: Vec<u8>,
    down_w: Vec<u8>,
    down_s: Vec<u8>,
    down_b: Vec<u8>,
}

impl SyntheticExpertBuffers {
    fn from_seed(expert_idx: usize) -> Self {
        let words_gate_up = INTERMEDIATE_SIZE * (HIDDEN_SIZE >> 3);
        let groups_gate_up = INTERMEDIATE_SIZE * HIDDEN_SIZE.div_ceil(GROUP_SIZE);
        let words_down = HIDDEN_SIZE * (INTERMEDIATE_SIZE >> 3);
        let groups_down = HIDDEN_SIZE * INTERMEDIATE_SIZE.div_ceil(GROUP_SIZE);

        let build_words = |salt: usize, count: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 4);
            for i in 0..count {
                let nib0 = u32::try_from((expert_idx * 13 + i * 7 + salt) % 15 + 1).unwrap_or(1);
                let nib1 = u32::try_from((expert_idx * 17 + i * 5 + salt) % 15 + 1).unwrap_or(1);
                let packed = nib0
                    | (nib1 << 4)
                    | (nib0 << 8)
                    | (nib1 << 12)
                    | (nib0 << 16)
                    | (nib1 << 20)
                    | (nib0 << 24)
                    | (nib1 << 28);
                bytes.extend_from_slice(&packed.to_le_bytes());
            }
            bytes
        };

        let build_scales = |base_scale: f32, count: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 2);
            for i in 0..count {
                let rem = u16::try_from((expert_idx + i) % 5).map_or(0.0, f32::from);
                let s = base_scale * (1.0 + 0.05 * rem);
                bytes.extend_from_slice(&f32_to_bf16_bits(s).to_le_bytes());
            }
            bytes
        };

        let build_biases = |base_bias: f32, count: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 2);
            for _ in 0..count {
                bytes.extend_from_slice(&f32_to_bf16_bits(base_bias).to_le_bytes());
            }
            bytes
        };

        Self {
            gate_w: build_words(1, words_gate_up),
            gate_s: build_scales(0.04, groups_gate_up),
            gate_b: build_biases(-0.12, groups_gate_up),
            up_w: build_words(2, words_gate_up),
            up_s: build_scales(0.05, groups_gate_up),
            up_b: build_biases(-0.10, groups_gate_up),
            down_w: build_words(3, words_down),
            down_s: build_scales(0.06, groups_down),
            down_b: build_biases(-0.08, groups_down),
        }
    }

    fn as_bundle_ref(&self) -> ExpertBundleRef<'_> {
        ExpertBundleRef {
            gate_w: &self.gate_w,
            gate_s: &self.gate_s,
            gate_b: &self.gate_b,
            up_w: &self.up_w,
            up_s: &self.up_s,
            up_b: &self.up_b,
            down_w: &self.down_w,
            down_s: &self.down_s,
            down_b: &self.down_b,
            bit_width: 4,
        }
    }
}

fn build_routed_top_k_for_step(step: usize, batch_size: usize) -> Vec<(Vec<usize>, Vec<f32>)> {
    let mut routes = Vec::with_capacity(batch_size);
    let top_k_f32 = u16::try_from(TOP_K).map_or(6.0, f32::from);
    for tok in 0..batch_size {
        let mut indices = Vec::with_capacity(TOP_K);
        // Include 2 hot resident experts (0, 1) and 4 rotating cold experts in [4..16]
        // guaranteeing >= 2 cold misses per step against HotSlotPool capacity 4.
        indices.push(0);
        indices.push(1);
        for k in 0..(TOP_K - 2) {
            let cold_id = 4 + ((step * 3 + tok * 5 + k * 2) % (NUM_EXPERTS - 4));
            indices.push(cold_id);
        }
        let weights = vec![1.0 / top_k_f32; TOP_K];
        routes.push((indices, weights));
    }
    routes
}

fn build_seeded_activations(step: usize, batch_size: usize) -> Vec<f32> {
    let total = batch_size * HIDDEN_SIZE;
    let mut x = Vec::with_capacity(total);
    for i in 0..total {
        let rem = u16::try_from((step * 19 + i * 11) % 29).map_or(0.0, f32::from);
        let val = 0.25 + 0.5 * (rem / 29.0);
        x.push(val);
    }
    x
}

#[test]
fn test_hybrid_cold_expert_cpu_qmv_matches_gpu_slot_pool() {
    let layer = LayerIdx::new(0);
    let expert_storage: Vec<SyntheticExpertBuffers> = (0..NUM_EXPERTS)
        .map(SyntheticExpertBuffers::from_seed)
        .collect();
    let shared_storage = SyntheticExpertBuffers::from_seed(99);

    for exp in &expert_storage {
        let advise_res = advise_unpinned_cold_expert_slice(&exp.gate_w);
        assert!(
            advise_res.is_ok(),
            "advise_unpinned_cold_expert_slice must succeed on cold expert slice"
        );
    }

    let bundles: Vec<ExpertBundleRef<'_>> = expert_storage
        .iter()
        .map(SyntheticExpertBuffers::as_bundle_ref)
        .collect();
    let shared_ref = shared_storage.as_bundle_ref();
    let layer_view = HybridMoeLayerView {
        layer,
        bundles: &bundles,
        shared_bundle: Some(&shared_ref),
        dims: HybridMoeDims::new(HIDDEN_SIZE, INTERMEDIATE_SIZE, GROUP_SIZE),
    };

    // Test M in {1, 4} decode steps: HybridMoeExecutionPolicy enabled vs full GPU SlotPool upload.
    for &m_tokens in &[1usize, 4usize] {
        let mut residency_hybrid =
            ResidencyManager::new_with_topology(HOT_SLOT_POOL_CAPACITY, &[NUM_EXPERTS]);
        let mut residency_full_gpu =
            ResidencyManager::new_with_topology(HOT_SLOT_POOL_CAPACITY, &[NUM_EXPERTS]);

        for hot_idx in 0..HOT_SLOT_POOL_CAPACITY {
            let admit_h = residency_hybrid.admit_and_pin_ephemeral(layer, ExpertId::new(hot_idx));
            assert!(admit_h.is_ok(), "Hot slot admission must succeed");
            residency_hybrid.unpin(&[(layer, ExpertId::new(hot_idx))]);

            let admit_g = residency_full_gpu.admit_and_pin_ephemeral(layer, ExpertId::new(hot_idx));
            assert!(admit_g.is_ok(), "Hot slot admission must succeed");
            residency_full_gpu.unpin(&[(layer, ExpertId::new(hot_idx))]);
        }

        let mut tracker_hybrid = EwmaPromotionTracker::new();
        let mut tracker_gpu = EwmaPromotionTracker::new();

        let hybrid_policy = HybridMoeExecutionPolicy::new();
        let full_gpu_policy = HybridMoeExecutionPolicy::full_gpu_slot_upload();

        let routes = build_routed_top_k_for_step(0, m_tokens);
        let x_batch = build_seeded_activations(0, m_tokens);

        let mut out_hybrid = vec![0.0f32; m_tokens * HIDDEN_SIZE];
        let mut out_full_gpu = vec![0.0f32; m_tokens * HIDDEN_SIZE];

        let tel_hybrid = execute_hybrid_moe_step(
            layer_view,
            &routes,
            &x_batch,
            &mut residency_hybrid,
            &mut tracker_hybrid,
            &hybrid_policy,
            &mut out_hybrid,
        );
        assert!(tel_hybrid.is_ok(), "Hybrid MoE step must succeed");
        let tel_hybrid = match tel_hybrid {
            Ok(t) => t,
            Err(e) => panic!("unexpected error: {e}"),
        };

        let tel_gpu = execute_hybrid_moe_step(
            layer_view,
            &routes,
            &x_batch,
            &mut residency_full_gpu,
            &mut tracker_gpu,
            &full_gpu_policy,
            &mut out_full_gpu,
        );
        assert!(tel_gpu.is_ok(), "Full GPU SlotPool MoE step must succeed");
        let tel_gpu = match tel_gpu {
            Ok(t) => t,
            Err(e) => panic!("unexpected error: {e}"),
        };

        assert!(
            tel_hybrid.cpu_cold_qmv_misses >= 2,
            "Expected >= 2 cold misses for M={m_tokens} with top_k=6 and capacity=4, got {}",
            tel_hybrid.cpu_cold_qmv_misses
        );

        let max_abs_diff = out_hybrid
            .iter()
            .zip(out_full_gpu.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_abs_diff < 1e-5,
            "M={m_tokens} hybrid CPU cold QMV vs full GPU SlotPool max_abs_diff={max_abs_diff} >= 1e-5"
        );

        assert_eq!(
            residency_hybrid.metrics().host_to_device_bytes_per_miss,
            COLD_EXPERT_OUTPUT_UPLOAD_BYTES,
            "M={m_tokens} hybrid cold miss must upload 8192 B (2048 * 4 B output vector) instead of 1,327,104 B"
        );
        assert_eq!(
            residency_hybrid.metrics().host_to_device_bytes_per_miss(),
            8192,
            "StreamingMetrics::host_to_device_bytes_per_miss must equal 8192 B"
        );
        assert_eq!(
            tel_gpu.host_to_device_bytes_per_miss, FULL_SLOT_BUNDLE_UPLOAD_BYTES,
            "Full GPU SlotPool policy must record 1,327,104 B (write_slot_bundle)"
        );
        assert_eq!(FULL_SLOT_BUNDLE_UPLOAD_BYTES, 1_327_104);
    }

    // Execute 64 decode steps and verify /proc/self/status VmPin remains 0 kB throughout.
    let mut residency_64 =
        ResidencyManager::new_with_topology(HOT_SLOT_POOL_CAPACITY, &[NUM_EXPERTS]);
    for hot_idx in 0..HOT_SLOT_POOL_CAPACITY {
        let admit_res = residency_64.admit_and_pin_ephemeral(layer, ExpertId::new(hot_idx));
        assert!(admit_res.is_ok(), "Initial hot admission must succeed");
        residency_64.unpin(&[(layer, ExpertId::new(hot_idx))]);
    }
    let mut tracker_64 = EwmaPromotionTracker::new();
    let policy_64 = HybridMoeExecutionPolicy::new();
    let mut out_step = vec![0.0f32; HIDDEN_SIZE];

    for step in 0..DECODE_STEPS_VMPIN_CHECK {
        let routes = build_routed_top_k_for_step(step, 1);
        let x_step = build_seeded_activations(step, 1);
        let step_res = execute_hybrid_moe_step(
            layer_view,
            &routes,
            &x_step,
            &mut residency_64,
            &mut tracker_64,
            &policy_64,
            &mut out_step,
        );
        assert!(step_res.is_ok(), "Step {step} must succeed");
        let tel = match step_res {
            Ok(t) => t,
            Err(e) => panic!("step {step} error: {e}"),
        };
        assert_eq!(
            tel.vm_pin_kb, 0,
            "VmPin must remain 0 kB at decode step {step}"
        );
    }

    assert_eq!(
        read_proc_self_vm_pin_kb(),
        0,
        "/proc/self/status VmPin must remain 0 kB after 64 decode steps"
    );
}
