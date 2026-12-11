// verification-level: V5
//! Level 5 Streaming Equivalence (`ExecutionClass::R` vs `ExecutionClass::S`) (`L88.A.3`, `docs/design/conformance_and_benchmarks.md` §9.6).
//!
//! Runs a 2-layer, 8-expert seeded non-zero tiny MoE model in fully-resident mode
//! (`ExecutionClass::R`, `slots = 16`) vs streaming mode with tight slot constraints
//! (`ExecutionClass::S`, `slots = 3` forcing continuous LRU eviction and slot thrashing),
//! and asserts `rel_l2 < 1e-6` on output logits across prefill and multi-step decode in `< 1s`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use flm_common::{
    AttentionKind, CfgIdx, ExecutionClass, ExpertCount, ExpertId, ExpertLayout, HeadCount, KdaSpec,
    LayerIdx, LayerPlan, MlpKind, MlpSpec, MoeSpec, ResidencyPolicy, RoutingSpec, SharedExpertSpec,
    SigmoidGroupTopKSpec,
};
use flm_engine::{
    SessionState, decode_step, prefill, state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::MlpModule};
use flm_ops::CpuDevice;
use flm_stream::{ResidencyManager, SlotId, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::ComputeDevice;

const NUM_MOE_LAYERS: usize = 2;
const NUM_EXPERTS_PER_LAYER: usize = 8;
const TOP_K_EXPERTS: usize = 3;
const TOTAL_ROUTED_EXPERTS: usize = NUM_MOE_LAYERS * NUM_EXPERTS_PER_LAYER;
const CLASS_R_SLOTS: usize = TOTAL_ROUTED_EXPERTS;
const CLASS_S_TIGHT_SLOTS: usize = 3;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 64;
const VOCAB_SIZE: usize = 128;
const MODEL_SEED: u64 = 0x88A3_5EED_CAFE_BEEF;
const MAX_LOGIT_REL_L2: f64 = 1e-6;
const MAX_WALL_TIME_SECS: f64 = if cfg!(debug_assertions) { 5.0 } else { 1.0 };

fn build_two_layer_eight_expert_config() -> ModelConfig {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    cfg.num_hidden_layers = NUM_MOE_LAYERS;
    cfg.hidden_size = HIDDEN_SIZE;
    cfg.intermediate_size = INTERMEDIATE_SIZE;
    cfg.moe_intermediate_size = INTERMEDIATE_SIZE;
    cfg.moe_shared_expert_intermediate_size = INTERMEDIATE_SIZE;
    cfg.vocab_size = VOCAB_SIZE;
    cfg.num_experts = NUM_EXPERTS_PER_LAYER;
    cfg.num_experts_per_tok = TOP_K_EXPERTS;
    cfg.first_k_dense_replace = 0;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 256;

    let layers = (0..NUM_MOE_LAYERS)
        .map(|idx| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(0),
        })
        .collect();

    let mut spec = cfg.to_spec();
    spec.dims = flm_common::Dims {
        hidden_size: HIDDEN_SIZE,
        vocab_size: VOCAB_SIZE,
        num_hidden_layers: NUM_MOE_LAYERS,
        max_position_embeddings: 8192,
        tie_word_embeddings: false,
    };
    spec.layers = layers;
    spec.attn_cfgs = vec![flm_common::AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount::new(4),
        head_dim: 16,
        conv_kernel_size: 4,
        conv_dim: HIDDEN_SIZE,
    })];
    spec.mlp_cfgs = vec![MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(NUM_EXPERTS_PER_LAYER),
        top_k: ExpertCount::new(TOP_K_EXPERTS),
        shared: Some(SharedExpertSpec {
            intermediate: INTERMEDIATE_SIZE,
            gated: true,
        }),
        intermediate: INTERMEDIATE_SIZE,
        act: flm_common::ActKind::Swiglu,
        routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group: 2,
            topk_group: 2,
            expert_bias: true,
            scaling: 1.0,
            norm_topk: true,
        })),
        layout: ExpertLayout::PerExpert,
    })];
    spec.residency = ResidencyPolicy::StreamedExperts(flm_common::StreamOptions {
        slots: CLASS_S_TIGHT_SLOTS,
        ..Default::default()
    });
    cfg.cached_spec = Some(spec);

    cfg
}

fn simulate_expert_slot_paging(
    residency: &mut ResidencyManager,
    num_slots: usize,
    active_experts: &[(usize, usize)],
) -> usize {
    let mut evictions = 0usize;
    let mut occupied_slots = (0..NUM_MOE_LAYERS)
        .flat_map(|l| (0..NUM_EXPERTS_PER_LAYER).map(move |e| (l, e)))
        .filter(|&(l, e)| {
            matches!(
                residency.lookup(LayerIdx::new(l), ExpertId::new(e)),
                flm_stream::Residency::Resident(_)
            )
        })
        .count();

    for &(layer_idx, expert_idx) in active_experts {
        let layer = LayerIdx::new(layer_idx);
        let expert = ExpertId::new(expert_idx);
        if matches!(
            residency.lookup(layer, expert),
            flm_stream::Residency::Resident(_)
        ) {
            continue;
        }
        let target_slot = if occupied_slots < num_slots {
            let s = SlotId::new(occupied_slots);
            occupied_slots += 1;
            s
        } else {
            match residency.evict() {
                Ok(evicted_slot) => {
                    evictions += 1;
                    evicted_slot
                }
                Err(_err) => SlotId::new(0),
            }
        };
        residency.mark_resident(layer, expert, target_slot);
    }
    evictions
}

#[test]
fn test_streaming_equivalence_class_r_vs_s_under_tight_slot_thrashing() {
    let cfg = build_two_layer_eight_expert_config();
    let spec = cfg.to_spec();

    // Verify ExecutionPlan classification for Class R (16 slots) vs Class S (3 slots)
    let caps = flm_common::HostCapabilities::new(8 << 30, 134_217_728, 268_435_456, true);
    let base_plan =
        flm_common::ExecutionPlan::derive(&spec, &caps, &flm_common::SessionShape::default())
            .expect("derive base execution plan");
    let plan_r = base_plan
        .clone()
        .with_resolved_residency(CLASS_R_SLOTS, TOTAL_ROUTED_EXPERTS);
    let plan_s = base_plan.with_resolved_residency(CLASS_S_TIGHT_SLOTS, TOTAL_ROUTED_EXPERTS);
    assert_eq!(plan_r.class, ExecutionClass::R);
    assert_eq!(plan_s.class, ExecutionClass::S);
    assert_eq!(plan_r.slot_pool_size, CLASS_R_SLOTS);
    assert_eq!(plan_s.slot_pool_size, CLASS_S_TIGHT_SLOTS);

    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = build_seeded_random_model(Arc::clone(&dev), &cfg, MODEL_SEED);
    assert_eq!(model.layers.len(), NUM_MOE_LAYERS);
    for layer in &mut model.layers {
        match &mut layer.mlp {
            MlpModule::Moe(moe) => {
                moe.top_k = TOP_K_EXPERTS;
                assert_eq!(moe.num_experts, NUM_EXPERTS_PER_LAYER);
                assert_eq!(moe.top_k, TOP_K_EXPERTS);
            }
            MlpModule::Dense(_) => panic!("expected all 2 layers to be MoE"),
        }
    }

    // Build Class R session (slots = 16, all 16 routed experts across 2 layers fit without eviction)
    let opts_r = StreamOptions {
        slots: CLASS_R_SLOTS,
        ..Default::default()
    };
    let pool_r: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(dev.as_ref(), &opts_r).expect("pool R"));
    let mut residency_r = ResidencyManager::new(CLASS_R_SLOTS);
    let all_experts: Vec<(usize, usize)> = (0..NUM_MOE_LAYERS)
        .flat_map(|l| (0..NUM_EXPERTS_PER_LAYER).map(move |e| (l, e)))
        .collect();
    let evictions_r = simulate_expert_slot_paging(&mut residency_r, CLASS_R_SLOTS, &all_experts);
    assert_eq!(evictions_r, 0, "Class R must never evict any routed expert");

    let mut state_r = SessionState::from_config(&cfg)
        .with_slot_pool(pool_r)
        .with_residency(residency_r);
    state_r.force_cpu = true;

    // Build Class S session (slots = 3, forcing continuous eviction across 8 experts per layer)
    let opts_s = StreamOptions {
        slots: CLASS_S_TIGHT_SLOTS,
        ..Default::default()
    };
    let pool_s: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(dev.as_ref(), &opts_s).expect("pool S"));
    let mut residency_s = ResidencyManager::new(CLASS_S_TIGHT_SLOTS);
    let evictions_s =
        simulate_expert_slot_paging(&mut residency_s, CLASS_S_TIGHT_SLOTS, &all_experts);
    assert!(
        evictions_s >= TOTAL_ROUTED_EXPERTS - CLASS_S_TIGHT_SLOTS,
        "Class S with slots = 3 must continuously evict and thrash across 16 routed experts (got {evictions_s} evictions)"
    );

    let mut state_s = SessionState::from_config(&cfg)
        .with_slot_pool(pool_s)
        .with_residency(residency_s);
    state_s.force_cpu = true;

    let start = Instant::now();

    // 1. Prefill equivalence check
    let prompt_tokens = [3_u32, 17];
    let mut logits_r = vec![0.0f32; VOCAB_SIZE];
    let mut logits_s = vec![0.0f32; VOCAB_SIZE];

    prefill(&model, &prompt_tokens, &mut state_r, None, &mut logits_r).expect("prefill Class R");
    prefill(&model, &prompt_tokens, &mut state_s, None, &mut logits_s).expect("prefill Class S");

    let prefill_l2 = rel_l2(&logits_r, &logits_s);
    assert!(
        prefill_l2 < MAX_LOGIT_REL_L2,
        "Prefill logits diverged between Class R and Class S: rel_l2={prefill_l2:.3e} >= {MAX_LOGIT_REL_L2:.3e}"
    );
    assert!(
        logits_r.iter().any(|&x| x.abs() > 1e-5),
        "Seeded model prefill logits must be non-zero"
    );

    // 2. Multi-step decode equivalence under continuous slot eviction
    let decode_tokens = [55_u32, 12, 108];
    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        // Force slot thrashing on Class S residency before each decode step
        if let Some(res_s) = state_s.residency_mut() {
            let thrash_seq = [
                (0, (step_idx * 3) % NUM_EXPERTS_PER_LAYER),
                (0, (step_idx * 3 + 1) % NUM_EXPERTS_PER_LAYER),
                (1, (step_idx * 5 + 2) % NUM_EXPERTS_PER_LAYER),
                (1, (step_idx * 5 + 4) % NUM_EXPERTS_PER_LAYER),
            ];
            let step_evictions =
                simulate_expert_slot_paging(res_s, CLASS_S_TIGHT_SLOTS, &thrash_seq);
            assert!(step_evictions > 0);
        }

        decode_step(&model, tok, &mut state_r, &mut logits_r).expect("decode_step Class R");
        decode_step(&model, tok, &mut state_s, &mut logits_s).expect("decode_step Class S");

        let step_l2 = rel_l2(&logits_r, &logits_s);
        assert!(
            step_l2 < MAX_LOGIT_REL_L2,
            "Decode step {step_idx} logits diverged between Class R and Class S: rel_l2={step_l2:.3e} >= {MAX_LOGIT_REL_L2:.3e}"
        );
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    assert!(
        elapsed_secs < MAX_WALL_TIME_SECS,
        "Level 5 streaming equivalence test took {elapsed_secs:.3}s (must complete in < {MAX_WALL_TIME_SECS:.1}s)"
    );
}
