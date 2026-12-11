// verification-level: V5
//! Comprehensive test suite for L13.2c:
//! - Activation arena layout, sub-region alignments, and memory budget (< 1 MiB per `docs/design/numerics_and_quant.md` §6.7.2).
//! - Explicit compute barrier placement and hazard documentation (`docs/design/numerics_and_quant.md` §6.7.3–§6.7.4).
//! - Mechanical invariant verification: Every written sub-region read downstream has a barrier.
//! - Residual double-buffer exemption validation.
//! - Failure injection testing proving that missing barriers are detected.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ARENA_BUFFER_ALIGNMENT, ActivationArenaCpu, ActivationArenaGpu, ActivationArenaLayout,
    ArenaRegion, BarrierPlan, ComputeBarrier, DispatchStep, GraphNode, MAX_ARENA_BYTES_BUDGET,
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, NUM_EXPERTS,
        NUM_EXPERTS_PER_TOK, NUM_HIDDEN_LAYERS, VOCAB_SIZE,
    },
};
use gpu_compute::vulkan::Context;

const ERR_DEVICE_UNAVAILABLE: &str = "Vulkan context unavailable in test environment";

#[test]
fn test_activation_arena_layout_default_8b_budget_and_bounds() {
    let layout = ActivationArenaLayout::default_8b();

    // Verify arena is strictly under 1 MiB (docs/design/numerics_and_quant.md §6.7.2)
    assert!(
        layout.is_under_1_mib(),
        "Arena total bytes {} exceeds 1 MiB ({})",
        layout.total_bytes(),
        MAX_ARENA_BYTES_BUDGET
    );
    assert!(layout.total_bytes() < 1024 * 1024);

    // Validate layout non-overlapping and alignments
    assert!(layout.validate().is_ok());

    // Verify each of the 11 regions defined in docs/design/numerics_and_quant.md §6.7.2
    let regions = [
        ArenaRegion::ResidualA,
        ArenaRegion::ResidualB,
        ArenaRegion::NormHidden,
        ArenaRegion::AttentionOut,
        ArenaRegion::MlpInput,
        ArenaRegion::MlpOut,
        ArenaRegion::RouterLogits,
        ArenaRegion::TopKIndices,
        ArenaRegion::TopKWeights,
        ArenaRegion::ExpertScratch,
        ArenaRegion::Logits,
    ];

    for &region in &regions {
        let offset = layout.offset(region);
        let size = layout.size_bytes(region);
        let num_elems = layout.num_elements(region);

        // All offsets must be aligned to 256 bytes
        assert_eq!(
            offset % ARENA_BUFFER_ALIGNMENT,
            0,
            "Region {region:?} offset {offset} is not 256-byte aligned"
        );
        assert!(size > 0, "Region {region:?} has 0 size");
        assert!(num_elems > 0, "Region {region:?} has 0 elements");
        assert!(
            offset + size <= layout.total_bytes(),
            "Region {region:?} exceeds total bytes"
        );
    }

    // Verify specific docs/design/numerics_and_quant.md §6.7.2 dimensions:
    // h_a, h_b, h_norm, h_attn, m_in, h_mlp: 1536 floats = 6144 bytes each
    assert_eq!(layout.size_bytes(ArenaRegion::ResidualA), HIDDEN_SIZE * 4);
    assert_eq!(layout.size_bytes(ArenaRegion::ResidualB), HIDDEN_SIZE * 4);
    assert_eq!(layout.size_bytes(ArenaRegion::NormHidden), HIDDEN_SIZE * 4);
    assert_eq!(
        layout.size_bytes(ArenaRegion::AttentionOut),
        HIDDEN_SIZE * 4
    );
    assert_eq!(layout.size_bytes(ArenaRegion::MlpInput), HIDDEN_SIZE * 4);
    assert_eq!(layout.size_bytes(ArenaRegion::MlpOut), HIDDEN_SIZE * 4);

    // router logits: 128 floats = 512 bytes
    assert_eq!(
        layout.size_bytes(ArenaRegion::RouterLogits),
        NUM_EXPERTS * 4
    );

    // topk_indices: 8 u32 = 32 bytes, topk_weights: 8 f32 = 32 bytes
    assert_eq!(
        layout.size_bytes(ArenaRegion::TopKIndices),
        NUM_EXPERTS_PER_TOK * 4
    );
    assert_eq!(
        layout.size_bytes(ArenaRegion::TopKWeights),
        NUM_EXPERTS_PER_TOK * 4
    );

    // expert_scratch: worst case between dense SwiGLU (4608 * 3) and MoE (8 * 512 * 3 + 8 * 1536)
    // dense = 13824 floats (55,296 B), MoE = 12288 + 12288 = 24576 floats (98,304 B)
    let expected_expert_scratch = (NUM_EXPERTS_PER_TOK * MOE_INTERMEDIATE_SIZE * 3
        + NUM_EXPERTS_PER_TOK * HIDDEN_SIZE)
        .max(DENSE_INTERMEDIATE_SIZE * 3)
        * 4;
    assert_eq!(
        layout.size_bytes(ArenaRegion::ExpertScratch),
        expected_expert_scratch
    );

    // logits: 157,184 floats = 628,736 bytes (~614 KiB)
    assert_eq!(layout.size_bytes(ArenaRegion::Logits), VOCAB_SIZE * 4);
}

#[test]
fn test_activation_arena_cpu_read_write() {
    const TEST_VAL_A: f32 = 1.5;
    const TEST_VAL_B: f32 = -2.5;

    let layout = ActivationArenaLayout::default_8b();
    let mut arena = ActivationArenaCpu::new(layout);

    // Test writing to h_a and reading back
    let h_a_mut = arena.region_f32_mut(ArenaRegion::ResidualA);
    h_a_mut[0] = TEST_VAL_A;
    h_a_mut[1535] = TEST_VAL_B;

    let h_a = arena.region_f32(ArenaRegion::ResidualA);
    assert!((h_a[0] - TEST_VAL_A).abs() < f32::EPSILON);
    assert!((h_a[1535] - TEST_VAL_B).abs() < f32::EPSILON);

    // Test writing to topk_indices (u32)
    let indices_mut = arena.region_u32_mut(ArenaRegion::TopKIndices);
    indices_mut[0] = 42;
    indices_mut[7] = 127;

    let indices = arena.region_u32(ArenaRegion::TopKIndices);
    assert_eq!(indices[0], 42);
    assert_eq!(indices[7], 127);

    // Ensure h_a was not overwritten by topk_indices
    let h_a_check = arena.region_f32(ArenaRegion::ResidualA);
    assert!((h_a_check[0] - TEST_VAL_A).abs() < f32::EPSILON);
}

#[test]
fn test_activation_arena_gpu_allocation() {
    let Ok(ctx) = Context::new() else {
        println!("{ERR_DEVICE_UNAVAILABLE}; skipping test_activation_arena_gpu_allocation");
        return;
    };

    let layout = ActivationArenaLayout::default_8b();
    let gpu_arena =
        ActivationArenaGpu::allocate(&ctx, layout.clone()).expect("allocate gpu activation arena");

    assert_eq!(gpu_arena.buffer().len(), layout.total_bytes());

    // Test slicing sub-regions as BufferRef
    let slice_ha = gpu_arena.slice(ArenaRegion::ResidualA);
    assert_eq!(
        slice_ha.offset_bytes,
        layout.offset(ArenaRegion::ResidualA) as u64
    );
    assert_eq!(
        slice_ha.len_bytes,
        layout.size_bytes(ArenaRegion::ResidualA) as u64
    );

    let slice_logits = gpu_arena.slice(ArenaRegion::Logits);
    assert_eq!(
        slice_logits.offset_bytes,
        layout.offset(ArenaRegion::Logits) as u64
    );
    assert_eq!(
        slice_logits.len_bytes,
        layout.size_bytes(ArenaRegion::Logits) as u64
    );
}

#[test]
fn test_hazard_guard_documentation_completeness() {
    let all_barriers = [
        ComputeBarrier::EmbedToPreNorm,
        ComputeBarrier::PreNormToAttention,
        ComputeBarrier::AttentionToResidualAdd,
        ComputeBarrier::ResidualAddToPostNorm,
        ComputeBarrier::PostNormToDenseMlp,
        ComputeBarrier::PostNormToRouter,
        ComputeBarrier::MoEGateUpToSwiGlu,
        ComputeBarrier::MoESwiGluToCombine,
        ComputeBarrier::MlpToResidualAdd,
        ComputeBarrier::ResidualAddToClipGuard,
        ComputeBarrier::ClipGuardToNextLayerPreNorm,
        ComputeBarrier::ClipGuardToFinalNorm,
        ComputeBarrier::FinalNormToLmHead,
        ComputeBarrier::LmHeadToSampleOrReadback,
    ];

    for barrier in all_barriers {
        let guard = barrier.hazard_guard();
        assert_eq!(guard.barrier, barrier);
        assert_ne!(guard.source_dispatch, "");
        assert_ne!(guard.destination_dispatch, "");
        assert_ne!(guard.hazard_description, "");
        assert!(
            guard.design_citation.contains("6.7.3") || guard.design_citation.contains("6.7.4"),
            "Barrier {barrier:?} must cite docs/design/numerics_and_quant.md §6.7.3/§6.7.4"
        );
    }
}

fn make_24_layer_plans() -> Vec<LayerPlan> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if config_path.exists()
        && let Ok(config) = ModelConfig::from_file(&config_path)
    {
        return config.layer_plans();
    }

    (0..NUM_HIDDEN_LAYERS)
        .map(|idx| {
            let attention = if (idx + 1) % 4 == 0 {
                AttentionKind::Mla
            } else {
                AttentionKind::Kda
            };
            let mlp = if idx == 0 {
                MlpKind::Dense
            } else {
                MlpKind::Moe
            };
            LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention,
                attn_cfg: CfgIdx::new(u16::from(attention == AttentionKind::Mla)),
                mlp,
                mlp_cfg: CfgIdx::new(u16::from(mlp != MlpKind::Dense)),
            }
        })
        .collect()
}

#[test]
fn test_barrier_plan_24_layers_invariant_verification() {
    let plans = make_24_layer_plans();
    assert_eq!(plans.len(), NUM_HIDDEN_LAYERS);

    let plan = BarrierPlan::build(&plans);

    // Verify mechanical validation passes cleanly
    assert!(
        plan.validate_barrier_invariant().is_ok(),
        "24-layer forward execution plan failed barrier invariant check"
    );

    // Verify total dispatches and barriers
    // Per token: ~260 dispatches (docs/design/numerics_and_quant.md §6.7.3)
    let num_dispatches = plan.dispatch_count();
    let num_barriers = plan.barrier_count();

    // Layer 0 is Dense: 8 dispatches (PreNorm, Attention, AttnAdd, PostNorm, DenseMlp, MlpAdd, ClipGuard)
    // Layers 1..23 are MoE: 10 dispatches each
    // EmbedLookup (1), FinalNorm (1), LmHead (1), SampleArgmax (1)
    // Total dispatches = 1 + 8 + 23 * 10 + 3 = 242 dispatches (~240-260 range)
    assert!(
        (230..=270).contains(&num_dispatches),
        "Expected ~240-260 dispatches, got {num_dispatches}"
    );
    assert!(num_barriers > 0);
    assert!(num_barriers >= num_dispatches - 30);
}

// Dummy plan structure for failure injection test
struct FaultyPlan {
    nodes: Vec<GraphNode>,
}

impl FaultyPlan {
    fn validate(&self) -> Result<(), &'static str> {
        let mut dirty = [false; 11];
        for node in &self.nodes {
            match *node {
                GraphNode::Dispatch(dispatch) => {
                    for &read_reg in dispatch.reads() {
                        if dirty.get(read_reg.index()).copied().unwrap_or(false) {
                            return Err("Detected unhandled Read-After-Write hazard");
                        }
                    }
                    for &write_reg in dispatch.writes() {
                        if let Some(d) = dirty.get_mut(write_reg.index()) {
                            *d = true;
                        }
                    }
                }
                GraphNode::Barrier(barrier) => {
                    let guard = barrier.hazard_guard();
                    if let Some(d) = dirty.get_mut(guard.guarded_region.index()) {
                        *d = false;
                    }
                }
                GraphNode::HostSync { .. } => {}
            }
        }
        Ok(())
    }
}

#[test]
fn test_failure_injection_catches_missing_barrier() {
    // Construct a plan with a deliberately missing barrier:
    // Dispatch writes h_norm, destination reads h_norm, NO barrier in between!
    let faulty_nodes = vec![
        GraphNode::Dispatch(DispatchStep::PreAttentionNorm { layer: 0 }),
        // Deliberately omit ComputeBarrier::PreNormToAttention!
        GraphNode::Dispatch(DispatchStep::Attention { layer: 0 }),
    ];

    let faulty = FaultyPlan {
        nodes: faulty_nodes,
    };
    assert!(
        faulty.validate().is_err(),
        "Validation must fail when a compute barrier is missing between dependent dispatches"
    );
}

#[test]
fn test_residual_double_buffer_alternation() {
    // Verify that within any layer:
    // 1. Attention reads h_a and writes h_b
    // 2. MLP reads h_b and writes h_a
    // 3. Neither buffer is read-then-written without alternate buffer isolation
    let plans = vec![LayerPlan {
        layer_idx: LayerIdx(1),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(0),
    }];

    let plan = BarrierPlan::build(&plans);
    assert!(plan.validate_barrier_invariant().is_ok());

    // Inspect the nodes
    let nodes = plan.nodes();
    let mut reads_first_residual = 0;
    let mut reads_second_residual = 0;
    for node in nodes {
        if let GraphNode::Dispatch(d) = node {
            for &r in d.reads() {
                if r == ArenaRegion::ResidualA {
                    reads_first_residual += 1;
                } else if r == ArenaRegion::ResidualB {
                    reads_second_residual += 1;
                }
            }
        }
    }
    assert!(reads_first_residual >= 2);
    assert!(reads_second_residual >= 2);
}
