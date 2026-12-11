// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test verifying FFI load paths derive `RuntimeOptions` from `ExecutionPlan` (`L80.C.4`).
#![cfg(test)]

use std::error::Error;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExecutionPlan,
    ExpertCount, ExpertLayout, GqaSpec, HeadCount, HostCapabilities, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, SoftmaxTopKSpec,
    policy::Scheduling,
};
use flm_runtime::RuntimeOptions;

const TEST_VOCAB_SIZE: usize = 32_000;
const TEST_HIDDEN_SIZE: usize = 1024;
const TEST_LAYERS: usize = 2;
const TEST_HEADS_Q: usize = 16;
const TEST_HEADS_KV: usize = 4;
const TEST_HEAD_DIM: usize = 64;
const TEST_ROUTED_EXPERTS: usize = 16;
const TEST_TOP_K: usize = 2;
const TEST_INTERMEDIATE: usize = 512;
const TEST_QUANTUM_TOKENS: usize = 16;
const TEST_DEVICE_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const TEST_MAX_BINDING_SIZE: u64 = 2 * 1024 * 1024 * 1024;
const TEST_MAX_BUFFER_SIZE: u64 = 2 * 1024 * 1024 * 1024;

fn make_test_spec() -> ModelSpec {
    let mut layers = Vec::with_capacity(TEST_LAYERS);
    for idx in 0..TEST_LAYERS {
        layers.push(LayerPlan::new(
            LayerIdx::new(idx),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        ));
    }

    let attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(TEST_HEADS_Q),
        kv_heads: HeadCount::new(TEST_HEADS_KV),
        head_dim: TEST_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];

    let mlp_cfgs = vec![MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(TEST_ROUTED_EXPERTS),
        top_k: ExpertCount::new(TEST_TOP_K),
        intermediate: TEST_INTERMEDIATE,
        shared: Some(SharedExpertSpec {
            intermediate: TEST_INTERMEDIATE,
            gated: true,
        }),
        routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
        layout: ExpertLayout::Stacked,
        act: ActKind::Swiglu,
    })];

    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: TEST_VOCAB_SIZE,
            hidden_size: TEST_HIDDEN_SIZE,
            num_hidden_layers: TEST_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs,
        mlp_cfgs,
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        quant: QuantScheme::Affine8Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    }
}

fn make_test_caps() -> HostCapabilities {
    HostCapabilities::new(
        TEST_DEVICE_RAM_BYTES,
        TEST_MAX_BINDING_SIZE,
        TEST_MAX_BUFFER_SIZE,
        false,
    )
}

#[test]
fn test_runtime_options_derived_from_plan_scheduling() -> Result<(), Box<dyn Error>> {
    let spec = make_test_spec();
    let caps = make_test_caps();
    let shape = SessionShape::default();

    let mut plan = ExecutionPlan::derive(&spec, &caps, &shape)?;
    plan.policy.scheduling = Scheduling::RoundRobin;
    let options_rr = RuntimeOptions::from_plan(&plan);
    assert_eq!(
        options_rr.scheduling,
        flm_runtime::Scheduling::RoundRobin {
            quantum_tokens: TEST_QUANTUM_TOKENS,
        }
    );

    plan.policy.scheduling = Scheduling::Exclusive;
    let options_ex = RuntimeOptions::from_plan(&plan);
    assert_eq!(options_ex.scheduling, flm_runtime::Scheduling::Exclusive);

    Ok(())
}

#[test]
fn test_ffi_load_memory_config_and_session_shape() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let config_content = "[memory]\nexpert_cache_fraction = 0.5\nsessions = 4\n";
    std::fs::write(temp_dir.path().join("flm.toml"), config_content)?;

    let memory_config = flm_engine::load_memory_config_from_dir(temp_dir.path());
    assert_eq!(memory_config.sessions, Some(4));

    let shape = SessionShape::from_memory_config(&memory_config);
    assert_eq!(shape.active_sessions, 4);

    Ok(())
}

#[test]
fn test_ffi_worker_threads_derived_from_plan() -> Result<(), Box<dyn Error>> {
    const OVERRIDE_IO_THREADS: usize = 7;
    let spec = make_test_spec();
    let caps = make_test_caps();
    let shape = SessionShape::default();

    let mut plan = ExecutionPlan::derive(&spec, &caps, &shape)?;
    plan.policy.io_threads = OVERRIDE_IO_THREADS;
    flm_ffi::state::set_ffi_worker_threads_from_io_threads(plan.policy.io_threads);
    assert_eq!(
        flm_ffi::state::get_ffi_worker_threads(),
        OVERRIDE_IO_THREADS
    );

    Ok(())
}

#[test]
fn test_l165_e2_mmap_headroom_and_expert_store_page_cache_release() -> Result<(), Box<dyn Error>> {
    use flm_common::{
        DEFAULT_IO_THREADS, ExecutionClass, compute_feasibility_floor,
        memory_budget::{FIT_MIN_CONTEXT_LEN, FitPlan, FitStatus, FitTarget},
    };

    let spec = make_test_spec();
    let min_shape = SessionShape {
        max_context_tokens: FIT_MIN_CONTEXT_LEN,
        ..SessionShape::default()
    };
    let floor = compute_feasibility_floor(&spec, &min_shape, DEFAULT_IO_THREADS);
    let anon_floor = floor
        .recurrent_state_bytes
        .saturating_add(floor.activation_arena_bytes)
        .saturating_add(floor.io_staging_bytes)
        .saturating_add(floor.min_slots_bytes);

    let uma_caps = HostCapabilities::new(
        anon_floor.saturating_add(8 * 1024 * 1024),
        TEST_MAX_BINDING_SIZE,
        TEST_MAX_BUFFER_SIZE,
        true,
    )
    .with_mmap_swap_headroom(&spec, &min_shape);
    assert!(uma_caps.device_memory_bytes >= floor.total_floor_bytes);

    let plan = ExecutionPlan::derive(&spec, &uma_caps, &min_shape)?;
    assert_eq!(plan.class, ExecutionClass::StreamedMoe);

    let profile = flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            available_budget_bytes: uma_caps.device_memory_bytes,
            device_local_budget_bytes: uma_caps.device_memory_bytes,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: flm_common::policy::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        limits: flm_common::policy::DeviceLimits {
            max_storage_buffer_range: TEST_MAX_BINDING_SIZE,
            ..flm_common::policy::DeviceLimits::default()
        },
        ..flm_common::policy::DeviceProfile::default()
    };
    let fit = FitPlan::solve(&profile, &spec, &FitTarget::for_model(&spec));
    assert!(matches!(
        fit.status,
        FitStatus::Fits | FitStatus::FitsReduced { .. }
    ));

    Ok(())
}
