// verification-level: V5
//! Acceptance test verifying session shape derivation from memory config and spec (`L80.C.5`).
//!
//! Criteria:
//! 1. `SessionShape` derives from `MemoryConfig.sessions` and `spec.session_state_bytes`.
//! 2. Admitting 4 sessions on a 16 GiB synthetic device succeeds.
//! 3. Refusing a 5th session yields `Err(MemoryBudgetError::SessionsDoNotFit)`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::time::Duration;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, ComputeProfile,
    DeviceLimits, DeviceProfile, Dims, ExpertCount, ExpertLayout, GqaSpec, HeadCount, LayerIdx,
    LayerPlan, MemoryArchitecture, MemoryBudgetError, MemoryPressure, MemoryProfile, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, SoftmaxTopKSpec,
    StorageProfile, StreamOptions, ThermalProfile, check_session_budget,
};
use flm_config::MemoryConfig;
use flm_runtime::{SessionId, SessionRegistry};

const GIB_BYTES: u64 = 1024 * 1024 * 1024;
const MIB_BYTES: u64 = 1024 * 1024;

const SYNTHETIC_16GIB_TOTAL_RAM_BYTES: u64 = 16 * GIB_BYTES;
const SYNTHETIC_16GIB_AVAILABLE_BYTES: u64 = 14 * GIB_BYTES + 614 * MIB_BYTES; // 14.6 GiB
const SYNTHETIC_HOST_RESERVE_BYTES: u64 = 3 * GIB_BYTES;

const TEST_NUM_LAYERS: usize = 24;
const TEST_VOCAB_SIZE: usize = 32_000;
const TEST_HIDDEN_SIZE: usize = 1024;
const TEST_NUM_ROUTED_EXPERTS: usize = 128;
const TEST_TOP_K: usize = 8;
const TEST_MLP_INTERMEDIATE: usize = 512;
const TEST_Q_HEADS: usize = 16;
const TEST_KV_HEADS: usize = 4;
const TEST_HEAD_DIM: usize = 64;

const TEST_CONTEXT_TOKENS: usize = 24_000;
const TEST_IDLE_TTL_SECS: u64 = 60;
const FOUR_SESSIONS_COUNT: usize = 4;
const FIVE_SESSIONS_COUNT: usize = 5;

const SESSION_ID_1: &str = "sess-1";
const SESSION_ID_2: &str = "sess-2";
const SESSION_ID_3: &str = "sess-3";
const SESSION_ID_4: &str = "sess-4";
const SESSION_ID_5: &str = "sess-5";

fn create_synthetic_16gib_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: SYNTHETIC_16GIB_TOTAL_RAM_BYTES,
            available_budget_bytes: SYNTHETIC_16GIB_AVAILABLE_BYTES,
            device_local_budget_bytes: SYNTHETIC_16GIB_AVAILABLE_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn create_synthetic_moe_spec() -> ModelSpec {
    let mut layers = Vec::with_capacity(TEST_NUM_LAYERS);
    for idx in 0..TEST_NUM_LAYERS {
        layers.push(LayerPlan::new(
            LayerIdx::new(idx),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        ));
    }

    let attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(TEST_Q_HEADS),
        kv_heads: HeadCount::new(TEST_KV_HEADS),
        head_dim: TEST_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];

    let mlp_cfgs = vec![MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(TEST_NUM_ROUTED_EXPERTS),
        top_k: ExpertCount::new(TEST_TOP_K),
        intermediate: TEST_MLP_INTERMEDIATE,
        shared: Some(SharedExpertSpec {
            intermediate: TEST_MLP_INTERMEDIATE,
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
            num_hidden_layers: TEST_NUM_LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs,
        mlp_cfgs,
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-5,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::StreamedExperts(StreamOptions::default()),
        quirks: ArchQuirks::default(),
    }
}

#[test]
fn test_session_shape_from_config_admits_four_and_refuses_fifth() {
    let profile = create_synthetic_16gib_profile();
    let spec = create_synthetic_moe_spec();

    let config_4 = MemoryConfig {
        sessions: Some(FOUR_SESSIONS_COUNT),
        host_reserve_bytes: Some(flm_config::ByteSize::from_bytes(
            SYNTHETIC_HOST_RESERVE_BYTES,
        )),
        ..Default::default()
    };

    // 1. SessionShape must derive active_sessions from MemoryConfig.sessions
    let mut shape_4 = SessionShape::from_memory_config(&config_4);
    shape_4.max_context_tokens = TEST_CONTEXT_TOKENS;
    assert_eq!(shape_4.active_sessions, FOUR_SESSIONS_COUNT);

    // 2. Memory budget check for 4 sessions must succeed
    assert_eq!(
        check_session_budget(&spec, &profile, &config_4, &shape_4),
        Ok(())
    );

    // 3. Initialize SessionRegistry from config and spec for 4 sessions
    let idle_ttl = Duration::from_secs(TEST_IDLE_TTL_SECS);
    let mut registry = SessionRegistry::from_config_and_spec(
        &spec,
        &profile,
        &config_4,
        TEST_CONTEXT_TOKENS,
        idle_ttl,
    )
    .expect("4 sessions must fit within 16 GiB synthetic device budget");

    assert_eq!(registry.max_sessions(), FOUR_SESSIONS_COUNT);

    // 4. Admit 4 sessions successfully
    let id_1 = SessionId::new(SESSION_ID_1);
    let id_2 = SessionId::new(SESSION_ID_2);
    let id_3 = SessionId::new(SESSION_ID_3);
    let id_4 = SessionId::new(SESSION_ID_4);
    let id_5 = SessionId::new(SESSION_ID_5);

    assert_eq!(registry.admit(&id_1), Ok(()));
    assert_eq!(registry.admit(&id_2), Ok(()));
    assert_eq!(registry.admit(&id_3), Ok(()));
    assert_eq!(registry.admit(&id_4), Ok(()));
    assert_eq!(registry.active_count(), FOUR_SESSIONS_COUNT);

    // 5. Refuse the 5th session with Err(MemoryBudgetError::SessionsDoNotFit)
    let refuse_result = registry.admit(&id_5);
    assert_eq!(refuse_result, Err(MemoryBudgetError::SessionsDoNotFit));
    assert_eq!(
        registry.can_admit(),
        Err(MemoryBudgetError::SessionsDoNotFit)
    );
    assert_eq!(registry.active_count(), FOUR_SESSIONS_COUNT);

    // 6. Direct config with 5 sessions must be refused
    let mut config_5 = config_4;
    config_5.sessions = Some(FIVE_SESSIONS_COUNT);
    let mut shape_5 = SessionShape::from_memory_config(&config_5);
    shape_5.max_context_tokens = TEST_CONTEXT_TOKENS;
    assert_eq!(shape_5.active_sessions, FIVE_SESSIONS_COUNT);

    assert_eq!(
        check_session_budget(&spec, &profile, &config_5, &shape_5),
        Err(MemoryBudgetError::SessionsDoNotFit)
    );

    let reg_5_result = SessionRegistry::from_config_and_spec(
        &spec,
        &profile,
        &config_5,
        TEST_CONTEXT_TOKENS,
        idle_ttl,
    );
    assert!(matches!(
        reg_5_result,
        Err(MemoryBudgetError::SessionsDoNotFit)
    ));
}
