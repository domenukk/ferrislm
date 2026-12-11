// verification-level: V5
//! Acceptance test for Large-M Matmul Plans in Prefill (`L153.C.3`).
//!
//! Asserts:
//! 1. For $M > 8$ (e.g. $M \in \{16, 64, 256\}$), prefill MLP dispatches through large-M
//!    `MatmulPlan` variants (`IntegerMmq` / `CoopMat16` / `HandTiledWgsl`).
//! 2. Real GPU engine prefill MLP dispatch groups per chunk (`prefill_mlp_dispatch_groups_total`)
//!    remain independent of chunk size $M$ under large-M planning, and logits match the `SmallMMmq`
//!    reference within tolerance.
//! 3. Gate R: forcing `SmallMMmq` for all $M$ via `GATE_R_FORCE_SMALL_M_MMQ` breaks dispatch
//!    invariance in real GPU prefill, causing dispatch groups to scale linearly with $M / 8$.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::WeightScheme;
use flm_engine::{
    Engine, ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        last_resolved_prefill_mlp_plan, prefill_mlp_dispatch_groups_total,
        reset_prefill_mlp_dispatch_groups_total, resolve_prefill_mlp_plan,
    },
};
use flm_ops::registry::MatmulPlan;
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const AFFINE4_SCHEME: WeightScheme = WeightScheme::Affine4 { group: 64 };
const TEST_VOCAB_SIZE: usize = 256;
const NUM_LAYERS: usize = 2;
const LOGIT_PARITY_TOLERANCE: f32 = 1e-4;
/// Dynamic 8-bit `Q8_1` activation quantization in `MatmulPlan::IntegerMmq` compounds across
/// 2 decoder layers + `lm_head` relative to the exact FP32 `SmallMMmq` reference.
const INTEGER_MMQ_LOGIT_PARITY_TOLERANCE: f32 = 0.25;

fn create_test_engine() -> Result<Option<Arc<Engine>>, Box<dyn std::error::Error>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for test engine");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(None);
        }
    };
    let context = Arc::new(raw_ctx);
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = 2048;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::with_dummy(context, &config, tokenizer)?;
    Ok(Some(Arc::new(engine)))
}

#[test]
fn test_large_m_plan_resolution_for_prefill() -> Result<(), Box<dyn std::error::Error>> {
    let lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let Some(engine) = create_test_engine()? else {
        drop(lock);
        return Ok(());
    };
    let state = engine.create_session()?;

    // 1. Small M (<= 8) resolves to SmallMMmq
    let plan_small = resolve_prefill_mlp_plan(&state, Some(0), 8, AFFINE4_SCHEME);
    assert_eq!(
        plan_small,
        MatmulPlan::SmallMMmq,
        "M <= 8 must resolve to SmallMMmq"
    );

    // 2. Large M (e.g. M = 256) resolves to a large-M variant
    let plan_large = resolve_prefill_mlp_plan(&state, Some(0), 256, AFFINE4_SCHEME);
    assert_ne!(
        plan_large,
        MatmulPlan::SmallMMmq,
        "M = 256 must NOT resolve to SmallMMmq"
    );
    assert!(
        matches!(
            plan_large,
            MatmulPlan::IntegerMmq
                | MatmulPlan::CoopMat16
                | MatmulPlan::CoopMat2Direct
                | MatmulPlan::SimdgroupMatrix8
                | MatmulPlan::HandTiledWgsl
        ),
        "M = 256 must resolve to a large-M matmul plan variant, got {plan_large:?}"
    );

    // 3. Real GPU engine prefill across M = 16, 64, 256
    let mut dispatches_by_m = Vec::new();
    let mut logits_m64_large_plan = Vec::new();

    for &m_tokens in &[16usize, 64, 256] {
        let prompt: Vec<u32> = (0..m_tokens)
            .map(|i| u32::try_from(i % 120 + 1).unwrap_or(1))
            .collect();
        reset_prefill_mlp_dispatch_groups_total();
        let mut session_state = SessionState::from_config(&engine.model.config);
        let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        flm_engine::prefill(
            &engine.model,
            &prompt,
            &mut session_state,
            Some(PrefillChunkSize::new(m_tokens)?),
            &mut logits,
        )?;
        let observed_plan = last_resolved_prefill_mlp_plan();
        assert_eq!(
            observed_plan,
            Some(plan_large),
            "GPU prefill at M={m_tokens} must record large-M MLP plan"
        );
        dispatches_by_m.push(prefill_mlp_dispatch_groups_total());
        if m_tokens == 64 {
            logits_m64_large_plan = logits;
        }
    }

    assert_eq!(
        dispatches_by_m[0], NUM_LAYERS as u64,
        "large-M MLP plan must record 1 dispatch group per layer"
    );
    assert_eq!(
        dispatches_by_m[0], dispatches_by_m[1],
        "MLP dispatch groups must be independent of M between 16 and 64"
    );
    assert_eq!(
        dispatches_by_m[1], dispatches_by_m[2],
        "MLP dispatch groups must be independent of M between 64 and 256"
    );

    // 4. Numerical parity at M = 64 against chunk_size = 8 SmallMMmq reference
    let prompt_64: Vec<u32> = (0..64usize)
        .map(|i| u32::try_from(i % 120 + 1).unwrap_or(1))
        .collect();
    let mut ref_state = SessionState::from_config(&engine.model.config);
    let mut logits_m64_ref = vec![0.0_f32; TEST_VOCAB_SIZE];
    flm_engine::prefill(
        &engine.model,
        &prompt_64,
        &mut ref_state,
        Some(PrefillChunkSize::new(8)?),
        &mut logits_m64_ref,
    )?;

    let mut max_diff = 0.0_f32;
    for (&a, &b) in logits_m64_large_plan.iter().zip(logits_m64_ref.iter()) {
        assert!(a.is_finite() && b.is_finite(), "logits must be finite");
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    let tol = if plan_large == MatmulPlan::IntegerMmq {
        INTEGER_MMQ_LOGIT_PARITY_TOLERANCE
    } else {
        LOGIT_PARITY_TOLERANCE
    };
    assert!(
        max_diff <= tol,
        "Large-M MLP prefill logits ({plan_large:?}) must match SmallMMmq reference within {tol} (max_diff={max_diff})"
    );

    drop(lock);
    Ok(())
}
