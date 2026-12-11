// verification-level: V5
//! Integration tests for prefill execution loop and staging invariants (L26.15 / COR-03).
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{PrefillChunkSize, SessionState, prefill};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn setup_model() -> Option<(Arc<dyn ComputeDevice>, ModelConfig, Model)> {
    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("GPU context unavailable: {err}");
            return None;
        }
    };
    let spec = TinyModelSpec::default();
    let config = match ModelConfig::from_json_str(&spec.config_json_string()) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::warn!("Failed to parse config: {err}");
            return None;
        }
    };
    let model = Model::zeros(Arc::clone(&ctx), &config);
    Some((ctx, config, model))
}

#[test]
fn test_prefill_executes_fully_on_valid_context() -> flm_common::Result<()> {
    let Some((_ctx, config, model)) = setup_model() else {
        return Ok(());
    };

    let mut state = SessionState::from_config(&config);
    let mut out_logits = vec![0.0f32; config.vocab_size];
    let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];

    assert_eq!(state.step, 0);
    assert_eq!(state.token_history.len(), 0);

    // Execute prefill with chunk size 4 (2 chunks total)
    let chunk_size = match PrefillChunkSize::new(4) {
        Ok(sz) => Some(sz),
        Err(err) => {
            tracing::warn!("Chunk size invalid: {err}");
            None
        }
    };
    prefill(&model, &tokens, &mut state, chunk_size, &mut out_logits)?;

    // Verify state was fully advanced through all 8 tokens
    assert_eq!(state.step, 8);
    assert_eq!(state.token_history, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(out_logits.len(), config.vocab_size);

    Ok(())
}

#[test]
fn test_prefill_empty_prompt_is_noop() -> flm_common::Result<()> {
    let Some((_ctx, config, model)) = setup_model() else {
        return Ok(());
    };
    let mut state = SessionState::from_config(&config);
    let mut out_logits = vec![0.0f32; config.vocab_size];

    prefill(&model, &[], &mut state, None, &mut out_logits)?;
    assert_eq!(state.step, 0);
    assert_eq!(state.token_history.len(), 0);
    Ok(())
}

#[test]
fn test_prefill_rejects_vocab_size_mismatch() {
    let Some((_ctx, config, model)) = setup_model() else {
        return;
    };
    let mut state = SessionState::from_config(&config);
    let mut wrong_logits = vec![0.0f32; config.vocab_size.saturating_add(10)];
    let tokens = [10u32, 20];

    let err = prefill(&model, &tokens, &mut state, None, &mut wrong_logits)
        .expect_err("mismatched logits must fail");
    assert!(matches!(err, flm_common::Error::InvalidShape(_)));
}

#[test]
fn test_prefill_plan_parity_with_tokens() -> flm_common::Result<()> {
    use flm_engine::prefill_plan;
    use flm_tokenizer::plan::PromptPlan;

    let Some((_ctx, config, model)) = setup_model() else {
        return Ok(());
    };

    let tokens = vec![11u32, 22, 33, 44, 55, 66];
    let plan = PromptPlan::from_tokens(tokens.clone());

    // Run standard prefill
    let mut state_raw = SessionState::from_config(&config);
    let mut logits_raw = vec![0.0f32; config.vocab_size];
    prefill(&model, &tokens, &mut state_raw, None, &mut logits_raw)?;

    // Run prefill_plan
    let mut state_plan = SessionState::from_config(&config);
    let mut logits_plan = vec![0.0f32; config.vocab_size];
    prefill_plan(&model, &plan, &mut state_plan, None, &mut logits_plan)?;

    // Assert bit-identical state and logits
    assert_eq!(state_raw.step, state_plan.step);
    assert_eq!(state_raw.token_history, state_plan.token_history);
    assert_eq!(logits_raw, logits_plan);

    Ok(())
}

#[test]
fn test_prefill_mrope_plan_decode_resumption() -> flm_common::Result<()> {
    use flm_tokenizer::plan::{
        MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
        PromptPlan,
    };

    let Some((_ctx, config, base_model)) = setup_model() else {
        return Ok(());
    };
    let patch_size = 14;
    let patch_dim = patch_size * patch_size * 3;
    let projector = flm_model::modules::vision::VisionPatchProjector::new(
        patch_size,
        config.hidden_size,
        vec![0.0_f32; config.hidden_size * patch_dim],
        Some(vec![0.0_f32; config.hidden_size]),
    )
    .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let model = base_model.with_vision_projector(projector);

    let grid = MediaGrid::new(1, 2, 2);
    let media_ref = flm_tokenizer::plan::MediaRef::from_bytes(
        b"P6\n2 2\n255\n\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\xc0",
    );
    let slot = MediaSlot::new(
        media_ref.as_bytes(),
        MediaKind::Image,
        grid,
        MediaSource::Inline,
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..3 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 3..5 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    let ids = vec![101u32, 102, 103, 104, 105];
    let plan = PromptPlan::new(ids, segments, vec![slot], positions);

    plan.validate()?;
    assert!(plan.positions().is_mrope());

    let mut state = SessionState::from_config(&config);
    let mut out_logits = vec![0.0f32; config.vocab_size];
    let media_emb = vec![0.1f32; grid.token_count() * config.hidden_size];
    prefill::prefill_plan_with_media(
        &model,
        &plan,
        &[&media_emb],
        &mut state,
        None,
        &mut out_logits,
    )?;

    let expected_resumption_step = (plan.max_position() as usize).saturating_add(1);
    assert_eq!(state.step, expected_resumption_step);
    assert_ne!(state.step, plan.len());

    Ok(())
}
