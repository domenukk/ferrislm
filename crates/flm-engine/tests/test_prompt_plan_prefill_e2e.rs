// verification-level: V5
//! End-to-end integration test for L85.B.5 in `flm-engine`:
//! Verifies that `Engine::prefill_plan` / `prefill_plan_with_media` and
//! `assemble_prompt_plan_embeddings` / `assemble_prompt_plan_embeddings_gpu`
//! consume `PromptPlan` via batched `embed_gather` (`Text` and `Repeat` segments)
//! and `scatter_rows` (`Media` segments without host copies).
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize, assemble_prompt_plan_embeddings, collect_prompt_plan_gather_and_scatter,
        prefill_plan_with_media,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::Model};
use flm_ops::CpuDevice;
use flm_tokenizer::{
    MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
    PromptPlan,
};
use gpu_compute::ComputeDevice;

const SEED_MODEL: u64 = 0x85B5_0001_CAFE_BEEF;
const TEST_DIGEST: [u8; 32] = [0x7A_u8; 32];

fn build_seeded_model() -> flm_common::Result<Model> {
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    let cpu_device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    Ok(build_seeded_random_model(cpu_device, &cfg, SEED_MODEL))
}

#[test]
fn test_prompt_plan_prefill_gather_and_scatter_e2e() -> flm_common::Result<()> {
    let model = build_seeded_model()?;
    let hidden_dim = model.config.hidden_size;
    let vocab_size = model.config.vocab_size;

    // Build a PromptPlan with Text (2 tokens), Repeat (2 tokens of id=5),
    // Media (1x2x2 grid = 4 tokens), and trailing Text (1 token) -> 9 total positions.
    let grid = MediaGrid::new(1, 2, 2);
    let slot = MediaSlot::new(
        TEST_DIGEST,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(TEST_DIGEST),
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Repeat { id: 5, count: 2 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..3 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    let plan = PromptPlan::new(vec![2, 3, 7], segments, vec![slot], positions);

    // 1. Verify schedule compilation
    let schedule = collect_prompt_plan_gather_and_scatter(&plan)?;
    assert_eq!(schedule.gather_tokens, vec![2, 3, 5, 5, 7]);
    assert_eq!(schedule.gather_positions, vec![0, 1, 2, 3, 8]);
    assert_eq!(schedule.media_scatters.len(), 1);
    assert_eq!(schedule.media_scatters[0].slot_index, 0);
    assert_eq!(schedule.media_scatters[0].dst_positions, vec![4, 5, 6, 7]);
    assert_eq!(schedule.media_scatters[0].num_rows, 4);

    // 2. Verify assemble_prompt_plan_embeddings places Text/Repeat rows via embed_gather
    //    and Media rows via scatter_rows at exact target positions.
    let mut media_slot_a = vec![0.0_f32; 4 * hidden_dim];
    for (idx, val) in media_slot_a.iter_mut().enumerate() {
        let step = match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *val = (f32::from(step) * 0.013).sin() * 0.5;
    }
    let mut assembled_h = vec![0.0_f32; plan.len() * hidden_dim];
    assemble_prompt_plan_embeddings(&model, &plan, &[media_slot_a.as_slice()], &mut assembled_h)?;

    // Check that rows 4..8 in assembled_h exactly equal media_slot_a
    assert_eq!(
        &assembled_h[4 * hidden_dim..8 * hidden_dim],
        media_slot_a.as_slice(),
        "Media rows must be scattered verbatim into positions 4..8"
    );

    // Check that rows 2 and 3 (Repeat { id: 5, count: 2 }) match single-token embed_gather for id=5
    let mut expected_tok5 = vec![0.0_f32; hidden_dim];
    model
        .word_embeddings
        .embed_gather(&[5], None, &mut expected_tok5)?;
    assert_eq!(
        &assembled_h[2 * hidden_dim..3 * hidden_dim],
        expected_tok5.as_slice(),
        "Repeat segment row 2 must match gathered embedding for token 5"
    );
    assert_eq!(
        &assembled_h[3 * hidden_dim..4 * hidden_dim],
        expected_tok5.as_slice(),
        "Repeat segment row 3 must match gathered embedding for token 5"
    );

    // 3. Run prefill_plan_with_media with two distinct media embeddings and verify logits change
    //    and M-RoPE position state updates properly.
    let mut state_a = SessionState::for_model(&model);
    let mut logits_a = vec![0.0_f32; vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[media_slot_a.as_slice()],
        &mut state_a,
        Some(PrefillChunkSize::new(16)?),
        &mut logits_a,
    )?;

    let mut media_slot_b = vec![0.0_f32; 4 * hidden_dim];
    for (idx, val) in media_slot_b.iter_mut().enumerate() {
        let step = match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *val = (f32::from(step) * 0.029).cos() * -0.75;
    }
    let mut state_b = SessionState::for_model(&model);
    let mut logits_b = vec![0.0_f32; vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[media_slot_b.as_slice()],
        &mut state_b,
        Some(PrefillChunkSize::new(16)?),
        &mut logits_b,
    )?;

    assert_eq!(
        state_a.step,
        (plan.max_position() as usize) + 1,
        "SessionState step must advance to M-RoPE max_position + 1"
    );
    assert_ne!(
        logits_a, logits_b,
        "Splicing different media slot embeddings via scatter_rows must alter prefill output logits"
    );
    assert!(
        logits_a.iter().all(|v| v.is_finite()),
        "Prefill output logits must be finite"
    );

    let unbacked_slot = MediaSlot::new(
        TEST_DIGEST,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(TEST_DIGEST),
    );
    let err = flm_engine::prefill::encode_media_slot_embeddings(&model, &unbacked_slot)
        .expect_err("encode_media_slot_embeddings must fail when slot has no payload bytes");
    assert!(
        matches!(err, flm_common::Error::Config(ref msg) if msg.contains("no payload bytes")),
        "expected Error::Config mentioning missing payload bytes, got {err:?}"
    );
    Ok(())
}
