// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L114.A.3`: Multimodal attachment token counts come from `PromptPlan`
//! placeholder-span lengths (`measure_attachment_tokens`) and populate `ContextZone::Attachments`.
#![cfg(test)]

use flm_chat::measure_attachment_tokens;
use flm_common::{ContextCapacity, ContextLedger, ContextZone, TokenCount};
use flm_tokenizer::{
    MediaKind, PositionPlan, PromptPlan,
    processor::{MediaDims, MediaProcessorKind, layout_media, media_grid},
};

#[test]
fn test_two_fixture_images_of_different_resolutions_yield_different_prompt_plan_counts() {
    let kind = MediaProcessorKind::Qwen25Vl;

    // Image A: 280x280 pixels -> 10x10 merged patches = 100 image_pad + 2 vision boundary tokens = 102 tokens
    let measured_small_res = measure_attachment_tokens(kind, MediaKind::Image, 280, 280, 1);
    assert!(measured_small_res.is_ok());
    let measured_small = match measured_small_res {
        Ok(c) => c,
        Err(e) => panic!("unexpected error for small image: {e}"),
    };

    // Image B: 560x560 pixels -> 20x20 merged patches = 400 image_pad + 2 vision boundary tokens = 402 tokens
    let measured_large_res = measure_attachment_tokens(kind, MediaKind::Image, 560, 560, 1);
    assert!(measured_large_res.is_ok());
    let measured_large = match measured_large_res {
        Ok(c) => c,
        Err(e) => panic!("unexpected error for large image: {e}"),
    };

    // Assert the two different resolutions yield strictly different token counts (never one constant!).
    assert_ne!(
        measured_small, measured_large,
        "different image resolutions must yield different measured token counts"
    );

    // Assert each matches the exact PromptPlan placeholder-span length.
    let grid_small = media_grid(kind, MediaDims::image(280, 280)).expect("small image media_grid");
    let mut plan_small = PromptPlan::new_empty(PositionPlan::Linear);
    let layout_res = layout_media(kind, MediaKind::Image, grid_small, &mut plan_small);
    assert!(layout_res.is_ok());
    assert_eq!(
        measured_small.get() as usize,
        plan_small.len(),
        "small image measured tokens must equal PromptPlan placeholder-span length"
    );

    let grid_large = media_grid(kind, MediaDims::image(560, 560)).expect("large image media_grid");
    let mut plan_large = PromptPlan::new_empty(PositionPlan::Linear);
    let layout_res = layout_media(kind, MediaKind::Image, grid_large, &mut plan_large);
    assert!(layout_res.is_ok());
    assert_eq!(
        measured_large.get() as usize,
        plan_large.len(),
        "large image measured tokens must equal PromptPlan placeholder-span length"
    );

    // Populate ContextZone::Attachments in ContextLedger and verify summation.
    let core_small = TokenCount::new(measured_small.get());
    let core_large = TokenCount::new(measured_large.get());
    let ledger_res: Result<ContextLedger, std::convert::Infallible> = ContextLedger::measure(
        ContextCapacity::Known(TokenCount::new(16_384)),
        &[(ContextZone::SystemPrompt, "system")],
        &[core_small, core_large],
        |_text| Ok(TokenCount::new(4)),
    );
    assert!(ledger_res.is_ok());
    let ledger = match ledger_res {
        Ok(l) => l,
        Err(never) => match never {},
    };
    assert_eq!(
        ledger.zone_tokens(ContextZone::Attachments),
        TokenCount::new(measured_small.get() + measured_large.get())
    );
    assert_eq!(
        ledger.used(),
        TokenCount::new(4 + measured_small.get() + measured_large.get())
    );
}
