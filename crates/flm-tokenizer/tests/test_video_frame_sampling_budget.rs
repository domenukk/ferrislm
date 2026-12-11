// verification-level: V5
//! Video frame sampling budget and 2x2 spatial patch pooling parity test (`L93.B.1`).
#![cfg(test)]

use flm_tokenizer::{
    processor::PromptPlan,
    video::{
        VIDEO_DEFAULT_FPS, VIDEO_DEFAULT_MAX_FRAMES, VIDEO_POOL_STRIDE_2X2, VideoFrameData,
        VideoFrameSampler,
    },
};

const TEST_TOTAL_FRAMES_30S_30FPS: usize = 900;
const TEST_SOURCE_FPS: f32 = 30.0;
const TEST_FRAME_WIDTH: u32 = 56;
const TEST_FRAME_HEIGHT: u32 = 56;
const TEST_PATCH_GRID_H: usize = 4;
const TEST_PATCH_GRID_W: usize = 4;
const TEST_HIDDEN_DIM: usize = 8;
const TEST_VIDEO_TOKEN_ID: u32 = 32001;
const TEST_PROMPT_PREFIX_ID: u32 = 1;
const TEST_PROMPT_SUFFIX_ID: u32 = 2;

#[test]
fn test_video_frame_sampling_budget() {
    // 30-second video stream at 30 fps (900 frames total)
    let mut frames = Vec::with_capacity(TEST_TOTAL_FRAMES_30S_30FPS);
    let rgb_len = (TEST_FRAME_WIDTH as usize) * (TEST_FRAME_HEIGHT as usize) * 3;
    for idx in 0..TEST_TOTAL_FRAMES_30S_30FPS {
        let byte_val = match u8::try_from(idx % 255) {
            Ok(v) => v,
            Err(err) => panic!("idx % 255 fits in u8: {err}"),
        };
        frames.push(VideoFrameData {
            width: TEST_FRAME_WIDTH,
            height: TEST_FRAME_HEIGHT,
            rgb_bytes: vec![byte_val; rgb_len],
        });
    }

    let sampler = VideoFrameSampler::new(VIDEO_DEFAULT_MAX_FRAMES, VIDEO_DEFAULT_FPS);
    let mut plan = PromptPlan::from_tokens(vec![TEST_PROMPT_PREFIX_ID, TEST_PROMPT_SUFFIX_ID]);

    let sampled_result = sampler.sample_and_inject_into_prompt_plan(
        &mut plan,
        &frames,
        TEST_SOURCE_FPS,
        TEST_PATCH_GRID_H,
        TEST_PATCH_GRID_W,
        TEST_VIDEO_TOKEN_ID,
    );
    assert!(sampled_result.is_ok());
    let sampled_plan = match sampled_result {
        Ok(s) => s,
        Err(err) => panic!("unexpected video sampling error: {err}"),
    };

    // Must sample at most 16 frames (`max_frames = 16`)
    assert!(
        sampled_plan.frames.len() <= VIDEO_DEFAULT_MAX_FRAMES,
        "Expected <= 16 sampled frames, got {}",
        sampled_plan.frames.len()
    );
    assert_eq!(sampled_plan.frames.len(), VIDEO_DEFAULT_MAX_FRAMES);

    // Verify 2x2 spatial-temporal patch pooling reduces token count by 4x:
    let unpooled_tokens_per_frame = TEST_PATCH_GRID_H * TEST_PATCH_GRID_W;
    let expected_pooled_tokens_per_frame = (TEST_PATCH_GRID_H >> 1) * (TEST_PATCH_GRID_W >> 1);
    assert_eq!(
        sampled_plan.pooled_tokens_per_frame * 4,
        unpooled_tokens_per_frame,
        "2x2 spatial patch pooling must reduce per-frame token count by 4x"
    );
    assert_eq!(
        sampled_plan.pooled_tokens_per_frame,
        expected_pooled_tokens_per_frame
    );

    let expected_temporal_groups = sampled_plan.frames.len() >> 1;
    let expected_total_video_tokens = expected_temporal_groups * expected_pooled_tokens_per_frame;
    assert_eq!(
        sampled_plan.total_pooled_tokens,
        expected_total_video_tokens
    );

    // Verify PromptPlan media slot and expanded token budget
    assert!(plan.has_media());
    assert_eq!(plan.media().len(), 1);
    let Some(slot) = plan.media().first() else {
        panic!("expected at least one media slot");
    };
    assert_eq!(slot.kind, flm_tokenizer::plan::MediaKind::Video);
    assert_eq!(slot.grid, sampled_plan.grid);
    assert_eq!(slot.grid.token_count(), expected_total_video_tokens);
    assert_eq!(
        plan.len(),
        2 + expected_total_video_tokens,
        "PromptPlan must include text tokens plus pooled video token budget"
    );

    // Also verify pooling tensor shape reduction directly
    let unpooled_embeddings =
        vec![0.5f32; sampled_plan.frames.len() * unpooled_tokens_per_frame * TEST_HIDDEN_DIM];
    let pooled_result = sampler.pool_video_patches(
        &unpooled_embeddings,
        sampled_plan.frames.len(),
        TEST_PATCH_GRID_H,
        TEST_PATCH_GRID_W,
        TEST_HIDDEN_DIM,
    );
    assert!(pooled_result.is_ok());
    let pooled_embeddings = match pooled_result {
        Ok(p) => p,
        Err(err) => panic!("unexpected pooling error: {err}"),
    };
    assert_eq!(
        pooled_embeddings.len() * (VIDEO_POOL_STRIDE_2X2 * VIDEO_POOL_STRIDE_2X2),
        unpooled_embeddings.len(),
        "Pooled embedding tensor must be exactly 1/4th the size of unpooled embeddings"
    );
}
