// verification-level: V5
//! Tests for video frame sampling policy, video Repeat layouts, and Qwen2.5-VL video golden acceptance.
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_tokenizer::{
    MediaDims, MediaGrid, MediaKind, MediaProcessorKind, PositionPlan, PromptPlan,
    VideoSamplingPolicy, layout, layout_media, layout_repeat, layout_video_repeat,
    linspace_indices, media_grid,
};
use serde::Deserialize;

const GOLDEN_FAMILY: &str = "qwen2_5_vl";
const GOLDEN_VIDEO_CASE_NAME: &str = "video_56x56_4frames";

#[derive(Debug, Deserialize)]
struct GoldenCase {
    name: String,
    width: u32,
    height: u32,
    frames: u32,
    image_grid_thw: [u32; 3],
    merged_grid: MergedGridGolden,
    total_tokens: usize,
    input_ids: Vec<u32>,
    position_ids: Vec<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct MergedGridGolden {
    t: u16,
    h: u16,
    w: u16,
}

#[derive(Debug, Deserialize)]
struct GoldenSuite {
    family: String,
    cases: Vec<GoldenCase>,
}

fn resolve_golden_path(rel_path: &str) -> Option<PathBuf> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let candidate = Path::new(manifest_dir)
        .join("../../tests/golden")
        .join(rel_path);
    if candidate.exists() {
        return Some(candidate);
    }
    let candidate_parent = Path::new(manifest_dir)
        .join("../../../tests/golden")
        .join(rel_path);
    if candidate_parent.exists() {
        return Some(candidate_parent);
    }
    None
}

#[test]
fn test_video_sampling_policy_validation() {
    let valid = VideoSamplingPolicy::qwen2_5_vl();
    assert!(valid.validate().is_ok());

    let invalid_fps = VideoSamplingPolicy::new(0.0, 4, 768, 2);
    assert!(invalid_fps.validate().is_err());

    let neg_fps = VideoSamplingPolicy::new(-1.0, 4, 768, 2);
    assert!(neg_fps.validate().is_err());

    let nan_fps = VideoSamplingPolicy::new(f64::NAN, 4, 768, 2);
    assert!(nan_fps.validate().is_err());

    let zero_patch = VideoSamplingPolicy::new(2.0, 4, 768, 0);
    assert!(zero_patch.validate().is_err());

    let zero_min = VideoSamplingPolicy::new(2.0, 0, 768, 2);
    assert!(zero_min.validate().is_err());

    let max_less_than_min = VideoSamplingPolicy::new(2.0, 10, 4, 2);
    assert!(max_less_than_min.validate().is_err());
}

#[test]
fn test_video_sampling_policy_num_frames_computation() {
    let policy = VideoSamplingPolicy::qwen2_5_vl();

    // 10-second video at 30 fps -> 300 total frames
    // target fps = 2.0 -> raw desired = 20 frames
    let num_frames = policy
        .compute_num_frames(300, 30.0)
        .expect("compute_num_frames");
    assert_eq!(num_frames, 20);
    assert_eq!(num_frames % policy.temporal_patch_size, 0);

    // Very short video: 2 frames at 30 fps (0.067s) -> raw = 0 -> clamped to min 4
    let short_frames = policy
        .compute_num_frames(2, 30.0)
        .expect("compute_num_frames");
    assert_eq!(short_frames, 4);
    assert_eq!(short_frames % policy.temporal_patch_size, 0);

    // Enforce multiple of temporal_patch_size (e.g. raw 5 -> rounded to 6 or 4)
    // 2.5 seconds at 2.0 fps = 5 frames -> clamped/rounded to 6
    let odd_frames = policy
        .compute_num_frames(75, 30.0)
        .expect("compute_num_frames");
    assert_eq!(odd_frames, 6);
    assert_eq!(odd_frames % policy.temporal_patch_size, 0);

    // Very long video: exceeds max_frames (768)
    // 1000 seconds at 30 fps = 30000 frames -> desired 2000 -> clamped to 768
    let long_frames = policy
        .compute_num_frames(30000, 30.0)
        .expect("compute_num_frames");
    assert_eq!(long_frames, 768);
    assert_eq!(long_frames % policy.temporal_patch_size, 0);
}

#[test]
fn test_video_sampling_policy_sample_indices_uniform() {
    let policy = VideoSamplingPolicy::qwen2_5_vl();

    // 4 frames sampled from 4 total frames -> [0, 1, 2, 3]
    let indices_4 = policy.sample_indices(4, 2.0).expect("sample_indices");
    assert_eq!(indices_4, vec![0, 1, 2, 3]);

    // 4 frames sampled from 10 total frames -> linspace(0, 9, 4) = [0, 3, 6, 9]
    let indices_10 = linspace_indices(10, 4);
    assert_eq!(indices_10, vec![0, 3, 6, 9]);

    // Sample from single-frame input -> all zeros
    let single = linspace_indices(1, 4);
    assert_eq!(single, vec![0, 0, 0, 0]);

    // Sample targeting explicit requested count
    let explicit = policy
        .sample_indices_for_count(100, 7)
        .expect("sample_indices_for_count");
    // 7 rounded to multiple of 2 is 8
    assert_eq!(explicit.len(), 8);
    assert_eq!(explicit.first().copied(), Some(0));
    assert_eq!(explicit.last().copied(), Some(99));
}

#[test]
fn test_qwen2_5_vl_video_golden_exact_acceptance() {
    let Some(golden_path) = resolve_golden_path("qwen2_5_vl/processor_golden.json") else {
        return;
    };
    let json_bytes = std::fs::read(&golden_path)
        .unwrap_or_else(|err| panic!("Failed to read {golden_path:?}: {err:?}"));
    let suite: GoldenSuite = serde_json::from_slice(&json_bytes)
        .unwrap_or_else(|err| panic!("Invalid golden JSON in {golden_path:?}: {err:?}"));

    assert_eq!(suite.family, GOLDEN_FAMILY);
    let video_case = suite
        .cases
        .into_iter()
        .find(|c| c.name == GOLDEN_VIDEO_CASE_NAME)
        .expect("video_56x56_4frames case must exist in golden JSON");

    let dims = MediaDims::video(video_case.width, video_case.height, video_case.frames);
    let grid = media_grid(MediaProcessorKind::Qwen25Vl, dims).expect("media_grid");

    assert_eq!(grid.t, video_case.merged_grid.t);
    assert_eq!(grid.h, video_case.merged_grid.h);
    assert_eq!(grid.w, video_case.merged_grid.w);

    let derived_thw = grid.image_grid_thw(MediaProcessorKind::Qwen25Vl);
    assert_eq!(derived_thw, video_case.image_grid_thw);

    // 1. Validate layout with Media segment (vision tower path)
    let mut plan_media = PromptPlan::new_empty(PositionPlan::MRope(Vec::new()));
    layout(MediaProcessorKind::Qwen25Vl, grid, &mut plan_media).expect("layout");
    plan_media.validate().expect("plan_media.validate");

    let flat_tokens_media = plan_media.flatten_tokens();
    assert_eq!(flat_tokens_media, video_case.input_ids);
    assert_eq!(plan_media.len(), video_case.total_tokens);

    match plan_media.positions() {
        PositionPlan::MRope(coords) => {
            assert_eq!(coords.len(), video_case.input_ids.len());
            let temporal: Vec<u32> = coords.iter().map(|c| c[0]).collect();
            let height: Vec<u32> = coords.iter().map(|c| c[1]).collect();
            let width: Vec<u32> = coords.iter().map(|c| c[2]).collect();
            assert_eq!(temporal, video_case.position_ids[0]);
            assert_eq!(height, video_case.position_ids[1]);
            assert_eq!(width, video_case.position_ids[2]);
        }
        PositionPlan::Linear => panic!("expected M-RoPE position plan"),
    }

    // 2. Validate layout_video_repeat (run-length Repeat layout)
    let mut plan_repeat = PromptPlan::new_empty(PositionPlan::Linear);
    layout_video_repeat(MediaProcessorKind::Qwen25Vl, grid, &mut plan_repeat)
        .expect("layout_video_repeat");
    plan_repeat.validate().expect("plan_repeat.validate");

    let flat_tokens_repeat = plan_repeat.flatten_tokens();
    assert_eq!(flat_tokens_repeat, video_case.input_ids);
    assert_eq!(plan_repeat.len(), video_case.total_tokens);

    // Verify segment structure has Repeat { id: video_pad, count: 8 }
    let repeat_seg = plan_repeat
        .segments()
        .iter()
        .find(|s| s.is_repeat())
        .expect("Repeat segment must exist");
    assert_eq!(repeat_seg.len(), 8);
}

#[test]
fn test_layout_media_explicit_video_kind() {
    // Test that layout_media with MediaKind::Video preserves video pad ID even when grid.t == 1
    let single_temporal_group_grid = MediaGrid::new(1, 2, 2);
    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);

    layout_media(
        MediaProcessorKind::Qwen25Vl,
        MediaKind::Video,
        single_temporal_group_grid,
        &mut plan,
    )
    .expect("layout_media");

    let tokens = plan.flatten_tokens();
    // Must contain QWEN_VIDEO_PAD (151656), not QWEN_IMAGE_PAD (151655)
    let expected_video_pad_id = 151_656u32;
    assert_eq!(tokens[1], expected_video_pad_id);
    assert_eq!(tokens[2], expected_video_pad_id);
    assert_eq!(tokens[3], expected_video_pad_id);
    assert_eq!(tokens[4], expected_video_pad_id);
}

#[test]
fn test_video_repeat_layouts_across_architectures() {
    let grid = MediaGrid::new(2, 4, 4);

    // Qwen2.5-VL video repeat
    let mut qwen_plan = PromptPlan::new_empty(PositionPlan::Linear);
    layout_video_repeat(MediaProcessorKind::Qwen25Vl, grid, &mut qwen_plan)
        .expect("qwen layout_video_repeat");
    assert_eq!(qwen_plan.len(), 2 + grid.token_count()); // start + pad + end

    // Llava video repeat
    let mut llava_plan = PromptPlan::new_empty(PositionPlan::Linear);
    layout_repeat(
        MediaProcessorKind::Llava,
        MediaKind::Video,
        grid,
        &mut llava_plan,
    )
    .expect("llava layout_repeat");
    assert_eq!(llava_plan.len(), grid.token_count());

    // Gemma-3 video repeat
    let mut gemma_plan = PromptPlan::new_empty(PositionPlan::Linear);
    layout_repeat(
        MediaProcessorKind::Gemma3,
        MediaKind::Video,
        grid,
        &mut gemma_plan,
    )
    .expect("gemma layout_repeat");
    assert_eq!(gemma_plan.len(), 44); // 2 views * (2 newlines + 1 boi + 16 soft tokens + 1 eoi + 2 newlines)
}
