// verification-level: V5
//! Golden integration and conformance tests for `media_grid` and per-family `layout`
//! (`docs/design/multimodal_tokenizer.md` §4.2, §4.3, Track L68.B.3).
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_common::Error;
use flm_tokenizer::{
    FamilyLayoutTokens, MediaDims, MediaGrid, MediaProcessorKind, PositionPlan, PromptPlan, layout,
    layout_with_tokens, media_grid,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct GoldenCase {
    name: String,
    width: u32,
    height: u32,
    frames: u32,
    num_crops: u32,
    image_grid_thw: [u32; 3],
    merged_grid: GoldenMergedGrid,
    total_tokens: usize,
    input_ids: Vec<u32>,
    position_ids: Vec<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct GoldenMergedGrid {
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
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir.join("../../tests/golden").join(rel_path);
    if candidate.exists() {
        return Some(candidate);
    }
    let candidate_parent = manifest_dir.join("../../../tests/golden").join(rel_path);
    if candidate_parent.exists() {
        return Some(candidate_parent);
    }
    None
}

#[test]
fn test_qwen2_5_vl_auto_processor_golden_exact() {
    let Some(golden_path) = resolve_golden_path("qwen2_5_vl/processor_golden.json") else {
        return;
    };
    let json_bytes = match std::fs::read(&golden_path) {
        Ok(b) => b,
        Err(err) => panic!("HARD FAILURE: failed to read {golden_path:?}: {err:?}"),
    };
    let suite: GoldenSuite = match serde_json::from_slice(&json_bytes) {
        Ok(s) => s,
        Err(err) => panic!("HARD FAILURE: invalid golden JSON in {golden_path:?}: {err:?}"),
    };

    assert_eq!(suite.family, "qwen2_5_vl");
    assert!(!suite.cases.is_empty());

    for case in suite.cases {
        let dims = if case.frames > 1 {
            MediaDims::video(case.width, case.height, case.frames)
        } else {
            MediaDims::image(case.width, case.height)
        };

        let grid = match media_grid(MediaProcessorKind::Qwen25Vl, dims) {
            Ok(g) => g,
            Err(err) => panic!("media_grid failed for case '{}': {err:?}", case.name),
        };

        assert_eq!(
            grid.t, case.merged_grid.t,
            "temporal grid mismatch in case '{}'",
            case.name
        );
        assert_eq!(
            grid.h, case.merged_grid.h,
            "height grid mismatch in case '{}'",
            case.name
        );
        assert_eq!(
            grid.w, case.merged_grid.w,
            "width grid mismatch in case '{}'",
            case.name
        );

        let derived_thw = grid.image_grid_thw(MediaProcessorKind::Qwen25Vl);
        assert_eq!(
            derived_thw, case.image_grid_thw,
            "image_grid_thw mismatch in case '{}'",
            case.name
        );

        let mut plan = PromptPlan::new_empty(PositionPlan::MRope(Vec::new()));
        match layout(MediaProcessorKind::Qwen25Vl, grid, &mut plan) {
            Ok(()) => {}
            Err(err) => panic!("layout failed for case '{}': {err:?}", case.name),
        }

        match plan.validate() {
            Ok(()) => {}
            Err(err) => panic!("plan.validate failed for case '{}': {err:?}", case.name),
        }

        let flat_tokens = plan.flatten_tokens();
        assert_eq!(
            flat_tokens, case.input_ids,
            "input_ids mismatch for case '{}'",
            case.name
        );
        assert_eq!(plan.len(), case.total_tokens);

        match plan.positions() {
            PositionPlan::MRope(coords) => {
                assert_eq!(
                    coords.len(),
                    case.input_ids.len(),
                    "M-RoPE coordinates length mismatch in case '{}'",
                    case.name
                );

                let temporal: Vec<u32> = coords.iter().map(|c| c[0]).collect();
                let height: Vec<u32> = coords.iter().map(|c| c[1]).collect();
                let width: Vec<u32> = coords.iter().map(|c| c[2]).collect();

                assert_eq!(
                    temporal, case.position_ids[0],
                    "temporal position_ids mismatch in case '{}'",
                    case.name
                );
                assert_eq!(
                    height, case.position_ids[1],
                    "height position_ids mismatch in case '{}'",
                    case.name
                );
                assert_eq!(
                    width, case.position_ids[2],
                    "width position_ids mismatch in case '{}'",
                    case.name
                );
            }
            PositionPlan::Linear => {
                panic!(
                    "expected PositionPlan::MRope for Qwen2.5-VL in case '{}'",
                    case.name
                );
            }
        }
    }
}

#[test]
fn test_gemma_3_auto_processor_golden_exact() {
    let Some(golden_path) = resolve_golden_path("gemma_3/processor_golden.json") else {
        return;
    };
    let json_bytes = match std::fs::read(&golden_path) {
        Ok(b) => b,
        Err(err) => panic!("HARD FAILURE: failed to read {golden_path:?}: {err:?}"),
    };
    let suite: GoldenSuite = match serde_json::from_slice(&json_bytes) {
        Ok(s) => s,
        Err(err) => panic!("HARD FAILURE: invalid golden JSON in {golden_path:?}: {err:?}"),
    };

    assert_eq!(suite.family, "gemma_3");
    assert!(!suite.cases.is_empty());

    for case in suite.cases {
        let dims = MediaDims::image_with_crops(case.width, case.height, case.num_crops);
        let grid = match media_grid(MediaProcessorKind::Gemma3, dims) {
            Ok(g) => g,
            Err(err) => panic!(
                "media_grid failed for Gemma-3 case '{}': {err:?}",
                case.name
            ),
        };

        assert_eq!(
            grid.t, case.merged_grid.t,
            "temporal grid mismatch in Gemma-3 case '{}'",
            case.name
        );
        assert_eq!(grid.h, 16);
        assert_eq!(grid.w, 16);
        assert_eq!(
            grid.image_grid_thw(MediaProcessorKind::Gemma3),
            case.image_grid_thw
        );

        let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
        match layout(MediaProcessorKind::Gemma3, grid, &mut plan) {
            Ok(()) => {}
            Err(err) => panic!("layout failed for Gemma-3 case '{}': {err:?}", case.name),
        }

        match plan.validate() {
            Ok(()) => {}
            Err(err) => panic!(
                "plan.validate failed for Gemma-3 case '{}': {err:?}",
                case.name
            ),
        }

        let flat_tokens = plan.flatten_tokens();
        assert_eq!(
            flat_tokens, case.input_ids,
            "input_ids mismatch for Gemma-3 case '{}'",
            case.name
        );
        assert_eq!(plan.len(), case.total_tokens);
    }
}

#[test]
fn test_pixtral_grid_and_row_break_layout() {
    let dims = MediaDims::image(64, 48);
    let grid = match media_grid(MediaProcessorKind::Pixtral, dims) {
        Ok(g) => g,
        Err(err) => panic!("{err:?}"),
    };
    assert_eq!(grid.t, 1);
    assert_eq!(grid.h, 3);
    assert_eq!(grid.w, 4);

    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
    match layout(MediaProcessorKind::Pixtral, grid, &mut plan) {
        Ok(()) => {}
        Err(err) => panic!("{err:?}"),
    }

    match plan.validate() {
        Ok(()) => {}
        Err(err) => panic!("{err:?}"),
    }

    // 3 rows * (4 [IMG] + 1 [IMG_BREAK]) + 1 [IMG_END] = 16 tokens
    assert_eq!(plan.len(), 16);
    let flat = plan.flatten_tokens();
    assert_eq!(flat.len(), 16);
    assert_eq!(flat[4], 12); // first row break
    assert_eq!(flat[9], 12); // second row break
    assert_eq!(flat[14], 12); // third row break
    assert_eq!(flat[15], 13); // end token
}

#[test]
fn test_llava_and_idefics3_and_audio_grids() {
    let dims_llava = MediaDims::image(500, 500);
    let grid_llava = match media_grid(MediaProcessorKind::Llava, dims_llava) {
        Ok(g) => g,
        Err(err) => panic!("{err:?}"),
    };
    assert_eq!(grid_llava, MediaGrid::new(1, 24, 24));
    assert_eq!(grid_llava.token_count(), 576);

    let dims_idefics = MediaDims::image(500, 500);
    let grid_idefics = match media_grid(MediaProcessorKind::Idefics3, dims_idefics) {
        Ok(g) => g,
        Err(err) => panic!("{err:?}"),
    };
    assert_eq!(grid_idefics, MediaGrid::new(1, 8, 8));
    assert_eq!(grid_idefics.token_count(), 64);

    let dims_audio = MediaDims::audio(16_000); // 1 second mono 16kHz
    let grid_audio = match media_grid(MediaProcessorKind::WhisperAudio, dims_audio) {
        Ok(g) => g,
        Err(err) => panic!("{err:?}"),
    };
    assert_eq!(grid_audio.h, 1);
    assert_eq!(grid_audio.w, 1);
    assert!(grid_audio.t > 0);
}

#[test]
fn test_zero_dimensions_rejected() {
    match media_grid(MediaProcessorKind::Qwen25Vl, MediaDims::image(0, 100)) {
        Ok(_) => panic!("expected Error::Config on zero width"),
        Err(Error::Config(msg)) => assert!(msg.contains("non-zero")),
        Err(err) => panic!("unexpected error type: {err:?}"),
    }

    match media_grid(MediaProcessorKind::Qwen25Vl, MediaDims::image(100, 0)) {
        Ok(_) => panic!("expected Error::Config on zero height"),
        Err(Error::Config(msg)) => assert!(msg.contains("non-zero")),
        Err(err) => panic!("unexpected error type: {err:?}"),
    }
}

#[test]
fn test_empty_grid_layout_rejected() {
    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
    match layout(
        MediaProcessorKind::Qwen25Vl,
        MediaGrid::new(0, 0, 0),
        &mut plan,
    ) {
        Ok(()) => panic!("expected Error::Config on empty grid"),
        Err(Error::Config(msg)) => assert!(msg.contains("empty media grid")),
        Err(err) => panic!("unexpected error type: {err:?}"),
    }
}

#[test]
fn test_custom_layout_tokens() {
    let custom_tokens = FamilyLayoutTokens {
        vision_start_id: 9901,
        vision_end_id: 9902,
        image_pad_id: 9903,
        video_pad_id: 9904,
        row_break_id: None,
        newline_ids: Vec::new(),
    };

    let grid = MediaGrid::new(1, 2, 2); // 4 tokens
    let mut plan = PromptPlan::new_empty(PositionPlan::MRope(Vec::new()));
    match layout_with_tokens(
        MediaProcessorKind::Qwen25Vl,
        grid,
        &custom_tokens,
        &mut plan,
    ) {
        Ok(()) => {}
        Err(err) => panic!("{err:?}"),
    }

    assert_eq!(
        plan.flatten_tokens(),
        vec![9901, 9903, 9903, 9903, 9903, 9902]
    );
    match plan.validate() {
        Ok(()) => {}
        Err(err) => panic!("{err:?}"),
    }
}

#[test]
fn test_consolidated_family_fixtures_yield_exact_media_grid_and_mrope_text_equals_linear() {
    let fixed_image = MediaDims::image_with_crops(560, 280, 2);
    let expected_families = [
        (MediaProcessorKind::Qwen2Vl, MediaGrid::new(1, 10, 20)),
        (MediaProcessorKind::Qwen25Vl, MediaGrid::new(1, 10, 20)),
        (MediaProcessorKind::Gemma3, MediaGrid::new(3, 16, 16)),
        (MediaProcessorKind::Pixtral, MediaGrid::new(1, 18, 35)),
        (MediaProcessorKind::Llava, MediaGrid::new(1, 24, 24)),
        (MediaProcessorKind::LlavaNext, MediaGrid::new(1, 24, 24)),
        (MediaProcessorKind::Idefics3, MediaGrid::new(1, 8, 8)),
        (MediaProcessorKind::WhisperAudio, MediaGrid::new(49, 1, 1)),
    ];

    for (kind, expected_grid) in expected_families {
        let dims = if kind.is_audio() {
            MediaDims::audio(16_000)
        } else {
            fixed_image
        };
        let actual_grid = match media_grid(kind, dims) {
            Ok(g) => g,
            Err(err) => panic!("media_grid({kind:?}) failed: {err:?}"),
        };
        assert_eq!(
            actual_grid, expected_grid,
            "family {kind:?} MediaGrid changed after multimodal.rs consolidation"
        );
    }

    // Verify PositionPlan::MRope on a text-only plan equals Linear ([i, i, i] at position i).
    let text_tokens = vec![101, 102, 103, 104, 105, 106];
    let linear_plan = PromptPlan::from_tokens(text_tokens.clone());
    let mrope_pos = PositionPlan::compute_mrope(linear_plan.segments());
    let mrope_plan = PromptPlan::new(
        text_tokens,
        linear_plan.segments().to_vec(),
        Vec::new(),
        mrope_pos,
    );
    assert!(mrope_plan.validate().is_ok());
    assert_eq!(mrope_plan.max_position(), linear_plan.max_position());
    if let Some(coords) = mrope_plan.positions().coordinates() {
        for (pos, &[t, h, w]) in (0u32..).zip(coords.iter()) {
            assert_eq!([t, h, w], [pos, pos, pos]);
        }
    } else {
        panic!("expected MRope coordinates");
    }
}
