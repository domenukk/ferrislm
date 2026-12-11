// verification-level: V5
//! Integration and property tests for `PromptPlan`, typed segments, and M-RoPE (`docs/design/multimodal_tokenizer.md` §2, §4.5, L68.B.1).
#![cfg(test)]

use flm_tokenizer::plan::{
    MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
    PrefixHash, PromptPlan,
};

#[test]
fn test_text_only_prompt_plan_from_tokens() {
    let tokens = vec![101, 2054, 2003, 1037, 3835, 102];
    let plan = PromptPlan::from_tokens(tokens.clone());

    assert_eq!(plan.len(), tokens.len());
    assert!(!plan.is_empty());
    assert_eq!(plan.ids(), tokens.as_slice());
    assert_eq!(plan.as_flat_tokens(), Some(tokens.as_slice()));
    assert_eq!(plan.flatten_tokens(), tokens);
    assert_eq!(plan.media().len(), 0);
    assert!(plan.positions().is_linear());
    assert!(!plan.positions().is_mrope());
    assert_eq!(plan.positions().coordinates(), None);

    assert_eq!(plan.segments().len(), 1);
    match &plan.segments()[0] {
        PlanSegment::Text { ids } => {
            assert_eq!(ids.start, 0);
            assert_eq!(ids.end, u32::try_from(tokens.len()).unwrap_or(1));
        }
        _ => panic!("Expected PlanSegment::Text"),
    }

    assert!(plan.validate().is_ok());

    // Verify rolling prefix hashes
    let rolling = plan.compute_rolling_prefix_hashes();
    assert_eq!(rolling.len(), tokens.len());
    assert_eq!(plan.prefix_cache_hash(), rolling[rolling.len() - 1]);
}

#[test]
fn test_empty_prompt_plan() {
    let plan = PromptPlan::from_tokens(Vec::new());
    assert_eq!(plan.len(), 0);
    assert!(plan.is_empty());
    assert_eq!(plan.as_flat_tokens(), Some(&[][..]));
    assert!(plan.validate().is_ok());
    assert_eq!(plan.compute_rolling_prefix_hashes().len(), 0);
    assert_eq!(plan.prefix_cache_hash(), PrefixHash::empty());
}

#[test]
fn test_prompt_plan_validate_segment_sum_property() {
    let tokens = vec![1, 2, 3, 4, 5];

    // Case 1: Text segment range out of bounds of plan.ids
    let invalid_plan_oob = PromptPlan::new(
        tokens.clone(),
        vec![PlanSegment::Text { ids: 0..10 }],
        Vec::new(),
        PositionPlan::Linear,
    );
    assert!(invalid_plan_oob.validate().is_err());

    // Case 2: Inverted range (start > end)
    let inverted_start = 4u32;
    let inverted_end = 2u32;
    let invalid_plan_inverted = PromptPlan::new(
        tokens.clone(),
        vec![PlanSegment::Text {
            ids: inverted_start..inverted_end,
        }],
        Vec::new(),
        PositionPlan::Linear,
    );
    assert!(invalid_plan_inverted.validate().is_err());

    // Case 3: Sum of text segment lengths does not match ids length
    let invalid_plan_mismatch = PromptPlan::new(
        tokens.clone(),
        vec![PlanSegment::Text { ids: 0..3 }], // missing 2 tokens
        Vec::new(),
        PositionPlan::Linear,
    );
    assert!(invalid_plan_mismatch.validate().is_err());

    // Case 4: Multiple contiguous valid text segments matching ids length
    let valid_multi_segment = PromptPlan::new(
        tokens,
        vec![
            PlanSegment::Text { ids: 0..2 },
            PlanSegment::Text { ids: 2..5 },
        ],
        Vec::new(),
        PositionPlan::Linear,
    );
    assert!(valid_multi_segment.validate().is_ok());
    assert_eq!(valid_multi_segment.len(), 5);
}

#[test]
fn test_prompt_plan_validate_media_bounds_and_slots() {
    let dummy_digest = [42u8; 32];
    let grid = MediaGrid::new(1, 14, 14); // 196 tokens
    let slot = MediaSlot::new(
        dummy_digest,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef([1u8; 32]),
    );

    // Case 1: Slot ID out of bounds
    let invalid_slot_id = PromptPlan::new(
        vec![151_644, 151_645], // <|vision_start|>, <|vision_end|>
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(99),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..2 },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(invalid_slot_id.validate().is_err());

    // Case 2: Mismatched MediaKind
    let invalid_kind = PromptPlan::new(
        vec![151_644, 151_645],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Video, // slot has Image
                grid,
            },
            PlanSegment::Text { ids: 1..2 },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(invalid_kind.validate().is_err());

    // Case 3: Mismatched MediaGrid
    let invalid_grid = PromptPlan::new(
        vec![151_644, 151_645],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid: MediaGrid::new(1, 28, 28), // slot has 14x14
            },
            PlanSegment::Text { ids: 1..2 },
        ],
        vec![slot],
        PositionPlan::Linear,
    );
    assert!(invalid_grid.validate().is_err());

    // Case 4: Zero dimension grid
    let zero_grid_slot = MediaSlot::new(
        dummy_digest,
        MediaKind::Image,
        MediaGrid::new(0, 14, 14),
        MediaSource::StoreRef([1u8; 32]),
    );
    let invalid_zero_dim = PromptPlan::new(
        vec![151_644, 151_645],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid: MediaGrid::new(0, 14, 14),
            },
            PlanSegment::Text { ids: 1..2 },
        ],
        vec![zero_grid_slot],
        PositionPlan::Linear,
    );
    assert!(invalid_zero_dim.validate().is_err());
}

#[test]
fn test_prompt_plan_validate_media_bracketing() {
    let dummy_digest = [7u8; 32];
    let grid = MediaGrid::new(1, 2, 2); // 4 tokens
    let slot = MediaSlot::new(dummy_digest, MediaKind::Image, grid, MediaSource::Inline);

    // Case 1: Media at start of prompt (index 0, missing start bracket)
    let unbracketed_left = PromptPlan::new(
        vec![151_645],
        vec![
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 0..1 },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(unbracketed_left.validate().is_err());

    // Case 2: Media at end of prompt (missing end bracket)
    let unbracketed_right = PromptPlan::new(
        vec![151_644],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(unbracketed_right.validate().is_err());

    // Case 3: Consecutive media segments without intervening bracket
    let consecutive_media = PromptPlan::new(
        vec![151_644, 151_645],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..2 },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(consecutive_media.validate().is_err());

    // Case 4: Preceding segment is empty text (zero length)
    let empty_bracket = PromptPlan::new(
        vec![151_645],
        vec![
            PlanSegment::Text { ids: 0..0 }, // empty!
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 0..1 },
        ],
        vec![slot.clone()],
        PositionPlan::Linear,
    );
    assert!(empty_bracket.validate().is_err());

    // Case 5: Properly bracketed Media segment
    let valid_bracketed = PromptPlan::new(
        vec![151_644, 151_645],
        vec![
            PlanSegment::Text { ids: 0..1 }, // <|vision_start|>
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..2 }, // <|vision_end|>
        ],
        vec![slot],
        PositionPlan::Linear,
    );
    assert!(valid_bracketed.validate().is_ok());
    assert_eq!(valid_bracketed.len(), 1 + 4 + 1); // 6 positions
}

#[test]
fn test_prefix_cache_hash_media_digest_substitution() {
    let first_image_digest = [11u8; 32];
    let second_image_digest = [22u8; 32];
    let grid = MediaGrid::new(1, 2, 2);

    let slot_a1 = MediaSlot::new(
        first_image_digest,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef([1u8; 32]),
    );
    let slot_a2 = MediaSlot::new(
        first_image_digest, // same digest!
        MediaKind::Image,
        grid,
        MediaSource::Inline, // different source
    );
    let slot_b = MediaSlot::new(
        second_image_digest, // different digest!
        MediaKind::Image,
        grid,
        MediaSource::StoreRef([1u8; 32]),
    );

    let plan_a1 = PromptPlan::new(
        vec![151_644, 151_645, 999],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..3 },
        ],
        vec![slot_a1],
        PositionPlan::Linear,
    );

    let plan_a2 = PromptPlan::new(
        vec![151_644, 151_645, 999],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..3 },
        ],
        vec![slot_a2],
        PositionPlan::Linear,
    );

    let plan_b = PromptPlan::new(
        vec![151_644, 151_645, 999],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid,
            },
            PlanSegment::Text { ids: 1..3 },
        ],
        vec![slot_b],
        PositionPlan::Linear,
    );

    // Identical content + identical digest must have identical prefix cache hash!
    assert_eq!(plan_a1.prefix_cache_hash(), plan_a2.prefix_cache_hash());

    // Rolling prefix hashes must match across all positions
    let rolling_a1 = plan_a1.compute_rolling_prefix_hashes();
    let rolling_a2 = plan_a2.compute_rolling_prefix_hashes();
    assert_eq!(rolling_a1, rolling_a2);

    // Plan with different image digest must diverge after position 0
    let rolling_b = plan_b.compute_rolling_prefix_hashes();
    assert_eq!(rolling_a1[0], rolling_b[0]); // Both start with same vision_start token
    assert_ne!(rolling_a1[1], rolling_b[1]); // Diverges at media positions!
    assert_ne!(plan_a1.prefix_cache_hash(), plan_b.prefix_cache_hash());
}

#[test]
fn test_mrope_coordinate_generation() {
    let grid = MediaGrid::new(1, 2, 2); // t=1, h=2, w=2 -> 4 tokens
    let slot = MediaSlot::new(
        [1u8; 32],
        MediaKind::Image,
        grid,
        MediaSource::StoreRef([1u8; 32]),
    );

    // Prompt: Text(3 tokens) -> Media(1x2x2) -> Text(2 tokens)
    let segments = vec![
        PlanSegment::Text { ids: 0..3 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 3..5 },
    ];
    let media = vec![slot];

    let mrope_plan = PositionPlan::compute_mrope(&segments);
    let coords = mrope_plan
        .coordinates()
        .expect("M-RoPE coordinates must exist");

    // Total length = 3 + 4 + 2 = 9
    assert_eq!(coords.len(), 9);

    // Prefix text: 0, 1, 2
    assert_eq!(coords[0], [0, 0, 0]);
    assert_eq!(coords[1], [1, 1, 1]);
    assert_eq!(coords[2], [2, 2, 2]);

    // Media starts at current_pos = 3:
    // t=0, h=0, w=0 -> [3, 3, 3]
    assert_eq!(coords[3], [3, 3, 3]);
    // t=0, h=0, w=1 -> [3, 3, 4]
    assert_eq!(coords[4], [3, 3, 4]);
    // t=0, h=1, w=0 -> [3, 4, 3]
    assert_eq!(coords[5], [3, 4, 3]);
    // t=0, h=1, w=1 -> [3, 4, 4]
    assert_eq!(coords[6], [3, 4, 4]);

    // Suffix text resumes at max(previous) + 1 = 4 + 1 = 5
    assert_eq!(coords[7], [5, 5, 5]);
    assert_eq!(coords[8], [6, 6, 6]);

    let plan = PromptPlan::new(vec![10, 20, 30, 40, 50], segments, media, mrope_plan);
    assert!(plan.validate().is_ok());
    assert_eq!(plan.len(), 9);
}

#[test]
fn test_repeat_segment_and_flatten() {
    let plan = PromptPlan::new(
        vec![101, 102],
        vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Repeat { id: 999, count: 3 },
            PlanSegment::Text { ids: 1..2 },
        ],
        Vec::new(),
        PositionPlan::Linear,
    );

    assert_eq!(plan.len(), 5);
    assert_eq!(plan.flatten_tokens(), vec![101, 999, 999, 999, 102]);
    assert!(plan.validate().is_ok());
}

#[test]
fn test_property_arbitrary_text_only_plans_always_valid() {
    use fast_rands::{Rand, RomuDuoJrRand};
    let mut rng = RomuDuoJrRand::with_seed(42);

    for _ in 0..100 {
        let len = rng.between(0, 256);
        let mut tokens = Vec::with_capacity(len);
        for _ in 0..len {
            tokens.push(u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1));
        }

        let plan = PromptPlan::from_tokens(tokens.clone());
        assert_eq!(plan.len(), len);
        assert!(plan.validate().is_ok());
        assert_eq!(plan.as_flat_tokens(), Some(tokens.as_slice()));
        assert_eq!(plan.compute_rolling_prefix_hashes().len(), len);
    }
}

#[test]
fn test_property_corrupted_text_ranges_always_rejected() {
    use fast_rands::{Rand, RomuDuoJrRand};
    let mut rng = RomuDuoJrRand::with_seed(1337);

    for _ in 0..100 {
        let len = rng.between(10, 60);
        let tokens = vec![42; len];

        // Random corrupted start > end
        let start: u32 = 5 + u32::try_from(rng.next() % 10).unwrap_or(1);
        let delta: u32 = 1 + u32::try_from(rng.next() % 4).unwrap_or(1);
        let end: u32 = start.saturating_sub(delta);
        let plan = PromptPlan::new(
            tokens.clone(),
            vec![PlanSegment::Text { ids: start..end }],
            Vec::new(),
            PositionPlan::Linear,
        );
        assert!(plan.validate().is_err());

        // Random corrupted end > ids.len
        let oob_end =
            u32::try_from(len).unwrap_or(1) + 1 + u32::try_from(rng.next() % 20).unwrap_or(1);
        let plan_oob = PromptPlan::new(
            tokens,
            vec![PlanSegment::Text { ids: 0..oob_end }],
            Vec::new(),
            PositionPlan::Linear,
        );
        assert!(plan_oob.validate().is_err());
    }
}

#[test]
fn test_property_mismatched_mrope_coords_always_rejected() {
    use fast_rands::{Rand, RomuDuoJrRand};
    let mut rng = RomuDuoJrRand::with_seed(999);

    for _ in 0..50 {
        let len = rng.between(5, 25);
        let tokens = vec![7; len];
        let segments = vec![PlanSegment::Text {
            ids: 0..u32::try_from(len).unwrap_or(1),
        }];

        // Coordinates count doesn't match segment length
        let delta = if rng.next().is_multiple_of(2) { 1 } else { 2 };
        let mismatched_coords = vec![[0, 0, 0]; len + delta];

        let plan = PromptPlan::new(
            tokens,
            segments,
            Vec::new(),
            PositionPlan::MRope(mismatched_coords),
        );
        assert!(plan.validate().is_err());
    }
}

#[test]
fn test_mrope_on_text_only_plan_equals_linear() {
    let tokens = vec![11, 22, 33, 44, 55, 66, 77, 88];
    let linear_plan = match PromptPlan::try_from_tokens(tokens.clone()) {
        Ok(p) => p,
        Err(err) => panic!("{err:?}"),
    };
    let mrope = PositionPlan::compute_mrope(linear_plan.segments());
    let mrope_plan = PromptPlan::new(tokens, linear_plan.segments().to_vec(), Vec::new(), mrope);
    assert!(mrope_plan.validate().is_ok());
    assert_eq!(mrope_plan.max_position(), linear_plan.max_position());
    let coords = mrope_plan.positions().coordinates().unwrap_or(&[]);
    assert_eq!(coords.len(), linear_plan.len());
    for (linear_idx, &coord) in (0u32..).zip(coords.iter()) {
        assert_eq!(coord, [linear_idx, linear_idx, linear_idx]);
    }
}
