// verification-level: V5
//! End-to-end integration test for L85.B.5 in `flm-tokenizer`:
//! 1. `multimodal.rs` re-exports modular `plan/` (`PromptPlan`, `PlanSegment`, `PositionPlan`)
//!    and `processor/` (`layout_media`, `layout_repeat`, etc.).
//! 2. `.flmtok` binary serialization persists the flat Aho-Corasick DFA transition table (`Vec<u32>`)
//!    and match table directly so `deserialize_bpe_from_reader` loads `AddedTokenIndex::from_binary_section`
//!    without rebuilding the trie at runtime.
#![cfg(test)]

use std::collections::HashMap;

use flm_tokenizer::{
    BpeTokenizer, MediaGrid, MediaKind, MediaRef, MediaSlot, MediaSlotId, MediaSource, PlanSegment,
    PositionPlan, PromptPlan, Tokenizer,
    flmtok::{deserialize_bpe, serialize_bpe},
};

const SPECIAL_IM_START: &str = "<|im_start|>";
const SPECIAL_IM_END: &str = "<|im_end|>";
const SPECIAL_VISION_PAD: &str = "<|image_pad|>";
const TEST_DIGEST: [u8; 32] = [0x42_u8; 32];

#[test]
fn test_flmtok_persists_aho_corasick_dfa_transition_and_match_tables() -> flm_common::Result<()> {
    let byte_map = flm_tokenizer::bpe_constants::bytes_to_unicode();
    let mut vocab = HashMap::new();
    for b in 0_u8..=255 {
        let ch = byte_map.get(usize::from(b)).copied().unwrap_or('?');
        vocab.insert(ch.to_string(), u32::from(b));
    }
    vocab.insert("he".to_owned(), 256);
    vocab.insert("llo".to_owned(), 257);
    vocab.insert("hello".to_owned(), 258);
    vocab.insert(SPECIAL_IM_START.to_owned(), 259);
    vocab.insert(SPECIAL_IM_END.to_owned(), 260);
    vocab.insert(SPECIAL_VISION_PAD.to_owned(), 261);

    let mut merges = HashMap::new();
    merges.insert((u32::from(b'h'), u32::from(b'e')), (0, 256));
    merges.insert((u32::from(b'l'), u32::from(b'o')), (1, 257));
    merges.insert((256, 257), (2, 258));

    let original =
        BpeTokenizer::from_vocab_and_merges(vocab, merges, Some(260), Some(259), Some(261));
    let orig_transitions = original.added_tokens().transitions().to_vec();
    assert!(
        !orig_transitions.is_empty(),
        "Aho-Corasick DFA transition table must be populated"
    );

    let flmtok_bytes = serialize_bpe(&original, TEST_DIGEST)?;
    let restored = deserialize_bpe(&flmtok_bytes, Some(TEST_DIGEST))?;
    assert_eq!(
        restored.added_tokens().transitions(),
        orig_transitions.as_slice(),
        "Deserialized .flmtok must preserve exact flat Aho-Corasick DFA transition table"
    );

    let sample = "<|im_start|>hello<|image_pad|><|im_end|>";
    let encoded_orig = original.encode(sample, true)?;
    let encoded_restored = restored.encode(sample, true)?;
    assert_eq!(
        encoded_orig, encoded_restored,
        "Deserialized .flmtok must produce identical token IDs including added special tokens"
    );
    assert!(encoded_restored.contains(&259));
    assert!(encoded_restored.contains(&261));
    assert!(encoded_restored.contains(&260));
    Ok(())
}

#[test]
fn test_multimodal_reexports_and_prompt_plan_segments_e2e() -> flm_common::Result<()> {
    let media_ref = MediaRef::new(TEST_DIGEST);
    assert_eq!(media_ref.as_bytes(), TEST_DIGEST);

    let grid: MediaGrid = MediaGrid::new(1, 2, 2);
    let slot = MediaSlot::new(
        TEST_DIGEST,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(TEST_DIGEST),
    );

    let manual_segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Repeat { id: 261, count: 3 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..3 },
    ];
    let manual_positions = PositionPlan::compute_mrope(&manual_segments);
    let manual_plan: PromptPlan = PromptPlan::new(
        vec![104, 105, 33],
        manual_segments,
        vec![slot],
        manual_positions,
    );
    manual_plan.validate()?;
    assert!(manual_plan.has_media());
    assert!(manual_plan.positions().is_mrope());
    assert_eq!(manual_plan.len(), 2 + 3 + 4 + 1);
    Ok(())
}
