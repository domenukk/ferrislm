// verification-level: V5
//! Verification suite for `L143.B.2`: Parser corpora and chunk-split invariance.
//!
//! Asserts that for every corpus message across all dialects (`ChatML`, `Bailing`, `Mistral`,
//! `Gemma`, `DeepSeek`, `Harmony`), across all split points (including 1-char, 2-char, 4-char splits
//! and pseudo-random splits generated via `fast_rands`), streaming parsing into the dialect
//! parser yields the exact same parsed tool calls and reasoning as parsing the complete message
//! in one go.
//!
//! Gate R: resetting parser state between chunks breaks chunked streaming parsing and fails.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_agent::{
    parser::{ParserDialect, StreamingToolParser, TemplateDiffAnalyzer, coalesce_stream_events},
    parsing::corpora::{
        CorpusEntry, all_corpora, bailing_corpus, chatml_corpus, corpus_for_dialect,
        deepseek_corpus, gemma_corpus, harmony_corpus, mistral_corpus, verify_all_corpora,
        verify_dialect_corpus,
    },
};

#[test]
fn test_all_corpora_soundness_and_expected_values() {
    let corpora = all_corpora();
    assert!(
        corpora.len() >= 24,
        "Expected at least 24 standard corpora cases across dialects, got {}",
        corpora.len()
    );

    for entry in &corpora {
        let (full_coalesced, full_tools, full_reasoning) = entry.parse_complete();

        // 1. Tool calls must exactly match expected function names and JSON argument values
        assert_eq!(
            full_tools, entry.expected_tools,
            "Corpus entry '{}' failed tool matching: expected {:?}, got {:?}",
            entry.id, entry.expected_tools, full_tools
        );
        assert_eq!(
            entry.expected_function_names.len(),
            full_tools.len(),
            "Corpus entry '{}' tool count mismatch",
            entry.id
        );
        for (idx, expected_name) in entry.expected_function_names.iter().enumerate() {
            let actual = full_tools.get(idx);
            assert_eq!(
                actual.map(|t| t.name.as_str()),
                Some(expected_name.as_str()),
                "Corpus entry '{}' tool name mismatch at index {idx}",
                entry.id
            );
        }
        for (idx, expected_args) in entry.expected_arguments.iter().enumerate() {
            let actual = full_tools.get(idx);
            assert_eq!(
                actual.map(|t| &t.arguments),
                Some(expected_args),
                "Corpus entry '{}' argument object mismatch at index {idx}",
                entry.id
            );
        }

        // 2. Reasoning traces must exactly match expected thought blocks
        assert_eq!(
            full_reasoning, entry.expected_reasoning,
            "Corpus entry '{}' reasoning trace mismatch: expected {:?}, got {:?}",
            entry.id, entry.expected_reasoning, full_reasoning
        );

        assert!(
            !full_coalesced.is_empty(),
            "Corpus entry '{}' must produce non-empty stream events",
            entry.id
        );
    }
}

#[test]
fn test_fixed_chunk_split_invariance_1char_2char_4char() {
    let corpora = all_corpora();
    let fixed_chunk_sizes = [1, 2, 4];

    for entry in &corpora {
        let (full_coalesced, full_tools, full_reasoning) = entry.parse_complete();

        for &chunk_size in &fixed_chunk_sizes {
            let (chunk_coalesced, chunk_tools, chunk_reasoning) = entry.parse_chunked(chunk_size);

            assert_eq!(
                chunk_coalesced, full_coalesced,
                "Events mismatch for corpus '{}' at chunk size {chunk_size}",
                entry.id
            );
            assert_eq!(
                chunk_tools, full_tools,
                "Tool calls mismatch for corpus '{}' at chunk size {chunk_size}",
                entry.id
            );
            assert_eq!(
                chunk_reasoning, full_reasoning,
                "Reasoning mismatch for corpus '{}' at chunk size {chunk_size}",
                entry.id
            );
        }
    }
}

#[test]
fn test_all_single_split_points_invariance() {
    let corpora = all_corpora();

    for entry in &corpora {
        let (full_coalesced, full_tools, full_reasoning) = entry.parse_complete();
        let bytes = entry.raw_text.as_bytes();
        let len = bytes.len();

        // Exercise EVERY possible 2-way split point [0..cut] and [cut..len]
        for cut in 1..len {
            let (split_coalesced, split_tools, split_reasoning) =
                entry.parse_with_split_points(&[cut]);

            assert_eq!(
                split_coalesced, full_coalesced,
                "Events mismatch for corpus '{}' at single split point {cut}/{len}",
                entry.id
            );
            assert_eq!(
                split_tools, full_tools,
                "Tool calls mismatch for corpus '{}' at single split point {cut}/{len}",
                entry.id
            );
            assert_eq!(
                split_reasoning, full_reasoning,
                "Reasoning mismatch for corpus '{}' at single split point {cut}/{len}",
                entry.id
            );
        }
    }
}

#[test]
fn test_pseudo_random_splits_invariance_fast_rands() {
    let corpora = all_corpora();
    let mut rng = RomuDuoJrRand::with_seed(0x1337_BEEF_4242_CAFE);

    for entry in &corpora {
        let (full_coalesced, full_tools, full_reasoning) = entry.parse_complete();
        let bytes = entry.raw_text.as_bytes();
        let len = bytes.len();
        if len <= 1 {
            continue;
        }

        // Test 25 pseudo-random partition configurations per corpus entry
        for trial in 0..25 {
            let raw_splits = rng.next();
            let num_splits = match usize::try_from(raw_splits % 12) {
                Ok(v) => v.saturating_add(1),
                Err(err) => {
                    tracing::debug!(error = %err, "failed usize::try_from");
                    1
                }
            };
            let mut split_set = BTreeSet::new();
            for _ in 0..num_splits {
                let raw_pt = rng.next();
                let divisor = match u64::try_from(len) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, "failed u64::try_from");
                        1
                    }
                };
                let rem = raw_pt % divisor;
                let pt = match usize::try_from(rem) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, "failed usize::try_from");
                        0
                    }
                };
                if pt > 0 {
                    split_set.insert(pt);
                }
            }
            let split_vec: Vec<usize> = split_set.into_iter().collect();

            let (split_coalesced, split_tools, split_reasoning) =
                entry.parse_with_split_points(&split_vec);

            assert_eq!(
                split_coalesced, full_coalesced,
                "Events mismatch for corpus '{}' on trial {trial} with splits {split_vec:?}",
                entry.id
            );
            assert_eq!(
                split_tools, full_tools,
                "Tool calls mismatch for corpus '{}' on trial {trial} with splits {split_vec:?}",
                entry.id
            );
            assert_eq!(
                split_reasoning, full_reasoning,
                "Reasoning mismatch for corpus '{}' on trial {trial} with splits {split_vec:?}",
                entry.id
            );
        }
    }
}

#[test]
fn test_gate_r_resetting_parser_state_breaks_chunked_streaming() {
    // Gate R: resetting parser state between chunks breaks chunked streaming parsing and fails the test.
    let corpora = all_corpora();
    let mut broken_cases_detected: usize = 0;

    for entry in &corpora {
        // Only entries with tool calls or reasoning can demonstrate statefulness breakages
        if entry.expected_tools.is_empty() && entry.expected_reasoning.is_empty() {
            continue;
        }

        let (full_coalesced, full_tools, _full_reasoning) = entry.parse_complete();

        // Feed in 2-byte chunks, resetting the parser on every chunk
        let bytes = entry.raw_text.as_bytes();
        let mut broken_events = Vec::new();
        for chunk in bytes.chunks(2) {
            let mut fresh_parser = StreamingToolParser::new()
                .with_dialect(entry.dialect)
                .with_tools(entry.tools.clone());
            broken_events.extend(fresh_parser.push_bytes(chunk));
            broken_events.extend(fresh_parser.finish());
        }
        let broken_coalesced = coalesce_stream_events(broken_events);
        let (broken_tools, _broken_reasoning) =
            CorpusEntry::extract_tools_and_reasoning(&broken_coalesced);

        // Resetting parser state between chunks MUST break either the tool calls or event stream
        let is_broken = broken_tools != full_tools || broken_coalesced != full_coalesced;
        assert!(
            is_broken,
            "Gate R failure: resetting parser state between chunks unexpectedly succeeded for corpus '{}'",
            entry.id
        );
        broken_cases_detected = broken_cases_detected.saturating_add(1);
    }

    assert!(
        broken_cases_detected >= 18,
        "Gate R must verify statefulness breakages across at least 18 corpus entries, verified: {broken_cases_detected}"
    );
}

#[test]
fn test_dialect_verification_helpers_and_spec_agreement() {
    // Verify each dialect corpus helper
    assert_eq!(chatml_corpus().len(), 4);
    assert_eq!(bailing_corpus().len(), 4);
    assert_eq!(mistral_corpus().len(), 4);
    assert_eq!(gemma_corpus().len(), 4);
    assert_eq!(deepseek_corpus().len(), 4);
    assert_eq!(harmony_corpus().len(), 4);

    // Verify corpus_for_dialect
    assert_eq!(corpus_for_dialect(ParserDialect::Standard).len(), 8);
    assert_eq!(corpus_for_dialect(ParserDialect::Ministral).len(), 4);
    assert_eq!(corpus_for_dialect(ParserDialect::Gemma4).len(), 4);
    assert_eq!(corpus_for_dialect(ParserDialect::DeepSeek3).len(), 4);
    assert_eq!(corpus_for_dialect(ParserDialect::Harmony).len(), 4);

    // Verify parser conformance via dialect methods
    for dialect in [
        ParserDialect::Standard,
        ParserDialect::Ministral,
        ParserDialect::Gemma4,
        ParserDialect::DeepSeek3,
        ParserDialect::Harmony,
    ] {
        let count = match verify_dialect_corpus(dialect) {
            Ok(c) => c,
            Err(err) => panic!("verify_dialect_corpus failed for {dialect:?}: {err}"),
        };
        assert!(count >= 4);

        let parser = StreamingToolParser::new().with_dialect(dialect);
        let conformance_count = match parser.verify_corpus_conformance() {
            Ok(c) => c,
            Err(err) => panic!("verify_corpus_conformance failed for {dialect:?}: {err}"),
        };
        assert_eq!(conformance_count, count);
    }

    let all_count = match verify_all_corpora() {
        Ok(c) => c,
        Err(err) => panic!("verify_all_corpora failed: {err}"),
    };
    assert_eq!(all_count, 24);

    let analyzer = TemplateDiffAnalyzer::new();
    let agreement_count = match analyzer.verify_all_corpora_agreement() {
        Ok(c) => c,
        Err(err) => panic!("verify_all_corpora_agreement failed: {err}"),
    };
    assert_eq!(agreement_count, 24);
}
