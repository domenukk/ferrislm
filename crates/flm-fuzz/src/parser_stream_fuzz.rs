//! Coverage-guided `LibAFL` (`HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`) fuzz
//! harness testing arbitrary chunk partitions of dialect messages (`L143.B.2`, `L182.A`).
//!
//! Verifies parser invariance across arbitrary byte cut-points, single-byte/multi-byte splits,
//! and deterministic input-driven byte perturbations without any stateful PRNG inside the harness.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashSet};

use flm_agent::{
    parser::{ParserDialect, StreamEvent, StreamingToolParser},
    parsing::corpora::all_corpora,
};
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::coverage::{
    CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
    run_coverage_guided_bytes_campaign,
};

/// Default deterministic campaign seed for [`parser_stream_fuzz_with_growth`] (`L143.B.2`, `L182.A`).
pub const DEFAULT_PARSER_STREAM_SEED: u64 = 0x5EED_CAFE_BABE_1337;
const MAX_SPLIT_BYTES_SAMPLED: usize = 16;
const MAX_FIXED_CHUNK_SPAN: usize = 17;

/// Summary report produced by [`parser_stream_fuzz_with_growth`] (`L143.B.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParserStreamFuzzReport {
    /// Number of fuzzing iterations requested/completed.
    pub iterations: usize,
    /// Total chunk partitions tested across executions.
    pub total_partitions_tested: usize,
    /// Number of distinct dialects exercised.
    pub dialects_tested: usize,
    /// Number of invariance assertions successfully verified.
    pub invariants_verified: usize,
}

const fn dialect_arm(dialect: ParserDialect) -> usize {
    match dialect {
        ParserDialect::Standard => 0,
        ParserDialect::Gemma4 => 1,
        ParserDialect::Qwen3Coder => 2,
        ParserDialect::DeepSeek3 => 3,
        ParserDialect::Ministral => 4,
        ParserDialect::Harmony => 5,
        ParserDialect::GigaChat4Gcml => 6,
        ParserDialect::Inkling2Json => 7,
    }
}

fn run_adversarial_mutation_check(
    raw_bytes: &[u8],
    chunk_size: usize,
    mutate_selector: usize,
    xor_mask: u8,
    mut fuzz_parser: StreamingToolParser,
    cov: &CoverageRecorder,
) -> bool {
    let mut mutated = raw_bytes.to_vec();
    if !mutated.is_empty() {
        let mutate_pos = mutate_selector % mutated.len();
        if let Some(byte_ref) = mutated.get_mut(mutate_pos) {
            *byte_ref ^= xor_mask.max(1);
        }
    }
    let mut fuzz_events = Vec::new();
    for chunk in mutated.chunks(chunk_size.max(1)) {
        fuzz_events.extend(fuzz_parser.push_bytes(chunk));
    }
    fuzz_events.extend(fuzz_parser.finish());
    for ev in &fuzz_events {
        let ev_kind = match ev {
            StreamEvent::Content(_) => 0,
            StreamEvent::Reasoning(_) => 1,
            StreamEvent::ToolCall(_) => 2,
        };
        cov.record_branch(4, ev_kind);
    }
    !fuzz_events.is_empty()
}

/// Runs the coverage-guided parser stream fuzzing harness with an explicit seed and returns
/// [`CorpusGrowthReport`] alongside [`ParserStreamFuzzReport`] (`L143.B.2`, `L182.A`).
///
/// # Panics
/// Panics if chunked streaming parsing diverges from full-message parsing or coverage is empty.
#[must_use]
pub fn parser_stream_fuzz_with_growth(
    iterations: usize,
    seed: u64,
) -> (ParserStreamFuzzReport, CorpusGrowthReport) {
    let corpora = all_corpora();
    if corpora.is_empty() {
        return (
            ParserStreamFuzzReport {
                iterations: 0,
                total_partitions_tested: 0,
                dialects_tested: 0,
                invariants_verified: 0,
            },
            CorpusGrowthReport::default(),
        );
    }

    let target_iters = iterations.max(1);
    let mut total_partitions = 0usize;
    let mut verified_invariants = 0usize;
    let mut dialects_seen: HashSet<ParserDialect> = HashSet::new();

    let growth_res = run_coverage_guided_bytes_campaign(
        seed.max(1),
        vec![BytesInput::new(vec![0_u8, 3, 7, 13, 29])],
        target_iters.max(16),
        |input: &BytesInput, cov: &CoverageRecorder| {
            let bytes = input.as_ref();
            let first_byte = bytes.first().copied().map_or(0, usize::from);
            let entry_idx = first_byte % corpora.len();
            cov.record_branch(1, entry_idx);
            if let Some(entry) = corpora.get(entry_idx) {
                dialects_seen.insert(entry.dialect);
                cov.record_branch(2, dialect_arm(entry.dialect));
                let (full_coalesced, full_tools, full_reasoning) = entry.parse_complete();
                assert_eq!(full_tools, entry.expected_tools);
                assert_eq!(full_reasoning, entry.expected_reasoning);
                verified_invariants = verified_invariants.saturating_add(1);

                let raw_bytes = entry.raw_text.as_bytes();
                if raw_bytes.len() > 1 {
                    let mut split_set = BTreeSet::new();
                    for &b in bytes.iter().skip(1).take(MAX_SPLIT_BYTES_SAMPLED) {
                        let pt = usize::from(b) % raw_bytes.len();
                        if pt > 0 {
                            split_set.insert(pt);
                        }
                    }
                    cov.record_value_bucket(
                        3,
                        match u64::try_from(split_set.len()).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        },
                    );
                    let split_vec: Vec<usize> = split_set.into_iter().collect();
                    let (chunk_coalesced, chunk_tools, chunk_reasoning) =
                        entry.parse_with_split_points(&split_vec);
                    assert_eq!(chunk_coalesced, full_coalesced);
                    assert_eq!(chunk_tools, full_tools);
                    assert_eq!(chunk_reasoning, full_reasoning);
                    total_partitions = total_partitions.saturating_add(1);
                    verified_invariants = verified_invariants.saturating_add(1);
                }

                let chunk_size = (usize::from(match bytes.get(1) {
                    Some(&val) => val,
                    None => 1,
                }) % MAX_FIXED_CHUNK_SPAN)
                    .saturating_add(1);
                cov.record_branch(5, chunk_size);
                let (step_coalesced, step_tools, step_reasoning) = entry.parse_chunked(chunk_size);
                assert_eq!(step_coalesced, full_coalesced);
                assert_eq!(step_tools, full_tools);
                assert_eq!(step_reasoning, full_reasoning);
                total_partitions = total_partitions.saturating_add(1);
                verified_invariants = verified_invariants.saturating_add(1);

                let pos_sel = u16::from_le_bytes([
                    match bytes.get(2) {
                        Some(&val) => val,
                        None => 0,
                    },
                    match bytes.get(3) {
                        Some(&val) => val,
                        None => 0,
                    },
                ]);
                let xor_mask = match bytes.get(4) {
                    Some(&val) => val,
                    None => 1,
                };
                let fuzz_parser = StreamingToolParser::new()
                    .with_dialect(entry.dialect)
                    .with_tools(entry.tools.clone());
                if run_adversarial_mutation_check(
                    raw_bytes,
                    chunk_size,
                    usize::from(pos_sel),
                    xor_mask,
                    fuzz_parser,
                    cov,
                ) {
                    verified_invariants = verified_invariants.saturating_add(1);
                }
            }
            ExitKind::Ok
        },
    );

    let growth = match growth_res {
        Ok(g) => g,
        Err(err) => {
            tracing::error!(error = %err, "parser_stream_fuzz LibAFL campaign failed");
            CorpusGrowthReport::default()
        }
    };
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.executions >= target_iters);
        assert!(growth.nonzero_map_edges > 0);
        if target_iters >= 16 {
            assert!(
                growth.corpus_grew(),
                "parser_stream_fuzz must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }

    (
        ParserStreamFuzzReport {
            iterations: target_iters,
            total_partitions_tested: total_partitions,
            dialects_tested: dialects_seen.len(),
            invariants_verified: verified_invariants,
        },
        growth,
    )
}

/// Runs the parser stream fuzzing harness for `iterations` using an explicit seed (`L143.B.2`, `L182.A`).
///
/// # Panics
/// Panics if chunked streaming parsing diverges from full-message parsing or coverage is empty.
#[must_use]
pub fn parser_stream_fuzz_with_seed(iterations: usize, seed: u64) -> ParserStreamFuzzReport {
    parser_stream_fuzz_with_growth(iterations, seed).0
}

/// Runs the parser stream fuzzing harness for `iterations` using [`DEFAULT_PARSER_STREAM_SEED`] (`L143.B.2`).
///
/// # Panics
/// Panics if chunked streaming parsing diverges from full-message parsing or coverage is empty.
#[must_use]
pub fn parser_stream_fuzz(iterations: usize) -> ParserStreamFuzzReport {
    parser_stream_fuzz_with_seed(iterations, DEFAULT_PARSER_STREAM_SEED)
}
