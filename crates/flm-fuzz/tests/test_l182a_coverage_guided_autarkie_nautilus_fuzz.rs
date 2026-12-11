// verification-level: V5
#![forbid(unsafe_code)]
//! `L182.A` end-to-end verification suite.
//!
//! Covers:
//! 1. Coverage-guided `LibAFL` (`HitcountsMapObserver` / `StdMapObserver` + `MaxMapFeedback` +
//!    `IndexesLenTimeMinimizerScheduler`) multi-branch corpus growth.
//! 2. Compile-time typed `#[derive(Autarkie)]` over unit/tuple/named structs, exhaustive enums,
//!    primitives (`bool`, `u8..u64`, `i8..i64`, `usize`, `f32`, `f64`, `String`), tuples, arrays,
//!    `Option<T>`, `Vec<T>`, and recursive `Box<Self>` ASTs + `encode_tape` <-> `generate`
//!    bijection + `AutarkieGenerator` / `AutarkieRandomMutator` / `AutarkieSpliceMutator` chimeric
//!    donor feature transfer + full `exhaustive_variant_seeds` corpus seeding.
//! 3. `LibAFL Nautilus` (`NautilusInput: Input`, `NautilusGenerator: Generator`,
//!    `NautilusRandomMutator: Mutator`, `NautilusRecursionMutator: Mutator`, and
//!    `NautilusSpliceMutator: Mutator` sampling real corpus donors from `state.corpus()`).
//! 4. All 4 new containment & parser fuzz targets (`flm_box_containment_fuzz`,
//!    `safetensors_gguf_header_fuzz`, `mcp_sse_wire_fuzz`, `tool_call_stream_grammar_fuzz`) plus
//!    upgraded `async_lifecycle_fuzz`, `linkifier_fuzz`, and all 7 `L137` harnesses.
#![cfg(test)]

use std::sync::Arc;

use flm_fuzz::{
    CoverageRecorder, acquire_non_inproc_test_guard,
    async_lifecycle_fuzz::run_libafl_async_lifecycle_fuzzer_with_growth,
    autarkie::{
        Autarkie, AutarkieCursor, AutarkieFuzzState, AutarkieGenerator, AutarkieInput,
        AutarkieRandomMutator, AutarkieSpliceMutator, DEFAULT_AUTARKIE_MAX_DEPTH,
        run_autarkie_campaign,
    },
    harnesses::safetensors_gguf_header_fuzz::MAX_MALFORMED_PARSE_RSS_DELTA_BYTES,
    linkifier_fuzz::run_libafl_linkifier_fuzzer_with_growth,
    nautilus::{
        NautilusContext, NautilusFuzzState, NautilusGenerator, NautilusInput,
        NautilusRandomMutator, NautilusRecursionMutator, NautilusSpliceMutator, NautilusSymbol,
        run_nautilus_campaign,
    },
    run_all_l137_fuzz_harnesses, run_coverage_guided_bytes_campaign, run_flm_box_containment_fuzz,
    run_mcp_sse_wire_fuzz, run_safetensors_gguf_header_fuzz, run_tool_call_stream_grammar_fuzz,
};
use libafl::{
    corpus::{Corpus, InMemoryCorpus},
    executors::ExitKind,
    feedbacks::CrashFeedback,
    generators::Generator,
    inputs::{BytesInput, Input},
    mutators::{MutationResult, Mutator},
    state::{HasCorpus, StdState},
};
use libafl_bolts::rands::StdRand;
use serde::{Deserialize, Serialize};

const RECIPIENT_PREFIX_TAG: u32 = 0x1111_2222;
const DONOR_PREFIX_TAG: u32 = 0x8888_9999;
const RECIPIENT_SUFFIX_SECRET: u64 = 0x0000_0000_0000_0001;
const DONOR_SUFFIX_SECRET: u64 = 0xCAFE_F00D_DEAD_BEEF;
const DONOR_AST_CONST: i32 = 0x1337_7331;

#[derive(Autarkie, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct SampleUnitMarker;

#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct SampleTuplePair(pub bool, pub [i16; 3]);

#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct SpliceProbeRecord {
    prefix_tag: u32,
    middle_flag: bool,
    suffix_secret: u64,
}

#[derive(Autarkie, Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AllPrimitivesRecord {
    flag: bool,
    b_u8: u8,
    b_u16: u16,
    b_u32: u32,
    b_u64: u64,
    b_usize: usize,
    s_i8: i8,
    s_i16: i16,
    s_i32: i32,
    s_i64: i64,
    flt32: f32,
    flt64: f64,
    label: String,
    tuple_field: (u8, i32, String),
    opt_tag: Option<u16>,
    items: Vec<u8>,
    marker: SampleUnitMarker,
    pair: SampleTuplePair,
}

#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
enum RecursiveAst {
    ConstLeaf(i32),
    IdentLeaf { name: String },
    EmptyLeaf,
    UnaryNeg(Box<Self>),
    BinaryAdd { lhs: Box<Self>, rhs: Box<Self> },
}

impl RecursiveAst {
    const fn variant_tag(&self) -> u8 {
        match self {
            Self::ConstLeaf(_) => 0,
            Self::IdentLeaf { .. } => 1,
            Self::EmptyLeaf => 2,
            Self::UnaryNeg(_) => 3,
            Self::BinaryAdd { .. } => 4,
        }
    }

    fn ast_depth(&self) -> usize {
        match self {
            Self::ConstLeaf(_) | Self::IdentLeaf { .. } | Self::EmptyLeaf => 1,
            Self::UnaryNeg(inner) => 1 + inner.ast_depth(),
            Self::BinaryAdd { lhs, rhs } => 1 + lhs.ast_depth().max(rhs.ast_depth()),
        }
    }

    fn leaf_signature(&self) -> u64 {
        match self {
            Self::ConstLeaf(v) => u64::from(v.unsigned_abs()),
            Self::IdentLeaf { name } => {
                (match u64::try_from(name.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) + 17
            }
            Self::EmptyLeaf => 0,
            Self::UnaryNeg(inner) => inner.leaf_signature().wrapping_add(31),
            Self::BinaryAdd { lhs, rhs } => lhs
                .leaf_signature()
                .wrapping_mul(13)
                .wrapping_add(rhs.leaf_signature()),
        }
    }

    fn contains_const(&self, needle: i32) -> bool {
        match self {
            Self::ConstLeaf(v) => *v == needle,
            Self::IdentLeaf { .. } | Self::EmptyLeaf => false,
            Self::UnaryNeg(inner) => inner.contains_const(needle),
            Self::BinaryAdd { lhs, rhs } => {
                lhs.contains_const(needle) || rhs.contains_const(needle)
            }
        }
    }
}

fn assert_tape_roundtrip<T: Autarkie + PartialEq>(val: &T) {
    let mut tape = Vec::new();
    val.encode_tape(&mut tape);
    let mut decode_cur = AutarkieCursor::with_max_depth(&tape, DEFAULT_AUTARKIE_MAX_DEPTH);
    let decoded = T::generate(&mut decode_cur, 0);
    assert_eq!(
        &decoded, val,
        "encode_tape <-> T::generate round-trip mismatch"
    );
}

#[test]
fn test_l182a_hitcounts_map_observer_and_max_map_feedback_grow_corpus()
-> Result<(), Box<dyn std::error::Error>> {
    let growth = run_coverage_guided_bytes_campaign(
        0x182A_C0DE_0001,
        vec![BytesInput::new(vec![0_u8; 8])],
        96,
        |input: &BytesInput, cov: &CoverageRecorder| {
            let raw = input.as_ref();
            let b0 = match raw.first() {
                Some(&val) => val,
                None => 0,
            };
            let b1 = match raw.get(1) {
                Some(&val) => val,
                None => 0,
            };
            cov.record_branch(1, usize::from(b0 >> 5));
            cov.record_branch(2, usize::from(b1 & 0x07));
            cov.record_value_bucket(
                3,
                match u64::try_from(raw.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            ExitKind::Ok
        },
    )?;

    let _guard = acquire_non_inproc_test_guard();
    assert_eq!(growth.initial_corpus_count, 1);
    assert!(
        growth.nonzero_map_edges >= 6,
        "expected >= 6 covered hitcount edges, got {growth:?}"
    );
    assert!(
        growth.final_corpus_count > growth.initial_corpus_count,
        "MaxMapFeedback must retain newly discovered edge-covering inputs: {growth:?}"
    );
    assert!(growth.executions >= 96);
    Ok(())
}

#[test]
fn test_l182a_autarkie_tape_roundtrip_and_splice_donor_transfer()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = acquire_non_inproc_test_guard();

    // 1. Exact encode_tape <-> T::generate round-trip across primitives, structs, collections, & mutated values
    let mut cur = AutarkieCursor::new(&[0x13, 0x37, 0xA5, 0x5A, 0x7F, 0x01, 0x02, 0x03]);
    let mut rec = AllPrimitivesRecord::generate(&mut cur, 0);
    assert!(rec.flt32.is_finite() && rec.flt64.is_finite());
    assert_tape_roundtrip(&SampleUnitMarker);
    assert_tape_roundtrip(&rec.pair);
    assert_tape_roundtrip(&rec);
    rec.mutate(&mut cur, 0);
    assert!(rec.flt32.is_finite() && rec.flt64.is_finite());
    assert_tape_roundtrip(&rec);

    // 2. Exhaustive variant table + round-trip on all 5 RecursiveAst variants
    assert_eq!(RecursiveAst::VARIANT_COUNT, 5);
    assert_eq!(
        RecursiveAst::VARIANT_NAMES,
        &[
            "ConstLeaf",
            "IdentLeaf",
            "EmptyLeaf",
            "UnaryNeg",
            "BinaryAdd"
        ]
    );
    let seeds = RecursiveAst::exhaustive_variant_seeds();
    assert_eq!(
        seeds.len(),
        5,
        "exhaustive_variant_seeds must emit 1 seed per enum variant"
    );
    let mut variant_mask = 0_u8;
    for s in &seeds {
        variant_mask |= 1_u8 << s.variant_tag();
        assert!(s.ast_depth() <= 4, "seed AST must terminate cleanly");
        assert_tape_roundtrip(s);
        let wrapped = AutarkieInput::from_seed_value(s.clone());
        let redecoded = RecursiveAst::generate(
            &mut AutarkieCursor::with_max_depth(&wrapped.raw_tape, DEFAULT_AUTARKIE_MAX_DEPTH),
            0,
        );
        assert_eq!(&redecoded, wrapped.value());
    }
    assert_eq!(
        variant_mask, 0b0001_1111,
        "exhaustive_variant_seeds must cover all 5 RecursiveAst variants"
    );

    // 3. Genuine AutarkieSpliceMutator chimeric donor feature transfer (prefix from recipient + suffix from donor)
    let mut f1 = CrashFeedback::new();
    let mut f2 = CrashFeedback::new();
    let mut state: AutarkieFuzzState<SpliceProbeRecord> = StdState::new(
        StdRand::with_seed(2026_1820),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut f1,
        &mut f2,
    )?;

    let donor_record = SpliceProbeRecord {
        prefix_tag: DONOR_PREFIX_TAG,
        middle_flag: false,
        suffix_secret: DONOR_SUFFIX_SECRET,
    };
    let donor_input = AutarkieInput::from_seed_value(donor_record);
    assert_ne!(donor_input.generate_name(None), "");
    state.corpus_mut().add(donor_input.into())?;

    let recipient_input = AutarkieInput::from_seed_value(SpliceProbeRecord {
        prefix_tag: RECIPIENT_PREFIX_TAG,
        middle_flag: true,
        suffix_secret: RECIPIENT_SUFFIX_SECRET,
    });

    let mut spl_mut = AutarkieSpliceMutator::<SpliceProbeRecord>::new();
    let mut saw_chimeric_transfer = false;
    for _ in 0..64 {
        let mut candidate = recipient_input.clone();
        let res = spl_mut.mutate(&mut state, &mut candidate)?;
        assert_eq!(res, MutationResult::Mutated);
        // Verify candidate.raw_tape stays synchronized with candidate.value()
        let mut expected_tape = Vec::new();
        candidate.value().encode_tape(&mut expected_tape);
        assert_eq!(candidate.raw_tape, expected_tape);

        if candidate.value().prefix_tag == RECIPIENT_PREFIX_TAG
            && candidate.value().suffix_secret == DONOR_SUFFIX_SECRET
        {
            saw_chimeric_transfer = true;
            break;
        }
    }
    assert!(
        saw_chimeric_transfer,
        "AutarkieSpliceMutator must transfer donor suffix field while preserving recipient prefix"
    );

    // 4. AutarkieSpliceMutator & AutarkieRandomMutator on RecursiveAst enum donor subtree transfer
    let mut af1 = CrashFeedback::new();
    let mut af2 = CrashFeedback::new();
    let mut ast_state: AutarkieFuzzState<RecursiveAst> = StdState::new(
        StdRand::with_seed(99),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut af1,
        &mut af2,
    )?;
    let ast_donor = AutarkieInput::from_seed_value(RecursiveAst::BinaryAdd {
        lhs: Box::new(RecursiveAst::EmptyLeaf),
        rhs: Box::new(RecursiveAst::ConstLeaf(DONOR_AST_CONST)),
    });
    ast_state.corpus_mut().add(ast_donor.into())?;

    let ast_recipient = AutarkieInput::from_seed_value(RecursiveAst::BinaryAdd {
        lhs: Box::new(RecursiveAst::ConstLeaf(7)),
        rhs: Box::new(RecursiveAst::EmptyLeaf),
    });
    let mut ast_splice = AutarkieSpliceMutator::<RecursiveAst>::new();
    let mut saw_donor_ast_const = false;
    for _ in 0..64 {
        let mut attempt = ast_recipient.clone();
        assert_eq!(
            ast_splice.mutate(&mut ast_state, &mut attempt)?,
            MutationResult::Mutated
        );
        if attempt.value().contains_const(DONOR_AST_CONST) {
            saw_donor_ast_const = true;
            break;
        }
    }
    assert!(
        saw_donor_ast_const,
        "AutarkieSpliceMutator must splice RecursiveAst suffix subtrees from corpus donors"
    );

    let mut generator = AutarkieGenerator::<RecursiveAst>::new();
    assert_eq!(
        generator.pending_exhaustive_count(),
        RecursiveAst::VARIANT_COUNT
    );
    let mut rnd_candidate = generator.generate(&mut ast_state)?;
    let mut rnd_mut = AutarkieRandomMutator::<RecursiveAst>::new();
    assert_eq!(
        rnd_mut.mutate(&mut ast_state, &mut rnd_candidate)?,
        MutationResult::Mutated
    );
    let mut check_tape = Vec::new();
    rnd_candidate.value().encode_tape(&mut check_tape);
    assert_eq!(rnd_candidate.raw_tape, check_tape);
    Ok(())
}

#[test]
fn test_l182a_nautilus_input_generator_and_corpus_splice_mutator()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = acquire_non_inproc_test_guard();

    let mut raw_ctx = NautilusContext::new(4);
    assert_eq!(raw_ctx.max_depth(), 4);
    raw_ctx.add_rule(
        "EXPR",
        vec![
            NautilusSymbol::Terminal("fn(".to_owned()),
            NautilusSymbol::NonTerminal("ARG".to_owned()),
            NautilusSymbol::Terminal(")".to_owned()),
        ],
    );
    raw_ctx.add_rule(
        "ARG",
        vec![
            NautilusSymbol::Terminal("[".to_owned()),
            NautilusSymbol::NonTerminal("ARG".to_owned()),
            NautilusSymbol::Terminal("]".to_owned()),
        ],
    );
    raw_ctx.add_terminal_rules("ARG", &["alpha", "DONOR_BETA_TOKEN"]);
    let ctx = Arc::new(raw_ctx);

    let mut f1 = CrashFeedback::new();
    let mut f2 = CrashFeedback::new();
    let mut state: NautilusFuzzState = StdState::new(
        StdRand::with_seed(2026),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut f1,
        &mut f2,
    )?;

    let donor = NautilusInput {
        root: flm_fuzz::nautilus::NautilusNode {
            non_terminal: "EXPR".to_owned(),
            rule_idx: 0,
            children: vec![
                flm_fuzz::nautilus::NautilusChild::Leaf("fn(".to_owned()),
                flm_fuzz::nautilus::NautilusChild::Subtree(flm_fuzz::nautilus::NautilusNode {
                    non_terminal: "ARG".to_owned(),
                    rule_idx: 2,
                    children: vec![flm_fuzz::nautilus::NautilusChild::Leaf(
                        "DONOR_BETA_TOKEN".to_owned(),
                    )],
                }),
                flm_fuzz::nautilus::NautilusChild::Leaf(")".to_owned()),
            ],
        },
    };
    assert!(donor.generate_name(None).starts_with("nautilus_"));
    state.corpus_mut().add(donor.into())?;

    let mut naut_gen = NautilusGenerator::new(Arc::clone(&ctx), "EXPR");
    let generated = naut_gen.generate(&mut state)?;
    assert!(generated.unparse().starts_with("fn("));

    let mut target = ctx.generate_minimal("EXPR");
    assert_eq!(target.unparse(), "fn(alpha)");

    let mut splice = NautilusSpliceMutator::new();
    let mut saw_donor_token = false;
    for _ in 0..16 {
        let mut attempt = target.clone();
        let res = splice.mutate(&mut state, &mut attempt)?;
        if res == MutationResult::Mutated && attempt.unparse().contains("DONOR_BETA_TOKEN") {
            saw_donor_token = true;
            break;
        }
    }
    assert!(
        saw_donor_token,
        "NautilusSpliceMutator must splice subtrees from state.corpus() entries"
    );

    let mut rec_mut = NautilusRecursionMutator::new(Arc::clone(&ctx));
    assert_eq!(
        rec_mut.mutate(&mut state, &mut target)?,
        MutationResult::Mutated
    );
    assert!(target.unparse().contains('['));

    let mut rnd_mut = NautilusRandomMutator::new(Arc::clone(&ctx));
    assert_eq!(
        rnd_mut.mutate(&mut state, &mut target)?,
        MutationResult::Mutated
    );
    Ok(())
}

#[test]
fn test_l182a_autarkie_and_nautilus_campaigns_seed_all_variants_and_grow_corpus()
-> Result<(), Box<dyn std::error::Error>> {
    let mut observed_mask = 0_u8;
    let autarkie_growth = run_autarkie_campaign::<RecursiveAst, _>(
        0x182A_A07A_0002,
        64,
        |ast: &RecursiveAst, cov: &CoverageRecorder| {
            observed_mask |= 1_u8 << ast.variant_tag();
            cov.record_branch(1, usize::from(ast.variant_tag()));
            cov.record_value_bucket(2, u64::try_from(ast.ast_depth()).unwrap_or(1));
            cov.record_value_bucket(3, ast.leaf_signature());
            ExitKind::Ok
        },
    )?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(
            autarkie_growth.initial_corpus_count >= RecursiveAst::VARIANT_COUNT,
            "run_autarkie_campaign must seed all {} exhaustive variants, got {autarkie_growth:?}",
            RecursiveAst::VARIANT_COUNT
        );
        assert_eq!(observed_mask, 0b0001_1111);
        assert!(autarkie_growth.nonzero_map_edges >= 5);
        assert!(autarkie_growth.corpus_grew());
    }

    let mut raw_ctx = NautilusContext::new(4);
    raw_ctx.add_rule(
        "EXPR",
        vec![
            NautilusSymbol::Terminal("fn(".to_owned()),
            NautilusSymbol::NonTerminal("ARG".to_owned()),
            NautilusSymbol::Terminal(")".to_owned()),
        ],
    );
    raw_ctx.add_rule(
        "ARG",
        vec![
            NautilusSymbol::Terminal("[".to_owned()),
            NautilusSymbol::NonTerminal("ARG".to_owned()),
            NautilusSymbol::Terminal("]".to_owned()),
        ],
    );
    raw_ctx.add_terminal_rules("ARG", &["alpha", "DONOR_BETA_TOKEN"]);
    let ctx = Arc::new(raw_ctx);

    let nautilus_growth = run_nautilus_campaign(
        0x182A_4A07_0003,
        &ctx,
        "EXPR",
        0,
        64,
        |inp: &NautilusInput, cov: &CoverageRecorder| {
            let s = inp.unparse();
            cov.record_branch(1, usize::from(s.contains("DONOR_BETA_TOKEN")));
            cov.record_branch(2, usize::from(s.contains('[')));
            cov.record_value_bucket(3, u64::try_from(inp.node_count()).unwrap_or(1));
            ExitKind::Ok
        },
    )?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(nautilus_growth.nonzero_map_edges >= 3);
    assert!(nautilus_growth.corpus_grew());
    Ok(())
}

#[test]
fn test_l182a_four_new_containment_and_parser_harnesses_end_to_end()
-> Result<(), Box<dyn std::error::Error>> {
    // (a) flm_box_containment_fuzz
    let box_rep = run_flm_box_containment_fuzz(0x182A_B070_0010, 64)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(box_rep.nautilus_growth.nonzero_map_edges > 0);
        assert!(box_rep.nautilus_growth.corpus_grew());
        assert!(box_rep.autarkie_growth.nonzero_map_edges > 0);
        assert!(box_rep.autarkie_growth.corpus_grew());
        assert!(box_rep.escape_probes_blocked > 0);
    }

    // (b) safetensors_gguf_header_fuzz
    let st_rep = run_safetensors_gguf_header_fuzz(0x182A_5AFE_0020, 64)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(st_rep.autarkie_growth.nonzero_map_edges > 0);
        assert!(st_rep.autarkie_growth.corpus_grew());
        assert!(st_rep.havoc_growth.nonzero_map_edges > 0);
        assert!(st_rep.havoc_growth.corpus_grew());
        assert!(st_rep.malformed_headers_rejected > 0);
        assert!(st_rep.valid_headers_parsed > 0);
        assert!(st_rep.max_observed_rss_delta_bytes < MAX_MALFORMED_PARSE_RSS_DELTA_BYTES);
    }

    // (c) mcp_sse_wire_fuzz
    let wire_rep = run_mcp_sse_wire_fuzz(0x182A_55EE_0030, 72)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(wire_rep.mcp_nautilus_growth.corpus_grew());
        assert!(wire_rep.sse_nautilus_growth.corpus_grew());
        assert!(wire_rep.havoc_growth.corpus_grew());
        assert!(wire_rep.valid_mcp_frames_classified > 0);
        assert!(wire_rep.malformed_mcp_frames_rejected > 0);
        assert!(wire_rep.sse_chunk_invariances_verified > 0);
    }

    // (d) tool_call_stream_grammar_fuzz
    let tool_rep = run_tool_call_stream_grammar_fuzz(0x182A_7001_0040, 80)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(tool_rep.nautilus_growth.corpus_grew());
        assert!(tool_rep.autarkie_growth.corpus_grew());
        assert_eq!(tool_rep.dialects_covered_mask, 0b0011_1111);
        assert!(tool_rep.streaming_equivalences_verified > 0);
        assert!(tool_rep.adversarial_streams_survived > 0);
    }

    // Upgraded existing async_lifecycle + linkifier + all 7 L137 campaigns
    let (_async_rep, async_growth) =
        run_libafl_async_lifecycle_fuzzer_with_growth(0x182A_A51C_0050, 48)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(async_growth.nonzero_map_edges > 0 && async_growth.corpus_grew());
    }

    let (_link_rep, link_growth) = run_libafl_linkifier_fuzzer_with_growth(0x182A_114C_0060, 48)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(link_growth.nonzero_map_edges > 0 && link_growth.corpus_grew());
    }

    let l137 = run_all_l137_fuzz_harnesses(32);
    let _guard = acquire_non_inproc_test_guard();
    for (campaign_name, growth) in l137.campaign_growths() {
        assert!(
            growth.nonzero_map_edges > 0 && growth.corpus_grew(),
            "L137 campaign {campaign_name} must record edges and grow corpus: {growth:?}"
        );
    }

    Ok(())
}
