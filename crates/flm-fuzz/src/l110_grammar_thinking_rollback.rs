#![forbid(unsafe_code)]
//! Harness 2 — `fuzz_l110_grammar_thinking_rollback` (`LibAFL Nautilus` CFG + `#[derive(Autarkie)]`
//! + `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`, `L110.O.2`, `L182.A`).

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_engine::{
    SamplingOptions,
    constrained::{ConstraintState, ThinkingDfa, VocabTokens},
    sampling::SamplingWorkspace,
};
use libafl::executors::ExitKind;
use serde::{Deserialize, Serialize};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

const DEFAULT_VOCAB_SIZE: usize = 64;
const DEFAULT_TOP_K: usize = 16;
const MIN_SUB_CAMPAIGN_EXECS: usize = 8;

/// Speculative draft and rollback action transcript item (`L110.O.2`, `L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DraftRollbackAction {
    /// Advance by a single accepted token.
    Advance {
        /// Accepted token ID.
        token_id: u32,
        /// Sequence step tag.
        step_tag: u32,
        /// Context state tag.
        ctx_tag: u32,
    },
    /// Speculatively draft a batch of 6 tokens and roll back `k`.
    DraftBatch([u32; 6]),
    /// Roll back `k` tokens.
    Rollback {
        /// Number of tokens to roll back.
        k: u8,
        /// Sequence step tag.
        step_tag: u32,
        /// Context state tag.
        ctx_tag: u32,
    },
}

/// Build the `NautilusContext` CFG generating interleaved `<think>`, adversarial partial closing
/// tags (`</`, `</thi`, `</think_`, `<|end|`), valid `</think>`, and JSON payloads (`L110.O.2`).
#[must_use]
pub fn build_thinking_json_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule(
        "START",
        vec![
            NautilusSymbol::Terminal("<think>".to_owned()),
            NautilusSymbol::NonTerminal("THINK_BODY".to_owned()),
            NautilusSymbol::Terminal("</think>".to_owned()),
            NautilusSymbol::NonTerminal("JSON_OBJ".to_owned()),
        ],
    );
    ctx.add_rule(
        "THINK_BODY",
        vec![NautilusSymbol::NonTerminal("THINK_CHUNK".to_owned())],
    );
    ctx.add_rule(
        "THINK_BODY",
        vec![
            NautilusSymbol::NonTerminal("THINK_CHUNK".to_owned()),
            NautilusSymbol::NonTerminal("THINK_BODY".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "THINK_CHUNK",
        &["step ", "</", "</thi", "</think_", "<|end|", "utf8_🦀 "],
    );
    ctx.add_terminal_rules(
        "JSON_OBJ",
        &[
            "{\"ok\":true}",
            "{\"ok\":false}",
            "{\"ok\":true,\"extra\":1}",
        ],
    );
    ctx
}

fn build_thinking_rollback_vocab(vocab_size: usize) -> Arc<VocabTokens> {
    let mut vocab_strings = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        let s = match i {
            0 => "{".to_owned(),
            1 => "\"ok\"".to_owned(),
            2 => ":".to_owned(),
            3 => "true".to_owned(),
            4 => "false".to_owned(),
            5 => "}".to_owned(),
            6 => "{\"ok\":true}".to_owned(),
            7 => "{\"ok\":false}".to_owned(),
            _ => format!("invalid_prose_{i}"),
        };
        vocab_strings.push(s);
    }
    Arc::new(VocabTokens::from_strings(vocab_strings, u32::MAX))
}

fn record_nautilus_thinking_edges(rendered: &str, tree: &NautilusInput, cov: &CoverageRecorder) {
    cov.record_value_bucket(
        1,
        match u64::try_from(tree.node_count()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        },
    );
    if rendered.contains("</thi") {
        cov.record_branch(2, 1);
    }
    if rendered.contains("</think_") {
        cov.record_branch(2, 2);
    }
    if rendered.contains("<|end|") {
        cov.record_branch(2, 3);
    }
    if rendered.contains("🦀") {
        cov.record_branch(2, 4);
    }
    if rendered.contains("false") {
        cov.record_branch(3, 1);
    } else if rendered.contains("extra") {
        cov.record_branch(3, 2);
    } else {
        cov.record_branch(3, 0);
    }
}

fn verify_constraint_rollback_and_sample(
    action: &DraftRollbackAction,
    constraint: &ConstraintState,
    dfa_counter: &AtomicUsize,
    ws: &mut SamplingWorkspace,
    opts: &SamplingOptions,
    vocab_size: usize,
    cov: &CoverageRecorder,
) -> ExitKind {
    let top_k = match opts.top_k {
        Some(val) => val,
        None => DEFAULT_TOP_K,
    };
    let saved_hash = constraint.current_state_hash();
    let legal_tok_idx = match action {
        DraftRollbackAction::Advance { token_id, .. } => {
            cov.record_branch(10, 0);
            cov.record_branch(
                14,
                match usize::try_from(token_id & 1).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            assert!(constraint.advance_token(0).is_ok(), "advance '{{'");
            assert!(constraint.advance_token(1).is_ok(), "advance '\"ok\"'");
            constraint.rollback(2);
            if (token_id & 1) == 0 {
                6_usize
            } else {
                7_usize
            }
        }
        DraftRollbackAction::DraftBatch(words) => {
            cov.record_branch(10, 1);
            assert!(constraint.advance_token(0).is_ok(), "advance '{{'");
            assert!(constraint.advance_token(1).is_ok(), "advance '\"ok\"'");
            assert!(constraint.advance_token(2).is_ok(), "advance ':'");
            let bool_tok = if (match words.first() {
                Some(&val) => val,
                None => 0,
            }) & 1
                == 0
            {
                3_u32
            } else {
                4_u32
            };
            cov.record_branch(
                11,
                match usize::try_from(bool_tok).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 3,
                },
            );
            assert!(
                constraint.advance_token(bool_tok).is_ok(),
                "advance boolean literal"
            );
            constraint.rollback(4);
            6_usize
        }
        DraftRollbackAction::Rollback { k, .. } => {
            cov.record_branch(10, 2);
            let depth = (usize::from(*k) % 3) + 1;
            cov.record_branch(12, depth);
            for step_tok in 0..depth {
                let tok_u32 = match u32::try_from(step_tok).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                assert!(constraint.advance_token(tok_u32).is_ok(), "advance prefix");
            }
            constraint.rollback(depth);
            7_usize
        }
    };
    assert_eq!(
        constraint.current_state_hash(),
        saved_hash,
        "ConstraintState::rollback(k) must restore exact pre-draft current_state_hash"
    );

    let mut logits = vec![-10.0_f32; vocab_size];
    if let Some(legal_slot) = logits.get_mut(legal_tok_idx) {
        *legal_slot = 25.0;
    }
    for (i, slot) in logits.iter_mut().take(top_k).enumerate() {
        if i != legal_tok_idx {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            *slot = 15.0 - i_f32 * 0.2;
        }
    }
    dfa_counter.store(0, Ordering::Relaxed);
    let sampled_res = ws.sample_token_step(&mut logits, &[], opts, Some(constraint), None);
    assert!(sampled_res.is_ok(), "sample_token_step must succeed");
    let Ok(sampled) = sampled_res else {
        return ExitKind::Crash;
    };
    let checks = dfa_counter.load(Ordering::Relaxed);
    cov.record_value_bucket(
        13,
        match u64::try_from(checks).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );
    assert!(
        checks <= top_k,
        "dfa_token_checks ({checks}) must be <= top_k ({top_k})"
    );
    assert!(
        constraint.is_token_allowed(sampled),
        "Sampled token {sampled} must satisfy active grammar schema"
    );
    ExitKind::Ok
}

/// Run coverage-guided `LibAFL Nautilus` + `#[derive(Autarkie)]` campaigns and return both
/// combined execution count and per-stage [`CorpusGrowthReport`]s (`L110.O.2`, `L182.A`).
///
/// # Errors
/// Returns an error if either `LibAFL` executor fails to initialize or run.
///
/// # Panics
/// Panics if any grammar thinking DFA, speculative rollback, or coverage invariant fails.
pub fn run_fuzz_l110_grammar_thinking_rollback_with_growth(
    seed: u64,
    iterations: usize,
) -> Result<(usize, CorpusGrowthReport, CorpusGrowthReport), Box<dyn std::error::Error>> {
    let half = iterations.div_euclid(2).max(MIN_SUB_CAMPAIGN_EXECS);
    let second_half = iterations.saturating_sub(half).max(MIN_SUB_CAMPAIGN_EXECS);

    let ctx = Arc::new(build_thinking_json_nautilus_context());
    let schema = crate::ok_verdict_compiled_schema();
    let schema_for_nautilus = schema.clone();

    let nautilus_growth = run_nautilus_campaign(
        seed,
        &ctx,
        "START",
        0,
        half,
        move |tree: &NautilusInput, cov: &CoverageRecorder| {
            let rendered = tree.unparse();
            record_nautilus_thinking_edges(&rendered, tree, cov);
            let mut thinking_dfa = ThinkingDfa::new(schema_for_nautilus.clone());
            assert!(
                thinking_dfa.feed_str(&rendered).is_ok(),
                "ThinkingDfa feed_str on Nautilus grammar output"
            );
            assert!(
                thinking_dfa.is_accepting(),
                "Nautilus grammar includes valid </think> + accepting JSON object: {rendered}"
            );
            ExitKind::Ok
        },
    )?;

    let vocab = build_thinking_rollback_vocab(DEFAULT_VOCAB_SIZE);
    let dfa_counter = Arc::new(AtomicUsize::new(0));
    let mut ws = SamplingWorkspace::new(DEFAULT_VOCAB_SIZE);
    let opts = SamplingOptions {
        temperature: 0.0,
        top_k: Some(DEFAULT_TOP_K),
        top_p: Some(0.95),
        repetition_penalty: None,
        seed: Some(seed),
        greedy: true,
        ..Default::default()
    };

    let autarkie_growth = run_autarkie_campaign::<DraftRollbackAction, _>(
        seed ^ 0x55AA_55AA_1102_u64,
        second_half,
        |action: &DraftRollbackAction, cov: &CoverageRecorder| {
            let constraint = ConstraintState::with_vocab_tokens(schema.clone(), Arc::clone(&vocab))
                .with_dfa_counter(Arc::clone(&dfa_counter));
            verify_constraint_rollback_and_sample(
                action,
                &constraint,
                &dfa_counter,
                &mut ws,
                &opts,
                DEFAULT_VOCAB_SIZE,
                cov,
            )
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(nautilus_growth.nonzero_map_edges > 0);
        assert!(autarkie_growth.nonzero_map_edges > 0);
        if iterations >= 32 {
            assert!(
                nautilus_growth.corpus_grew(),
                "Nautilus grammar campaign must grow corpus: {nautilus_growth:?}"
            );
            assert!(
                autarkie_growth.corpus_grew(),
                "Autarkie rollback campaign must grow corpus: {autarkie_growth:?}"
            );
        }
    }

    let total_execs = nautilus_growth
        .executions
        .saturating_add(autarkie_growth.executions);
    Ok((total_execs, nautilus_growth, autarkie_growth))
}

/// Run a deterministic coverage-guided `LibAFL Nautilus` + `#[derive(Autarkie)]` campaign (`L110.O.2`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize.
///
/// # Panics
/// Panics if any grammar thinking DFA, rollback, or `MaxMapFeedback` corpus growth invariant is violated.
pub fn run_fuzz_l110_grammar_thinking_rollback(
    seed: u64,
    iterations: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let (total_execs, _naut_growth, _aut_growth) =
        run_fuzz_l110_grammar_thinking_rollback_with_growth(seed, iterations)?;
    Ok(total_execs)
}
