// verification-level: V5
//! Regression tests for the schema-constraint thinking gate, EOS handling on the top-k-first
//! grammar path and `sync_history` bookkeeping.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{
    CompiledSchema, GrammarGateState, LogitsProcessor, SchemaConstraint, VocabTokens,
    sampling::{SamplingOptions, SamplingWorkspace},
};

const THINK_CLOSE_TAG: &str = "</think>";

const TOK_REASON: u32 = 0;
const TOK_THINK_CLOSE: u32 = 1;
const TOK_NEWLINES_OPEN_BRACE: u32 = 2;
const TOK_OPEN_BRACE: u32 = 3;
const TOK_OK_TRUE: u32 = 4;
const TOK_CLOSE_BRACE: u32 = 5;
const TOK_SPACE: u32 = 6;
const TOK_EMPTY: u32 = 7;
const TOK_NEWLINES: u32 = 8;
const TOK_EOS: u32 = 9;
const TOK_OUT_OF_VOCAB: u32 = 1_000;

/// Logit of the preferred candidate in the EOS test.
const EOS_LOGIT: f32 = 10.0;
/// Logit of the runner-up whitespace candidate in the EOS test.
const WHITESPACE_LOGIT: f32 = 9.0;
/// Logit of every other candidate.
const BACKGROUND_LOGIT: f32 = 0.0;
/// Two candidates survive top-k: EOS and whitespace.
const EOS_TEST_TOP_K: usize = 2;

fn vocab() -> Arc<VocabTokens> {
    Arc::new(VocabTokens::from_strings(
        vec![
            " reason".to_owned(),
            THINK_CLOSE_TAG.to_owned(),
            "\n\n{".to_owned(),
            "{".to_owned(),
            "\"ok\":true".to_owned(),
            "}".to_owned(),
            " ".to_owned(),
            String::new(),
            "\n\n".to_owned(),
            "<|endoftext|>".to_owned(),
        ],
        TOK_EOS,
    ))
}

fn thinking_constraint() -> SchemaConstraint {
    SchemaConstraint::with_vocab_tokens(CompiledSchema::json_object(), vocab())
        .for_thinking(true, THINK_CLOSE_TAG)
}

fn json_constraint() -> SchemaConstraint {
    SchemaConstraint::with_vocab_tokens(CompiledSchema::json_object(), vocab())
}

fn masked_logits(constraint: &mut SchemaConstraint, history: &[u32]) -> Vec<f32> {
    let mut logits = vec![1.0f32; vocab().vocab_size()];
    constraint.process_logits(history, &mut logits);
    logits
}

fn logit(logits: &[f32], token: u32) -> f32 {
    logits
        .get(usize::try_from(token).expect("token id fits usize"))
        .copied()
        .expect("token inside vocab")
}

/// `</think>` arriving as its own token must open the gate for the next token. The previous gate
/// matched the tag at the end of the token and then never left `WaitingForThinkingClose`, so the
/// grammar stayed off for the rest of the generation.
#[test]
fn standalone_think_close_token_opens_gate_for_newlines_brace_token() {
    let mut constraint = thinking_constraint();
    let mut history = vec![TOK_REASON];
    let initial = masked_logits(&mut constraint, &history);
    assert!(logit(&initial, TOK_REASON).is_finite());
    assert!(!constraint.is_grammar_active());

    history.push(TOK_THINK_CLOSE);
    let after_close = masked_logits(&mut constraint, &history);
    assert_eq!(
        constraint.gate_state(),
        GrammarGateState::EatingTrailingWhitespace
    );
    assert!(constraint.is_grammar_active());
    assert!(
        logit(&after_close, TOK_REASON).is_infinite()
            && logit(&after_close, TOK_REASON).is_sign_negative()
    );
    assert!(logit(&after_close, TOK_NEWLINES_OPEN_BRACE).is_finite());
    assert!(logit(&after_close, TOK_OPEN_BRACE).is_finite());
    assert!(constraint.is_token_allowed(TOK_NEWLINES_OPEN_BRACE));
    assert!(constraint.is_token_allowed(TOK_NEWLINES));
    assert!(!constraint.is_token_allowed(TOK_REASON));

    history.push(TOK_NEWLINES_OPEN_BRACE);
    let after_brace = masked_logits(&mut constraint, &history);
    assert_eq!(constraint.gate_state(), GrammarGateState::Active);
    assert!(
        logit(&after_brace, TOK_REASON).is_infinite()
            && logit(&after_brace, TOK_REASON).is_sign_negative()
    );
    assert!(logit(&after_brace, TOK_OK_TRUE).is_finite());

    history.extend([TOK_OK_TRUE, TOK_CLOSE_BRACE]);
    constraint.sync_history(&history).expect("valid JSON syncs");
    assert!(constraint.is_finished());
}

/// A whitespace-only token after the tag keeps the gate open for the grammar byte that follows.
#[test]
fn whitespace_token_after_standalone_think_close_then_brace() {
    let constraint = thinking_constraint();
    let mut history = vec![TOK_REASON];
    constraint.sync_history(&history).expect("init");
    history.extend([TOK_THINK_CLOSE, TOK_NEWLINES, TOK_OPEN_BRACE]);
    constraint
        .sync_history(&history)
        .expect("whitespace then brace syncs");
    assert_eq!(constraint.gate_state(), GrammarGateState::Active);
    assert!(constraint.is_token_allowed(TOK_OK_TRUE));
}

/// With a complete JSON value, EOS as the top candidate must win on the top-k-first grammar path.
/// Previously `is_token_allowed` tested the EOS text against the automaton, refused it, and the
/// sampler emitted the whitespace runner-up instead.
#[test]
fn greedy_top_k_grammar_path_accepts_eos_after_complete_json() {
    let constraint = json_constraint();
    let mut history = vec![TOK_REASON];
    constraint.sync_history(&history).expect("init");
    history.extend([TOK_OPEN_BRACE, TOK_OK_TRUE, TOK_CLOSE_BRACE]);
    constraint.sync_history(&history).expect("valid JSON syncs");
    assert!(constraint.is_finished());
    assert!(constraint.is_token_allowed(TOK_EOS));

    let mut logits = vec![BACKGROUND_LOGIT; vocab().vocab_size()];
    for (token, value) in [(TOK_EOS, EOS_LOGIT), (TOK_SPACE, WHITESPACE_LOGIT)] {
        let slot = logits
            .get_mut(usize::try_from(token).expect("token id fits usize"))
            .expect("token inside vocab");
        *slot = value;
    }
    let options = SamplingOptions {
        top_k: Some(EOS_TEST_TOP_K),
        ..SamplingOptions::greedy()
    };
    let mut workspace = SamplingWorkspace::new(logits.len());
    let sampled = workspace
        .sample_token_step(&mut logits, &history, &options, Some(&constraint), None)
        .expect("constrained greedy sampling succeeds");
    assert_eq!(sampled, TOK_EOS);
}

/// EOS stays refused while the JSON value is incomplete.
#[test]
fn eos_refused_before_json_completes() {
    let constraint = json_constraint();
    let mut history = vec![TOK_REASON];
    constraint.sync_history(&history).expect("init");
    history.push(TOK_OPEN_BRACE);
    constraint.sync_history(&history).expect("brace syncs");
    assert!(!constraint.is_token_allowed(TOK_EOS));
}

/// A shorter history (rejected speculative tokens) rewinds the automaton. Previously the shrink
/// was ignored and the constraint kept the state of the rejected tokens.
#[test]
fn shrinking_history_rewinds_constraint_state() {
    let constraint = json_constraint();
    let prompt = [TOK_REASON];
    constraint.sync_history(&prompt).expect("init");
    let initial_hash = constraint.current_state_hash();

    let accepted = [TOK_REASON, TOK_OPEN_BRACE];
    constraint.sync_history(&accepted).expect("brace syncs");
    let after_brace_hash = constraint.current_state_hash();
    assert_ne!(after_brace_hash, initial_hash);

    let speculative = [TOK_REASON, TOK_OPEN_BRACE, TOK_OK_TRUE, TOK_CLOSE_BRACE];
    constraint.sync_history(&speculative).expect("draft syncs");
    assert!(constraint.is_finished());

    constraint
        .sync_history(&accepted)
        .expect("rewind to accepted");
    assert_eq!(constraint.current_state_hash(), after_brace_hash);
    assert!(!constraint.is_finished());

    let err = constraint.sync_history(&[]);
    assert!(err.is_err(), "shrinking below the prompt must fail loudly");
}

/// A token without text still records one rollback entry, so `rollback(1)` undoes exactly that
/// token. Previously the empty token advanced the synced length without an entry and
/// `rollback(1)` popped the preceding brace.
#[test]
fn text_less_token_records_one_rollback_entry() {
    let constraint = json_constraint();
    let mut history = vec![TOK_REASON];
    constraint.sync_history(&history).expect("init");
    history.push(TOK_OPEN_BRACE);
    constraint.sync_history(&history).expect("brace syncs");
    let after_brace_hash = constraint.current_state_hash();
    let entries_after_brace = constraint.state_history().len();

    history.push(TOK_EMPTY);
    constraint
        .sync_history(&history)
        .expect("empty token syncs");
    assert_eq!(constraint.state_history().len(), entries_after_brace + 1);

    constraint.rollback(1);
    assert_eq!(constraint.current_state_hash(), after_brace_hash);
    assert_eq!(constraint.state_history().len(), entries_after_brace);
}

/// A generated token that violates the grammar, or lies outside the vocabulary, is an error
/// instead of being skipped silently.
#[test]
fn invalid_generated_tokens_fail_sync() {
    let constraint = json_constraint();
    let prompt = [TOK_REASON];
    constraint.sync_history(&prompt).expect("init");
    assert!(
        constraint
            .sync_history(&[TOK_REASON, TOK_CLOSE_BRACE])
            .is_err(),
        "'}}' cannot start a JSON object"
    );

    let fresh = json_constraint();
    fresh.sync_history(&prompt).expect("init");
    assert!(
        fresh.sync_history(&[TOK_REASON, TOK_OUT_OF_VOCAB]).is_err(),
        "out-of-vocabulary token must fail"
    );
}

/// The logits processor fails closed when the history cannot be synced.
#[test]
fn logits_processor_masks_everything_on_sync_failure() {
    let mut constraint = json_constraint();
    let prompt = [TOK_REASON];
    let initial = masked_logits(&mut constraint, &prompt);
    assert!(logit(&initial, TOK_OPEN_BRACE).is_finite());
    let failed = masked_logits(&mut constraint, &[TOK_REASON, TOK_CLOSE_BRACE]);
    assert!(failed.iter().all(|v| *v == f32::NEG_INFINITY));
}
