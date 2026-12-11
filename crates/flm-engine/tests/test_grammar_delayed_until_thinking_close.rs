// verification-level: V5
//! Integration test for `L106.A.2`: Delayed structured output (`json_object` / `json_schema`)
//! grammar activation until after `ThinkingClose()`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{
    CompiledSchema, GrammarGateState, LogitsProcessor, SchemaConstraint, VocabTokens,
};
use flm_tokenizer::chat_template::ChatTemplateStyle;

const TOK_LET: u32 = 0;
const TOK_ME: u32 = 1;
const TOK_REASON: u32 = 2;
const TOK_DOTS: u32 = 3;
const TOK_THINK_CLOSE_NL: u32 = 4;
const TOK_OPEN_BRACE: u32 = 5;
const TOK_QUOTE_KEY: u32 = 6;
const TOK_CLOSE_BRACE: u32 = 7;
const TOK_GEMMA_CLOSE: u32 = 8;
const TOK_MINISTRAL_CLOSE: u32 = 9;
const TOK_HARMONY_CLOSE: u32 = 10;
const TOK_EOS: u32 = 11;

fn build_test_vocab() -> Arc<VocabTokens> {
    Arc::new(VocabTokens::from_strings(
        vec![
            "Let".to_owned(),
            " me".to_owned(),
            " reason".to_owned(),
            "...".to_owned(),
            "</think>\n".to_owned(),
            "{".to_owned(),
            "\"ok\":true".to_owned(),
            "}".to_owned(),
            "<channel|>\n".to_owned(),
            "[/THINK]\n".to_owned(),
            "<|end|>\n".to_owned(),
            "<|endoftext|>".to_owned(),
        ],
        TOK_EOS,
    ))
}

#[test]
fn test_json_object_grammar_delayed_until_thinking_close() {
    let vocab = build_test_vocab();
    let vocab_len = vocab.vocab_size();
    let close_tag = ChatTemplateStyle::ChatMl.thinking_close_delimiter();
    assert_eq!(close_tag, "</think>");

    let mut constraint = SchemaConstraint::with_vocab_tokens(CompiledSchema::json_object(), vocab)
        .for_thinking(true, close_tag);

    assert_eq!(
        constraint.gate_state(),
        GrammarGateState::WaitingForThinkingClose {
            close_tag: "</think>",
            matched_bytes: 0,
            eat_trailing_ws: true,
        }
    );
    assert!(!constraint.is_grammar_active());

    let mut history: Vec<u32> = Vec::new();
    let reasoning_sequence = [TOK_LET, TOK_ME, TOK_REASON, TOK_DOTS, TOK_THINK_CLOSE_NL];

    for &tok in &reasoning_sequence {
        let mut logits = vec![1.0f32; vocab_len];
        constraint.process_logits(&history, &mut logits);
        let let_logit = logits
            .get(TOK_LET as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        assert!(
            let_logit.is_finite(),
            "expected 'Let' token to remain unconstrained before </think>\\n, got {let_logit}"
        );
        history.push(tok);
    }

    // Now `"</think>\n"` is at the end of `history`. On the very next token step:
    // `SchemaConstraint` must transition to `GrammarGateState::Active` and mask all non-`{` tokens to `-inf`.
    let mut post_think_logits = vec![1.0f32; vocab_len];
    constraint.process_logits(&history, &mut post_think_logits);

    assert_eq!(constraint.gate_state(), GrammarGateState::Active);
    assert!(constraint.is_grammar_active());

    let let_logit_after = post_think_logits
        .get(TOK_LET as usize)
        .copied()
        .unwrap_or(0.0);
    let open_brace_logit_after = post_think_logits
        .get(TOK_OPEN_BRACE as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);

    assert!(
        let_logit_after == f32::NEG_INFINITY,
        "expected non-'{{' token 'Let' to be masked to -inf after </think>\\n, got {let_logit_after}"
    );
    assert!(
        open_brace_logit_after.is_finite(),
        "expected '{{' token to remain allowed after </think>\\n, got {open_brace_logit_after}"
    );

    history.push(TOK_OPEN_BRACE);
    history.push(TOK_QUOTE_KEY);
    history.push(TOK_CLOSE_BRACE);
    let assistant_json = [TOK_OPEN_BRACE, TOK_QUOTE_KEY, TOK_CLOSE_BRACE]
        .into_iter()
        .map(|tok| match tok {
            TOK_OPEN_BRACE => "{",
            TOK_QUOTE_KEY => "\"ok\":true",
            TOK_CLOSE_BRACE => "}",
            _ => "",
        })
        .collect::<String>();
    let parsed: serde_json::Value =
        serde_json::from_str(&assistant_json).expect("assistant output must parse as valid JSON");
    assert_eq!(parsed["ok"], serde_json::json!(true));
}

#[test]
fn test_dialect_specific_thinking_close_delimiters_activate_grammar() {
    let vocab = build_test_vocab();
    let vocab_len = vocab.vocab_size();

    let cases = [
        (ChatTemplateStyle::Gemma4, TOK_GEMMA_CLOSE),
        (ChatTemplateStyle::Ministral, TOK_MINISTRAL_CLOSE),
        (ChatTemplateStyle::Harmony, TOK_HARMONY_CLOSE),
    ];

    for (style, close_tok) in cases {
        let mut constraint =
            SchemaConstraint::with_vocab_tokens(CompiledSchema::json_object(), Arc::clone(&vocab))
                .for_thinking(true, style.thinking_close_delimiter());

        let mut history = vec![TOK_LET, TOK_REASON];
        let mut pre_logits = vec![1.0f32; vocab_len];
        constraint.process_logits(&history, &mut pre_logits);
        assert!(!constraint.is_grammar_active());
        assert!(
            pre_logits
                .get(TOK_LET as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY)
                .is_finite()
        );

        history.push(close_tok);
        let mut post_logits = vec![1.0f32; vocab_len];
        constraint.process_logits(&history, &mut post_logits);
        assert_eq!(constraint.gate_state(), GrammarGateState::Active);
        assert_eq!(
            post_logits.get(TOK_LET as usize).copied(),
            Some(f32::NEG_INFINITY)
        );
        assert!(
            post_logits
                .get(TOK_OPEN_BRACE as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY)
                .is_finite()
        );
    }
}
