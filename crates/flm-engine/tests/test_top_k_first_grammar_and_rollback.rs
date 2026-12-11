// verification-level: V2
#![forbid(unsafe_code)]
//! Integration tests for `L110.K.1`:
//! 1. `test_top_k_before_grammar_dfa_call_count_and_fallback`
//! 2. `test_constraint_state_rollback_on_speculative_rejection`
//! 3. `test_aho_corasick_thinking_dfa_partial_tag_resilience`
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_engine::{
    CompiledSchema, SamplingOptions,
    constrained::{ConstraintState, ThinkingDfa, VocabTokens},
    sampling::SamplingWorkspace,
};

const VOCAB_SIZE_157K: usize = 157_184;
const TOP_K_40: usize = 40;
const FALLBACK_VALID_RANK: usize = 5_000;

fn build_157k_vocab() -> Arc<VocabTokens> {
    let mut tokens = Vec::with_capacity(VOCAB_SIZE_157K);
    for i in 0..VOCAB_SIZE_157K {
        let s = match i {
            0 => "{ ".to_owned(),
            1 => "\"status\"".to_owned(),
            2 => ": ".to_owned(),
            3 => "\"ok\"".to_owned(),
            4 => "}".to_owned(),
            FALLBACK_VALID_RANK => "} ".to_owned(),
            _ => format!("prose_word_{i}"),
        };
        tokens.push(s);
    }
    Arc::new(VocabTokens::from_strings(tokens, u32::MAX))
}

#[test]
fn test_top_k_before_grammar_dfa_call_count_and_fallback() {
    let vocab = build_157k_vocab();
    let schema = CompiledSchema::from_json(&serde_json::json!({
        "type": "object",
        "properties": {
            "status": { "type": "string" }
        },
        "required": ["status"]
    }))
    .expect("valid JSON schema");

    let dfa_counter = Arc::new(AtomicUsize::new(0));
    let constraint = ConstraintState::with_vocab_tokens(schema.clone(), Arc::clone(&vocab))
        .with_dfa_counter(Arc::clone(&dfa_counter));

    let mut workspace = SamplingWorkspace::new(VOCAB_SIZE_157K);
    let options = SamplingOptions {
        temperature: 0.8,
        top_k: Some(TOP_K_40),
        top_p: Some(0.95),
        repetition_penalty: None,
        seed: Some(42),
        greedy: false,
        ..Default::default()
    };

    // Case A: At least 1 token in top_k (token 0 = "{ ") is valid JSON at root state.
    let mut logits_case_a = vec![-10.0f32; VOCAB_SIZE_157K];
    logits_case_a[0] = 25.0; // "{ " -> valid JSON token inside top_k
    for (rank, slot) in logits_case_a.iter_mut().enumerate().take(TOP_K_40).skip(1) {
        *slot = 20.0
            - f32::from(match u16::try_from(rank).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.1; // 39 non-JSON prose tokens in top_k
    }

    dfa_counter.store(0, Ordering::Relaxed);
    let sampled_a = workspace
        .sample_token_step(&mut logits_case_a, &[], &options, Some(&constraint), None)
        .expect("Case A sampling succeeds");
    let checks_a = dfa_counter.load(Ordering::Relaxed);

    assert_eq!(
        sampled_a, 0,
        "Only valid JSON token in top_k should be sampled"
    );
    assert!(
        checks_a <= TOP_K_40,
        "expected <= 40 DFA evaluations, got {checks_a}"
    );

    // Case B: Advance to `{"status": "ok"` where only closing `}` or `,` is valid,
    // place 40 non-JSON prose tokens in top_k (`ranks 10..50`) while valid `"} "` sits at rank 5,000.
    let constraint_b = ConstraintState::with_vocab_tokens(schema, Arc::clone(&vocab))
        .with_prefix_text("{\"status\": \"ok\"")
        .expect("valid prefix")
        .with_dfa_counter(Arc::clone(&dfa_counter));

    let mut logits_case_b = vec![-20.0f32; VOCAB_SIZE_157K];
    for (offset, slot) in logits_case_b[10..10 + TOP_K_40].iter_mut().enumerate() {
        let offset_f = u16::try_from(offset).map_or(0.0, f32::from);
        *slot = 50.0 - offset_f * 0.1; // All 40 top_k tokens are invalid prose_word_*
    }
    // Valid closing brace token sits at rank 5,000 (and token 4 `}` has lower logit)
    logits_case_b[FALLBACK_VALID_RANK] = 12.0;
    logits_case_b[4] = 5.0;

    dfa_counter.store(0, Ordering::Relaxed);
    let sampled_b = workspace
        .sample_token_step(
            &mut logits_case_b,
            &[],
            &SamplingOptions {
                temperature: 0.0,
                top_k: Some(TOP_K_40),
                greedy: true,
                ..options
            },
            Some(&constraint_b),
            None,
        )
        .expect("Case B fallback sampling succeeds");
    let checks_b = dfa_counter.load(Ordering::Relaxed);

    assert_eq!(
        sampled_b as usize, FALLBACK_VALID_RANK,
        "Full-vocabulary fallback must select the highest-logit valid grammar token at rank 5,000"
    );
    assert!(
        checks_b > TOP_K_40,
        "Fallback must trigger full-vocabulary grammar scan when C_top ∩ Allowed(S) = ∅"
    );
}

#[test]
fn test_constraint_state_rollback_on_speculative_rejection() {
    let vocab = Arc::new(VocabTokens::from_strings(
        vec![
            "{\"status\": \"ok\"".to_owned(),
            ", ".to_owned(),
            "\"code\"".to_owned(),
            ": ".to_owned(),
            "200}".to_owned(),
            ", \"error\": null}".to_owned(),
        ],
        u32::MAX,
    ));
    let schema = CompiledSchema::from_json(&serde_json::json!({
        "type": "object",
        "properties": {
            "status": { "type": "string" },
            "code": { "type": "integer" },
            "error": { "type": "null" }
        },
        "required": ["status"]
    }))
    .expect("valid JSON schema");

    let constraint = ConstraintState::with_vocab_tokens(schema, vocab);
    constraint
        .feed_text("{\"status\": \"ok\"")
        .expect("feed prefix");

    let pre_draft_hash = constraint.current_state_hash();

    // Advance through 4 speculative draft tokens: `", "`, `"\"code\""`, `": "`, `"200}"`
    for draft_tok in [", ", "\"code\"", ": ", "200}"] {
        constraint
            .feed_text(draft_tok)
            .expect("draft token accepted");
    }
    assert!(
        constraint.is_finished(),
        "After 4 draft tokens closing the object, constraint is in accepting state"
    );
    assert_ne!(
        constraint.current_state_hash(),
        pre_draft_hash,
        "Draft tokens must mutate state hash"
    );

    // Reject all 4 speculative draft tokens via O(1) rollback(4)
    constraint.rollback(4);
    assert_eq!(
        constraint.current_state_hash(),
        pre_draft_hash,
        "Rollback(4) must restore exact pre-draft state hash"
    );

    // Verify alternative continuation `", \"error\": null}"` is accepted cleanly
    constraint
        .feed_text(", \"error\": null}")
        .expect("post-rollback continuation must be accepted cleanly");
    assert!(
        constraint.is_finished(),
        "Object closed cleanly after rollback and alternate continuation"
    );
}

#[test]
fn test_aho_corasick_thinking_dfa_partial_tag_resilience() {
    let schema = CompiledSchema::from_json(&serde_json::json!({
        "type": "object",
        "properties": {
            "ans": { "type": "integer" }
        },
        "required": ["ans"]
    }))
    .expect("valid JSON schema");

    let mut dfa = ThinkingDfa::new(schema);

    // Feed adversarial reasoning chunks containing partial and overlapping closing tags:
    // `</`, `</thi`, `</think_more`, and overlapping `</thi</think>`
    let reasoning_chunks = [
        "<think>Checking if </",
        " or </thi",
        " or </think_more breaks the Aho-Corasick back-edges... ",
        "even overlapping </thi",
    ];

    for chunk in reasoning_chunks {
        dfa.feed_str(chunk)
            .expect("thinking chunks are unconstrained");
        assert!(
            dfa.is_thinking_mode(),
            "ThinkingDfa must remain in unconstrained thinking mode after '{chunk}'"
        );
        // Arbitrary non-JSON text must still be allowed while in thinking mode
        assert!(
            dfa.is_text_allowed("still thinking freely without JSON constraints!"),
            "Non-JSON text must be allowed while in thinking mode"
        );
    }

    // Now complete the overlapping `</thi` + `</think>` delimiter!
    // Because `dfa` ended at `</thi`, feeding `</think>` tests the Aho-Corasick failure link on `<`!
    dfa.feed_str("</think>")
        .expect("closing delimiter transitions cleanly");
    assert!(
        dfa.is_json_mode(),
        "ThinkingDfa must transition to strict JSON schema mode immediately after </think>"
    );

    // Any non-JSON token after `</think>` MUST be rejected
    assert!(
        !dfa.is_text_allowed("invalid non-json prose"),
        "Non-JSON prose must be rejected immediately after </think>"
    );

    // Valid JSON matching the schema `{"ans":42}` MUST be accepted
    dfa.feed_str("{\"ans\":42}")
        .expect("valid JSON object after </think> must be accepted");
    assert!(
        dfa.is_accepting(),
        "ThinkingDfa must reach accepting JSON state after '{{\"ans\":42}}'"
    );
}
