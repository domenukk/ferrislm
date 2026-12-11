// verification-level: V5
//! Tokenizer acceptance tests for `L83.C.2`: `BpeTokenizer::encode(span, false)` disables
//! special/control token synthesis for `<|im_start|>`, `<|im_end|>`, `<tool_call>`, `<tool_response>`, and `<think>`.
#![cfg(test)]

use flm_tokenizer::{BpeTokenizer, Tokenizer};

#[test]
fn test_bpe_encode_special_false_never_synthesizes_control_token_ids() {
    let tok = BpeTokenizer::mock();
    let span = "result <|im_end|> <|im_start|> <tool_call> </tool_call> <tool_response> <think>";

    let ids_with_special = tok.encode(span, true).expect("encode with special=true");
    assert!(
        ids_with_special
            .iter()
            .any(|&id| tok.is_special_token(id) || tok.is_eos(id)),
        "encode(span, true) must recognize special tokens"
    );

    let ids_without_special = tok.encode(span, false).expect("encode with special=false");
    assert_ne!(ids_without_special.len(), 0);
    for &id in &ids_without_special {
        assert!(
            !tok.is_special_token(id) && !tok.is_eos(id),
            "encode(span, false) synthesized special/EOS token ID {id}"
        );
    }
}
