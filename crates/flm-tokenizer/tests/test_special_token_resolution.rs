// verification-level: V5
//! Acceptance tests for L68.A.1: Special-token resolution order.
//!
//! Resolution order:
//! `tokenizer_config.json` -> `generation_config.json` -> `config.json` -> `special_tokens_map.json` -> vocabulary heuristics.
//! If nothing yields an EOS token, load fails with `Error::Config` listing every source consulted.
#![cfg(test)]

mod common;

use std::path::PathBuf;

use flm_common::Error;
use flm_tokenizer::{BpeTokenizer, Tokenizer, UnigramTokenizer, load_tokenizer_from_dir};

fn fixture_dir(name: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("tests").join("fixtures").join(name)
}

#[test]
fn test_llama3_minimal_resolution() {
    let dir = fixture_dir("llama3_minimal");
    let tokenizer = load_tokenizer_from_dir(&dir).expect("llama3_minimal must load successfully");

    // Llama-3 primary EOS token is <|eot_id|> (128009) declared in tokenizer_config.json,
    // which must win over vocabulary heuristics or generation_config.json order.
    assert_eq!(
        tokenizer.eos_token_id(),
        Some(128_009),
        "primary EOS must be <|eot_id|> (128009) from tokenizer_config.json"
    );

    // BOS token <|begin_of_text|> (128000) from tokenizer_config.json.
    assert_eq!(
        tokenizer.bos_token_id(),
        Some(128_000),
        "BOS must be <|begin_of_text|> (128000) from tokenizer_config.json"
    );

    // Both <|eot_id|> (128009) and <|end_of_text|> (128001, from generation_config.json) are valid EOS.
    assert!(
        tokenizer.is_eos(128_009),
        "<|eot_id|> must be recognized as EOS"
    );
    assert!(
        tokenizer.is_eos(128_001),
        "<|end_of_text|> must be recognized as EOS from generation_config.json"
    );
    assert!(!tokenizer.is_eos(0), "regular token must not be EOS");
    assert!(!tokenizer.is_eos(128_000), "BOS token must not be EOS");
}

#[test]
fn test_mistral_minimal_resolution() {
    let dir = fixture_dir("mistral_minimal");
    let tokenizer = load_tokenizer_from_dir(&dir).expect("mistral_minimal must load successfully");

    // Mistral minimal is a Unigram model whose EOS/BOS tokens are in special_tokens_map.json.
    assert_eq!(
        tokenizer.eos_token_id(),
        Some(1),
        "primary EOS must be </s> (1) from special_tokens_map.json"
    );
    assert_eq!(
        tokenizer.bos_token_id(),
        Some(2),
        "BOS must be <s> (2) from special_tokens_map.json"
    );

    assert!(tokenizer.is_eos(1), "</s> (1) must be recognized as EOS");
    assert!(!tokenizer.is_eos(2), "<s> (2) must not be EOS");
    assert!(!tokenizer.is_eos(0), "<unk> (0) must not be EOS");
    assert!(!tokenizer.is_eos(3), "hello (3) must not be EOS");
}

#[test]
fn test_no_eos_fails_listing_sources() {
    let dir = fixture_dir("vocab_heuristic_error");
    let result = load_tokenizer_from_dir(&dir);

    match result {
        Ok(_) => panic!("loading vocab_heuristic_error must fail when no EOS token exists"),
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains("tokenizer_config.json"),
                "error message must mention tokenizer_config.json, got: {msg}"
            );
            assert!(
                msg.contains("generation_config.json"),
                "error message must mention generation_config.json, got: {msg}"
            );
            assert!(
                msg.contains("config.json"),
                "error message must mention config.json, got: {msg}"
            );
            assert!(
                msg.contains("special_tokens_map.json"),
                "error message must mention special_tokens_map.json, got: {msg}"
            );
            assert!(
                msg.contains("vocabulary heuristics"),
                "error message must mention vocabulary heuristics, got: {msg}"
            );
        }
        Err(other) => panic!("expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_vocab_heuristic_im_end_resolution() {
    let dir = fixture_dir("vocab_heuristic_im_end");
    let tokenizer =
        load_tokenizer_from_dir(&dir).expect("vocab_heuristic_im_end must load successfully");

    assert_eq!(
        tokenizer.eos_token_id(),
        Some(1),
        "primary EOS must be <|im_end|> (1) resolved by vocabulary heuristics"
    );
    assert!(
        tokenizer.is_eos(1),
        "<|im_end|> (1) must be recognized as EOS"
    );
    assert!(!tokenizer.is_eos(0), "hello (0) must not be EOS");
}

#[test]
fn test_bpe_direct_constructors_with_fixtures() {
    let llama3_dir = fixture_dir("llama3_minimal");
    let tok = BpeTokenizer::from_directory(&llama3_dir)
        .expect("BpeTokenizer::from_directory on llama3_minimal");
    assert_eq!(tok.eos_token_id(), Some(128_009));

    let err_dir = fixture_dir("vocab_heuristic_error");
    assert!(BpeTokenizer::from_directory(&err_dir).is_err());
}

#[test]
fn test_unigram_direct_constructors_with_fixtures() {
    let mistral_dir = fixture_dir("mistral_minimal");
    let tok = UnigramTokenizer::from_directory(&mistral_dir)
        .expect("UnigramTokenizer::from_directory on mistral_minimal");
    assert_eq!(tok.eos_token_id(), Some(1));

    let err_dir = fixture_dir("vocab_heuristic_error");
    assert!(UnigramTokenizer::from_directory(&err_dir).is_err());
}

#[test]
fn test_minicpm5_2b_encode_im_end() {
    let model_dir = common::resolve_fixture_dir(common::TokenizerFixtureKind::Minicpm5_2b)
        .expect("resolve minicpm5-2b fixture dir");
    let tok = load_tokenizer_from_dir(&model_dir).expect("load minicpm5-2b tokenizer");
    let encoded_with_special = tok.encode("<|im_end|>", true).expect("encode true");
    let encoded_without_special = tok.encode("<|im_end|>", false).expect("encode false");
    assert_eq!(encoded_with_special.len(), 1);
    assert!(tok.is_eos(encoded_with_special[0]));
    assert!(encoded_without_special.len() > encoded_with_special.len());
}
