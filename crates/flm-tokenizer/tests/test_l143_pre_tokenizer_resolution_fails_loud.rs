// verification-level: V5
//! Test suite for L143.D.2: Pre-tokenizer resolution and loud failure invariants.
//!
//! Asserts that:
//! 1. Each Hugging Face pre-tokenizer type resolves to its exact strongly-typed variant.
//! 2. Each supported `tokenizer.ggml.pre` value resolves to its exact variant.
//! 3. Missing or unknown configurations produce loud [`flm_common::Error::Config`] errors.
//! 4. Gate R property: restoring `Cl100k` default returns `Ok` and fails the test.
#![cfg(test)]

use flm_common::Error;
use flm_tokenizer::{PreTokenizerConfig, PreTokenizerKind, TokenizerJson};
use serde_json::json;

#[test]
fn test_hf_pre_tokenizer_types_resolve_to_exact_variants() {
    // 1. ByteLevel
    let byte_level: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": true,
        "use_regex": true
    }))
    .expect("ByteLevel must deserialize");
    assert_eq!(
        byte_level.resolve_kind().expect("resolve ByteLevel"),
        PreTokenizerKind::ByteLevel
    );

    // 2. BertPreTokenizer
    let bert: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "BertPreTokenizer"
    }))
    .expect("BertPreTokenizer must deserialize");
    assert_eq!(
        bert.resolve_kind().expect("resolve Bert"),
        PreTokenizerKind::Bert
    );

    // 2b. Bert alias
    let bert_alias: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Bert"
    }))
    .expect("Bert alias must deserialize");
    assert_eq!(
        bert_alias.resolve_kind().expect("resolve Bert alias"),
        PreTokenizerKind::Bert
    );

    // 3. Metaspace
    let metaspace: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Metaspace",
        "replacement": " ",
        "add_prefix_space": true
    }))
    .expect("Metaspace must deserialize");
    assert_eq!(
        metaspace.resolve_kind().expect("resolve Metaspace"),
        PreTokenizerKind::Metaspace
    );

    // 4. Whitespace
    let whitespace: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Whitespace"
    }))
    .expect("Whitespace must deserialize");
    assert_eq!(
        whitespace.resolve_kind().expect("resolve Whitespace"),
        PreTokenizerKind::Whitespace
    );

    // 5. WhitespaceSplit
    let whitespace_split: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "WhitespaceSplit"
    }))
    .expect("WhitespaceSplit must deserialize");
    assert_eq!(
        whitespace_split
            .resolve_kind()
            .expect("resolve WhitespaceSplit"),
        PreTokenizerKind::WhitespaceSplit
    );

    // 6. Punctuation
    let punctuation: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Punctuation"
    }))
    .expect("Punctuation must deserialize");
    assert_eq!(
        punctuation.resolve_kind().expect("resolve Punctuation"),
        PreTokenizerKind::Punctuation
    );

    // 7. Digits
    let digits: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Digits",
        "individual_digits": true
    }))
    .expect("Digits must deserialize");
    assert_eq!(
        digits.resolve_kind().expect("resolve Digits"),
        PreTokenizerKind::Digits
    );
}

#[test]
fn test_split_and_sequence_resolve_to_specific_architectures() {
    let llama3_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+";
    let split_llama3: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Split",
        "pattern": { "Regex": llama3_regex }
    }))
    .expect("Split must deserialize");
    assert_eq!(
        split_llama3.resolve_kind().expect("resolve Llama3"),
        PreTokenizerKind::Llama3
    );

    // Sequence containing Split and ByteLevel
    let seq_llama3: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Sequence",
        "pretokenizers": [
            { "type": "Split", "pattern": { "Regex": llama3_regex } },
            { "type": "ByteLevel", "add_prefix_space": false }
        ]
    }))
    .expect("Sequence must deserialize");
    assert_eq!(
        seq_llama3.resolve_kind().expect("resolve Sequence Llama3"),
        PreTokenizerKind::Llama3
    );

    // Sequence containing ByteLevel only
    let seq_byte_level: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Sequence",
        "pretokenizers": [
            { "type": "ByteLevel", "add_prefix_space": false }
        ]
    }))
    .expect("Sequence ByteLevel must deserialize");
    assert_eq!(
        seq_byte_level
            .resolve_kind()
            .expect("resolve Sequence ByteLevel"),
        PreTokenizerKind::ByteLevel
    );
}

#[test]
fn test_ggml_pre_architectures_resolve_exhaustively() {
    let cases = [
        ("llama3", PreTokenizerKind::Llama3),
        ("llama-v3", PreTokenizerKind::Llama3),
        ("llama-bpe", PreTokenizerKind::Llama3),
        ("deepseek-llm", PreTokenizerKind::DeepSeek),
        ("deepseek-coder", PreTokenizerKind::DeepSeek),
        ("deepseek-v3", PreTokenizerKind::DeepSeekV3),
        ("qwen2", PreTokenizerKind::Qwen),
        ("qwen35", PreTokenizerKind::Qwen),
        ("gemma4", PreTokenizerKind::Gemma),
        ("gemma", PreTokenizerKind::Gemma),
        ("gpt-2", PreTokenizerKind::Gpt2),
        ("falcon", PreTokenizerKind::Falcon),
        ("starcoder", PreTokenizerKind::StarCoder),
        ("refact", PreTokenizerKind::Refact),
        ("command-r", PreTokenizerKind::CommandR),
        ("mpt", PreTokenizerKind::Mpt),
        ("smollm", PreTokenizerKind::SmolLM),
        ("glm4", PreTokenizerKind::ChatGlm),
        ("viking", PreTokenizerKind::Viking),
        ("tekken", PreTokenizerKind::Tekken),
        ("chameleon", PreTokenizerKind::Chameleon),
        ("gpt-4o", PreTokenizerKind::Gpt4o),
        ("whitespace", PreTokenizerKind::Whitespace),
        ("bert", PreTokenizerKind::Bert),
        ("default", PreTokenizerKind::Cl100k),
    ];

    for (pre_str, expected_kind) in cases {
        let resolved = PreTokenizerKind::from_ggml_pre(pre_str)
            .unwrap_or_else(|err| panic!("Expected '{pre_str}' to resolve: {err}"));
        assert_eq!(resolved, expected_kind, "Mismatch for ggml.pre '{pre_str}'");
    }
}

#[test]
fn test_unknown_ggml_pre_fails_loud() {
    let err = PreTokenizerKind::from_ggml_pre("nonexistent_arch_xyz")
        .expect_err("unknown ggml.pre must error");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains("nonexistent_arch_xyz"),
                "Error message must include unknown arch: {msg}"
            );
        }
        other => panic!("Expected Error::Config, got {other:?}"),
    }
}

#[test]
fn test_empty_sequence_fails_loud() {
    let empty_seq: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Sequence",
        "pretokenizers": []
    }))
    .expect("empty sequence deserializes");

    let err = empty_seq
        .resolve_kind()
        .expect_err("empty sequence must error");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains("Empty pre-tokenizer sequence"),
                "Unexpected error message: {msg}"
            );
        }
        other => panic!("Expected Error::Config, got {other:?}"),
    }
}

#[test]
fn test_unrecognized_sequence_fails_loud() {
    let unknown_regex = r"(?:custom_pattern_unlisted_[0-9]+)";
    let seq_unknown: PreTokenizerConfig = serde_json::from_value(json!({
        "type": "Sequence",
        "pretokenizers": [
            { "type": "Split", "pattern": { "Regex": unknown_regex } }
        ]
    }))
    .expect("sequence deserializes");

    let err = seq_unknown
        .resolve_kind()
        .expect_err("unknown regex in sequence must error");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(unknown_regex),
                "Error message must name unknown regex: {msg}"
            );
        }
        other => panic!("Expected Error::Config, got {other:?}"),
    }
}

#[test]
fn test_missing_pre_tokenizer_in_tokenizer_json_fails_loud() {
    let raw = json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "sample": 0,
                "token": 1
            },
            "merges": ["s a", "sa m"]
        }
    });

    let parsed = TokenizerJson::from_value(&raw).expect("valid JSON without pre_tokenizer");
    let err = parsed
        .pre_tokenizer_kind()
        .expect_err("Missing pre_tokenizer must return Error::Config, not silent Cl100k");

    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains("Missing pre_tokenizer"),
                "Expected missing pre_tokenizer error, got: {msg}"
            );
        }
        other => panic!("Expected Error::Config, got {other:?}"),
    }
}

#[test]
fn test_gate_r_restoring_cl100k_default_would_fail() {
    // Gate R verification:
    // If the old silent fallback to Cl100k were active:
    // parsed.pre_tokenizer_kind() would return Ok(PreTokenizerKind::Cl100k).
    // This test verifies that the result is strictly Err, proving the silent fallback is removed.
    let raw = json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "arbitrary_token": 0
            },
            "merges": ["a r", "ar b"]
        }
    });
    let parsed = TokenizerJson::from_value(&raw).expect("valid json structure");
    let res = parsed.pre_tokenizer_kind();
    assert!(
        res.is_err(),
        "Gate R violated: pre_tokenizer_kind returned Ok({res:?}) instead of Err! Silent fallback must not be present."
    );
}
