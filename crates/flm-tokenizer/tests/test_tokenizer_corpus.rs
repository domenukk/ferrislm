// verification-level: V5
//! Comprehensive corpus test suite for Flm BPE Tokenizer (L6.1 - L6.4).
//!
//! Tests include:
//! - Tokenizer loading from `tokenizer.json`, `special_tokens_map.json`, `tokenizer_config.json`
//! - ASCII text and English sentences
//! - CJK text (Chinese, Japanese)
//! - Emoji sequences (including ZWJ and modifiers)
//! - Source code with indentation and whitespace runs
//! - Round-trip encoding and decoding
//! - Parity against Python `HuggingFace` reference tokenizer
#![cfg(test)]

mod common;

use std::path::{Path, PathBuf};

use common::{TokenizerFixtureKind, resolve_fixture_dir};
use flm_tokenizer::{
    BpeTokenizer, Tokenizer,
    bpe::{default_tokens, mock_tokens},
    chat_template::{ChatMessage, ChatTemplate},
    load_tokenizer_from_dir,
};
use serde::Deserialize;
use tempfile::TempDir;

fn golden_json_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir.join("tests/corpus_golden.json");
    if candidate.exists() {
        candidate
    } else {
        PathBuf::from("crates/flm-tokenizer/tests/corpus_golden.json")
    }
}

#[derive(Debug, Deserialize)]
struct GoldenRecord {
    text: String,
    ids: Vec<u32>,
    decoded: String,
    decoded_no_skip: String,
}

fn load_optional_edge0_8b_tokenizer() -> Option<BpeTokenizer> {
    let path = resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b)?;
    Some(BpeTokenizer::from_directory(&path).expect("load edge0-8b tokenizer"))
}

fn load_test_or_family_tokenizer() -> BpeTokenizer {
    if let Some(tok) = load_optional_edge0_8b_tokenizer() {
        return tok;
    }
    let temp_dir = TempDir::new().expect("create family tokenizer temp dir");
    setup_family_tokenizer_dir(ModelFamily::BailingMoeV3, temp_dir.path())
        .expect("setup BailingMoeV3 tokenizer dir");
    BpeTokenizer::from_directory(temp_dir.path()).expect("load BailingMoeV3 tokenizer")
}

#[test]
fn test_tokenizer_loading_and_metadata() {
    if let Some(tok) = load_optional_edge0_8b_tokenizer() {
        assert!(
            tok.vocab_size() >= 156_891,
            "Vocab size should be at least 156891"
        );
        assert_eq!(
            tok.eos_token_id(),
            Some(156_895),
            "EOS token should be 156895"
        );
        assert_eq!(
            tok.bos_token_id(),
            Some(156_891),
            "BOS token should be 156891"
        );
        assert_eq!(
            tok.pad_token_id(),
            Some(156_892),
            "PAD token should be 156892"
        );

        assert!(
            tok.is_special_token(156_895),
            "<|role_end|> must be special"
        );
        assert!(
            tok.is_special_token(156_891),
            "<|startoftext|> must be special"
        );
        assert!(
            tok.is_special_token(156_892),
            "<|endoftext|> must be special"
        );
        assert!(tok.is_special_token(157_151), "<role> must be special");
        assert!(tok.is_special_token(157_152), "</role> must be special");

        assert_eq!(tok.token_to_id("<|role_end|>"), Some(156_895));
        assert_eq!(tok.token_to_id("<|startoftext|>"), Some(156_891));
        assert_eq!(tok.token_to_id("<role>"), Some(157_151));
        assert_eq!(tok.token_to_id("</role>"), Some(157_152));
    }
}

#[test]
fn test_mock_tokenizer() {
    let mock = BpeTokenizer::mock();
    assert_eq!(mock.eos_token_id(), Some(mock_tokens::ROLE_END_ID.get()));
    assert_eq!(mock.bos_token_id(), Some(mock_tokens::BOS_ID.get()));
    assert_eq!(mock.pad_token_id(), None);
    assert_eq!(
        mock.token_to_id(mock_tokens::BOS),
        Some(mock_tokens::BOS_ID.get())
    );
    assert_eq!(
        mock.token_to_id(mock_tokens::EOS),
        Some(mock_tokens::EOS_ID.get())
    );
}

/// The mock tokenizer must stay inside its own vocabulary.
///
/// It used to map `<|endoftext|>` and `<|role_end|>` to the production id 156 895, 76x its own
/// vocabulary, so pairing it with a small model produced an out-of-range embedding lookup deep
/// inside a forward pass rather than an error at construction.
#[test]
fn test_mock_tokenizer_ids_fit_its_own_vocab() {
    let mock = BpeTokenizer::mock();
    for token in [
        mock_tokens::UNK,
        mock_tokens::BOS,
        mock_tokens::EOS,
        mock_tokens::IM_START,
        mock_tokens::IM_END,
        default_tokens::TOKEN_END_OF_TEXT,
        default_tokens::TOKEN_ROLE_END,
    ] {
        let id = mock
            .token_to_id(token)
            .unwrap_or_else(|| panic!("mock tokenizer must know {token}"));
        assert!(
            id < mock_tokens::MOCK_VOCAB_SIZE,
            "{token} has id {id}, outside the {} token mock vocabulary",
            mock_tokens::MOCK_VOCAB_SIZE
        );
    }

    let prompt = ChatTemplate::new()
        .render(&[ChatMessage::user("Hi")], true)
        .expect("render chat prompt");
    let max_id = mock
        .encode(&prompt, true)
        .expect("encode chat prompt")
        .into_iter()
        .max()
        .expect("prompt must produce tokens");
    assert!(
        max_id < mock_tokens::MOCK_VOCAB_SIZE,
        "encoded id {max_id} is outside the {} token mock vocabulary",
        mock_tokens::MOCK_VOCAB_SIZE
    );
}

#[test]
fn test_golden_corpus_parity() {
    if let Some(tok) = load_optional_edge0_8b_tokenizer() {
        let json_path = golden_json_path();
        let golden_content = std::fs::read_to_string(&json_path)
            .unwrap_or_else(|e| panic!("Failed to read {}: {e}", json_path.display()));
        let records: Vec<GoldenRecord> =
            serde_json::from_str(&golden_content).expect("Failed to parse corpus_golden.json");

        assert!(!records.is_empty(), "Golden records should not be empty");

        for (idx, record) in records.iter().enumerate() {
            let encoded = tok
                .encode(&record.text, true)
                .unwrap_or_else(|e| panic!("Record {idx} encoding failed: {e}"));

            assert_eq!(
                encoded, record.ids,
                "Encoding mismatch at record {idx} for text: {:?}",
                record.text
            );

            let token_bytes: Vec<u8> = encoded
                .iter()
                .filter_map(|&id| tok.id_to_bytes().get(id))
                .flatten()
                .copied()
                .collect();
            let reconstructed = String::from_utf8_lossy(&token_bytes);
            assert_eq!(
                reconstructed, record.decoded_no_skip,
                "Reconstructed token bytes mismatch at record {idx}"
            );

            let decoded_no_skip = tok
                .decode(&encoded, false)
                .unwrap_or_else(|e| panic!("Record {idx} decoding failed: {e}"));

            assert_eq!(
                decoded_no_skip, record.decoded_no_skip,
                "Decoded (no skip) mismatch at record {idx}"
            );

            let decoded_skip = tok
                .decode(&encoded, true)
                .unwrap_or_else(|e| panic!("Record {idx} decoding (skip) failed: {e}"));

            assert_eq!(
                decoded_skip, record.decoded,
                "Decoded (skip) mismatch at record {idx}"
            );
        }
    }
}

#[test]
fn test_ascii_and_english_sentences() {
    let tok = load_test_or_family_tokenizer();
    let cases = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "It's great, we'll see, they're here, I'd go, I'm ready, isn't it?",
        "Numbers: 0, 1, 42, 1000000, 3.14159, and negative -123.",
        "Special characters: ~!@#$%^&*()_+-=[]{}|;:,.<>?/",
        "Single letters: a b c d e f g h i j k l m n o p q r s t u v w x y z",
        "Uppercase: QUICK BROWN FOX",
    ];

    for case in cases {
        let ids = tok.encode(case, false).expect("encode failed");
        assert!(!ids.is_empty(), "Non-empty input should produce tokens");
        let decoded = tok.decode(&ids, false).expect("decode failed");
        assert_eq!(
            decoded, case,
            "Round-trip mismatch for ASCII case: {case:?}"
        );
    }
}

#[test]
fn test_cjk_sentences() {
    let tok = load_test_or_family_tokenizer();
    let cases = [
        "你好，世界！这是一个基于 Rust 和 Vulkan 的高效语言模型推理引擎。",
        "深度求索与阿里巴巴开源了高性能模型，支持长文本理解与复杂逻辑推理。",
        "こんにちは、世界！これは日本語のテスト文章です。",
        "東京特许許可局局長。本日は晴天なり。",
        "Flm-8b 是一个拥有 80 亿参数的 Mixture-of-Experts (MoE) 模型。",
        "混合中英文标点：Hello 世界！Are you okay？测试完成。",
        "日本語と英語の混在：Hello, 世界！This is a mixed test.",
    ];

    for case in cases {
        let ids = tok.encode(case, false).expect("encode failed");
        assert!(!ids.is_empty(), "CJK input should produce tokens");
        let decoded = tok.decode(&ids, false).expect("decode failed");
        assert_eq!(decoded, case, "Round-trip mismatch for CJK case: {case:?}");
    }
}

#[test]
fn test_emoji_sequences() {
    let tok = load_test_or_family_tokenizer();
    let cases = [
        "🚀🎉🔥✨🤖",
        "👨‍👩‍👧‍👦",     // Family emoji with Zero Width Joiner (ZWJ)
        "🇨🇦🇯🇵🇺🇸", // Regional indicator flags
        "👋🏽👍🏿",   // Skin tone modifiers
        "Rust is blazingly fast! 🦀🚀 Super happy! 😄❤️",
        "Emojis and punctuation: 🎯 -> 🏆 -> 🥇!",
    ];

    for case in cases {
        let ids = tok.encode(case, false).expect("encode failed");
        assert!(!ids.is_empty(), "Emoji input should produce tokens");
        let decoded = tok.decode(&ids, false).expect("decode failed");
        assert_eq!(
            decoded, case,
            "Round-trip mismatch for emoji case: {case:?}"
        );
    }
}

#[test]
fn test_source_code_and_whitespace_runs() {
    let tok = load_test_or_family_tokenizer();
    let cases = [
        "def foo(x: int) -> int:\n    if x > 0:\n        return x * 2\n    return -1\n",
        "pub struct Engine {\n        state: SessionState,\n}\n",
        "    4 spaces\n        8 spaces\n   3 spaces\n     5 spaces\n",
        "multiple    spaces   inside   sentence",
        "\t\ttwo tabs and four spaces    test",
        "Trailing spaces   \nNext line  \n",
        "\n\n\n\r\n\r\n",
        "class Empty:\n    pass\n",
    ];

    for case in cases {
        let ids = tok.encode(case, false).expect("encode failed");
        assert!(!ids.is_empty(), "Code/whitespace should produce tokens");
        let decoded = tok.decode(&ids, false).expect("decode failed");
        assert_eq!(
            decoded, case,
            "Round-trip mismatch for code/whitespace case: {case:?}"
        );
    }
}

#[test]
fn test_special_tokens_round_trip() {
    if let Some(tok) = load_optional_edge0_8b_tokenizer() {
        let prompt = "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hello, Flm!<|role_end|><role>ASSISTANT</role>\n<think>";

        let ids = tok.encode(prompt, true).expect("encode failed");
        assert!(ids.contains(&157_151), "Must contain <role>");
        assert!(ids.contains(&157_152), "Must contain </role>");
        assert!(ids.contains(&156_895), "Must contain <|role_end|>");
        assert!(ids.contains(&156_903), "Must contain <think>");

        let decoded_full = tok.decode(&ids, false).expect("decode failed");
        assert_eq!(decoded_full, prompt);

        let decoded_skipped = tok.decode(&ids, true).expect("decode failed");
        assert!(!decoded_skipped.contains("<role>"));
        assert!(!decoded_skipped.contains("</role>"));
        assert!(!decoded_skipped.contains("<|role_end|>"));
        assert!(decoded_skipped.contains("<think>"));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelFamily {
    BailingMoeV3,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen35Moe,
    Qwen36_35B,
    Llama,
    Mistral,
    Mixtral,
    DeepSeekV3,
    Gemma,
    Gemma2,
}

const ALL_12_FAMILIES: [ModelFamily; 12] = [
    ModelFamily::BailingMoeV3,
    ModelFamily::Qwen2,
    ModelFamily::Qwen3,
    ModelFamily::Qwen3Moe,
    ModelFamily::Qwen35Moe,
    ModelFamily::Qwen36_35B,
    ModelFamily::Llama,
    ModelFamily::Mistral,
    ModelFamily::Mixtral,
    ModelFamily::DeepSeekV3,
    ModelFamily::Gemma,
    ModelFamily::Gemma2,
];

fn gpt2_byte_chars_table() -> Vec<String> {
    let mut bs = Vec::with_capacity(256);
    let mut cs = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 161u8..=172 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 174u8..=255 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = Vec::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            table.push((b, ch.to_string()));
        }
    }
    table.sort_by_key(|(b, _)| *b);
    table.into_iter().map(|(_, s)| s).collect()
}

fn build_family_bpe_json(special: &[(&str, u32)]) -> serde_json::Value {
    let byte_chars = gpt2_byte_chars_table();
    let mut vocab = serde_json::Map::new();
    let mut id_counter = 0u32;

    for &(token_str, id) in special {
        vocab.insert(token_str.to_owned(), serde_json::json!(id));
        id_counter = id_counter.max(id + 1);
    }
    for byte_str in byte_chars {
        if !vocab.contains_key(&byte_str) {
            vocab.insert(byte_str, serde_json::json!(id_counter));
            id_counter += 1;
        }
    }

    let mut added_tokens = Vec::new();
    for &(token_str, id) in special {
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": token_str,
            "special": true
        }));
    }

    if !vocab.contains_key("<|endoftext|>") {
        vocab.insert("<|endoftext|>".to_owned(), serde_json::json!(id_counter));
        added_tokens.push(serde_json::json!({
            "id": id_counter,
            "content": "<|endoftext|>",
            "special": true
        }));
    }

    serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        },
        "added_tokens": added_tokens
    })
}

fn build_family_unigram_json(special: &[(&str, u32)]) -> serde_json::Value {
    let mut vocab = Vec::new();
    let mut added_tokens = Vec::new();

    for &(token_str, id) in special {
        vocab.push(serde_json::json!([token_str, 0.0]));
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": token_str,
            "special": true
        }));
    }

    vocab.push(serde_json::json!(["\u{2581}", -1.0]));

    for b in 0u8..=255 {
        vocab.push(serde_json::json!([format!("<0x{b:02X}>"), -10.0]));
    }

    serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": true,
            "vocab": vocab
        },
        "added_tokens": added_tokens
    })
}

fn setup_family_tokenizer_dir(family: ModelFamily, dir: &Path) -> std::io::Result<()> {
    let (tok_json, config_json) = match family {
        ModelFamily::BailingMoeV3 => {
            let special = [
                ("<|role_end|>", 156_895),
                ("<|startoftext|>", 156_891),
                ("<|endoftext|>", 156_892),
                ("<role>", 157_151),
                ("</role>", 157_152),
                ("<think>", 156_903),
            ];
            let tok = build_family_bpe_json(&special);
            let cfg = serde_json::json!({
                "bos_token": "<|startoftext|>",
                "eos_token": "<|role_end|>",
                "pad_token": "<|endoftext|>",
                "add_bos_token": false,
                "add_eos_token": false
            });
            (tok, cfg)
        }
        ModelFamily::Qwen2
        | ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen36_35B => {
            let special = [
                ("<|im_start|>", 151_644),
                ("<|im_end|>", 151_645),
                ("<|endoftext|>", 151_643),
            ];
            let tok = build_family_bpe_json(&special);
            let cfg = serde_json::json!({
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "add_bos_token": false,
                "add_eos_token": false
            });
            (tok, cfg)
        }
        ModelFamily::Llama | ModelFamily::Mistral | ModelFamily::Mixtral => {
            let special = [
                ("<unk>", 0),
                ("<s>", 1),
                ("</s>", 2),
                ("[INST]", 3),
                ("[/INST]", 4),
            ];
            let tok = build_family_bpe_json(&special);
            let cfg = serde_json::json!({
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "add_bos_token": true,
                "add_eos_token": false
            });
            (tok, cfg)
        }
        ModelFamily::DeepSeekV3 => {
            let special = [
                ("<｜begin of sentence｜>", 0),
                ("<｜end of sentence｜>", 1),
                ("<｜User｜>", 2),
                ("<｜Assistant｜>", 3),
            ];
            let tok = build_family_bpe_json(&special);
            let cfg = serde_json::json!({
                "bos_token": "<｜begin of sentence｜>",
                "eos_token": "<｜end of sentence｜>",
                "add_bos_token": true,
                "add_eos_token": false
            });
            (tok, cfg)
        }
        ModelFamily::Gemma | ModelFamily::Gemma2 => {
            let special = [
                ("<unk>", 0),
                ("<bos>", 1),
                ("<eos>", 2),
                ("<pad>", 3),
                ("<start_of_turn>", 4),
                ("<end_of_turn>", 5),
            ];
            let tok = build_family_unigram_json(&special);
            let cfg = serde_json::json!({
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
                "add_bos_token": true,
                "add_eos_token": false
            });
            (tok, cfg)
        }
    };

    let tok_path = dir.join("tokenizer.json");
    let cfg_path = dir.join("tokenizer_config.json");
    std::fs::write(&tok_path, serde_json::to_string_pretty(&tok_json)?)?;
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&config_json)?)?;
    Ok(())
}

#[test]
fn test_all_12_model_families_tokenizer_round_trip() {
    let test_cases = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Flm multi-family architecture test suite.",
        "Numbers: 12345, 67890, 3.14159, -42",
        "Code: fn main() { println!(\"Flm\"); }",
        "Mixed: 1 + 1 = 2; foo_bar_baz (test)",
    ];

    for &family in &ALL_12_FAMILIES {
        let temp_dir = TempDir::new().expect("create temp dir");
        setup_family_tokenizer_dir(family, temp_dir.path()).expect("setup family tokenizer dir");

        let tok = load_tokenizer_from_dir(temp_dir.path())
            .unwrap_or_else(|e| panic!("Failed to load tokenizer for {family:?}: {e}"));

        assert!(
            tok.vocab_size() >= 256,
            "Vocab size for {family:?} should be >= 256, got {}",
            tok.vocab_size()
        );
        assert!(
            tok.eos_token_id().is_some(),
            "EOS token id must be defined for {family:?}"
        );

        let is_unigram = matches!(family, ModelFamily::Gemma | ModelFamily::Gemma2);

        for case in test_cases {
            // Test without special tokens
            let encoded_no_special = tok
                .encode(case, false)
                .unwrap_or_else(|e| panic!("{family:?} failed to encode {case:?}: {e}"));
            assert!(
                !encoded_no_special.is_empty(),
                "{family:?} produced empty tokens for {case:?}"
            );

            let decoded_no_special = tok
                .decode(&encoded_no_special, false)
                .unwrap_or_else(|e| panic!("{family:?} failed to decode: {e}"));

            if is_unigram {
                assert_eq!(
                    decoded_no_special.trim(),
                    case,
                    "Roundtrip mismatch for {family:?} (Unigram) on {case:?}"
                );
            } else {
                assert_eq!(
                    decoded_no_special, case,
                    "Roundtrip mismatch for {family:?} (BPE) on {case:?}"
                );
            }

            // Test with special tokens (add_special = true)
            let encoded_special = tok
                .encode(case, true)
                .unwrap_or_else(|e| panic!("{family:?} failed to encode (special) {case:?}: {e}"));

            let decoded_skipped = tok
                .decode(&encoded_special, true)
                .unwrap_or_else(|e| panic!("{family:?} failed to decode (skip special): {e}"));

            if is_unigram {
                assert_eq!(
                    decoded_skipped.trim(),
                    case,
                    "Roundtrip (skip_special) mismatch for {family:?} (Unigram) on {case:?}"
                );
            } else {
                assert_eq!(
                    decoded_skipped, case,
                    "Roundtrip (skip_special) mismatch for {family:?} (BPE) on {case:?}"
                );
            }
        }
    }
}
