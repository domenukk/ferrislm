// verification-level: V1
//! Acceptance test suite for L68.A.5: Typed loader for `tokenizer.json` and pre-tokenizer registry.
//!
//! Verifies:
//! 1. Every pre-tokenizer splitter satisfies `concat(split(s)) == s` under deterministic seeded fuzzing.
//! 2. Llama-3 1..=3 digit grouping behavior vs Cl100k (single-digit) and GPT-2 (full digit run).
//! 3. Typed schema deserialization produces `Error::Config` naming unknown variants for
//!    `model`, `pre_tokenizer`, `normalizer`, `decoder`, and `post_processor`.
//! 4. Unlisted pre-tokenizer regex patterns fail to load with `Error::Config` printing the exact regex.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Error;
use flm_tokenizer::{BpeTokenizer, PreTokenizerKind, Tokenizer, TokenizerJson};
use serde_json::json;

const FUZZ_SEED: u64 = 0xFEFD_A5A5_1234_5678;
const FUZZ_ROUNDS: usize = 20_000;
const MAX_SAMPLE_CHARS: usize = 12;

const UNKNOWN_MODEL_TAG: &str = "CustomFancyTransformerModel";
const UNKNOWN_PRE_TOKENIZER_TAG: &str = "SuperSplitterPreTok";
const UNKNOWN_NORMALIZER_TAG: &str = "HyperNormalizer3000";
const UNKNOWN_DECODER_TAG: &str = "QuantumDecoder";
const UNKNOWN_POST_PROCESSOR_TAG: &str = "ExoticPostProcessor";
const UNLISTED_REGEX_PATTERN: &str = r"[a-z0-9_]{42,99}\b(?<invalid>test)";

const DIGIT_SAMPLE_1234: &str = "1234";
const DIGIT_SAMPLE_12345: &str = "12345";
const DIGIT_SAMPLE_123456: &str = "123456";
const DIGIT_SAMPLE_1234567: &str = "1234567";
const IP_ADDRESS_SAMPLE: &str = "IPv4 192.168.1.100";
const ORDER_SAMPLE: &str = "Order #9876543210 total $1299.99";

const ALL_PRE_TOKENIZER_KINDS: [PreTokenizerKind; 5] = [
    PreTokenizerKind::Cl100k,
    PreTokenizerKind::Llama3,
    PreTokenizerKind::Gpt2,
    PreTokenizerKind::DeepSeekV3,
    PreTokenizerKind::Metaspace,
];

const CORPUS_FRAGMENTS: [&str; 28] = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "Don't you'll they'd we've it's I'm couldn't",
    "DON'T YOU'LL THEY'D WE'VE IT'S I'M COULDN'T",
    "don’t you’ll they’d we’ve it’s I’m",
    "1234567890 007 3.1415926535",
    "    \t\t\n\r\n   \n\t",
    "fn main() -> Result<(), Box<dyn std::error::Error>> {",
    "let mut map = HashMap::new(); map.insert(\"key\", 42);",
    "こんにちは世界！日本語のテストです。",
    "你好，世界！这是中文分词测试。",
    "안녕하세요 세상! 한국어 테스트입니다.",
    "مرحبا بالعالم! هذا اختبار باللغة العربية.",
    "🔥🚀🎉🦀✨👩‍💻🧑🏽‍🚀",
    "foo-bar_baz.qux@example.com",
    "https://example.com/api/v1/resource?query=test#frag",
    "/* multi-line\n * comment\n */\n",
    "// single line comment\n",
    "<<<===>>> !== === && || ??",
    "a",
    " ",
    "\n",
    "1",
    "'",
    "  spaced  words  with   uneven    gaps  ",
    "!@#$%^&*()_+-=[]{}|;':\",./<>?",
    "   \x0b\x0c  trailing_ws_before_non_space",
    " ...\r\n\r\n next",
];

/// Deterministic adversarial straddle cases around 32-byte and 64-byte SIMD block boundaries
/// (offsets 31, 32, 33, 63, 64, 65).
fn boundary_straddle_cases() -> Vec<String> {
    let mut cases = Vec::new();
    let tokens_to_straddle = [
        "word",
        " word",
        "'ll",
        "'ve",
        "'re",
        "'s",
        "'t",
        "'d",
        "'m",
        "’ll",
        "’s",
        "1234567",
        " 12345",
        "   next",
        "  \r\nnext",
        " ...!\n\nafter",
        "Grüße",
    ];
    for &pad_len in &[29usize, 30, 31, 32, 33, 61, 62, 63, 64, 65] {
        let prefix = "a".repeat(pad_len);
        for &straddle in &tokens_to_straddle {
            cases.push(format!("{prefix}{straddle} tail_token 98765"));
            cases.push(format!("{prefix} {straddle}  tail"));
        }
    }
    cases
}

fn build_random_string(rng: &mut RomuDuoJrRand, max_len: usize) -> String {
    let mut out = String::new();
    let num_parts = (usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % max_len).max(1);
    for _ in 0..num_parts {
        let choice =
            usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % (CORPUS_FRAGMENTS.len() + 4);
        if let Some(&frag) = CORPUS_FRAGMENTS.get(choice) {
            out.push_str(frag);
        } else {
            match choice - CORPUS_FRAGMENTS.len() {
                0 => {
                    let digit = b'0' + u8::try_from(rng.next() % 10).unwrap_or(1);
                    out.push(digit as char);
                }
                1 => {
                    let letter = b'a' + u8::try_from(rng.next() % 26).unwrap_or(1);
                    out.push(letter as char);
                }
                2 => {
                    let space_chars = [' ', '\t', '\n', '\r'];
                    let idx =
                        usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % space_chars.len();
                    if let Some(&s) = space_chars.get(idx) {
                        out.push(s);
                    }
                }
                _ => {
                    let syms = ['\'', '"', '.', ',', ';', ':', '-', '_', '/', '\\'];
                    let idx = usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % syms.len();
                    if let Some(&s) = syms.get(idx) {
                        out.push(s);
                    }
                }
            }
        }
    }
    out
}

fn assert_simd_matches_scalar_and_concat(kind: PreTokenizerKind, sample: &str, context: &str) {
    let simd_tokens: Vec<&str> = kind.pre_tokens(sample).collect();
    let scalar_tokens: Vec<&str> = kind.pre_tokens_scalar(sample).collect();
    assert_eq!(
        simd_tokens, scalar_tokens,
        "Pre-tokenizer {kind:?} SIMD diverged from scalar ({context}) on input: {sample:?}"
    );
    let reconstructed = simd_tokens.concat();
    assert_eq!(
        reconstructed, sample,
        "Pre-tokenizer {kind:?} violated concat(split(s)) == s ({context}) on sample: {sample:?}"
    );
    for (idx, &tok) in simd_tokens.iter().enumerate() {
        assert!(
            !tok.is_empty(),
            "Pre-tokenizer {kind:?} emitted empty token at index {idx} ({context}) for sample: {sample:?}"
        );
    }
}

#[test]
fn test_pre_tokenizer_concat_identity_corpus() {
    for &sample in &CORPUS_FRAGMENTS {
        for &kind in &ALL_PRE_TOKENIZER_KINDS {
            assert_simd_matches_scalar_and_concat(kind, sample, "corpus");
        }
    }
    for case in boundary_straddle_cases() {
        for &kind in &ALL_PRE_TOKENIZER_KINDS {
            assert_simd_matches_scalar_and_concat(kind, &case, "boundary_straddle");
        }
    }
}

#[test]
fn test_pre_tokenizer_concat_identity_fuzz() {
    let mut rng = RomuDuoJrRand::with_seed(FUZZ_SEED);

    for round in 0..FUZZ_ROUNDS {
        let text = build_random_string(&mut rng, MAX_SAMPLE_CHARS);
        for &kind in &ALL_PRE_TOKENIZER_KINDS {
            assert_simd_matches_scalar_and_concat(kind, &text, "seeded_fuzz_20k");
        }
        assert!(round < FUZZ_ROUNDS);
    }
}

#[test]
fn test_llama3_digit_grouping_golden() {
    // Llama-3 groups digits into 1..=3 clusters: \p{N}{1,3}
    let tokens_1234: Vec<&str> = PreTokenizerKind::Llama3
        .pre_tokens(DIGIT_SAMPLE_1234)
        .collect();
    assert_eq!(tokens_1234, vec!["123", "4"]);

    let tokens_12345: Vec<&str> = PreTokenizerKind::Llama3
        .pre_tokens(DIGIT_SAMPLE_12345)
        .collect();
    assert_eq!(tokens_12345, vec!["123", "45"]);

    let tokens_123456: Vec<&str> = PreTokenizerKind::Llama3
        .pre_tokens(DIGIT_SAMPLE_123456)
        .collect();
    assert_eq!(tokens_123456, vec!["123", "456"]);

    let tokens_1234567: Vec<&str> = PreTokenizerKind::Llama3
        .pre_tokens(DIGIT_SAMPLE_1234567)
        .collect();
    assert_eq!(tokens_1234567, vec!["123", "456", "7"]);

    // Contrast with Cl100k which isolates EVERY single digit
    let cl100k_1234: Vec<&str> = PreTokenizerKind::Cl100k
        .pre_tokens(DIGIT_SAMPLE_1234)
        .collect();
    assert_eq!(cl100k_1234, vec!["1", "2", "3", "4"]);

    // Contrast with GPT-2 which collects whole digit runs
    let gpt2_1234: Vec<&str> = PreTokenizerKind::Gpt2
        .pre_tokens(DIGIT_SAMPLE_1234)
        .collect();
    assert_eq!(gpt2_1234, vec!["1234"]);

    // DeepSeekV3 also uses \p{N}{1,3}
    let deepseek_1234: Vec<&str> = PreTokenizerKind::DeepSeekV3
        .pre_tokens(DIGIT_SAMPLE_1234)
        .collect();
    assert_eq!(deepseek_1234, vec!["123", "4"]);

    // Complex IP address sample
    let llama3_ip: Vec<&str> = PreTokenizerKind::Llama3
        .pre_tokens(IP_ADDRESS_SAMPLE)
        .collect();
    assert_eq!(
        llama3_ip,
        vec!["IPv", "4", " ", "192", ".", "168", ".", "1", ".", "100"]
    );

    let cl100k_ip: Vec<&str> = PreTokenizerKind::Cl100k
        .pre_tokens(IP_ADDRESS_SAMPLE)
        .collect();
    assert_eq!(
        cl100k_ip,
        vec![
            "IPv", "4", " ", "1", "9", "2", ".", "1", "6", "8", ".", "1", ".", "1", "0", "0"
        ]
    );

    // Order with prices
    let llama3_order: Vec<&str> = PreTokenizerKind::Llama3.pre_tokens(ORDER_SAMPLE).collect();
    assert_eq!(
        llama3_order,
        vec![
            "Order", " #", "987", "654", "321", "0", " total", " $", "129", "9", ".", "99"
        ]
    );
}

#[test]
fn test_typed_loader_unknown_model_type_fails() {
    let raw = json!({
        "model": {
            "type": UNKNOWN_MODEL_TAG,
            "vocab": { "a": 0 }
        }
    });
    let err = TokenizerJson::from_value(&raw).expect_err("Unknown model type must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNKNOWN_MODEL_TAG),
                "Error message must contain unknown model tag '{UNKNOWN_MODEL_TAG}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_typed_loader_unknown_pre_tokenizer_type_fails() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "pre_tokenizer": {
            "type": UNKNOWN_PRE_TOKENIZER_TAG
        }
    });
    let err = TokenizerJson::from_value(&raw).expect_err("Unknown pre_tokenizer type must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNKNOWN_PRE_TOKENIZER_TAG),
                "Error message must contain unknown pre_tokenizer tag '{UNKNOWN_PRE_TOKENIZER_TAG}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_typed_loader_unknown_normalizer_type_fails() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "normalizer": {
            "type": UNKNOWN_NORMALIZER_TAG
        }
    });
    let err = TokenizerJson::from_value(&raw).expect_err("Unknown normalizer type must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNKNOWN_NORMALIZER_TAG),
                "Error message must contain unknown normalizer tag '{UNKNOWN_NORMALIZER_TAG}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_typed_loader_unknown_decoder_type_fails() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "decoder": {
            "type": UNKNOWN_DECODER_TAG
        }
    });
    let err = TokenizerJson::from_value(&raw).expect_err("Unknown decoder type must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNKNOWN_DECODER_TAG),
                "Error message must contain unknown decoder tag '{UNKNOWN_DECODER_TAG}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_typed_loader_unknown_post_processor_type_fails() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "post_processor": {
            "type": UNKNOWN_POST_PROCESSOR_TAG
        }
    });
    let err = TokenizerJson::from_value(&raw).expect_err("Unknown post_processor type must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNKNOWN_POST_PROCESSOR_TAG),
                "Error message must contain unknown post_processor tag '{UNKNOWN_POST_PROCESSOR_TAG}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_typed_loader_missing_mandatory_fields_fails_naming_key() {
    let missing_merges = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 } }
    });
    let err = TokenizerJson::from_value(&missing_merges)
        .expect_err("Missing mandatory 'merges' in BPE model must fail");
    match err {
        Error::Config(msg) => assert!(msg.contains("merges"), "must name 'merges': {msg}"),
        other => panic!("Expected Error::Config, got: {other:?}"),
    }

    let missing_charsmap = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "normalizer": { "type": "Precompiled" }
    });
    let err_norm = TokenizerJson::from_value(&missing_charsmap)
        .expect_err("Missing mandatory 'precompiled_charsmap' must fail");
    match err_norm {
        Error::Config(msg) => assert!(
            msg.contains("precompiled_charsmap"),
            "must name 'precompiled_charsmap': {msg}"
        ),
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_unlisted_pre_tokenizer_regex_fails_with_printed_regex() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {
                "Regex": UNLISTED_REGEX_PATTERN
            }
        }
    });
    let parsed = TokenizerJson::from_value(&raw).expect("Schema structure itself is valid");
    let err = parsed
        .pre_tokenizer_kind()
        .expect_err("Unlisted regex must fail pre_tokenizer_kind resolution");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNLISTED_REGEX_PATTERN),
                "Error message must contain unlisted regex '{UNLISTED_REGEX_PATTERN}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }

    // Direct BpeTokenizer::from_json also rejects the unlisted regex
    let bpe_err =
        BpeTokenizer::from_json(&raw).expect_err("BpeTokenizer must reject unlisted regex");
    match bpe_err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNLISTED_REGEX_PATTERN),
                "BpeTokenizer error must contain unlisted regex '{UNLISTED_REGEX_PATTERN}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_unlisted_pre_tokenizer_regex_in_sequence_fails() {
    let raw = json!({
        "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": UNLISTED_REGEX_PATTERN
                    }
                }
            ]
        }
    });
    let parsed = TokenizerJson::from_value(&raw).expect("Schema structure is valid");
    let err = parsed
        .pre_tokenizer_kind()
        .expect_err("Unlisted regex in Sequence must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains(UNLISTED_REGEX_PATTERN),
                "Error message must contain unlisted regex '{UNLISTED_REGEX_PATTERN}': {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}

#[test]
fn test_registered_regexes_resolve_correctly() {
    // Cl100k standard pattern
    let cl100k_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
    assert_eq!(
        PreTokenizerKind::from_regex(cl100k_regex).expect("Cl100k regex must resolve"),
        PreTokenizerKind::Cl100k
    );

    // Llama-3 pattern
    let llama3_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
    assert_eq!(
        PreTokenizerKind::from_regex(llama3_regex).expect("Llama3 regex must resolve"),
        PreTokenizerKind::Llama3
    );

    // GPT-2 pattern
    let gpt2_regex = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    assert_eq!(
        PreTokenizerKind::from_regex(gpt2_regex).expect("Gpt2 regex must resolve"),
        PreTokenizerKind::Gpt2
    );

    // DeepSeek-V3 pattern
    let ds_regex = r"[\r\n\s]+|[^\r\n\s\p{L}\p{N}]+|\p{N}{1,3}|\p{L}+";
    assert_eq!(
        PreTokenizerKind::from_regex(ds_regex).expect("DeepSeekV3 regex must resolve"),
        PreTokenizerKind::DeepSeekV3
    );

    // Metaspace pattern
    assert_eq!(
        PreTokenizerKind::from_regex("Metaspace").expect("Metaspace must resolve"),
        PreTokenizerKind::Metaspace
    );
}

#[test]
fn test_bpe_tokenizer_pre_tokenizer_kind_integration() {
    let llama3_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
    let json_llama3 = json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "123": 1,
                "4": 2,
                "<|endoftext|>": 3
            },
            "merges": []
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {
                "Regex": llama3_regex
            }
        },
        "added_tokens": [
            { "id": 3, "content": "<|endoftext|>", "special": true }
        ]
    });

    let tok = BpeTokenizer::from_json(&json_llama3).expect("Valid Llama-3 BPE must load");
    assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Llama3);

    // Encode "1234" with Llama3 tokenizer vs Cl100k tokenizer
    let encoded_llama3 = tok.encode("1234", false).expect("encode succeeds");
    // "123" is token 1, "4" is token 2
    assert_eq!(encoded_llama3, vec![1, 2]);

    // Same vocabulary but with Cl100k pre_tokenizer splits "1", "2", "3", "4"
    let tok_cl100k = tok.with_pre_tokenizer_kind(PreTokenizerKind::Cl100k);
    assert_eq!(tok_cl100k.pre_tokenizer_kind(), PreTokenizerKind::Cl100k);
}
