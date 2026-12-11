// verification-level: V5
//! Acceptance test for `L143.D.1`: `WordPiece` and BERT end-to-end tokenization parity.
//!
//! Verifies:
//! 1. Parity against Hugging Face `tokenizers` `WordPiece` goldens across ASCII, accents, CJK,
//!    out-of-vocabulary, and words exceeding `max_input_chars_per_word` (100).
//! 2. Round-trip decoding parity with `skip_special = true` and `skip_special = false`.
//! 3. GGUF embedded tokenizer selection when `tokenizer.ggml.model == "bert"`.
//! 4. Gate R: skipping accent stripping in `WordPiece` normalizer fails goldens.
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf};

use flm_tokenizer::{
    Tokenizer,
    wordpiece::{
        GGUF_KEY_TOKENIZER_MODEL, GGUF_KEY_TOKENIZER_TOKENS, WordPieceConfig, WordPieceTokenizer,
    },
};
use serde::Deserialize;

fn build_test_gguf_v3_bytes(model: &str, tokens: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // Version 3
    out.extend_from_slice(&0u64.to_le_bytes()); // Tensor count 0
    out.extend_from_slice(&2u64.to_le_bytes()); // Metadata KV count 2

    // KV 1: tokenizer.ggml.model = "bert"
    let key1 = GGUF_KEY_TOKENIZER_MODEL.as_bytes();
    out.extend_from_slice(&(key1.len() as u64).to_le_bytes());
    out.extend_from_slice(key1);
    out.extend_from_slice(&8u32.to_le_bytes()); // String type 8
    let val1 = model.as_bytes();
    out.extend_from_slice(&(val1.len() as u64).to_le_bytes());
    out.extend_from_slice(val1);

    // KV 2: tokenizer.ggml.tokens = [tokens...]
    let key2 = GGUF_KEY_TOKENIZER_TOKENS.as_bytes();
    out.extend_from_slice(&(key2.len() as u64).to_le_bytes());
    out.extend_from_slice(key2);
    out.extend_from_slice(&9u32.to_le_bytes()); // Array type 9
    out.extend_from_slice(&8u32.to_le_bytes()); // Array elem_type String = 8
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for tok in tokens {
        let b = tok.as_bytes();
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
        out.extend_from_slice(b);
    }

    out
}

#[derive(Debug, Deserialize)]
struct GoldenFile {
    vocab: HashMap<String, u32>,
    records: Vec<GoldenRecord>,
}

#[derive(Debug, Deserialize)]
struct GoldenRecord {
    text: String,
    tokens_special: Vec<String>,
    ids_special: Vec<u32>,
    tokens_plain: Vec<String>,
    ids_plain: Vec<u32>,
    decoded: String,
    decoded_no_skip: String,
}

fn load_golden_file() -> Result<GoldenFile, Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let golden_path = manifest_dir.join("tests/corpus_wordpiece_golden.json");
    assert!(
        golden_path.exists(),
        "Golden file not found at {}",
        golden_path.display()
    );
    let content = std::fs::read_to_string(&golden_path)?;
    let parsed = serde_json::from_str(&content)?;
    Ok(parsed)
}

#[test]
fn test_l143_wordpiece_matches_hf_goldens_all_cases() {
    let golden = load_golden_file().expect("load golden file");
    let tokenizer =
        WordPieceTokenizer::from_vocab_and_config(golden.vocab.clone(), WordPieceConfig::default())
            .expect("build tokenizer from golden vocab");

    assert_eq!(tokenizer.vocab_size(), golden.vocab.len());

    for (idx, record) in golden.records.iter().enumerate() {
        // 1. Verify encoding with special tokens ([CLS] ... [SEP])
        let encoded_special = tokenizer
            .encode(&record.text, true)
            .unwrap_or_else(|e| panic!("record {idx} encode(true) failed: {e}"));
        assert_eq!(
            encoded_special, record.ids_special,
            "Record {idx} ('{}') ids_special mismatch!\nGot:      {:?}\nExpected: {:?}",
            record.text, encoded_special, record.ids_special
        );

        // 2. Verify encoding without special tokens
        let encoded_plain = tokenizer
            .encode(&record.text, false)
            .unwrap_or_else(|e| panic!("record {idx} encode(false) failed: {e}"));
        assert_eq!(
            encoded_plain, record.ids_plain,
            "Record {idx} ('{}') ids_plain mismatch!\nGot:      {:?}\nExpected: {:?}",
            record.text, encoded_plain, record.ids_plain
        );

        // 3. Verify decoding with skip_special = true
        let decoded = tokenizer
            .decode(&record.ids_special, true)
            .unwrap_or_else(|e| panic!("record {idx} decode(true) failed: {e}"));
        assert_eq!(
            decoded, record.decoded,
            "Record {idx} ('{}') decoded text mismatch!\nGot:      {:?}\nExpected: {:?}",
            record.text, decoded, record.decoded
        );

        // 4. Verify decoding without skipping special tokens
        let decoded_no_skip = tokenizer
            .decode(&record.ids_special, false)
            .unwrap_or_else(|e| panic!("record {idx} decode(false) failed: {e}"));
        assert_eq!(
            decoded_no_skip, record.decoded_no_skip,
            "Record {idx} ('{}') decoded_no_skip mismatch!\nGot:      {:?}\nExpected: {:?}",
            record.text, decoded_no_skip, record.decoded_no_skip
        );

        // 5. Verify token string vector counts match ID vector counts
        assert_eq!(encoded_special.len(), record.tokens_special.len());
        assert_eq!(encoded_plain.len(), record.tokens_plain.len());
    }
}

#[test]
fn test_l143_wordpiece_gguf_loading_and_tokenization() {
    let golden = load_golden_file().expect("load golden file");

    // Invert vocab map to ordered token vector for GGUF
    let mut tokens = vec![String::new(); golden.vocab.len()];
    for (tok, &id) in &golden.vocab {
        tokens[id as usize] = tok.clone();
    }

    let gguf_bytes = build_test_gguf_v3_bytes("bert", &tokens);

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let gguf_path = temp_dir.path().join("model.gguf");
    std::fs::write(&gguf_path, &gguf_bytes).expect("write gguf file");

    let loaded = flm_tokenizer::load_tokenizer_from_file(&gguf_path)
        .expect("load WordPieceTokenizer from gguf file");

    assert_eq!(loaded.vocab_size(), golden.vocab.len());

    let test_sentence = "Hello, world!";
    let ids = loaded
        .encode(test_sentence, true)
        .expect("encode via GGUF loaded tokenizer");
    assert_eq!(ids, vec![2, 5, 37, 6, 43, 3]);
}

#[test]
fn test_l143_wordpiece_tokenizer_json_roundtrip() {
    let golden = load_golden_file().expect("load golden file");

    let json_val = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": golden.vocab
        },
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": true,
            "lowercase": true
        }
    });

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let json_path = temp_dir.path().join("tokenizer.json");
    std::fs::write(&json_path, json_val.to_string()).expect("write tokenizer.json");

    let loaded = flm_tokenizer::load_tokenizer_from_dir(temp_dir.path())
        .expect("load WordPieceTokenizer from dir");

    let ids = loaded
        .encode("Hello, world!", true)
        .expect("encode with loaded tokenizer");
    assert_eq!(ids, vec![2, 5, 37, 6, 43, 3]);
}

#[test]
fn test_l143_gate_r_skip_accent_stripping_fails_goldens() {
    let golden = load_golden_file().expect("load golden file");

    let normal_tok =
        WordPieceTokenizer::from_vocab_and_config(golden.vocab, WordPieceConfig::default())
            .expect("build normal tokenizer");

    // WordPiece tokenizer with accent stripping disabled (Gate R mutation)
    let mutated_tok = normal_tok.clone().with_strip_accents(false);

    let accented_sentence = "café, résumé, naïve, über, façade, piñata.";
    let normal_ids = normal_tok
        .encode(accented_sentence, false)
        .expect("encode normal");
    let mutated_ids = mutated_tok
        .encode(accented_sentence, false)
        .expect("encode mutated");

    // Normal tokenization stripped accents: "café" -> "cafe", matching golden vocab IDs
    assert_ne!(
        normal_ids, mutated_ids,
        "Gate R verification failed: skipping accent stripping must change output token IDs"
    );

    // Specifically, without accent stripping, words with accents cannot match the unaccented
    // vocabulary entries and fallback to the [UNK] token (id 1)
    let unk_id = normal_tok.unk_token_id();
    assert!(
        mutated_ids.contains(&unk_id),
        "Mutated token sequence must contain [UNK] ({unk_id}) when accents are unstripped; got: {mutated_ids:?}"
    );
    assert!(
        !normal_ids.contains(&unk_id),
        "Normal token sequence must not contain [UNK]; got: {normal_ids:?}"
    );
}
