// verification-level: V5
//! Integration and acceptance tests for `tokenizer.flmtok` precompiled binary format (`L68.A.8`).
//!
//! Tests include:
//! - Bit-identical round-trip encoding and decoding across `corpus_golden.json`
//! - Fast-path Direct-Trie and BPE merge priority queue parity
//! - SHA-256 digest validation and hard error on mismatch (no silent rebuild or fallback)
//! - Directory loader priority: prefers `.flmtok` when present, falls back to `.json` when absent
#![cfg(test)]

mod common;

use std::{fs, path::PathBuf};

use common::{TokenizerFixtureKind, resolve_fixture_dir};
use flm_common::Error;
use flm_tokenizer::{
    BpeTokenizer, DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer, bpe_constants::filenames,
    compile_flmtok_in_dir, compute_source_digest, load_tokenizer_from_dir,
};
use serde::Deserialize;
use tempfile::TempDir;

/// Path to golden test corpus.
const GOLDEN_JSON_REL: &str = "tests/corpus_golden.json";
/// Fallback path to golden test corpus from workspace root.
const GOLDEN_JSON_FALLBACK: &str = "crates/flm-tokenizer/tests/corpus_golden.json";
/// Synthetic corrupted SHA-256 digest for mismatch testing.
const CORRUPTED_DIGEST: [u8; 32] = [0xDE; 32];
/// Error substring expected on digest mismatch.
const DIGEST_MISMATCH_FRAGMENT: &str = "digest mismatch";
/// Expected minimum vocabulary size for the edge0-8b model.
const MIN_EXPECTED_VOCAB: usize = 156_891;
/// Maximum expected footprint for corpus arena trie.
const MAX_CORPUS_ARENA_TRIE_FOOTPRINT_BYTES: usize = 35 * 1024 * 1024;

fn golden_json_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir.join(GOLDEN_JSON_REL);
    if candidate.exists() {
        candidate
    } else {
        PathBuf::from(GOLDEN_JSON_FALLBACK)
    }
}

#[derive(Debug, Deserialize)]
struct GoldenRecord {
    text: String,
    ids: Vec<u32>,
    decoded: String,
    decoded_no_skip: String,
}

fn load_golden_records() -> Result<Vec<GoldenRecord>, String> {
    let path = golden_json_path();
    let content =
        fs::read_to_string(&path).map_err(|e| format!("failed to read golden corpus: {e}"))?;
    serde_json::from_str(&content).map_err(|e| format!("failed to parse golden corpus JSON: {e}"))
}

#[test]
fn test_flmtok_round_trip_golden_parity() {
    if let Some(dir) = resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b) {
        assert!(dir.exists(), "Model directory missing at {}", dir.display());

        // 1. Load baseline tokenizer from JSON
        let tok_json = BpeTokenizer::from_directory(&dir).expect("load json tokenizer");
        assert!(
            tok_json.vocab_size() >= MIN_EXPECTED_VOCAB,
            "Vocab size {} < {MIN_EXPECTED_VOCAB}",
            tok_json.vocab_size()
        );

        let golden = load_golden_records().expect("load golden records");

        // 2. Prepare temp dir and copy companion JSON files
        let temp_dir = TempDir::new().expect("create temp dir");
        for companion in [
            filenames::TOKENIZER_JSON,
            filenames::TOKENIZER_CONFIG_JSON,
            filenames::SPECIAL_TOKENS_MAP_JSON,
        ] {
            let src = dir.join(companion);
            if src.exists() {
                fs::copy(&src, temp_dir.path().join(companion)).expect("copy companion file");
            }
        }

        // 3. Compile .flmtok in temp directory
        let flmtok_path =
            compile_flmtok_in_dir(temp_dir.path()).expect("compile flmtok in temp dir");
        assert!(flmtok_path.is_file(), "flmtok file should exist");
        let file_size = fs::metadata(&flmtok_path).expect("flmtok metadata").len();
        assert!(file_size > 0, "flmtok file must not be empty");

        // 4. Load precompiled .flmtok
        let source_digest = compute_source_digest(temp_dir.path()).expect("compute digest");
        let tok_flmtok = BpeTokenizer::from_flmtok_file(&flmtok_path, Some(source_digest))
            .expect("load flmtok tokenizer");

        // 5. Verify structural parity
        assert_eq!(tok_json.vocab_size(), tok_flmtok.vocab_size());
        assert_eq!(tok_json.eos_token_id(), tok_flmtok.eos_token_id());
        assert_eq!(tok_json.bos_token_id(), tok_flmtok.bos_token_id());
        assert_eq!(tok_json.pad_token_id(), tok_flmtok.pad_token_id());
        assert_eq!(tok_json.token_kinds(), tok_flmtok.token_kinds());
        assert_eq!(
            tok_json.trie().token_count(),
            tok_flmtok.trie().token_count()
        );
        assert!(
            tok_flmtok.arena_trie_footprint_bytes() < MAX_CORPUS_ARENA_TRIE_FOOTPRINT_BYTES,
            "Footprint {} exceeds maximum limit {}",
            tok_flmtok.arena_trie_footprint_bytes(),
            MAX_CORPUS_ARENA_TRIE_FOOTPRINT_BYTES
        );

        // 6. Verify bit-identical encode/decode across all golden corpus records
        let mut scratch = EncodeScratch::new();

        for record in &golden {
            let enc_special_json = tok_json
                .encode(&record.text, true)
                .expect("json enc special");
            let enc_special_flm = tok_flmtok
                .encode(&record.text, true)
                .expect("flm enc special");
            assert_eq!(
                enc_special_json, enc_special_flm,
                "enc special parity failed for {:?}",
                record.text
            );
            assert_eq!(
                enc_special_flm, record.ids,
                "enc special matches golden for {:?}",
                record.text
            );

            let enc_no_special_json = tok_json
                .encode(&record.text, false)
                .expect("json enc no special");
            let enc_no_special_flm = tok_flmtok
                .encode(&record.text, false)
                .expect("flm enc no special");
            assert_eq!(
                enc_no_special_json, enc_no_special_flm,
                "enc no special parity failed for {:?}",
                record.text
            );

            let mut out_tokens = Vec::new();
            tok_flmtok
                .encode_into(
                    &record.text,
                    EncodeOptions::DEFAULT,
                    &mut scratch,
                    &mut out_tokens,
                )
                .expect("encode_into flm");
            assert_eq!(
                out_tokens, record.ids,
                "encode_into matches golden for {:?}",
                record.text
            );

            let dec_skip_json = tok_json.decode(&record.ids, true).expect("json dec skip");
            let dec_skip_flm = tok_flmtok.decode(&record.ids, true).expect("flm dec skip");
            assert_eq!(
                dec_skip_json, dec_skip_flm,
                "dec skip parity failed for {:?}",
                record.text
            );
            assert_eq!(
                dec_skip_flm, record.decoded,
                "dec skip matches golden for {:?}",
                record.text
            );

            let dec_noskip_json = tok_json
                .decode(&record.ids, false)
                .expect("json dec noskip");
            let dec_noskip_flm = tok_flmtok
                .decode(&record.ids, false)
                .expect("flm dec noskip");
            assert_eq!(
                dec_noskip_json, dec_noskip_flm,
                "dec noskip parity failed for {:?}",
                record.text
            );
            assert_eq!(
                dec_noskip_flm, record.decoded_no_skip,
                "dec noskip matches golden for {:?}",
                record.text
            );

            let mut out_bytes = Vec::new();
            tok_flmtok
                .decode_into(&record.ids, DecodeOptions::DEFAULT, &mut out_bytes)
                .expect("decode_into flm");
            let dec_into_str = String::from_utf8_lossy(&out_bytes);
            assert_eq!(
                dec_into_str, record.decoded,
                "decode_into matches golden for {:?}",
                record.text
            );
        }
    }
}

#[test]
fn test_flmtok_digest_mismatch_hard_error() {
    let dir = resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b)
        .or_else(|| resolve_fixture_dir(TokenizerFixtureKind::FlmTiny))
        .expect("flm-tiny fixture");
    let temp_dir = TempDir::new().expect("create temp dir");
    fs::copy(
        dir.join(filenames::TOKENIZER_JSON),
        temp_dir.path().join(filenames::TOKENIZER_JSON),
    )
    .expect("copy tokenizer.json");

    let flmtok_path = compile_flmtok_in_dir(temp_dir.path()).expect("compile flmtok");

    // Intentionally mismatch digest
    let res = BpeTokenizer::from_flmtok_file(&flmtok_path, Some(CORRUPTED_DIGEST));
    match res {
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains(DIGEST_MISMATCH_FRAGMENT),
                "Error message '{msg}' should mention '{DIGEST_MISMATCH_FRAGMENT}'"
            );
        }
        other => panic!("Expected Error::Config on digest mismatch, got {other:?}"),
    }
}

#[test]
fn test_flmtok_directory_loader_prefers_flmtok_and_fails_on_tamper() {
    let (dir, min_vocab) = match resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b) {
        Some(d) => (d, MIN_EXPECTED_VOCAB),
        None => (
            resolve_fixture_dir(TokenizerFixtureKind::FlmTiny).expect("flm-tiny fixture"),
            256,
        ),
    };
    let temp_dir = TempDir::new().expect("create temp dir");
    for companion in [
        filenames::TOKENIZER_JSON,
        filenames::TOKENIZER_CONFIG_JSON,
        filenames::SPECIAL_TOKENS_MAP_JSON,
    ] {
        let src = dir.join(companion);
        if src.exists() {
            fs::copy(&src, temp_dir.path().join(companion)).expect("copy companion file");
        }
    }

    compile_flmtok_in_dir(temp_dir.path()).expect("compile flmtok");

    // Loading from directory should succeed and prefer .flmtok
    let loaded = load_tokenizer_from_dir(temp_dir.path()).expect("load tokenizer from dir");
    assert!(loaded.vocab_size() >= min_vocab);

    // Tamper with tokenizer.json
    let tok_json_path = temp_dir.path().join(filenames::TOKENIZER_JSON);
    let mut content = fs::read_to_string(&tok_json_path).expect("read tokenizer.json");
    content.push(' ');
    fs::write(&tok_json_path, content).expect("tamper tokenizer.json");

    // Now load_tokenizer_from_dir MUST fail with a hard digest mismatch error (no silent fallback or rebuild!)
    let tamper_res = load_tokenizer_from_dir(temp_dir.path());
    match tamper_res {
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains(DIGEST_MISMATCH_FRAGMENT),
                "Error message '{msg}' should mention '{DIGEST_MISMATCH_FRAGMENT}'"
            );
        }
        other => panic!("Expected Error::Config on tampered JSON companion, got {other:?}"),
    }
}

#[test]
fn test_flmtok_directory_loader_fallback_when_flmtok_absent() {
    let (dir, min_vocab) = match resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b) {
        Some(d) => (d, MIN_EXPECTED_VOCAB),
        None => (
            resolve_fixture_dir(TokenizerFixtureKind::FlmTiny).expect("flm-tiny fixture"),
            256,
        ),
    };
    let temp_dir = TempDir::new().expect("create temp dir");
    for companion in [
        filenames::TOKENIZER_JSON,
        filenames::TOKENIZER_CONFIG_JSON,
        filenames::SPECIAL_TOKENS_MAP_JSON,
    ] {
        let src = dir.join(companion);
        if src.exists() {
            fs::copy(&src, temp_dir.path().join(companion)).expect("copy companion file");
        }
    }

    // No .flmtok compiled: must fall back cleanly to tokenizer.json
    let loaded =
        load_tokenizer_from_dir(temp_dir.path()).expect("load tokenizer from dir fallback");
    assert!(loaded.vocab_size() >= min_vocab);
}
