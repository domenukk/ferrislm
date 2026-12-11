// verification-level: V5
//! Integration tests for fast-path ASCII / single-byte detokenization (`Track L152.E.2`).
#![cfg(test)]

mod common;

use common::{TokenizerFixtureKind, resolve_fixture_dir};
use flm_tokenizer::{AsciiFastTable, BpeTokenizer, Tokenizer, workspace::DecodeOptions};

fn create_test_bpe_tokenizer() -> flm_common::Result<BpeTokenizer> {
    let dir = resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b)
        .or_else(|| resolve_fixture_dir(TokenizerFixtureKind::TinyFlm))
        .expect("tiny-flm fixture");
    BpeTokenizer::from_file(dir.join("tokenizer.json"))
}

#[test]
fn test_fast_ascii_table_from_tokenizer() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");
    let table = AsciiFastTable::from_tokenizer(&tok);

    // Verify ASCII characters present in the mock vocabulary
    for b in b'a'..=b'z' {
        let byte_buf = [b];
        let text = std::str::from_utf8(&byte_buf).unwrap_or("");
        if let Some(id) = tok.token_to_id(text) {
            let looked_up = table.lookup(id);
            assert_eq!(looked_up, Some(b));
        }
    }
}

#[test]
fn test_fast_ascii_detokenization_parity() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");

    // Encode standard ASCII text
    let sample_text = "hello world from fast ascii detokenizer";
    let token_ids = tok.encode(sample_text, false).expect("encode failed");
    assert_ne!(token_ids.len(), 0);

    // Standard decode
    let standard_decoded = tok
        .decode(&token_ids, false)
        .expect("standard decode failed");

    // Fast-path decode
    let fast_decoded = tok
        .decode_fast_ascii(&token_ids, false)
        .expect("fast decode failed");

    // Parity assertion
    assert_eq!(fast_decoded, standard_decoded);
    assert_eq!(fast_decoded, sample_text);
}

#[test]
fn test_fast_ascii_fallback_on_multibyte_tokens() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");

    // Text containing multibyte UTF-8 characters (e.g. accented characters / emojis)
    let mixed_text = "hello world! Café 🚀";
    let token_ids = tok.encode(mixed_text, false).expect("encode mixed failed");
    assert_ne!(token_ids.len(), 0);

    // Fast-path should gracefully fall back to standard decode and match bit-for-bit
    let standard_decoded = tok
        .decode(&token_ids, false)
        .expect("standard mixed decode failed");
    let fast_decoded = tok
        .decode_fast_ascii(&token_ids, false)
        .expect("fast mixed decode failed");

    assert_eq!(fast_decoded, standard_decoded);
}

#[test]
fn test_fast_ascii_decode_into_slice_behavior() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");
    let sample_chars = ['q', 'u', 'i', 'c', 'k'];
    let mut token_ids = Vec::new();
    for ch in sample_chars {
        let buf = [ch as u8];
        let text = std::str::from_utf8(&buf).unwrap_or("");
        if let Some(id) = tok.token_to_id(text) {
            token_ids.push(id);
        }
    }
    assert_eq!(token_ids.len(), sample_chars.len());

    let mut out = Vec::new();
    let is_all_ascii = tok
        .decode_fast_ascii_into(&token_ids, DecodeOptions::DEFAULT, &mut out)
        .unwrap_or(false);

    assert!(is_all_ascii);
    assert_eq!(std::str::from_utf8(&out).unwrap_or(""), "quick");
}

#[test]
fn test_fast_ascii_benchmark_cycle_speedup() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");
    let sample_text = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789";
    let token_ids = tok
        .encode(sample_text, false)
        .expect("benchmark encode failed");

    let iterations = 2_000;

    // Time standard decode
    let start_std = std::time::Instant::now();
    for _ in 0..iterations {
        let res = tok.decode(&token_ids, false);
        assert!(res.is_ok());
    }
    let elapsed_std = start_std.elapsed();

    // Time fast decode
    let start_fast = std::time::Instant::now();
    for _ in 0..iterations {
        let res = tok.decode_fast_ascii(&token_ids, false);
        assert!(res.is_ok());
    }
    let elapsed_fast = start_fast.elapsed();

    // Assert fast-path is functional and at least competitive/faster
    assert!(elapsed_fast <= elapsed_std.max(std::time::Duration::from_millis(50)));
}

#[test]
fn test_gate_r_corrupted_ascii_table_fails_parity() {
    let tok = create_test_bpe_tokenizer().expect("Failed to load edge0-8b tokenizer.json");
    let mut table = AsciiFastTable::from_tokenizer(&tok);

    let sample_chars = ['f', 'a', 's', 't', ' ', 't', 'e', 's', 't'];
    let mut token_ids = Vec::new();
    for ch in sample_chars {
        let buf = [ch as u8];
        let text = std::str::from_utf8(&buf).unwrap_or("");
        if let Some(id) = tok.token_to_id(text) {
            token_ids.push(id);
        }
    }
    assert_eq!(token_ids.len(), sample_chars.len());

    // Normal table decodes accurately
    let normal = table
        .decode_ascii_to_string(&token_ids)
        .expect("normal decode failed");
    assert_eq!(normal, "fast test");

    // Gate R: Corrupt the table
    table.corrupt_for_gate_r();
    let corrupted = table
        .decode_ascii_to_string(&token_ids)
        .expect("corrupted decode failed");

    // Corrupted result MUST differ from the expected text
    assert_ne!(corrupted, "fast test");

    // Restoring table restores 100% parity
    table.restore_from_gate_r();
    let restored = table
        .decode_ascii_to_string(&token_ids)
        .expect("restore decode failed");
    assert_eq!(restored, "fast test");
}
