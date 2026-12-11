// verification-level: V1
//! Differential fuzzing of Trie-accelerated Unigram Viterbi DP against naive `HashMap`
//! substring-probing reference, Gemma `\u{2581}` / `\u{2581}` prose round-trip testing,
//! and typed normalizer validation.
#![cfg(test)]

use std::collections::{HashMap, hash_map::Entry};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Error;
use flm_tokenizer::{
    EncodeOptions, Normalizer, Tokenizer,
    unigram::{ASCII_SPACE_CHAR, SPIECE_UNDERLINE, UnigramTokenizer, VocabEntry},
};
use serde_json::json;

/// Reference naive Viterbi dynamic programming using `HashMap<String, (u32, f64)>` substring probing.
///
/// For each byte index `start`, probes all slices `text[start..start + len]` up to `max_piece_len`.
fn reference_viterbi_hashmap(
    text: &str,
    vocab: &HashMap<String, (u32, f64)>,
    max_piece_len: usize,
) -> Option<Vec<u32>> {
    if text.is_empty() {
        return Some(Vec::new());
    }

    let n = text.len();
    let mut dp_score = vec![-f64::INFINITY; n + 1];
    let mut dp_prev = vec![(usize::MAX, 0u32); n + 1];
    if let Some(first_score) = dp_score.first_mut() {
        *first_score = 0.0;
    }

    for (start_byte, _) in text.char_indices() {
        let cur_score = dp_score.get(start_byte).copied().unwrap_or(-f64::INFINITY);
        if cur_score.is_infinite() {
            continue;
        }

        let max_len = (n - start_byte).min(max_piece_len);
        for len in 1..=max_len {
            let end_byte = start_byte + len;
            if let Some(sub) = text.get(start_byte..end_byte)
                && let Some(&(token_id, score)) = vocab.get(sub)
            {
                let cand_score = cur_score + score;
                if let (Some(end_score), Some(end_prev)) =
                    (dp_score.get_mut(end_byte), dp_prev.get_mut(end_byte))
                    && cand_score > *end_score
                {
                    *end_score = cand_score;
                    *end_prev = (start_byte, token_id);
                }
            }
        }
    }

    if dp_prev.get(n).is_none_or(|&(prev, _)| prev == usize::MAX) {
        return None;
    }

    let mut path = Vec::new();
    let mut curr = n;
    while curr > 0 {
        let &(prev, token_id) = dp_prev.get(curr)?;
        if prev == usize::MAX {
            return None;
        }
        path.push(token_id);
        curr = prev;
    }
    path.reverse();
    Some(path)
}

/// Helper to build a sample Unigram vocabulary with diverse pieces and single-byte fallbacks.
fn build_sample_fuzz_vocab() -> (Vec<VocabEntry>, HashMap<String, (u32, f64)>, usize) {
    let raw_pieces = [
        ("<unk>", 0.0),
        ("<s>", 0.0),
        ("</s>", 0.0),
        ("<start_of_image>", 0.0),
        ("<end_of_image>", 0.0),
        ("\u{2581}", -1.0),
        ("\u{2581}the", -0.5),
        ("\u{2581}quick", -0.8),
        ("\u{2581}brown", -0.9),
        ("\u{2581}fox", -0.7),
        ("\u{2581}jumps", -1.1),
        ("over", -1.2),
        ("\u{2581}lazy", -1.0),
        ("\u{2581}dog", -0.6),
        ("\u{2581}Hello", -0.5),
        ("\u{2581}world", -0.6),
        ("ing", -1.5),
        ("ed", -1.4),
        ("er", -1.3),
        ("th", -1.1),
        ("he", -1.0),
        ("in", -0.9),
        ("on", -0.9),
        ("at", -1.0),
        ("an", -1.1),
        ("is", -0.8),
        ("it", -0.9),
        ("of", -0.7),
        ("to", -0.6),
        ("and", -0.5),
        ("photo", -1.5),
        ("image", -1.4),
        ("look", -1.6),
        ("see", -1.7),
        ("cat", -1.8),
        ("!", -0.3),
        ("?", -0.4),
        (".", -0.2),
        (",", -0.2),
        (":", -0.5),
        (";", -0.6),
        ("-", -0.8),
        ("/", -0.9),
    ];

    let mut entries = Vec::new();
    let mut ref_map = HashMap::new();
    let mut max_len = 0usize;

    for (piece, score) in raw_pieces {
        let id = u32::try_from(entries.len()).unwrap_or(1);
        max_len = max_len.max(piece.len());
        entries.push(VocabEntry {
            piece: piece.to_owned(),
            score,
            id,
        });
        ref_map.insert(piece.to_owned(), (id, score));
    }

    // Add all 128 basic ASCII characters
    for b in 0u8..=127 {
        let ch = b as char;
        let piece = ch.to_string();
        if let Entry::Vacant(vacant) = ref_map.entry(piece.clone()) {
            let id = u32::try_from(entries.len()).unwrap_or(1);
            let score = -8.0;
            max_len = max_len.max(piece.len());
            entries.push(VocabEntry { piece, score, id });
            vacant.insert((id, score));
        }
    }

    (entries, ref_map, max_len)
}

#[test]
fn test_differential_fuzz_trie_viterbi_vs_hashmap_reference() {
    let (entries, ref_map, max_piece_len) = build_sample_fuzz_vocab();
    let tok = UnigramTokenizer::from_entries(entries, Some(0), false)
        .expect("vocab construction succeeds");

    let words = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "Hello", "world", "cat",
        "image", "photo", "look", "see", "and", "is", "it", "at", "an", "on", "in",
    ];

    let mut rng = RomuDuoJrRand::with_seed(0x4D69_6E69_6D61_6C21);

    for iteration in 0..200 {
        // Build random phrase of 1 to 15 words
        let word_count = (usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % 12) + 1;
        let mut phrase = String::new();
        for w in 0..word_count {
            if w > 0 {
                phrase.push(' ');
            }
            let word_idx = usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % words.len();
            if let Some(&word) = words.get(word_idx) {
                phrase.push_str(word);
            }
            if rng.next().is_multiple_of(4) {
                phrase.push('!');
            }
        }

        // Run tokenizer encode (which normalizes spaces to SPIECE_UNDERLINE and runs PopcountTrie Viterbi)
        let trie_tokens = tok
            .encode(&phrase, false)
            .unwrap_or_else(|e| panic!("Iter {iteration}: trie encode failed for '{phrase}': {e}"));

        // Prepare reference normalized text exactly as SentencePiece normalizer does:
        let mut ref_norm = String::new();
        if !phrase.starts_with(ASCII_SPACE_CHAR) && !phrase.starts_with(SPIECE_UNDERLINE) {
            ref_norm.push(SPIECE_UNDERLINE);
        }
        for ch in phrase.chars() {
            if ch == ASCII_SPACE_CHAR {
                ref_norm.push(SPIECE_UNDERLINE);
            } else {
                ref_norm.push(ch);
            }
        }

        let ref_tokens = reference_viterbi_hashmap(&ref_norm, &ref_map, max_piece_len)
            .unwrap_or_else(|| {
                panic!("Iter {iteration}: reference Viterbi found no path for '{ref_norm}'")
            });

        assert_eq!(
            trie_tokens, ref_tokens,
            "Iter {iteration}: Trie Viterbi tokens mismatch reference HashMap Viterbi for '{phrase}'"
        );
    }
}

#[test]
fn test_gemma_start_of_image_in_prose_round_trips() {
    let (entries, _, _) = build_sample_fuzz_vocab();
    let mut tok = UnigramTokenizer::from_entries(entries, Some(0), true)
        .expect("vocab construction succeeds");

    tok.special_tokens.insert(3); // <start_of_image>
    tok.special_tokens.insert(4); // <end_of_image>
    tok.sync_added_tokens();

    let test_cases = [
        "Look at this <start_of_image> photo in the middle of a sentence!",
        "Prefix text <start_of_image> and <end_of_image> suffix text.",
        "<start_of_image>hello world<end_of_image>",
        "Multiple <start_of_image> one <end_of_image> and <start_of_image> two <end_of_image> tags.",
        "Sentence with <start_of_image> right against word boundary.",
        "Two specials back to back: <start_of_image><end_of_image> done.",
    ];

    for (idx, &text) in test_cases.iter().enumerate() {
        let encoded = tok
            .encode_with_options(text, EncodeOptions::TEMPLATE_CONTINUATION)
            .unwrap_or_else(|e| panic!("Case {idx}: encode failed for '{text}': {e}"));

        // Trusted template continuations recognize special tokens as single token IDs without BOS.
        assert!(
            encoded.contains(&3),
            "Case {idx}: encoded sequence must contain <start_of_image> ID (3), got: {encoded:?}"
        );

        let decoded = tok
            .decode(&encoded, false)
            .unwrap_or_else(|e| panic!("Case {idx}: decode failed: {e}"));

        assert_eq!(
            decoded.trim(),
            text.trim(),
            "Case {idx}: decoded text must match original input preserving <start_of_image>"
        );

        // Untrusted prose (`encode(text, false)` -> `NO_SPECIAL`) must never synthesize special IDs.
        let untrusted = tok
            .encode(text, false)
            .unwrap_or_else(|e| panic!("Case {idx}: untrusted encode failed: {e}"));
        assert!(
            !untrusted.contains(&3) && !untrusted.contains(&4),
            "Case {idx}: NO_SPECIAL must not synthesize special token IDs, got: {untrusted:?}"
        );
        let untrusted_decoded = tok
            .decode(&untrusted, false)
            .unwrap_or_else(|e| panic!("Case {idx}: untrusted decode failed: {e}"));
        assert_eq!(
            untrusted_decoded.trim(),
            text.trim(),
            "Case {idx}: NO_SPECIAL character fallback must still round-trip text"
        );
    }
}

#[test]
fn test_typed_normalizer_replace_and_prepend() {
    let replace_norm = Normalizer::Replace {
        pattern: " ".to_owned(),
        content: SPIECE_UNDERLINE.to_string(),
    };
    let out = replace_norm.normalize_str("hello world");
    assert_eq!(out, "hello\u{2581}world");

    let prepend_norm = Normalizer::Prepend {
        prepend: "\u{2581}".to_owned(),
    };
    let prepended = prepend_norm.normalize_str("hello");
    assert_eq!(prepended, "\u{2581}hello");

    let already_prepended = prepend_norm.normalize_str("\u{2581}hello");
    assert_eq!(already_prepended, "\u{2581}hello");
}

#[test]
fn test_typed_normalizer_sequence() {
    let seq_norm = Normalizer::Sequence(vec![
        Normalizer::Prepend {
            prepend: " ".to_owned(),
        },
        Normalizer::Replace {
            pattern: " ".to_owned(),
            content: SPIECE_UNDERLINE.to_string(),
        },
    ]);

    let res = seq_norm.normalize_str("hello world");
    assert_eq!(res, "\u{2581}hello\u{2581}world");
}

#[test]
fn test_typed_normalizer_precompiled() {
    let precompiled = Normalizer::Precompiled { charsmap: None };
    let res = precompiled.normalize_str("hello world");
    assert_eq!(res, "hello\u{2581}world");
}

#[test]
fn test_typed_normalizer_from_json_and_unknown_fails() {
    let valid_json = json!({
        "type": "Sequence",
        "normalizers": [
            {
                "type": "Prepend",
                "prepend": " "
            },
            {
                "type": "Replace",
                "pattern": { "String": " " },
                "content": "\u{2581}"
            }
        ]
    });

    let norm = Normalizer::from_json(&valid_json).expect("valid normalizer JSON parses");
    match &norm {
        Normalizer::Sequence(steps) => {
            assert_eq!(steps.len(), 2);
        }
        other => panic!("Expected Sequence normalizer, got {other:?}"),
    }

    let unknown_json = json!({
        "type": "HyperNormalizer3000",
        "option": true
    });

    let err = Normalizer::from_json(&unknown_json).expect_err("unknown normalizer must fail");
    match err {
        Error::Config(msg) => {
            assert!(
                msg.contains("HyperNormalizer3000"),
                "Error message must contain unknown type tag: {msg}"
            );
        }
        other => panic!("Expected Error::Config, got: {other:?}"),
    }
}
