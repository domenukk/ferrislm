// verification-level: V1
//! Differential fuzzing for L68.A.2 added-token automaton against a naive longest-match reference.
//!
//! Uses `fast_rands::RomuDuoJrRand` for deterministic seeded PRNG generation per workspace rules.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_tokenizer::{AddedToken, AddedTokenFlags, AddedTokenIndex, AddedTokenMatch};

const FUZZ_SEED: u64 = 0xCAFE_BABE_DEAD_0042;
const ITERATIONS: usize = 64;
const TEXTS_PER_ITERATION: usize = 16;
const MAX_DICTIONARY_SIZE: u32 = 24;

fn check_single_word(text: &str, start: usize, end: usize) -> bool {
    let is_word_char = |c: char| c.is_alphanumeric() || c == '_';
    if start > 0
        && let Some(prev_char) = text.get(..start).and_then(|s| s.chars().next_back())
        && is_word_char(prev_char)
    {
        return false;
    }
    if end < text.len()
        && let Some(next_char) = text.get(end..).and_then(|s| s.chars().next())
        && is_word_char(next_char)
    {
        return false;
    }
    true
}

/// Naive reference implementation of leftmost-longest added-token search.
fn naive_find_from(tokens: &[AddedToken], text: &str, from: usize) -> Option<AddedTokenMatch> {
    let bytes = text.as_bytes();
    if from >= bytes.len() {
        return None;
    }

    for pos in from..bytes.len() {
        let mut candidates: Vec<(usize, &AddedToken)> = Vec::new();
        for (priority, token) in tokens.iter().enumerate() {
            let tb = token.content.as_bytes();
            if tb.is_empty() {
                continue;
            }
            if bytes.get(pos..).is_some_and(|s| s.starts_with(tb)) {
                let match_end = pos.saturating_add(tb.len());
                if token.flags.single_word() && !check_single_word(text, pos, match_end) {
                    continue;
                }
                candidates.push((priority, token));
            }
        }

        // Leftmost is fixed at `pos`.
        // Longest wins; tie-break by priority (first defined).
        candidates.sort_by(|(p_a, t_a), (p_b, t_b)| {
            t_b.content
                .len()
                .cmp(&t_a.content.len())
                .then_with(|| p_a.cmp(p_b))
        });

        if let Some(&(_, best)) = candidates.first() {
            let mut match_start = pos;
            if best.flags.lstrip() {
                while match_start > from {
                    if let Some(prev_char) =
                        text.get(..match_start).and_then(|s| s.chars().next_back())
                        && prev_char.is_whitespace()
                    {
                        match_start = match_start.saturating_sub(prev_char.len_utf8());
                        continue;
                    }
                    break;
                }
            }

            let mut match_end = pos.saturating_add(best.content.len());
            if best.flags.rstrip() {
                while match_end < text.len() {
                    if let Some(next_char) = text.get(match_end..).and_then(|s| s.chars().next())
                        && next_char.is_whitespace()
                    {
                        match_end = match_end.saturating_add(next_char.len_utf8());
                        continue;
                    }
                    break;
                }
            }

            return Some(AddedTokenMatch {
                start: match_start,
                end: match_end,
                id: best.id,
            });
        }
    }

    None
}

fn rand_choice<'a>(rng: &mut RomuDuoJrRand, items: &'a [&'static str]) -> &'a str {
    let idx = usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % items.len();
    items.get(idx).copied().unwrap_or("")
}

fn generate_random_dictionary(rng: &mut RomuDuoJrRand) -> Vec<AddedToken> {
    const FRAGMENTS: &[&str] = &[
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool>",
        "<tool_call>",
        "<tool_call_result>",
        "tool",
        "tools",
        "<img>",
        "<img_start>",
        "<img_end>",
        "foo",
        "foobar",
        "bar",
        "baz",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "special",
        "日本語",
        "alpha",
        "beta",
    ];

    let count = (u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % MAX_DICTIONARY_SIZE) + 1;
    let mut tokens = Vec::with_capacity(usize::try_from(count).unwrap_or(1));

    for token_id in 0..count {
        let content = rand_choice(rng, FRAGMENTS).to_owned();
        let r = rng.next();
        let flags = AddedTokenFlags::EMPTY
            .with_special((r & 1) == 0)
            .with_normalized(((r >> 1) & 1) == 0)
            .with_lstrip((r >> 2).trailing_zeros() >= 2)
            .with_rstrip((r >> 4).trailing_zeros() >= 2)
            .with_single_word((r >> 6).trailing_zeros() >= 2);
        tokens.push(AddedToken::with_flags(content, token_id, flags));
    }

    tokens
}

fn generate_random_text(rng: &mut RomuDuoJrRand, dict: &[AddedToken]) -> String {
    const NOISE: &[&str] = &[
        "The quick brown fox jumps over the lazy dog. ",
        "fn main() { let x = 42; } ",
        "<div><span>hello</span><br/></div> ",
        "<html><head><title>test</title></head> ",
        "日本語の文章です。 ",
        "alpha beta gamma delta. ",
        "  \t\n  lots of whitespace  \n\t  ",
        "<<<<<broken tags>>>>> ",
    ];

    let segments = (usize::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1) % 8) + 2;
    let mut text = String::new();

    for _ in 0..segments {
        let r = rng.next();
        if (r & 1) == 0 && !dict.is_empty() {
            let tok_idx = usize::try_from((r >> 1) & 0xFFFF_FFFF).unwrap_or(1) % dict.len();
            if let Some(tok) = dict.get(tok_idx) {
                text.push_str(&tok.content);
            }
        } else {
            text.push_str(rand_choice(rng, NOISE));
        }
    }

    text
}

#[test]
fn test_differential_fuzz_against_naive_longest_match() {
    let mut rng = RomuDuoJrRand::with_seed(FUZZ_SEED);

    for iter in 0..ITERATIONS {
        let dict = generate_random_dictionary(&mut rng);
        let dfa = AddedTokenIndex::from_added_tokens(dict.clone());

        for text_idx in 0..TEXTS_PER_ITERATION {
            let text = generate_random_text(&mut rng, &dict);

            // Test search from 0 and several internal character offsets
            let mut offsets = vec![0];
            for (byte_idx, _) in text.char_indices().take(10) {
                offsets.push(byte_idx);
            }
            if text.len() > 1 {
                offsets.push(text.len().div_euclid(2));
                offsets.push(text.len() - 1);
            }

            for from in offsets {
                let actual = dfa.find_from(&text, from);
                let expected = naive_find_from(&dict, &text, from);

                assert_eq!(
                    actual, expected,
                    "Differential fuzz mismatch on iter {iter}, text {text_idx} at from={from}:\nText: {text:?}\nDict: {dict:?}"
                );
            }

            // Test complete tokenization loop
            let mut cursor_dfa = 0;
            let mut dfa_matches = Vec::new();
            while cursor_dfa < text.len() {
                if let Some(m) = dfa.find_from(&text, cursor_dfa) {
                    dfa_matches.push((m.start, m.end, m.id));
                    cursor_dfa = m.end.max(cursor_dfa + 1);
                } else {
                    break;
                }
            }

            let mut cursor_ref = 0;
            let mut ref_matches = Vec::new();
            while cursor_ref < text.len() {
                if let Some(m) = naive_find_from(&dict, &text, cursor_ref) {
                    ref_matches.push((m.start, m.end, m.id));
                    cursor_ref = m.end.max(cursor_ref + 1);
                } else {
                    break;
                }
            }

            assert_eq!(
                dfa_matches, ref_matches,
                "Sequential tokenization mismatch on iter {iter}, text {text_idx}:\nText: {text:?}\nDict: {dict:?}"
            );
        }
    }
}
