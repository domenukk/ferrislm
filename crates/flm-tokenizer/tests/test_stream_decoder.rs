// verification-level: V5
//! Behavioural and allocation tests for [`Utf8StreamDecoder`] through its public API.
//!
//! The decoder's contract is that concatenating everything it emits equals
//! [`String::from_utf8_lossy`] of the concatenated input, for every way of splitting that input
//! into pushes, and that the per-push hot path never allocates once the output has capacity.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_tokenizer::Utf8StreamDecoder;

/// Global allocator that counts allocations on the calling thread.
struct AllocTracker;

// SAFETY: every call is forwarded unchanged to `System`; only a thread-local counter is added.
unsafe impl GlobalAlloc for AllocTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        // SAFETY: `layout` is forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` came from the matching `System.alloc` above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: AllocTracker = AllocTracker;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

/// Number of heap allocations performed so far on this thread.
fn alloc_count() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

/// Text mixing 1-, 2-, 3- and 4-byte scalars, combining marks and emoji ZWJ sequences.
const CORPUS: &str = concat!(
    "ASCII first: the quick brown fox. ",
    "Zwei-Byte: Grüße aus Köln, naïve café, Ærø. ",
    "三字节：你好，世界。日本語のテキスト。Привет мир. ",
    "Four-byte: 🤙🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🧑🏿‍🚀 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𠜎𠜱. ",
    "Combining: e\u{301}a\u{308} — done.\n",
);

/// Number of random split patterns the property tests try.
const RANDOM_SPLIT_PATTERNS: usize = 1_000;
/// Longest single push in a random split pattern.
const MAX_RANDOM_PUSH_BYTES: usize = 6;
/// Length of the random valid+invalid byte soup.
const SOUP_BYTES: usize = 512;
/// Number of `push_into` calls in the zero-allocation measurement.
const ZERO_ALLOC_PUSHES: usize = 10_000;
/// Longest token in the zero-allocation stream.
const ZERO_ALLOC_MAX_TOKEN_BYTES: usize = 4;
/// Odds (out of `SOUP_DRAW_RANGE`) that a soup element is a raw random byte instead of a scalar.
const SOUP_RAW_BYTE_ODDS: usize = 3;
/// Denominator for `SOUP_RAW_BYTE_ODDS`.
const SOUP_DRAW_RANGE: usize = 10;

/// Feed `bytes` to a fresh decoder in pushes of the given lengths and return the concatenation.
fn decode_with_splits(bytes: &[u8], mut split_lens: impl Iterator<Item = usize>) -> String {
    let mut decoder = Utf8StreamDecoder::new();
    let mut out = String::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let len = split_lens.next().unwrap_or(rest.len()).clamp(1, rest.len());
        let (push, tail) = rest.split_at(len);
        decoder.push_into(push, &mut out);
        rest = tail;
    }
    decoder.finish_into(&mut out);
    out
}

/// Random bytes that are mostly valid scalars interleaved with raw (often invalid) bytes.
fn random_soup(rng: &mut RomuDuoJrRand, len: usize) -> Vec<u8> {
    let corpus_chars: Vec<char> = CORPUS.chars().collect();
    let mut soup = Vec::with_capacity(len);
    while soup.len() < len {
        if rng.below_or_zero(SOUP_DRAW_RANGE) < SOUP_RAW_BYTE_ODDS {
            soup.extend(rng.next().to_le_bytes().first());
        } else if let Some(&ch) = rng.choose(corpus_chars.iter()) {
            let mut buf = [0u8; ZERO_ALLOC_MAX_TOKEN_BYTES];
            soup.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    soup.truncate(len);
    soup
}

#[test]
fn test_byte_by_byte_reproduces_corpus() {
    let decoded = decode_with_splits(CORPUS.as_bytes(), std::iter::repeat(1));
    assert_eq!(decoded, CORPUS);
}

#[test]
fn test_every_single_split_point_reproduces_corpus() {
    let bytes = CORPUS.as_bytes();
    for split in 0..=bytes.len() {
        let decoded = decode_with_splits(bytes, [split, bytes.len()].into_iter());
        assert_eq!(decoded, CORPUS, "split at {split}");
    }
}

#[test]
fn test_random_splits_match_whole_stream_lossy() {
    let mut rng = RomuDuoJrRand::with_seed(0x0BAD_F00D_5EED_0001);
    let soup = random_soup(&mut rng, SOUP_BYTES);
    let expected = String::from_utf8_lossy(&soup);
    assert!(
        expected.contains(char::REPLACEMENT_CHARACTER),
        "soup must contain invalid sequences to exercise the lossy path"
    );

    let one_push = decode_with_splits(&soup, std::iter::once(soup.len()));
    assert_eq!(one_push, expected, "single push");
    let byte_by_byte = decode_with_splits(&soup, std::iter::repeat(1));
    assert_eq!(byte_by_byte, expected, "byte by byte");

    for pattern in 0..RANDOM_SPLIT_PATTERNS {
        let mut lens = Vec::new();
        let mut covered = 0;
        while covered < soup.len() {
            let len = rng.between(1, MAX_RANDOM_PUSH_BYTES);
            lens.push(len);
            covered += len;
        }
        let decoded = decode_with_splits(&soup, lens.iter().copied());
        assert_eq!(decoded, expected, "pattern {pattern}: {lens:?}");
    }
}

#[test]
fn test_finish_flushes_truncated_tail_as_replacement() {
    let cases: [(&[u8], &str); 4] = [
        (b"ok\xE4\xBD", "ok\u{FFFD}"),
        (b"\xF0\x9F\xA4", "\u{FFFD}"),
        (b"\xF0\x9F", "\u{FFFD}"),
        (b"\xC3", "\u{FFFD}"),
    ];
    for (bytes, expected) in cases {
        let mut decoder = Utf8StreamDecoder::new();
        let mut out = String::new();
        decoder.push_into(bytes, &mut out);
        let emitted_before_finish = out.clone();
        assert!(
            !emitted_before_finish.contains(char::REPLACEMENT_CHARACTER),
            "{bytes:x?} must be held back, not replaced early"
        );
        decoder.finish_into(&mut out);
        assert_eq!(out, expected, "{bytes:x?}");
        decoder.finish_into(&mut out);
        assert_eq!(out, expected, "second finish must be a no-op");
    }
}

#[test]
fn test_invalid_sequences_are_replaced_immediately() {
    let cases: [(&[u8], &str); 5] = [
        (b"\x80a", "\u{FFFD}a"),
        (b"\xC0\xAF", "\u{FFFD}\u{FFFD}"),
        (b"\xC1a", "\u{FFFD}a"),
        (b"\xF5\xFFz", "\u{FFFD}\u{FFFD}z"),
        (b"\xE4\xBDa", "\u{FFFD}a"),
    ];
    for (bytes, expected) in cases {
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push_bytes(bytes), expected, "{bytes:x?}");
        assert_eq!(decoder.finish(), "", "{bytes:x?}");
        assert_eq!(String::from_utf8_lossy(bytes), expected, "{bytes:x?}");
    }
}

#[test]
fn test_legacy_push_bytes_wrapper_matches_push_into() {
    let mut rng = RomuDuoJrRand::with_seed(0x1234_5678_9ABC_DEF0);
    let soup = random_soup(&mut rng, SOUP_BYTES);
    let mut legacy = Utf8StreamDecoder::new();
    let mut legacy_out = String::new();
    let mut modern = Utf8StreamDecoder::new();
    let mut modern_out = String::new();
    for chunk in soup.chunks(MAX_RANDOM_PUSH_BYTES) {
        legacy_out.push_str(&legacy.push_bytes(chunk));
        modern.push_into(chunk, &mut modern_out);
    }
    legacy_out.push_str(&legacy.finish());
    modern.finish_into(&mut modern_out);
    assert_eq!(legacy_out, modern_out);
    assert_eq!(legacy_out, String::from_utf8_lossy(&soup));
}

#[test]
fn test_push_into_is_allocation_free_after_warm_up() {
    let mut rng = RomuDuoJrRand::with_seed(0xA110_C000_0000_0001);
    let stream: Vec<u8> = CORPUS
        .as_bytes()
        .iter()
        .copied()
        .cycle()
        .take(ZERO_ALLOC_PUSHES.saturating_mul(ZERO_ALLOC_MAX_TOKEN_BYTES))
        .collect();
    let mut tokens = Vec::with_capacity(ZERO_ALLOC_PUSHES);
    let mut rest = stream.as_slice();
    while tokens.len() < ZERO_ALLOC_PUSHES && !rest.is_empty() {
        let len = rng.between(1, ZERO_ALLOC_MAX_TOKEN_BYTES).min(rest.len());
        let (token, tail) = rest.split_at(len);
        tokens.push(token);
        rest = tail;
    }
    assert_eq!(tokens.len(), ZERO_ALLOC_PUSHES);

    let mut decoder = Utf8StreamDecoder::new();
    let mut out = String::with_capacity(stream.len());
    for token in &tokens {
        decoder.push_into(token, &mut out);
    }
    decoder.finish_into(&mut out);
    out.clear();

    let before = alloc_count();
    for token in &tokens {
        decoder.push_into(token, &mut out);
    }
    decoder.finish_into(&mut out);
    let allocations = alloc_count().saturating_sub(before);
    assert_eq!(allocations, 0, "push_into allocated {allocations} times");
    assert_ne!(out, "");
}

#[test]
fn test_push_bytes_wrapper_allocates_per_call() {
    let mut decoder = Utf8StreamDecoder::new();
    let warm = decoder.push_bytes(b"warm");
    drop(warm);
    let before = alloc_count();
    let chunk = decoder.push_bytes(b"allocates");
    assert!(
        alloc_count() > before,
        "the legacy wrapper is expected to allocate"
    );
    drop(chunk);
}
