//! Criterion microbenchmark for the streaming UTF-8 decoder's per-token hot path.
//!
//! Compares the allocating `push_bytes` wrapper against `push_into` reusing one output
//! `String`, over a token stream built by slicing a multilingual paragraph into 1–4 byte
//! chunks so that multi-byte scalars regularly straddle token boundaries.

use std::{hint::black_box, num::TryFromIntError};

use criterion::{Criterion, Throughput};
use fast_rands::{Rand, RomuDuoJrRand};
use flm_tokenizer::Utf8StreamDecoder;

use crate::harness::BenchInvocation;

mod harness;

/// Sample text mixing prose, code, punctuation runs, CJK and emoji.
const PARAGRAPH: &str = concat!(
    "The quick brown fox jumps over the lazy dog; on-device inference latency matters.\n",
    "fn main() { let xs: Vec<u32> = (0..10).map(|i| i * 2).collect(); println!(\"{xs:?}\"); }\n",
    "量子コンピュータは古典的な計算機より速い場合がある。这是一个中文句子。\n",
    "Grüße aus Köln — naïve café 🤙🏽 👨‍👩‍👧‍👦 Привет мир.\n",
);

/// Number of times the paragraph is repeated to build the token stream.
const PARAGRAPH_REPEATS: usize = 32;
/// Shortest token in bytes.
const MIN_TOKEN_BYTES: usize = 1;
/// Longest token in bytes (one full 4-byte scalar).
const MAX_TOKEN_BYTES: usize = 4;
/// Seed for the token boundary pattern.
const SPLIT_SEED: u64 = 0xDEC0_DE57_2EA4_0001;

/// Slice `text` into random 1–4 byte tokens.
fn token_stream(text: &str) -> Vec<Vec<u8>> {
    let mut rng = RomuDuoJrRand::with_seed(SPLIT_SEED);
    let mut tokens = Vec::new();
    let mut rest = text.as_bytes();
    while !rest.is_empty() {
        let len = rng
            .between(MIN_TOKEN_BYTES, MAX_TOKEN_BYTES)
            .min(rest.len());
        let (token, tail) = rest.split_at(len);
        tokens.push(token.to_vec());
        rest = tail;
    }
    tokens
}

/// Decode `tokens` through the allocating `push_bytes` wrapper.
fn decode_via_push_bytes(tokens: &[Vec<u8>]) -> String {
    let mut decoder = Utf8StreamDecoder::new();
    let mut out = String::new();
    for token in tokens {
        out.push_str(&decoder.push_bytes(token));
    }
    out.push_str(&decoder.finish());
    out
}

/// Decode `tokens` through `push_into`, appending into a caller-owned `String`.
fn decode_via_push_into(tokens: &[Vec<u8>], out: &mut String) {
    let mut decoder = Utf8StreamDecoder::new();
    for token in tokens {
        decoder.push_into(token, out);
    }
    decoder.finish_into(out);
}

/// Run both benchmark bodies once and assert each reproduced the benchmarked text.
///
/// This is what the binary does under `cargo test`, where Criterion cannot parse the
/// libtest command line; the benchmark is then a test, so it must be able to fail.
fn self_test(text: &str, tokens: &[Vec<u8>]) {
    let wrapper_out = decode_via_push_bytes(tokens);
    let mut into_out = String::with_capacity(text.len());
    decode_via_push_into(tokens, &mut into_out);
    assert_eq!(wrapper_out, text, "push_bytes must reproduce the paragraph");
    assert_eq!(into_out, text, "push_into must reproduce the paragraph");
}

fn bench_decode_stream(c: &mut Criterion, text: &str, tokens: &[Vec<u8>], token_count: u64) {
    let mut group = c.benchmark_group("decode_stream");
    group.throughput(Throughput::Elements(token_count));

    group.bench_function("push_bytes_alloc_per_token", |b| {
        b.iter(|| black_box(decode_via_push_bytes(black_box(tokens)).len()));
    });

    group.bench_function("push_into_reused_string", |b| {
        let mut out = String::with_capacity(text.len());
        b.iter(|| {
            out.clear();
            decode_via_push_into(black_box(tokens), &mut out);
            black_box(out.len())
        });
    });

    group.finish();
}

fn main() -> Result<(), TryFromIntError> {
    let text = PARAGRAPH.repeat(PARAGRAPH_REPEATS);
    let tokens = token_stream(&text);
    match BenchInvocation::from_env() {
        BenchInvocation::SelfTest => self_test(&text, &tokens),
        BenchInvocation::Measure => {
            let token_count = u64::try_from(tokens.len())?;
            let mut criterion = Criterion::default().configure_from_args();
            bench_decode_stream(&mut criterion, &text, &tokens, token_count);
            criterion.final_summary();
        }
    }
    Ok(())
}
