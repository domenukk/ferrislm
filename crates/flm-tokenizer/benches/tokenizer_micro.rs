//! Criterion microbenchmarks for tokenizer encoding and decoding.
//!
//! The fixture is synthesised rather than loaded from a checkpoint so the benchmark is hermetic,
//! but it is sized to exercise what dominates real encoding: a merge table with thousands of
//! entries, added tokens that must be located anywhere in the input, and inputs long enough for
//! per-byte costs to be visible.
//!
//! The tokenizer is built through the `tokenizer.json` path so that every synthetic
//! `<|special_N|>` literal is registered as an added token; `from_vocab_and_merges` only indexes
//! the handful of special ids it knows about, which would leave the added-token scan idle.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    hint::black_box,
};

use criterion::{Criterion, Throughput};
use flm_tokenizer::{
    BpeTokenizer, Tokenizer, UnigramTokenizer,
    bpe::{bytes_to_unicode, json_keys},
    unigram::VocabEntry,
};
use serde_json::{Value, json};

use crate::harness::BenchInvocation;

mod harness;

/// Vocabulary mapping token text to its id.
type Vocab = HashMap<String, u32>;
/// Merge table mapping an ordered id pair to the merged id and the pair's rank.
type Merges = HashMap<(u32, u32), (u32, u32)>;
/// Merge pairs as text, ordered by rank, in the `tokenizer.json` array form.
type MergeTexts = Vec<[String; 2]>;

/// Number of merges trained for the fixture vocabulary.
const TRAINED_MERGES: u32 = 4096;
/// Number of added tokens in the fixture, matching the order of magnitude of a real checkpoint.
const ADDED_TOKEN_COUNT: u32 = 256;
/// Number of times the sample paragraph is repeated to build the document input.
const DOCUMENT_REPEATS: usize = 64;
/// Number of times the sample paragraph is repeated to build the training corpus.
const CORPUS_REPEATS: usize = 8;
/// End-of-text literal the `tokenizer.json` loader requires for its eos id.
const END_OF_TEXT: &str = "<|endoftext|>";
/// Minimum number of occurrences before a pair is worth merging.
const MIN_PAIR_COUNT: usize = 2;
/// Reported when the synthetic fixture tokenizer cannot be built.
const ERR_FIXTURE_UNAVAILABLE: &str = "benchmark fixture tokenizer could not be built";
/// Reported when the synthetic unigram fixture tokenizer cannot be built.
const ERR_UNIGRAM_FIXTURE_UNAVAILABLE: &str =
    "benchmark unigram fixture tokenizer could not be built";
/// Unigram score for single-byte fallback tokens.
const UNIGRAM_BYTE_SCORE: f64 = -15.0;
/// Unigram score for individual UTF-8 characters.
const UNIGRAM_CHAR_SCORE: f64 = -10.0;
/// Maximum n-gram length extracted for the synthetic unigram vocabulary.
const UNIGRAM_MAX_PIECE_LEN: usize = 12;
/// SPIECE underline character used for space normalization.
const UNIGRAM_SPIECE_UNDERLINE: char = '\u{2581}';

/// Sample text mixing prose, code, punctuation runs and non-Latin script.
const PARAGRAPH: &str = concat!(
    "The quick brown fox jumps over the lazy dog; on-device inference latency matters.\n",
    "fn main() { let xs: Vec<u32> = (0..10).map(|i| i * 2).collect(); println!(\"{xs:?}\"); }\n",
    "量子コンピュータは古典的な計算機より速い場合がある。这是一个中文句子。\n",
    "see https://example.com/path?query=value&page=12#fragment -- it's cached, isn't it?\n",
);

/// HTML-like text with a `<` roughly every eight bytes and no added-token literal: the
/// adversarial input for an added-token scan keyed on the first byte of the literals.
const HTML_SNIPPET: &str = concat!(
    "<div><p>quick</p><a href=\"/fox\">fox</a><br/><i>dog</i></div>\n",
    "<ul><li>alpha</li><li>beta</li></ul><span>gamma</span>\n",
);

/// Vocabulary under construction: token text by id, with the reverse lookup.
struct Trainer {
    /// Token text indexed by id.
    text_by_id: Vec<String>,
    /// Id of each token text.
    vocab: Vocab,
}

impl Trainer {
    /// Start from the 256 byte-level tokens.
    fn new() -> Self {
        let mut trainer = Self {
            text_by_id: Vec::new(),
            vocab: HashMap::new(),
        };
        for &ch in &bytes_to_unicode() {
            trainer.intern(ch.to_string());
        }
        trainer
    }

    /// Add `text` to the vocabulary, returning its id.
    fn intern(&mut self, text: String) -> Option<u32> {
        if let Some(&id) = self.vocab.get(&text) {
            return Some(id);
        }
        let id = match u32::try_from(self.text_by_id.len()) {
            Ok(id) => id,
            Err(_err) => return None,
        };
        self.vocab.insert(text.clone(), id);
        self.text_by_id.push(text);
        Some(id)
    }

    /// Text of `id`.
    fn text(&self, id: u32) -> Option<&str> {
        let index = match usize::try_from(id) {
            Ok(index) => index,
            Err(_err) => return None,
        };
        self.text_by_id.get(index).map(String::as_str)
    }
}

/// Count every adjacent pair across `words`.
fn count_pairs(words: &[Vec<u32>]) -> HashMap<(u32, u32), usize> {
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for word in words {
        for pair in word.windows(2) {
            if let [left, right] = *pair {
                *counts.entry((left, right)).or_default() += 1;
            }
        }
    }
    counts
}

/// Replace every occurrence of `pair` in `word` with `merged`.
fn apply_merge(word: &[u32], pair: (u32, u32), merged: u32) -> Vec<u32> {
    let mut result = Vec::with_capacity(word.len());
    let mut index = 0;
    while let Some(&id) = word.get(index) {
        if (Some(pair.0), Some(pair.1)) == (Some(id), word.get(index + 1).copied()) {
            result.push(merged);
            index += 2;
        } else {
            result.push(id);
            index += 1;
        }
    }
    result
}

/// Train a byte-level BPE vocabulary on `corpus` by repeatedly merging the most frequent pair.
///
/// This is the standard greedy construction, and it gives the benchmark a merge table with
/// realistic depth instead of a handful of hand-written entries.
fn train(corpus: &str) -> Option<(Vocab, MergeTexts)> {
    let byte_chars = bytes_to_unicode();
    let mut trainer = Trainer::new();

    let mut words: Vec<Vec<u32>> = corpus
        .split_whitespace()
        .map(|word| {
            word.bytes()
                .filter_map(|byte| {
                    let ch = byte_chars.get(usize::from(byte))?;
                    trainer.vocab.get(&ch.to_string()).copied()
                })
                .collect()
        })
        .collect();

    let mut merges = Merges::new();
    for rank in 0..TRAINED_MERGES {
        let counts = count_pairs(&words);
        // Deterministic pick: most frequent, ties broken by pair order.
        let Some((&pair, _)) = counts
            .iter()
            .max_by_key(|&(&candidate, &count)| (count, Reverse(candidate)))
            .filter(|&(_, &count)| count >= MIN_PAIR_COUNT)
        else {
            break;
        };

        let merged_text = format!("{}{}", trainer.text(pair.0)?, trainer.text(pair.1)?);
        let merged_id = trainer.intern(merged_text)?;
        merges.insert(pair, (merged_id, rank));

        for word in &mut words {
            *word = apply_merge(word, pair, merged_id);
        }
    }

    let merge_texts = merge_texts(&trainer, &merges)?;
    Some((trainer.vocab, merge_texts))
}

/// Render `merges` as rank-ordered text pairs.
fn merge_texts(trainer: &Trainer, merges: &Merges) -> Option<MergeTexts> {
    let mut ranked: Vec<(u32, (u32, u32))> = merges
        .iter()
        .map(|(&pair, &(_merged, rank))| (rank, pair))
        .collect();
    ranked.sort_unstable();
    ranked
        .into_iter()
        .map(|(_rank, (left, right))| {
            Some([
                trainer.text(left)?.to_owned(),
                trainer.text(right)?.to_owned(),
            ])
        })
        .collect()
}

/// Build the benchmark tokenizer: a trained vocabulary plus a block of added tokens.
fn fixture() -> Option<BpeTokenizer> {
    let (vocab, merges) = train(&PARAGRAPH.repeat(CORPUS_REPEATS))?;
    let first_added_id = match u32::try_from(vocab.len()) {
        Ok(id) => id,
        Err(_err) => return None,
    };
    let mut added_tokens: Vec<Value> = (0..ADDED_TOKEN_COUNT)
        .map(|index| {
            json!({
                json_keys::CONTENT: format!("<|special_{index}|>"),
                json_keys::ID: first_added_id.saturating_add(index),
                json_keys::SPECIAL: true,
            })
        })
        .collect();
    added_tokens.push(json!({
        json_keys::CONTENT: END_OF_TEXT,
        json_keys::ID: first_added_id.saturating_add(ADDED_TOKEN_COUNT),
        json_keys::SPECIAL: true,
    }));
    let tokenizer_json = json!({
        json_keys::MODEL: {
            json_keys::VOCAB: vocab,
            json_keys::MERGES: merges,
        },
        json_keys::ADDED_TOKENS: added_tokens,
    });
    match BpeTokenizer::from_json(&tokenizer_json) {
        Ok(tok) => Some(tok),
        Err(err) => {
            tracing::warn!("{err}");
            None
        }
    }
}

/// Build a synthetic Unigram tokenizer with vocabulary pieces covering the benchmark corpus.
fn unigram_fixture() -> Option<UnigramTokenizer> {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut next_id = 0u32;

    let specials = ["<unk>", "<s>", "</s>"];
    for piece in specials {
        let id = next_id;
        next_id = next_id.saturating_add(1);
        seen.insert(piece.to_owned());
        entries.push(VocabEntry {
            piece: piece.to_owned(),
            score: 0.0,
            id,
        });
    }

    for index in 0..ADDED_TOKEN_COUNT {
        let piece = format!("<|special_{index}|>");
        let id = next_id;
        next_id = next_id.saturating_add(1);
        seen.insert(piece.clone());
        entries.push(VocabEntry {
            piece,
            score: 0.0,
            id,
        });
    }
    let id = next_id;
    next_id = next_id.saturating_add(1);
    seen.insert(END_OF_TEXT.to_owned());
    entries.push(VocabEntry {
        piece: END_OF_TEXT.to_owned(),
        score: 0.0,
        id,
    });

    for byte in 0u8..=255 {
        let piece = format!("<0x{byte:02X}>");
        let id = next_id;
        next_id = next_id.saturating_add(1);
        seen.insert(piece.clone());
        entries.push(VocabEntry {
            piece,
            score: UNIGRAM_BYTE_SCORE,
            id,
        });
    }

    let mut chars = HashSet::new();
    chars.insert(UNIGRAM_SPIECE_UNDERLINE);
    for ch in PARAGRAPH.chars().chain(HTML_SNIPPET.chars()) {
        if ch != ' ' {
            chars.insert(ch);
        }
    }
    for ch in chars {
        let piece = ch.to_string();
        if seen.insert(piece.clone()) {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            entries.push(VocabEntry {
                piece,
                score: UNIGRAM_CHAR_SCORE,
                id,
            });
        }
    }

    // Extract pieces per word (matching SentencePiece / Gemma design: SPIECE_UNDERLINE is only at position 0)
    for word in PARAGRAPH.split_whitespace() {
        let with_spiece = format!("{UNIGRAM_SPIECE_UNDERLINE}{word}");
        if seen.insert(with_spiece.clone()) {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            entries.push(VocabEntry {
                piece: with_spiece.clone(),
                score: -1.0,
                id,
            });
        }
        let spiece_char_indices: Vec<(usize, char)> = with_spiece.char_indices().collect();
        for end_idx in 2..spiece_char_indices.len() {
            let Some(&(end_byte, _)) = spiece_char_indices.get(end_idx) else {
                break;
            };
            if let Some(sub) = with_spiece.get(..end_byte)
                && seen.insert(sub.to_owned())
            {
                let id = next_id;
                next_id = next_id.saturating_add(1);
                entries.push(VocabEntry {
                    piece: sub.to_owned(),
                    score: -2.0,
                    id,
                });
            }
        }
        let word_char_indices: Vec<(usize, char)> = word.char_indices().collect();
        let word_num_chars = word_char_indices.len();
        for start_idx in 0..word_num_chars {
            let Some(&(start_byte, _)) = word_char_indices.get(start_idx) else {
                break;
            };
            for end_idx in (start_idx + 2)..=(start_idx + UNIGRAM_MAX_PIECE_LEN).min(word_num_chars)
            {
                let end_byte = if end_idx < word_num_chars {
                    match word_char_indices.get(end_idx) {
                        Some(&(b, _)) => b,
                        None => word.len(),
                    }
                } else {
                    word.len()
                };
                if let Some(sub) = word.get(start_byte..end_byte)
                    && seen.insert(sub.to_owned())
                {
                    let id = next_id;
                    next_id = next_id.saturating_add(1);
                    entries.push(VocabEntry {
                        piece: sub.to_owned(),
                        score: -3.0,
                        id,
                    });
                }
            }
        }
    }

    match UnigramTokenizer::from_entries(entries, Some(0), true) {
        Ok(tok) => Some(tok),
        Err(err) => {
            tracing::warn!("{err}");
            None
        }
    }
}

/// HTML-like text of exactly `len` bytes.
fn html_document(len: usize) -> String {
    let mut html = HTML_SNIPPET.repeat(len.div_ceil(HTML_SNIPPET.len()));
    html.truncate(html.floor_char_boundary(len));
    html
}

/// The inputs and pre-encoded token vectors shared by the benchmark bodies.
struct Inputs {
    /// Repeated prose, code and non-Latin script.
    document: String,
    /// HTML-like text of the same length as `document`.
    html: String,
    /// A prompt wrapped in two added-token literals.
    prompt: String,
    /// Token ids of `document`, the input of the BPE decode benchmark.
    tokens: Vec<u32>,
    /// Token ids of `document`, the input of the Unigram decode benchmark.
    unigram_tokens: Vec<u32>,
}

impl Inputs {
    /// Build the benchmark inputs, failing loudly if the fixture cannot encode them.
    fn build(tokenizer: &BpeTokenizer, unigram: &UnigramTokenizer) -> flm_common::Result<Self> {
        let document = PARAGRAPH.repeat(DOCUMENT_REPEATS);
        let html = html_document(document.len());
        let prompt = format!("<|special_0|>{PARAGRAPH}<|special_1|>");
        let tokens = tokenizer.encode(&document, false)?;
        let unigram_tokens = unigram.encode(&document, false)?;
        Ok(Self {
            document,
            html,
            prompt,
            tokens,
            unigram_tokens,
        })
    }
}

/// Run every benchmark body once and assert the result it produced.
///
/// This is what the binary does under `cargo test`, where Criterion cannot parse the
/// libtest command line; the benchmark is then a test, so it must be able to fail.
fn self_test(tokenizer: &BpeTokenizer, inputs: &Inputs) -> flm_common::Result<()> {
    for (label, text) in [
        ("document", &inputs.document),
        ("html", &inputs.html),
        ("prompt", &inputs.prompt),
    ] {
        let ids = tokenizer.encode(text, false)?;
        assert!(!ids.is_empty(), "encode {label} produced no tokens");
    }
    let decoded = tokenizer.decode(&inputs.tokens, false)?;
    assert_eq!(
        decoded, inputs.document,
        "decode(encode(document)) must round-trip"
    );
    Ok(())
}

fn self_test_unigram(unigram: &UnigramTokenizer, inputs: &Inputs) -> flm_common::Result<()> {
    for (label, text) in [
        ("document", &inputs.document),
        ("html", &inputs.html),
        ("prompt", &inputs.prompt),
    ] {
        let ids = unigram.encode(text, false)?;
        assert!(!ids.is_empty(), "unigram encode {label} produced no tokens");
    }
    let decoded = unigram.decode(&inputs.unigram_tokens, false)?;
    assert_eq!(
        decoded.strip_prefix(' ').unwrap_or(&decoded),
        inputs.document,
        "unigram decode(encode(document)) must round-trip"
    );
    Ok(())
}

fn bench_tokenizer(
    c: &mut Criterion,
    tokenizer: &BpeTokenizer,
    unigram: &UnigramTokenizer,
    inputs: &Inputs,
) {
    let Inputs {
        document,
        html,
        prompt,
        tokens,
        unigram_tokens,
    } = inputs;

    let mut group = c.benchmark_group("tokenizer_micro");

    group.throughput(Throughput::Bytes(document.len() as u64));
    group.bench_function("encode_document", |b| {
        b.iter(
            || match tokenizer.encode(black_box(document), black_box(false)) {
                Ok(ids) => {
                    black_box(ids);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    group.throughput(Throughput::Bytes(document.len() as u64));
    group.bench_function("encode_unigram", |b| {
        b.iter(
            || match unigram.encode(black_box(document), black_box(false)) {
                Ok(ids) => {
                    black_box(ids);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    group.throughput(Throughput::Bytes(html.len() as u64));
    group.bench_function("encode_html_heavy", |b| {
        b.iter(
            || match tokenizer.encode(black_box(html), black_box(false)) {
                Ok(ids) => {
                    black_box(ids);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    group.throughput(Throughput::Bytes(prompt.len() as u64));
    group.bench_function("encode_prompt_with_added_tokens", |b| {
        b.iter(
            || match tokenizer.encode(black_box(prompt), black_box(false)) {
                Ok(ids) => {
                    black_box(ids);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    group.throughput(Throughput::Bytes(document.len() as u64));
    group.bench_function("decode_document", |b| {
        b.iter(
            || match tokenizer.decode(black_box(tokens), black_box(false)) {
                Ok(decoded) => {
                    black_box(decoded);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    let doc_bytes = u64::from_le_bytes(document.len().to_le_bytes());
    group.throughput(Throughput::Bytes(doc_bytes));
    group.bench_function("decode_unigram", |b| {
        b.iter(
            || match unigram.decode(black_box(unigram_tokens), black_box(false)) {
                Ok(decoded) => {
                    black_box(decoded);
                }
                Err(err) => {
                    black_box(err);
                }
            },
        );
    });

    group.finish();
}

fn bench_pre_tokenize(c: &mut Criterion, document: &str) {
    let doc_bytes = u64::from_le_bytes(document.len().to_le_bytes());
    let mut pre_tok_group = c.benchmark_group("pre_tokenize");
    pre_tok_group.throughput(Throughput::Bytes(doc_bytes));
    pre_tok_group.bench_function("scalar", |b| {
        b.iter(|| {
            let count = flm_tokenizer::pre_tokens_scalar(black_box(document)).count();
            black_box(count);
        });
    });
    pre_tok_group.bench_function("simd", |b| {
        b.iter(|| {
            let count = flm_tokenizer::pre_tokens(black_box(document)).count();
            black_box(count);
        });
    });
    pre_tok_group.finish();
}

fn main() -> flm_common::Result<()> {
    let tokenizer =
        fixture().ok_or_else(|| flm_common::Error::Config(ERR_FIXTURE_UNAVAILABLE.to_owned()))?;
    let unigram = unigram_fixture()
        .ok_or_else(|| flm_common::Error::Config(ERR_UNIGRAM_FIXTURE_UNAVAILABLE.to_owned()))?;
    let inputs = Inputs::build(&tokenizer, &unigram)?;
    match BenchInvocation::from_env() {
        BenchInvocation::SelfTest => {
            self_test(&tokenizer, &inputs)?;
            self_test_unigram(&unigram, &inputs)?;
        }
        BenchInvocation::Measure => {
            let mut criterion = Criterion::default().configure_from_args();
            bench_tokenizer(&mut criterion, &tokenizer, &unigram, &inputs);
            bench_pre_tokenize(&mut criterion, &inputs.document);
        }
    }
    Ok(())
}
