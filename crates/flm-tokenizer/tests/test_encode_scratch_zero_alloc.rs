// verification-level: V5
//! Acceptance test for Track L68.A.3: `EncodeScratch` + `*_into` API and zero steady-state heap allocations.
//!
//! Enforces:
//! 1. `Tokenizer::encode_into` and `Tokenizer::decode_into` write into caller-owned buffers.
//! 2. Second and subsequent calls to `encode_into` and `decode_into` perform 0 heap allocations.
//! 3. Internal scratch capacities and output vector capacities never grow after warm-up.
//! 4. `EncodeOptions::add_special` and `DecodeOptions::skip_special` are honoured.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_tokenizer::{
    BpeTokenizer, DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer, UnigramTokenizer,
};

/// Global allocator tracking allocations on the calling thread.
struct AllocTracker;

// SAFETY: every call is forwarded unchanged to `System`; only a thread-local counter is incremented.
unsafe impl GlobalAlloc for AllocTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        // SAFETY: `layout` forwarded directly to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` forwarded directly to System.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: AllocTracker = AllocTracker;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn current_allocations() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

const SAMPLE_TEXT: &str =
    "The quick brown fox jumps over the lazy dog. 1234567890! Special: <dummy_0>";

#[test]
fn test_bpe_encode_into_and_decode_into_zero_alloc() {
    let tok = BpeTokenizer::dummy();
    let mut scratch = EncodeScratch::with_capacity(1024);
    let mut out_tokens = Vec::with_capacity(128);
    let mut out_bytes = Vec::with_capacity(512);

    // Warm-up call
    tok.encode_into(
        SAMPLE_TEXT,
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut out_tokens,
    )
    .expect("warmup encode_into");
    tok.decode_into(&out_tokens, DecodeOptions::DEFAULT, &mut out_bytes)
        .expect("warmup decode_into");

    let cap_tokens = out_tokens.capacity();
    let cap_bytes = out_bytes.capacity();
    let cap_symbols = scratch.symbols_capacity();
    let cap_heap = scratch.heap_capacity();

    // Hot path repetition: must perform zero heap allocations
    for _ in 0..20 {
        scratch.clear();
        out_tokens.clear();
        out_bytes.clear();

        let allocs_before_encode = current_allocations();
        tok.encode_into(
            SAMPLE_TEXT,
            EncodeOptions::DEFAULT,
            &mut scratch,
            &mut out_tokens,
        )
        .expect("hot encode_into");
        let encode_allocs = current_allocations().saturating_sub(allocs_before_encode);
        assert_eq!(
            encode_allocs, 0,
            "BpeTokenizer::encode_into performed {encode_allocs} heap allocations on hot path"
        );

        let allocs_before_decode = current_allocations();
        tok.decode_into(&out_tokens, DecodeOptions::DEFAULT, &mut out_bytes)
            .expect("hot decode_into");
        let decode_allocs = current_allocations().saturating_sub(allocs_before_decode);
        assert_eq!(
            decode_allocs, 0,
            "BpeTokenizer::decode_into performed {decode_allocs} heap allocations on hot path"
        );

        // Capacity invariants
        assert_eq!(out_tokens.capacity(), cap_tokens);
        assert_eq!(out_bytes.capacity(), cap_bytes);
        assert_eq!(scratch.symbols_capacity(), cap_symbols);
        assert_eq!(scratch.heap_capacity(), cap_heap);
    }
}

#[test]
fn test_unigram_encode_into_and_decode_into_zero_alloc() {
    let tok = UnigramTokenizer::dummy();
    let mut scratch = EncodeScratch::with_capacity(1024);
    let mut out_tokens = Vec::with_capacity(128);
    let mut out_bytes = Vec::with_capacity(512);

    // Warm-up call
    tok.encode_into(
        SAMPLE_TEXT,
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut out_tokens,
    )
    .expect("warmup encode_into");
    tok.decode_into(&out_tokens, DecodeOptions::DEFAULT, &mut out_bytes)
        .expect("warmup decode_into");

    let cap_tokens = out_tokens.capacity();
    let cap_bytes = out_bytes.capacity();
    let cap_dp_score = scratch.dp_score_capacity();
    let cap_dp_prev = scratch.dp_prev_capacity();

    // Hot path repetition: must perform zero heap allocations
    for _ in 0..20 {
        scratch.clear();
        out_tokens.clear();
        out_bytes.clear();

        let allocs_before_encode = current_allocations();
        tok.encode_into(
            SAMPLE_TEXT,
            EncodeOptions::DEFAULT,
            &mut scratch,
            &mut out_tokens,
        )
        .expect("hot encode_into");
        let encode_allocs = current_allocations().saturating_sub(allocs_before_encode);
        assert_eq!(
            encode_allocs, 0,
            "UnigramTokenizer::encode_into performed {encode_allocs} heap allocations on hot path"
        );

        let allocs_before_decode = current_allocations();
        tok.decode_into(&out_tokens, DecodeOptions::DEFAULT, &mut out_bytes)
            .expect("hot decode_into");
        let decode_allocs = current_allocations().saturating_sub(allocs_before_decode);
        assert_eq!(
            decode_allocs, 0,
            "UnigramTokenizer::decode_into performed {decode_allocs} heap allocations on hot path"
        );

        // Capacity invariants
        assert_eq!(out_tokens.capacity(), cap_tokens);
        assert_eq!(out_bytes.capacity(), cap_bytes);
        assert_eq!(scratch.dp_score_capacity(), cap_dp_score);
        assert_eq!(scratch.dp_prev_capacity(), cap_dp_prev);
    }
}

#[test]
fn test_encode_and_decode_options_honoured() {
    let tok = BpeTokenizer::dummy();
    let mut scratch = EncodeScratch::new();

    let mut with_special = Vec::new();
    let mut without_special = Vec::new();

    tok.encode_into(
        "Hello world",
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut with_special,
    )
    .expect("encode with special");
    tok.encode_into(
        "Hello world",
        EncodeOptions::NO_SPECIAL,
        &mut scratch,
        &mut without_special,
    )
    .expect("encode without special");

    // With special tokens has BOS token prepended
    if let Some(bos) = tok.bos_token_id() {
        assert_eq!(with_special.first(), Some(&bos));
        assert_ne!(without_special.first(), Some(&bos));
    }

    // Decode options honour skip_special
    let mut decoded_all = Vec::new();
    let mut decoded_no_special = Vec::new();
    tok.decode_into(&with_special, DecodeOptions::KEEP_SPECIAL, &mut decoded_all)
        .expect("decode keep special");
    tok.decode_into(
        &with_special,
        DecodeOptions::DEFAULT,
        &mut decoded_no_special,
    )
    .expect("decode skip special");

    assert_ne!(decoded_all, decoded_no_special);
}

#[test]
fn test_default_trait_methods_match_into_methods() {
    let tok = BpeTokenizer::dummy();
    let text = "Consistency test across default and _into trait methods.";

    let default_encoded = tok.encode(text, true).expect("default encode");
    let mut into_encoded = Vec::new();
    let mut scratch = EncodeScratch::new();
    tok.encode_into(
        text,
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut into_encoded,
    )
    .expect("encode_into");
    assert_eq!(default_encoded, into_encoded);

    let default_decoded = tok.decode(&default_encoded, true).expect("default decode");
    let mut into_bytes = Vec::new();
    tok.decode_into(&default_encoded, DecodeOptions::DEFAULT, &mut into_bytes)
        .expect("decode_into");
    assert_eq!(default_decoded.as_bytes(), into_bytes.as_slice());
}

/// `BpeTokenizer::encode_into_sink` must not allocate once the caller-owned scratch is warm:
/// the intermediate token buffer lives in `EncodeScratch::token_buf`, not a per-call `Vec`.
#[test]
fn test_bpe_encode_into_sink_zero_alloc_after_warmup() {
    let tok = BpeTokenizer::dummy();
    let mut scratch = EncodeScratch::with_capacities(1024, 128);
    let mut expected = Vec::with_capacity(128);
    tok.encode_into(
        SAMPLE_TEXT,
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut expected,
    )
    .expect("reference encode_into");

    let mut sink_buf = [0u32; 128];

    // Warm-up call grows `scratch.token_buf` if needed.
    let mut warm_sink = flm_tokenizer::SliceTokenSink::new(&mut sink_buf);
    tok.encode_into_sink(SAMPLE_TEXT, true, &mut scratch, &mut warm_sink)
        .expect("warmup encode_into_sink");
    assert_eq!(warm_sink.as_slice(), expected.as_slice());

    for _ in 0..20 {
        let mut sink = flm_tokenizer::SliceTokenSink::new(&mut sink_buf);
        let allocs_before = current_allocations();
        tok.encode_into_sink(SAMPLE_TEXT, true, &mut scratch, &mut sink)
            .expect("hot encode_into_sink");
        let allocs = current_allocations().saturating_sub(allocs_before);
        assert_eq!(
            allocs, 0,
            "BpeTokenizer::encode_into_sink performed {allocs} heap allocations on hot path"
        );
        assert_eq!(sink.as_slice(), expected.as_slice());
    }
}

/// The chat-template path (`ChatTemplate::render_into_with_tokenizer`) used by prompt preparation
/// must reuse `EncodeScratch` (`text_buf`, `token_buf`, and BPE arena/heap) and perform 0 heap
/// allocations once warm.
#[test]
fn test_chat_template_render_into_zero_alloc_after_warmup() {
    use flm_tokenizer::{ChatMessage, ChatTemplate, PositionPlan, PromptPlan, ThinkingOption};

    let tok = BpeTokenizer::dummy();
    let tpl = ChatTemplate::new().with_thinking(ThinkingOption::Off);
    let messages = [
        ChatMessage::system("You are a concise assistant."),
        ChatMessage::user(SAMPLE_TEXT),
        ChatMessage::assistant("Understood, ready to assist."),
        ChatMessage::user("Follow-up prompt turn."),
    ];

    let mut scratch = EncodeScratch::with_capacities(1024, 256);
    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);

    // Warm-up pass
    tpl.render_into_with_tokenizer(&messages, &[], true, &tok, &mut plan, &mut scratch)
        .expect("warmup render_into_with_tokenizer");
    let expected_tokens = plan.flatten_tokens();
    assert_ne!(expected_tokens.len(), 0);

    for _ in 0..20 {
        scratch.clear();
        plan.clear();

        let allocs_before = current_allocations();
        tpl.render_into_with_tokenizer(&messages, &[], true, &tok, &mut plan, &mut scratch)
            .expect("hot render_into_with_tokenizer");
        let allocs = current_allocations().saturating_sub(allocs_before);
        assert_eq!(
            allocs, 0,
            "ChatTemplate::render_into_with_tokenizer performed {allocs} heap allocations on hot path"
        );
        assert_eq!(plan.as_flat_tokens(), Some(expected_tokens.as_slice()));
    }
}

/// `L180.F`: Production `BpeTokenizer` (`Tokenizer::encode_into`, `encode_into_sink`, and
/// `encode_to_vec`) on a `Metaspace` pre-tokenizer (`\u{2581}`) must reuse `EncodeScratch`
/// (`norm_text` + `token_buf` + BPE arena) with 0 heap allocations on warm calls.
#[test]
fn test_bpe_metaspace_encode_into_and_sink_zero_alloc_on_hot_path() {
    let metaspace_json = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": true,
            "vocab": {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "\u2581": 3,
                "T": 4,
                "h": 5,
                "e": 6,
                "q": 7,
                "u": 8,
                "i": 9,
                "c": 10,
                "k": 11,
                "\u2581T": 12,
                "\u2581The": 13,
                "he": 14,
                "<0x20>": 15
            },
            "merges": [
                "\u2581 T",
                "h e",
                "\u2581T he"
            ]
        },
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always"
        }
    }"#;
    let tok = BpeTokenizer::from_json_bytes(metaspace_json.as_bytes())
        .expect("parse Metaspace BpeTokenizer");
    let sample = "\u{2581}The quick \u{2581}The";
    let mut scratch = EncodeScratch::with_capacities(256, 64);
    let mut out_tokens = Vec::with_capacity(64);
    let mut sink_storage = [0_u32; 64];

    // Warm-up both `Tokenizer::encode_into` and `BpeTokenizer::encode_into_sink`
    tok.encode_into(
        sample,
        EncodeOptions::DEFAULT,
        &mut scratch,
        &mut out_tokens,
    )
    .expect("warmup Metaspace encode_into");
    let vec_tokens = tok
        .encode_to_vec(sample, EncodeOptions::DEFAULT)
        .expect("encode_to_vec parity");
    assert_eq!(out_tokens, vec_tokens);
    let trait_tokens = Tokenizer::encode(&tok, sample, false).expect("Tokenizer::encode parity");
    assert_eq!(out_tokens, trait_tokens);

    for _ in 0..32 {
        scratch.clear();
        out_tokens.clear();
        let before_into = current_allocations();
        tok.encode_into(
            sample,
            EncodeOptions::DEFAULT,
            &mut scratch,
            &mut out_tokens,
        )
        .expect("hot Metaspace encode_into");
        let into_allocs = current_allocations().saturating_sub(before_into);
        assert_eq!(
            into_allocs, 0,
            "Metaspace BpeTokenizer::encode_into performed {into_allocs} heap allocations on hot path"
        );

        let mut sink = flm_tokenizer::SliceTokenSink::new(&mut sink_storage);
        let before_sink = current_allocations();
        tok.encode_into_sink(sample, EncodeOptions::DEFAULT, &mut scratch, &mut sink)
            .expect("hot Metaspace encode_into_sink");
        let sink_allocs = current_allocations().saturating_sub(before_sink);
        assert_eq!(
            sink_allocs, 0,
            "Metaspace BpeTokenizer::encode_into_sink performed {sink_allocs} heap allocations on hot path"
        );
        assert_eq!(sink.as_slice(), out_tokens.as_slice());
    }
}
