// verification-level: V5
//! Unit tests for Unigram/`SentencePiece` tokenizer and `TokenizerConfig` list/Jinja handling (L12.48–L12.50).
#![cfg(test)]

use std::collections::HashMap;

use flm_tokenizer::{
    ChatMessage, ChatTemplate, Tokenizer, TokenizerConfig,
    unigram::{UnigramTokenizer, VocabEntry},
};

fn create_sample_unigram_vocab() -> Vec<VocabEntry> {
    vec![
        VocabEntry {
            piece: "<unk>".to_owned(),
            score: 0.0,
            id: 0,
        },
        VocabEntry {
            piece: "<s>".to_owned(),
            score: 0.0,
            id: 1,
        },
        VocabEntry {
            piece: "</s>".to_owned(),
            score: 0.0,
            id: 2,
        },
        VocabEntry {
            piece: "\u{2581}".to_owned(), // SPIECE_UNDERLINE
            score: -1.0,
            id: 3,
        },
        VocabEntry {
            piece: "\u{2581}H".to_owned(),
            score: -2.0,
            id: 4,
        },
        VocabEntry {
            piece: "\u{2581}He".to_owned(),
            score: -1.5,
            id: 5,
        },
        VocabEntry {
            piece: "ll".to_owned(),
            score: -1.8,
            id: 6,
        },
        VocabEntry {
            piece: "o".to_owned(),
            score: -1.0,
            id: 7,
        },
        VocabEntry {
            piece: "\u{2581}Hello".to_owned(),
            score: -0.5,
            id: 8,
        },
        VocabEntry {
            piece: "\u{2581}world".to_owned(),
            score: -0.8,
            id: 9,
        },
        VocabEntry {
            piece: "!".to_owned(),
            score: -0.2,
            id: 10,
        },
        // Byte fallback tokens: <0x00> .. <0xFF>
        VocabEntry {
            piece: "<0xE4>".to_owned(),
            score: -10.0,
            id: 11,
        },
        VocabEntry {
            piece: "<0xBD>".to_owned(),
            score: -10.0,
            id: 12,
        },
        VocabEntry {
            piece: "<0xA0>".to_owned(),
            score: -10.0,
            id: 13,
        },
    ]
}

#[test]
fn test_unigram_viterbi_encoding_and_decoding() {
    let entries = create_sample_unigram_vocab();
    let mut tok =
        UnigramTokenizer::from_entries(entries, Some(0), true).expect("valid unigram entries");
    tok.bos_token = Some(1);
    tok.eos_token = Some(2);
    assert!(tok.special_tokens.insert(1));
    assert!(tok.special_tokens.insert(2));

    let text = "Hello world!";
    let encoded = tok.encode(text, true).expect("encoding should succeed");

    assert_eq!(encoded.first(), Some(&1)); // <s>
    assert!(encoded.contains(&8)); // " Hello"
    assert!(encoded.contains(&9)); // " world"
    assert!(encoded.contains(&10)); // "!"

    let decoded = tok.decode(&encoded, true).expect("decoding should succeed");
    assert_eq!(decoded.trim(), "Hello world!");
}

#[test]
fn test_unigram_byte_fallback() {
    let entries = create_sample_unigram_vocab();
    let tok =
        UnigramTokenizer::from_entries(entries, Some(0), true).expect("valid unigram entries");

    // Character with bytes [0xE4, 0xBD, 0xA0]
    let text = "\u{4F60}";
    let encoded = tok.encode(text, false).expect("encode fallback");
    assert!(encoded.contains(&11)); // <0xE4>
    assert!(encoded.contains(&12)); // <0xBD>
    assert!(encoded.contains(&13)); // <0xA0>

    let decoded = tok.decode(&encoded, false).expect("decode fallback");
    assert_eq!(decoded.trim(), "\u{4F60}");
}

#[test]
fn test_unigram_rejects_empty_or_broken_values() {
    // Empty vocab must error instead of falling back to -100.0
    let empty_err = UnigramTokenizer::from_entries(Vec::new(), None, false);
    assert!(empty_err.is_err(), "empty entries must return an error");

    // Non-finite score must error
    let nan_entries = vec![VocabEntry {
        piece: "bad".to_owned(),
        score: f64::NAN,
        id: 0,
    }];
    assert!(
        UnigramTokenizer::from_entries(nan_entries, None, false).is_err(),
        "NaN score must return an error"
    );

    // Invalid hex byte token in decode must error
    let bad_hex_entries = vec![VocabEntry {
        piece: "<0xZZ>".to_owned(),
        score: -1.0,
        id: 0,
    }];
    let tok = UnigramTokenizer::from_entries(bad_hex_entries, None, true)
        .expect("vocab construction succeeds");
    assert!(
        tok.decode(&[0], false).is_err(),
        "invalid hex byte token <0xZZ> must fail during decoding"
    );

    // Unknown token ID in decode must error
    assert!(
        tok.decode(&[999], false).is_err(),
        "unknown token ID must fail during decoding"
    );
}

#[test]
fn test_tokenizer_config_eos_list_and_chat_template() {
    let json = serde_json::json!({
        "chat_template": "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}",
        "eos_token": ["<|im_end|>", "<|endoftext|>", "</s>"],
        "bos_token": "<s>",
        "pad_token": "<pad>",
        "added_tokens_decoder": {
            "100": {
                "content": "<|im_end|>",
                "special": true
            },
            "101": {
                "content": "<|endoftext|>",
                "special": true
            }
        }
    });

    let config = TokenizerConfig::from_json(&json);
    assert_eq!(config.eos_tokens.len(), 3);
    assert_eq!(config.bos_token, Some("<s>".to_owned()));

    let mut vocab = HashMap::new();
    vocab.insert("</s>".to_owned(), 2u32);

    let eos_ids = config.resolve_eos_ids(&vocab);
    assert_eq!(eos_ids.len(), 3);
    assert!(eos_ids.contains(&100));
    assert!(eos_ids.contains(&101));
    assert!(eos_ids.contains(&2));

    // A checkpoint's Jinja template is carried verbatim for the offline repack converter, which
    // turns it into a typed `md-tmpl` template. Nothing renders Jinja at run time: no Jinja engine
    // ships or builds (see docs/design/conformance_and_benchmarks.md §12, question 3).
    let template_str = config.chat_template.expect("chat template present");
    assert!(
        template_str.contains("{% for message in messages %}"),
        "the raw upstream template must survive parsing unmodified, got: {template_str}"
    );

    // Rendering uses the built-in template, which needs no engine.
    let messages = vec![
        ChatMessage::user("Hi there"),
        ChatMessage::assistant("Hello!"),
    ];
    let rendered = ChatTemplate::new()
        .render(&messages, false)
        .expect("built-in render");
    assert!(
        rendered.contains("Hi there") && rendered.contains("Hello!"),
        "both turns must appear in the render, got: {rendered}"
    );
}

#[test]
fn test_bpe_encode_add_special_flag() {
    use flm_tokenizer::BpeTokenizer;

    let dummy_tok = BpeTokenizer::dummy();
    let text = "Hello world";

    let with_special = dummy_tok.encode(text, true).expect("encode with special");
    let without_special = dummy_tok
        .encode(text, false)
        .expect("encode without special");

    assert_ne!(
        with_special, without_special,
        "add_special=true must differ from add_special=false when bos_token is configured"
    );
    assert_eq!(
        with_special.first(),
        dummy_tok.bos_token_id().as_ref(),
        "First token must be bos_token_id when add_special is true"
    );
    assert_eq!(
        &with_special[1..],
        without_special.as_slice(),
        "Remaining tokens must match encode without special"
    );
}

/// Ids used by the synthetic Qwen-shaped vocabulary below; only their relative identity matters.
const SYNTHETIC_END_OF_TEXT_ID: u32 = 44;
const SYNTHETIC_IM_END_ID: u32 = 46;

/// A `tokenizer.json` that, like Qwen's, carries `<|endoftext|>` *and* a distinct turn terminator.
fn qwen_shaped_tokenizer_json() -> serde_json::Value {
    serde_json::json!({
        "model": { "type": "BPE", "vocab": { "hi": 1 }, "merges": [] },
        "added_tokens": [
            { "id": SYNTHETIC_END_OF_TEXT_ID, "content": "<|endoftext|>", "special": true },
            { "id": 45, "content": "<|im_start|>", "special": true },
            { "id": SYNTHETIC_IM_END_ID, "content": "<|im_end|>", "special": true }
        ]
    })
}

#[test]
fn declared_eos_token_overrides_vocabulary_guess() {
    use flm_tokenizer::BpeTokenizer;

    let mut tok =
        BpeTokenizer::from_json(&qwen_shaped_tokenizer_json()).expect("synthetic tokenizer parses");
    assert_eq!(
        tok.eos_token_id(),
        Some(SYNTHETIC_END_OF_TEXT_ID),
        "without a config the only available guess is <|endoftext|>"
    );

    // `tokenizer_config.json` states the turn terminator explicitly; it must win.
    let config = TokenizerConfig::from_json(&serde_json::json!({ "eos_token": "<|im_end|>" }));
    tok.apply_config(&config);

    assert_eq!(
        tok.eos_token_id(),
        Some(SYNTHETIC_IM_END_ID),
        "the checkpoint's declared eos_token must override the <|endoftext|> guess, \
         otherwise a chat turn never terminates and repeats until the token cap"
    );
}

#[test]
fn multi_eos_tokens_from_tokenizer_and_generation_config() {
    use flm_tokenizer::BpeTokenizer;

    let mut tok =
        BpeTokenizer::from_json(&qwen_shaped_tokenizer_json()).expect("synthetic tokenizer parses");

    // Both <|im_end|> and <|endoftext|> are valid EOS tokens present in the vocabulary:
    assert!(tok.is_eos(SYNTHETIC_IM_END_ID));
    assert!(tok.is_eos(SYNTHETIC_END_OF_TEXT_ID));
    assert!(!tok.is_eos(45));

    // Even when tokenizer_config sets primary eos_token to <|im_end|>:
    let config = TokenizerConfig::from_json(&serde_json::json!({ "eos_token": "<|im_end|>" }));
    tok.apply_config(&config);
    assert_eq!(tok.eos_token_id(), Some(SYNTHETIC_IM_END_ID));
    assert!(tok.is_eos(SYNTHETIC_IM_END_ID));
    assert!(tok.is_eos(SYNTHETIC_END_OF_TEXT_ID));

    // When generation_config.json specifies multiple eos_token_id:
    let gen_cfg =
        serde_json::json!({ "eos_token_id": [SYNTHETIC_IM_END_ID, SYNTHETIC_END_OF_TEXT_ID] });
    assert!(tok.load_generation_config_json(&gen_cfg).is_ok());
    assert!(tok.is_eos(SYNTHETIC_IM_END_ID));
    assert!(tok.is_eos(SYNTHETIC_END_OF_TEXT_ID));
    assert!(!tok.is_eos(999));
}
