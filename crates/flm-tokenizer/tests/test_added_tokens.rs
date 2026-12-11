// verification-level: V5
//! Added-token behaviour observable through the public `BpeTokenizer` API.
//!
//! The automaton itself is exercised by the differential fuzz inside `added_tokens.rs`; these
//! tests pin the end-to-end contract: literals are split out of `<`-dense text wherever they
//! occur, the longest literal wins, and a literal never starts inside a multibyte character.
#![cfg(test)]

use std::collections::HashMap;

use flm_common::Result;
use flm_tokenizer::{
    BpeTokenizer, Tokenizer,
    bpe::{bytes_to_unicode, json_keys},
};
use serde_json::{Value, json};

/// Number of `<|special_N|>` literals registered as added tokens.
const SPECIAL_COUNT: u32 = 200;
/// First id handed to an added token; the byte-level vocabulary sits below it.
const FIRST_SPECIAL_ID: u32 = 256;
/// Id of the `<|endoftext|>` literal required by the `tokenizer.json` loader.
const END_OF_TEXT_ID: u32 = FIRST_SPECIAL_ID + SPECIAL_COUNT;
/// Id of the `<tool>` literal.
const TOOL_ID: u32 = END_OF_TEXT_ID + 1;
/// Id of the `<tool_call>` literal, which extends `<tool>`.
const TOOL_CALL_ID: u32 = TOOL_ID + 1;
/// Id of the `<|end▁of▁sentence|>` literal, whose text contains multibyte characters.
const END_OF_SENTENCE_ID: u32 = TOOL_CALL_ID + 1;
/// Number of HTML rows in the `<`-dense document.
const HTML_ROWS: usize = 64;

/// Literals with fixed ids.
const NAMED_LITERALS: &[(&str, u32)] = &[
    ("<|endoftext|>", END_OF_TEXT_ID),
    ("<tool>", TOOL_ID),
    ("<tool_call>", TOOL_CALL_ID),
    ("<|end▁of▁sentence|>", END_OF_SENTENCE_ID),
];

/// Every added-token literal with its id.
fn added_tokens() -> Vec<(String, u32)> {
    (0..SPECIAL_COUNT)
        .map(|n| (format!("<|special_{n}|>"), FIRST_SPECIAL_ID + n))
        .chain(
            NAMED_LITERALS
                .iter()
                .map(|&(text, id)| (text.to_owned(), id)),
        )
        .collect()
}

/// A byte-level tokenizer without merges plus the added tokens: every plain byte encodes to its
/// own id, so expected encodings can be written down by hand.
fn tokenizer() -> Result<BpeTokenizer> {
    let byte_chars = bytes_to_unicode();
    let vocab: HashMap<String, u32> = (0u8..=255)
        .zip(byte_chars.iter())
        .map(|(byte, ch)| (ch.to_string(), u32::from(byte)))
        .collect();
    let added: Vec<Value> = added_tokens()
        .into_iter()
        .map(|(content, id)| {
            json!({
                json_keys::CONTENT: content,
                json_keys::ID: id,
                json_keys::SPECIAL: true,
            })
        })
        .collect();
    let tokenizer_json = json!({
        json_keys::MODEL: {
            json_keys::VOCAB: vocab,
            json_keys::MERGES: []
        },
        json_keys::ADDED_TOKENS: added,
    });
    BpeTokenizer::from_json(&tokenizer_json)
}

/// Ids of `text` when nothing in it is an added token: one id per byte.
fn byte_ids(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

#[test]
fn test_html_heavy_text_without_literals_encodes_byte_by_byte() -> Result<()> {
    let tok = tokenizer()?;
    let html = "<div><p>quick</p><a href=\"/fox\">fox</a><br/><i>dog</i></div>\n".repeat(HTML_ROWS);
    assert_eq!(tok.encode(&html, false)?, byte_ids(&html));
    Ok(())
}

#[test]
fn test_every_special_literal_is_split_out_of_html() -> Result<()> {
    let tok = tokenizer()?;
    let mut html = String::new();
    let mut expected = Vec::new();
    for n in 0..SPECIAL_COUNT {
        let row = format!("<li><|special_{n}|></li>");
        html.push_str(&row);
        expected.extend(byte_ids("<li>"));
        expected.push(FIRST_SPECIAL_ID + n);
        expected.extend(byte_ids("</li>"));
    }
    assert_eq!(tok.encode(&html, true)?, expected);
    Ok(())
}

#[test]
fn test_longest_literal_wins_and_its_prefix_still_matches_alone() -> Result<()> {
    let tok = tokenizer()?;
    let mut expected = byte_ids("a");
    expected.push(TOOL_CALL_ID);
    expected.extend(byte_ids("b"));
    expected.push(TOOL_ID);
    expected.extend(byte_ids("_c"));
    assert_eq!(tok.encode("a<tool_call>b<tool>_c", true)?, expected);
    Ok(())
}

#[test]
fn test_broken_off_literal_prefix_is_plain_text() -> Result<()> {
    let tok = tokenizer()?;
    let text = "<|special_1|<|special_2|>";
    let mut expected = byte_ids("<|special_1|");
    expected.push(FIRST_SPECIAL_ID + 2);
    assert_eq!(tok.encode(text, true)?, expected);
    Ok(())
}

#[test]
fn test_adjacent_literals_are_all_recognised() -> Result<()> {
    let tok = tokenizer()?;
    let text = "<|special_3|><|special_3|><|endoftext|>";
    assert_eq!(
        tok.encode(text, true)?,
        vec![FIRST_SPECIAL_ID + 3, FIRST_SPECIAL_ID + 3, END_OF_TEXT_ID]
    );
    Ok(())
}

#[test]
fn test_multibyte_literal_inside_multibyte_prose() -> Result<()> {
    let tok = tokenizer()?;
    let text = "日本語<|end▁of▁sentence|>😀";
    let mut expected = byte_ids("日本語");
    expected.push(END_OF_SENTENCE_ID);
    expected.extend(byte_ids("😀"));
    assert_eq!(tok.encode(text, true)?, expected);
    Ok(())
}

#[test]
fn test_literal_never_starts_inside_a_multibyte_character() -> Result<()> {
    let tok = tokenizer()?;
    let text = "é日😀▁ü".repeat(HTML_ROWS);
    assert!(!text.contains('<'));
    assert_eq!(tok.encode(&text, false)?, byte_ids(&text));
    Ok(())
}

#[test]
fn test_round_trip_through_decode_preserves_literals() -> Result<()> {
    let tok = tokenizer()?;
    let text = "x<|special_7|>y<tool_call>z<|endoftext|>";
    let ids = tok.encode(text, true)?;
    assert_eq!(tok.decode(&ids, false)?, text);
    Ok(())
}
