// verification-level: V5
//! `L149.B.3`: bytes the vocabulary cannot represent resolve to the declared `unk_token` or fail
//! with [`Error::UnencodableByte`]; they never become token `0`.
//!
//! `flm-tiny` has no byte-level symbols for `0x9F`, `0xA0` and `0xAD`, so `ß` (`C3 9F`) and `🦀`
//! (`F0 9F A6 80`) used to encode `0x9F` as token `0` (`!`), and `/tokenize` → `/detokenize` of
//! `"Grüße 🦀"` returned `"Grü!e !"`.
#![cfg(test)]

mod common;

use std::{
    fs,
    path::{Path, PathBuf},
};

use common::{TokenizerFixtureKind, resolve_fixture_dir};
use flm_common::{Error, TokenId};
use flm_tokenizer::{
    BpeTokenizer, Tokenizer,
    bpe_constants::dummy_tokens,
    compile_flmtok_in_dir, compute_source_digest, deserialize_bpe,
    flmtok::{COMPANION_FILES, HEADER_LEN, SECTION_ALIGN},
    load_tokenizer_from_dir, serialize_bpe,
};
use serde_json::Value;
use tempfile::TempDir;

/// Model fixtures directory relative to this crate.
const MODELS_DIR_REL: &str = "../../models";
/// Byte-level BPE fixture whose vocabulary lacks three byte symbols.
const TINY_MODEL: &str = "flm-tiny";
/// Bytes `flm-tiny` has no symbol for.
const TINY_MISSING_BYTES: [u8; 3] = [0x9F, 0xA0, 0xAD];
/// Text with a byte outside the `flm-tiny` vocabulary: `ß` is `C3 9F`, `🦀` is `F0 9F A6 80`.
const UNENCODABLE_TEXT: &str = "Grüße 🦀";
/// First byte of [`UNENCODABLE_TEXT`] without a symbol, and how often it occurs there.
const FIRST_UNENCODABLE_BYTE: u8 = 0x9F;
const FIRST_UNENCODABLE_BYTE_COUNT: usize = 2;
/// ASCII text `flm-tiny` can encode.
const ASCII_TEXT: &str = "Hello world";
/// `flm-tiny` token `0` (`!`), the id missing bytes used to encode to.
const TOKEN_ZERO: u32 = 0;
/// `flm-tiny` added special token declared as `unk_token` by the unknown-token tests.
const TINY_UNK_NAME: &str = "<|endoftext|>";
const TINY_UNK_ID: u32 = 254;
/// A name no vocabulary contains.
const UNKNOWN_UNK_NAME: &str = "<l149-not-in-vocab>";
/// Text every production vocabulary must round-trip: ASCII, Latin-1, CJK and emoji.
const ROUND_TRIP_TEXT: &str = "Hello, Grüße aus Zürich! 日本語のテキスト 🦀🚀";
/// Production checkpoints whose vocabularies must cover every byte.
const PRODUCTION_MODELS: [&str; 4] = ["minicpm5-2b", "edge0-8b", "gemma-4-e4b", "edge0-35b"];
/// `tokenizer.json` keys edited by the tests.
const MODEL_KEY: &str = "model";
const UNK_TOKEN_KEY: &str = "unk_token";
/// Byte offsets of the `.flmtok` header counts of the sections before the byte table.
const EOS_COUNT_OFFSET: usize = 72;
const TOKEN_KINDS_COUNT_OFFSET: usize = 76;
/// Bytes per stored token id.
const WORD_BYTES: usize = 4;
/// Magic of the previous `.flmtok` format, which stored missing bytes as token `0`.
const V2_MAGIC: &[u8; 8] = b"FLMTOK02";
/// Fragment of the recompile hint in `.flmtok` load errors.
const RECOMPILE_FRAGMENT: &str = "flm repack";

fn model_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_REL)
        .join(name)
}

fn require_model_dir(name: &str) -> PathBuf {
    if name == TINY_MODEL {
        return resolve_fixture_dir(TokenizerFixtureKind::FlmTiny).expect("flm-tiny fixture");
    }
    let dir = model_dir(name);
    assert!(dir.is_dir(), "model fixture {} is missing", dir.display());
    dir
}

fn tiny_json() -> Result<Value, Box<dyn std::error::Error>> {
    let path = require_model_dir(TINY_MODEL).join("tokenizer.json");
    let text = fs::read_to_string(&path)?;
    let parsed = serde_json::from_str(&text)?;
    Ok(parsed)
}

fn tiny_json_with_unk(unk_name: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let mut json = tiny_json()?;
    if let Some(model) = json.get_mut(MODEL_KEY).and_then(Value::as_object_mut) {
        model.insert(UNK_TOKEN_KEY.to_owned(), Value::String(unk_name.to_owned()));
    }
    Ok(json)
}

/// Copy the `flm-tiny` companion files into a fresh directory, optionally replacing
/// `tokenizer.json`.
fn tiny_companion_copy(
    tokenizer_json: Option<&Value>,
) -> Result<TempDir, Box<dyn std::error::Error>> {
    let source = require_model_dir(TINY_MODEL);
    let dir = TempDir::new()?;
    for name in COMPANION_FILES {
        let from = source.join(name);
        if from.is_file() {
            fs::copy(&from, dir.path().join(name))?;
        }
    }
    if let Some(json) = tokenizer_json {
        let text = serde_json::to_string(json)?;
        fs::write(dir.path().join("tokenizer.json"), text)?;
    }
    Ok(dir)
}

/// Compile `dir` to `tokenizer.flmtok` and load it back with digest validation.
fn compiled_round_trip(dir: &Path) -> flm_common::Result<BpeTokenizer> {
    let flmtok = compile_flmtok_in_dir(dir)?;
    let digest = compute_source_digest(dir)?;
    BpeTokenizer::from_flmtok_file(flmtok, Some(digest))
}

fn assert_rejects_first_missing_byte(tok: &dyn Tokenizer) {
    let res = tok.encode(UNENCODABLE_TEXT, false);
    assert!(
        matches!(
            res,
            Err(Error::UnencodableByte {
                byte: FIRST_UNENCODABLE_BYTE
            })
        ),
        "expected UnencodableByte({FIRST_UNENCODABLE_BYTE}) for {UNENCODABLE_TEXT:?}, got {res:?}"
    );
}

const fn aligned(len: usize) -> usize {
    len.div_ceil(SECTION_ALIGN) * SECTION_ALIGN
}

fn header_count(bytes: &[u8], offset: usize) -> usize {
    match bytes.get(offset..offset + WORD_BYTES) {
        Some(slice) => match <[u8; WORD_BYTES]>::try_from(slice) {
            Ok(word) => u32::from_le_bytes(word) as usize,
            Err(_err) => 0,
        },
        None => 0,
    }
}

/// Byte offset of `.flmtok` section 3 (the byte table).
fn byte_table_offset(bytes: &[u8]) -> usize {
    HEADER_LEN
        + aligned(header_count(bytes, EOS_COUNT_OFFSET) * WORD_BYTES)
        + aligned(header_count(bytes, TOKEN_KINDS_COUNT_OFFSET))
}

#[test]
fn tiny_vocabulary_rejects_bytes_without_a_symbol() {
    let tok = load_tokenizer_from_dir(require_model_dir(TINY_MODEL)).expect("load flm-tiny");
    assert_rejects_first_missing_byte(tok.as_ref());

    let ascii = tok.encode(ASCII_TEXT, false).expect("encode ASCII");
    assert_eq!(tok.decode(&ascii, false).expect("decode ASCII"), ASCII_TEXT);

    let bpe =
        BpeTokenizer::from_directory(require_model_dir(TINY_MODEL)).expect("load flm-tiny BPE");
    let missing: Vec<u8> = bpe.byte_table().missing_bytes().collect();
    assert_eq!(missing, TINY_MISSING_BYTES);
    assert_eq!(bpe.byte_table().unk(), None);
}

#[test]
fn declared_unk_token_stands_in_for_missing_bytes() {
    let json = tiny_json_with_unk(TINY_UNK_NAME).expect("tiny json with unk");
    let tok = BpeTokenizer::from_json(&json).expect("load with unk");
    assert_eq!(tok.byte_table().unk(), Some(TINY_UNK_ID));

    let ids = tok
        .encode(UNENCODABLE_TEXT, false)
        .expect("encode with unk");
    let unk_count = ids.iter().filter(|&&id| id == TINY_UNK_ID).count();
    assert_eq!(unk_count, FIRST_UNENCODABLE_BYTE_COUNT, "ids {ids:?}");
    assert!(
        !ids.contains(&TOKEN_ZERO),
        "missing bytes became token 0: {ids:?}"
    );
}

#[test]
fn unk_token_outside_the_vocabulary_fails_at_load() {
    let json = tiny_json_with_unk(UNKNOWN_UNK_NAME).expect("tiny json with unk");
    let err = BpeTokenizer::from_json(&json).expect_err("an unknown unk_token must fail the load");
    assert!(
        matches!(&err, Error::Config(message) if message.contains(UNKNOWN_UNK_NAME)),
        "unexpected error: {err}"
    );
}

#[test]
fn programmatic_vocabularies_declare_their_unknown_token() {
    let mock_ids = BpeTokenizer::mock()
        .encode(ASCII_TEXT, false)
        .expect("the mock encodes through its declared <unk>");
    assert_eq!(mock_ids, vec![dummy_tokens::UNK_ID.get(); ASCII_TEXT.len()]);

    let strict = BpeTokenizer::from_vocab(dummy_tokens::build_mock_vocab(), None, None);
    match strict.encode(ASCII_TEXT, false) {
        Err(Error::UnencodableByte { byte }) => assert_eq!(Some(byte), ASCII_TEXT.bytes().next()),
        other => panic!("expected UnencodableByte without an unknown token, got {other:?}"),
    }

    let declared = strict
        .with_unk_token(dummy_tokens::FILLER_FIRST_ID)
        .expect("declare a vocabulary token as the unknown token");
    let ids = declared
        .encode(ASCII_TEXT, false)
        .expect("encode through the declared unknown token");
    assert_eq!(
        ids,
        vec![dummy_tokens::FILLER_FIRST_ID.get(); ASCII_TEXT.len()]
    );

    let outside = TokenId::new(dummy_tokens::MOCK_VOCAB_SIZE);
    let err = declared
        .with_unk_token(outside)
        .expect_err("an unknown token outside the vocabulary must be rejected");
    assert!(matches!(err, Error::Config(_)), "unexpected error: {err}");
}

#[test]
fn production_vocabularies_cover_every_byte_and_round_trip() {
    let _optional_edge0 = resolve_fixture_dir(TokenizerFixtureKind::OptionalEdge08b);
    let mut failures = Vec::new();
    for name in PRODUCTION_MODELS {
        let dir = model_dir(name);
        if !dir.join("tokenizer.json").is_file() {
            continue;
        }
        let tok = BpeTokenizer::from_directory(&dir).expect("load production tokenizer");
        let missing: Vec<u8> = tok.byte_table().missing_bytes().collect();
        if !missing.is_empty() {
            failures.push(format!("{name}: no symbol for bytes {missing:02X?}"));
        }
        let ids = tok
            .encode(ROUND_TRIP_TEXT, false)
            .expect("encode round-trip text");
        let decoded = tok.decode(&ids, false).expect("decode round-trip text");
        if decoded != ROUND_TRIP_TEXT {
            failures.push(format!("{name}: round trip returned {decoded:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn flmtok_round_trip_keeps_missing_bytes_missing() {
    let json_tok =
        BpeTokenizer::from_directory(require_model_dir(TINY_MODEL)).expect("load flm-tiny");
    let dir = tiny_companion_copy(None).expect("copy companion files");
    let compiled = compiled_round_trip(dir.path()).expect("compiled round trip");
    assert_eq!(compiled.byte_table(), json_tok.byte_table());
    assert_rejects_first_missing_byte(&compiled);
}

#[test]
fn flmtok_round_trip_keeps_the_declared_unk_token() {
    let json = tiny_json_with_unk(TINY_UNK_NAME).expect("tiny json with unk");
    let dir = tiny_companion_copy(Some(&json)).expect("copy companion files");
    let compiled = compiled_round_trip(dir.path()).expect("compiled round trip");
    assert_eq!(compiled.byte_table().unk(), Some(TINY_UNK_ID));
    let ids = compiled
        .encode(UNENCODABLE_TEXT, false)
        .expect("encode with unk");
    assert!(ids.contains(&TINY_UNK_ID), "ids {ids:?}");
}

#[test]
fn flmtok_rejects_a_byte_table_that_maps_a_missing_byte_to_token_zero() {
    let tok = BpeTokenizer::from_directory(require_model_dir(TINY_MODEL)).expect("load flm-tiny");
    let mut bytes = serialize_bpe(&tok, [0; 32]).expect("serialize");
    let slot = byte_table_offset(&bytes) + usize::from(FIRST_UNENCODABLE_BYTE) * WORD_BYTES;
    bytes
        .get_mut(slot..slot + WORD_BYTES)
        .expect("byte table slot")
        .copy_from_slice(&TOKEN_ZERO.to_le_bytes());
    let err = deserialize_bpe(&bytes, None).expect_err("token 0 for 0x9F must be rejected");
    let message = err.to_string();
    assert!(
        message.contains("0x9F") && message.contains(RECOMPILE_FRAGMENT),
        "unexpected error: {message}"
    );
}

#[test]
fn flmtok_rejects_the_previous_format_with_a_recompile_hint() {
    let tok = BpeTokenizer::from_directory(require_model_dir(TINY_MODEL)).expect("load flm-tiny");
    let mut bytes = serialize_bpe(&tok, [0; 32]).expect("serialize");
    bytes
        .get_mut(..V2_MAGIC.len())
        .expect("magic")
        .copy_from_slice(V2_MAGIC);
    let err = deserialize_bpe(&bytes, None).expect_err("a v2 file must be rejected");
    assert!(
        err.to_string().contains(RECOMPILE_FRAGMENT),
        "unexpected error: {err}"
    );
}
