//! Byte-level tokenizer fixture for tests that exercise the dummy-model path.
//!
//! The shipped tokenizer maps its special tokens to the production model's ids (`<|role_end|>` is
//! 156 895), which no tiny test model can index: a dummy model's embedding table has exactly
//! `vocab_size` rows. This fixture writes a self-consistent byte-level tokenizer whose every id is
//! below [`MIN_VOCAB_SIZE`], so a tiny config can embed everything the tokenizer emits.

use std::{
    fs,
    path::{Path, PathBuf},
};

use flm_common::{Error, Result};
use flm_tokenizer::bpe::{bytes_to_unicode, default_tokens, filenames, json_keys};
use serde_json::{Map, Value};

/// Byte-level tokens occupy ids `0..BYTE_TOKEN_COUNT`, one per possible byte value.
const BYTE_TOKEN_COUNT: usize = 256;

/// Special tokens, appended directly after the byte tokens in this order.
const SPECIAL_TOKENS: [&str; 3] = [
    default_tokens::TOKEN_START_OF_TEXT,
    default_tokens::TOKEN_END_OF_TEXT,
    default_tokens::TOKEN_ROLE_END,
];

/// Smallest `vocab_size` a model config may declare while still being able to embed every token
/// this fixture can emit.
pub const MIN_VOCAB_SIZE: usize = BYTE_TOKEN_COUNT + SPECIAL_TOKENS.len();

/// Row counts are quantized in groups of this many elements.
const QUANT_GROUP_ALIGNMENT: usize = 64;

/// The `vocab_size` a tiny test config should declare when paired with this fixture.
///
/// It is the smallest group-aligned size that holds [`MIN_VOCAB_SIZE`] ids. Three orders of
/// magnitude below the production vocabulary, so a dummy model's embedding table and LM head
/// stay negligible.
///
/// Derived rather than hardcoded: a literal could drift below the ids the fixture emits, and the
/// mismatch would only surface deep in a forward pass as an out-of-range embedding lookup.
pub const TINY_MODEL_VOCAB_SIZE: usize = MIN_VOCAB_SIZE.next_multiple_of(QUANT_GROUP_ALIGNMENT);

/// Keys of the `tokenizer.json` and `special_tokens_map.json` schemas.
/// Model family the fixture declares under `model.type`; must match what `BpeTokenizer::from_json` accepts.
const MODEL_TYPE_BPE: &str = "BPE";

/// Insert into a freshly built map, rejecting collisions instead of silently overwriting.
fn insert_unique(map: &mut Map<String, Value>, key: &str, value: Value) -> Result<()> {
    if map.insert(key.to_owned(), value).is_some() {
        return Err(Error::Config(format!(
            "duplicate key {key} while building the tiny tokenizer fixture"
        )));
    }
    Ok(())
}

/// Serialize `value` to `path` as pretty JSON.
fn write_json(path: &Path, value: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| Error::Config(format!("failed to serialize {}: {e}", path.display())))?;
    fs::write(path, text)?;
    Ok(())
}

/// Build the `vocab` map: one entry per byte, then the special tokens.
fn build_vocab() -> Result<Map<String, Value>> {
    let mut vocab = Map::new();
    for (byte, ch) in bytes_to_unicode().into_iter().enumerate() {
        insert_unique(&mut vocab, &ch.to_string(), Value::from(byte))?;
    }
    for (offset, token) in SPECIAL_TOKENS.into_iter().enumerate() {
        insert_unique(&mut vocab, token, Value::from(BYTE_TOKEN_COUNT + offset))?;
    }
    Ok(vocab)
}

/// Build the `added_tokens` array declaring the special tokens.
fn build_added_tokens() -> Result<Vec<Value>> {
    let mut added = Vec::with_capacity(SPECIAL_TOKENS.len());
    for (offset, token) in SPECIAL_TOKENS.into_iter().enumerate() {
        let mut entry = Map::new();
        insert_unique(
            &mut entry,
            json_keys::ID,
            Value::from(BYTE_TOKEN_COUNT + offset),
        )?;
        insert_unique(&mut entry, json_keys::CONTENT, Value::from(token))?;
        insert_unique(&mut entry, json_keys::SPECIAL, Value::Bool(true))?;
        added.push(Value::Object(entry));
    }
    Ok(added)
}

/// Write `tokenizer.json` and `special_tokens_map.json` for a byte-level tokenizer into `dir`,
/// returning the path of the written `tokenizer.json`.
///
/// # Errors
/// Returns an error if `vocab_size` is below [`MIN_VOCAB_SIZE`] — a model that small could not
/// embed the tokenizer's own special tokens — or if either file cannot be written.
pub fn write_tiny_tokenizer(dir: &Path, vocab_size: usize) -> Result<PathBuf> {
    if vocab_size < MIN_VOCAB_SIZE {
        return Err(Error::Config(format!(
            "vocab_size {vocab_size} is below the {MIN_VOCAB_SIZE} ids the tiny tokenizer emits"
        )));
    }

    let mut model = Map::new();
    insert_unique(&mut model, json_keys::TYPE, Value::from(MODEL_TYPE_BPE))?;
    insert_unique(&mut model, json_keys::VOCAB, Value::Object(build_vocab()?))?;
    insert_unique(&mut model, json_keys::MERGES, Value::Array(Vec::new()))?;

    let mut root = Map::new();
    insert_unique(&mut root, json_keys::MODEL, Value::Object(model))?;
    insert_unique(
        &mut root,
        json_keys::ADDED_TOKENS,
        Value::Array(build_added_tokens()?),
    )?;

    let mut specials = Map::new();
    insert_unique(
        &mut specials,
        json_keys::BOS_TOKEN,
        Value::from(default_tokens::TOKEN_START_OF_TEXT),
    )?;
    insert_unique(
        &mut specials,
        json_keys::EOS_TOKEN,
        Value::from(default_tokens::TOKEN_ROLE_END),
    )?;
    insert_unique(
        &mut specials,
        json_keys::PAD_TOKEN,
        Value::from(default_tokens::TOKEN_END_OF_TEXT),
    )?;

    let tokenizer_path = dir.join(filenames::TOKENIZER_JSON);
    write_json(&tokenizer_path, &Value::Object(root))?;
    write_json(
        &dir.join(filenames::SPECIAL_TOKENS_MAP_JSON),
        &Value::Object(specials),
    )?;
    Ok(tokenizer_path)
}
