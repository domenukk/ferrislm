// verification-level: V5
//! Tests for the byte-level tokenizer fixture used by dummy-model tests.
#![cfg(test)]

use std::sync::Arc;

use flm_testkit::tiny_tokenizer::{MIN_VOCAB_SIZE, TINY_MODEL_VOCAB_SIZE, write_tiny_tokenizer};
use flm_tokenizer::{
    Tokenizer,
    chat_template::{ChatMessage, ChatTemplate},
};

/// A rendered chat prompt must encode entirely within the tiny vocabulary.
///
/// This is the regression the fixture exists for: the production tokenizer maps `<|role_end|>` to
/// id 156 895, so a chat prompt tokenized with it cannot be embedded by a tiny dummy model.
#[test]
fn test_tiny_tokenizer_encodes_chat_prompt_within_tiny_vocab() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_tiny_tokenizer(dir.path(), TINY_MODEL_VOCAB_SIZE).expect("write fixture");
    let tokenizer: Arc<dyn Tokenizer> =
        flm_tokenizer::load_tokenizer_from_file(&path).expect("load fixture");

    let prompt = ChatTemplate::new()
        .render(&[ChatMessage::user("Hi")], true)
        .expect("render chat prompt");
    let ids = tokenizer.encode(&prompt, true).expect("encode prompt");

    assert!(!ids.is_empty(), "a rendered prompt must produce tokens");
    let max_id = usize::try_from(ids.iter().copied().max().expect("non-empty"))
        .expect("token id fits usize");
    assert!(
        max_id < TINY_MODEL_VOCAB_SIZE,
        "token id {max_id} must fit a {TINY_MODEL_VOCAB_SIZE} row embedding table"
    );

    let decoded = tokenizer.decode(&ids, false).expect("decode");
    assert!(
        decoded.contains("Hi"),
        "round trip lost the prompt: {decoded}"
    );
}

/// A `vocab_size` too small to hold the fixture's own ids must fail at write time, not later as an
/// out-of-range embedding lookup inside a forward pass.
#[test]
fn test_tiny_tokenizer_rejects_undersized_vocab() {
    let dir = tempfile::tempdir().expect("tempdir");
    let err = write_tiny_tokenizer(dir.path(), MIN_VOCAB_SIZE - 1).expect_err("must fail loudly");
    let message = format!("{err}");
    assert!(
        message.contains(&MIN_VOCAB_SIZE.to_string()),
        "error must name the required size: {message}"
    );
}
