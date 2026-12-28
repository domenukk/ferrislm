//! Constants and default token definitions for BPE tokenizer.

/// Vocabulary size for raw byte tokens (0..=255).
pub const BYTE_VOCAB_SIZE: usize = 256;

/// Upper bound (`2,097,152` tokens) on dense vocabulary ID tables across `.flmtok`, JSON, and GGUF loaders.
pub const MAX_TOKENIZER_VOCAB_SIZE: usize = 2_097_152;

/// Maximum byte length of a single-token word indexed in the speculative `direct_trie`.
pub const MAX_DIRECT_TRIE_TOKEN_BYTES: usize = 24;

/// Default token ID constants for Bailing / Flm-8b and standard `HuggingFace` families.
pub mod default_tokens {
    use flm_common::TokenId;

    /// Default End-Of-Sequence token ID (`<|role_end|>`).
    pub const EOS_TOKEN_ID: TokenId = TokenId::new(156_895);
    /// Default Padding token ID (`<|endoftext|>`).
    pub const PAD_TOKEN_ID: TokenId = TokenId::new(156_892);
    /// Role end token string literal.
    pub const TOKEN_ROLE_END: &str = "<|role_end|>";
    /// `ChatML` turn end token string literal (`<|im_end|>`).
    pub const TOKEN_IM_END: &str = "<|im_end|>";
    /// Start of text token string literal.
    pub const TOKEN_START_OF_TEXT: &str = "<|startoftext|>";
    /// End of text token string literal.
    pub const TOKEN_END_OF_TEXT: &str = "<|endoftext|>";
    /// Llama-3 turn end token string literal (`<|eot_id|>`).
    pub const TOKEN_EOT_ID: &str = "<|eot_id|>";
    /// Llama-3 end-of-text token string literal (`<|end_of_text|>`).
    pub const TOKEN_LLAMA_END_OF_TEXT: &str = "<|end_of_text|>";
    /// Standard `SentencePiece` / Mistral EOS token string literal (`</s>`).
    pub const TOKEN_SLASH_S: &str = "</s>";
    /// Gemma / generic EOS token string literal (`<eos>`).
    pub const TOKEN_EOS_TAG: &str = "<eos>";
    /// Generic `<|eos|>` token string literal.
    pub const TOKEN_PIPE_EOS: &str = "<|eos|>";
}

/// Standard filenames for `HuggingFace` tokenizer assets and ferrisLM precompiled format.
pub mod filenames {
    /// File containing tokenizer model vocab, merges, and added tokens.
    pub const TOKENIZER_JSON: &str = "tokenizer.json";
    /// Precompiled binary tokenizer artefact.
    pub const TOKENIZER_FLMTOK: &str = "tokenizer.flmtok";
    /// File containing special tokens mappings.
    pub const SPECIAL_TOKENS_MAP_JSON: &str = "special_tokens_map.json";
    /// File containing tokenizer configuration options.
    pub const TOKENIZER_CONFIG_JSON: &str = "tokenizer_config.json";
    /// File containing generation configuration options.
    pub const GENERATION_CONFIG_JSON: &str = "generation_config.json";
    /// File containing model architecture configuration.
    pub const CONFIG_JSON: &str = "config.json";
}

/// Keys of the `tokenizer.json` schema.
pub mod json_keys {
    /// Key holding the tokenizer model object.
    pub const MODEL: &str = "model";
    /// Key naming the tokenizer model family (`BPE`, `Unigram`, ...).
    pub const TYPE: &str = "type";
    /// Vocabulary map key.
    pub const VOCAB: &str = "vocab";
    /// Added special tokens array key.
    pub const ADDED_TOKENS: &str = "added_tokens";
    /// BPE merges list key.
    pub const MERGES: &str = "merges";
    /// Token string content key.
    pub const CONTENT: &str = "content";
    /// Token numeric ID key.
    pub const ID: &str = "id";
    /// Special token flag key.
    pub const SPECIAL: &str = "special";
    /// End-of-sequence token string key.
    pub const EOS_TOKEN: &str = "eos_token";
    /// End-of-sequence token ID key.
    pub const EOS_TOKEN_ID: &str = "eos_token_id";
    /// Beginning-of-sequence token string key.
    pub const BOS_TOKEN: &str = "bos_token";
    /// Padding token string key.
    pub const PAD_TOKEN: &str = "pad_token";
    /// Unknown token numeric ID key.
    pub const UNK_ID: &str = "unk_id";
    /// Byte fallback enablement boolean key.
    pub const BYTE_FALLBACK: &str = "byte_fallback";
    /// Normalizer object key.
    pub const NORMALIZER: &str = "normalizer";
    /// Top-level key of the pre-tokenizer declaration.
    pub const PRE_TOKENIZER: &str = "pre_tokenizer";
}

/// Strongly-typed token IDs of the mock tokenizer returned by [`crate::bpe::BpeTokenizer::mock`].
pub mod mock_tokens {
    use flm_common::TokenId;

    /// Unknown token string.
    pub const UNK: &str = "<unk>";
    /// Beginning-of-sequence token string.
    pub const BOS: &str = "<s>";
    /// End-of-sequence token string.
    pub const EOS: &str = "</s>";
    /// Chat turn start token string.
    pub const IM_START: &str = "<|im_start|>";
    /// Chat turn end token string.
    pub const IM_END: &str = "<|im_end|>";
    /// Number of tokens in the mock vocabulary; no mock id reaches it.
    pub const MOCK_VOCAB_SIZE: u32 = 2048;
    /// Strongly-typed [`TokenId`] of [`UNK`].
    pub const UNK_ID: TokenId = TokenId::new(0);
    /// Strongly-typed [`TokenId`] of [`BOS`].
    pub const BOS_ID: TokenId = TokenId::new(1);
    /// Strongly-typed [`TokenId`] of [`EOS`].
    pub const EOS_ID: TokenId = TokenId::new(2);
    /// Strongly-typed [`TokenId`] of [`IM_START`].
    pub const IM_START_ID: TokenId = TokenId::new(3);
    /// Strongly-typed [`TokenId`] of [`IM_END`].
    pub const IM_END_ID: TokenId = TokenId::new(4);
    /// First [`TokenId`] of the `<mock_N>` filler tokens.
    pub const FILLER_FIRST_ID: TokenId = TokenId::new(5);
    /// Strongly-typed [`TokenId`] of `<|endoftext|>`, mirroring the production pad token.
    pub const END_OF_TEXT_ID: TokenId = TokenId::new(MOCK_VOCAB_SIZE - 2);
    /// Strongly-typed [`TokenId`] of `<|role_end|>`, the mock end-of-sequence token.
    pub const ROLE_END_ID: TokenId = TokenId::new(MOCK_VOCAB_SIZE - 1);

    /// Build the default mock vocabulary map.
    #[must_use]
    pub fn build_mock_vocab() -> std::collections::HashMap<String, u32> {
        let mut vocab = std::collections::HashMap::with_capacity(
            usize::try_from(MOCK_VOCAB_SIZE).unwrap_or(2048),
        );
        for (token, id) in [
            (UNK, UNK_ID.get()),
            (BOS, BOS_ID.get()),
            (EOS, EOS_ID.get()),
            (IM_START, IM_START_ID.get()),
            (IM_END, IM_END_ID.get()),
            (
                super::default_tokens::TOKEN_END_OF_TEXT,
                END_OF_TEXT_ID.get(),
            ),
            (super::default_tokens::TOKEN_ROLE_END, ROLE_END_ID.get()),
        ] {
            let _prev = vocab.insert(token.to_owned(), id);
        }
        for i in FILLER_FIRST_ID.get()..END_OF_TEXT_ID.get() {
            let _prev = vocab.insert(format!("<mock_{i}>"), i);
        }
        vocab
    }
}

pub use mock_tokens as dummy_tokens;

/// Compute GPT-2 standard byte-to-unicode character mapping for all 256 bytes.
#[must_use]
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs = Vec::with_capacity(256);
    let mut cs = Vec::with_capacity(256);

    for b in 33u8..=126 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 161u8..=172 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 174u8..=255 {
        bs.push(b);
        cs.push(u32::from(b));
    }

    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c)
            && let Some(slot) = table.get_mut(usize::from(b))
        {
            *slot = ch;
        }
    }
    table
}

use flm_common::{Error, Result};
use serde_json::Value;

/// Extracts `eos_token_id` values from a JSON configuration object.
///
/// # Errors
/// Returns [`Error::Config`] if `eos_token_id` has an invalid schema or overflows `u32`.
pub fn parse_eos_token_ids_from_json(json: &Value) -> Result<Vec<u32>> {
    let Some(eos_val) = json.get(json_keys::EOS_TOKEN_ID) else {
        return Ok(Vec::new());
    };
    if eos_val.is_null() {
        return Ok(Vec::new());
    }
    if let Some(id_u64) = eos_val.as_u64() {
        let id = u32::try_from(id_u64)
            .map_err(|err| Error::Config(format!("eos_token_id {id_u64} exceeds u32: {err}")))?;
        return Ok(vec![id]);
    }
    if let Some(arr) = eos_val.as_array() {
        let mut ids = Vec::with_capacity(arr.len());
        for item in arr {
            let id_u64 = item.as_u64().ok_or_else(|| {
                Error::Config(format!(
                    "Invalid non-integer element in eos_token_id array: {item}"
                ))
            })?;
            ids.push(u32::try_from(id_u64).map_err(|err| {
                Error::Config(format!("eos_token_id element {id_u64} exceeds u32: {err}"))
            })?);
        }
        return Ok(ids);
    }
    Err(Error::Config(format!(
        "Invalid eos_token_id value in JSON (expected integer or array of integers): {eos_val}"
    )))
}

use std::collections::HashMap;

/// Parses token vocabulary and inverted vocabulary mappings from BPE `tokenizer.json`.
///
/// # Errors
/// Returns [`Error::Config`] if `model.vocab` is missing, has an invalid structure, or token IDs overflow `u32`.
pub fn parse_vocab_from_json(json: &Value) -> Result<(HashMap<String, u32>, HashMap<u32, String>)> {
    let mut vocab = HashMap::new();
    let mut id_to_token_map = HashMap::new();
    let v = json
        .get(json_keys::MODEL)
        .and_then(|m| m.get(json_keys::VOCAB))
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Error::Config("Missing 'model.vocab' object in BPE tokenizer JSON".to_owned())
        })?;
    for (token, id_val) in v {
        let id_u64 = id_val.as_u64().ok_or_else(|| {
            Error::Config(format!(
                "Vocab entry '{token}' has non-integer id: {id_val}"
            ))
        })?;
        let id = u32::try_from(id_u64).map_err(|err| {
            Error::Config(format!(
                "Vocab entry '{token}' id {id_u64} exceeds u32: {err}"
            ))
        })?;
        vocab.insert(token.clone(), id);
        id_to_token_map.insert(id, token.clone());
    }
    Ok((vocab, id_to_token_map))
}

use crate::workspace::{DecodeOptions, EncodeOptions, EncodeScratch, with_thread_local_scratch};

/// Rough bytes-per-token ratio used to size the output buffer of [`Tokenizer::encode`].
pub const ESTIMATED_BYTES_PER_TOKEN: usize = 3;
/// Extra output slots reserved for the optional BOS and EOS tokens.
pub const SPECIAL_TOKEN_HEADROOM: usize = 2;

/// A common interface for tokenizers capable of bidirectional encoding and decoding.
pub trait Tokenizer: std::fmt::Debug + Send + Sync {
    /// Encode text directly into an output vector using caller-owned options and scratch space.
    ///
    /// Implementations must append token IDs to `out` without clearing existing contents.
    ///
    /// # Errors
    /// Returns an error if encoding fails.
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()>;

    /// Decode token IDs directly into a raw byte vector using caller-owned options.
    ///
    /// Implementations must append bytes to `out` without clearing existing contents.
    ///
    /// # Errors
    /// Returns an error if token IDs cannot be mapped back to byte sequences.
    fn decode_into(&self, ids: &[u32], options: DecodeOptions, out: &mut Vec<u8>) -> Result<()>;

    /// Encode text into token IDs.
    ///
    /// Default implementation delegates to [`Self::encode_with_options`].
    ///
    /// # Errors
    /// Returns an error if encoding fails.
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        self.encode_with_options(
            text,
            if add_special {
                EncodeOptions::DEFAULT
            } else {
                EncodeOptions::NO_SPECIAL
            },
        )
    }

    /// Encode text into token IDs with explicit [`EncodeOptions`].
    ///
    /// Default implementation allocates an output vector and delegates to [`Self::encode_into`]
    /// using thread-local scratch memory.
    ///
    /// # Errors
    /// Returns an error if encoding fails.
    fn encode_with_options(&self, text: &str, options: EncodeOptions) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(
            text.len()
                .saturating_div(ESTIMATED_BYTES_PER_TOKEN)
                .saturating_add(SPECIAL_TOKEN_HEADROOM),
        );
        with_thread_local_scratch(|scratch| self.encode_into(text, options, scratch, &mut tokens))?;
        Ok(tokens)
    }

    /// Encode a batch of string slices while acquiring thread-local scratch once (`L180.F`).
    ///
    /// # Errors
    /// Returns an error if encoding any item fails.
    fn encode_batch_str(&self, texts: &[&str], add_special: bool) -> Result<Vec<Vec<u32>>> {
        let options = if add_special {
            EncodeOptions::DEFAULT
        } else {
            EncodeOptions::NO_SPECIAL
        };
        let mut batch = Vec::with_capacity(texts.len());
        with_thread_local_scratch(|scratch| -> Result<()> {
            for &text in texts {
                let mut tokens = Vec::with_capacity(
                    text.len()
                        .saturating_div(ESTIMATED_BYTES_PER_TOKEN)
                        .saturating_add(SPECIAL_TOKEN_HEADROOM),
                );
                self.encode_into(text, options, scratch, &mut tokens)?;
                batch.push(tokens);
            }
            Ok(())
        })?;
        Ok(batch)
    }

    /// Decode token IDs back into text.
    ///
    /// Default implementation delegates to [`Self::decode_bytes`].
    ///
    /// # Errors
    /// Returns an error if token IDs cannot be mapped back to valid text.
    fn decode(&self, tokens: &[u32], skip_special: bool) -> Result<String> {
        let bytes = self.decode_bytes(tokens, skip_special)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Decode token IDs back into raw byte sequences without lossy UTF-8 conversion.
    ///
    /// Default implementation delegates to [`Self::decode_bytes_with_options`].
    ///
    /// # Errors
    /// Returns an error if token IDs cannot be mapped back to byte sequences.
    fn decode_bytes(&self, tokens: &[u32], skip_special: bool) -> Result<Vec<u8>> {
        self.decode_bytes_with_options(
            tokens,
            if skip_special {
                DecodeOptions::DEFAULT
            } else {
                DecodeOptions::KEEP_SPECIAL
            },
        )
    }

    /// Decode token IDs back into raw byte sequences with explicit [`DecodeOptions`].
    ///
    /// Default implementation delegates to [`Self::decode_into`].
    ///
    /// # Errors
    /// Returns an error if token IDs cannot be mapped back to byte sequences.
    fn decode_bytes_with_options(&self, tokens: &[u32], options: DecodeOptions) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(tokens.len().saturating_mul(4));
        self.decode_into(tokens, options, &mut bytes)?;
        Ok(bytes)
    }

    /// Return the vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Return the primary EOS token ID if defined.
    fn eos_token_id(&self) -> Option<u32>;

    /// Return all recognized EOS token IDs.
    fn eos_token_ids(&self) -> &[u32] {
        &[]
    }

    /// Return true if the given token ID is an EOS / turn termination token.
    fn is_eos(&self, token: u32) -> bool {
        if self.eos_token_id() == Some(token) {
            return true;
        }
        self.eos_token_ids().contains(&token)
    }

    /// Return the BOS token ID if defined.
    fn bos_token_id(&self) -> Option<u32>;
}

/// Populate initial `ArenaSymbol` list for a `SentencePiece` / Metaspace BPE pre-token where `' '` has been replaced with `'▁'`.
///
/// # Errors
/// Returns [`Error::UnencodableByte`] for a byte of an out-of-vocabulary character that has no
/// byte symbol while the vocabulary declares no unknown token.
pub(crate) fn populate_metaspace_symbols(
    slice: &str,
    trie: &crate::trie::PopcountTrie,
    byte_table: &crate::byte_table::ByteTokenTable,
    is_special: impl Fn(u32) -> bool,
    symbols: &mut Vec<crate::workspace::ArenaSymbol>,
) -> Result<()> {
    use crate::workspace::{ArenaSymbol, NO_LINK_U16, SymbolPos};
    let mut char_buf = [0u8; 4];
    for ch in slice.chars() {
        let lookup_ch = if ch == '\u{2581}' { ' ' } else { ch };
        let ch_str = lookup_ch.encode_utf8(&mut char_buf);
        if let Some(id) = trie.lookup_exact(ch_str.as_bytes())
            && !is_special(id)
        {
            let prev = SymbolPos::prev_sequential(symbols.len());
            symbols.push(ArenaSymbol {
                id,
                prev,
                next: NO_LINK_U16,
                generation: 0,
            });
        } else {
            for &b in ch_str.as_bytes() {
                let id = byte_table.resolve(b)?;
                let prev = SymbolPos::prev_sequential(symbols.len());
                symbols.push(ArenaSymbol {
                    id,
                    prev,
                    next: NO_LINK_U16,
                    generation: 0,
                });
            }
        }
    }
    let total = symbols.len();
    for (idx, sym) in symbols.iter_mut().enumerate() {
        sym.next = SymbolPos::next_sequential(idx, total);
    }
    Ok(())
}

fn parse_hex_byte_token(token_str: &str) -> Option<u8> {
    if token_str.len() == 6 && token_str.starts_with("<0x") && token_str.ends_with('>') {
        match u8::from_str_radix(token_str.get(3..5)?, 16) {
            Ok(byte) => Some(byte),
            Err(err) => {
                tracing::debug!(token_str, error = %err, "failed to parse <0x..> hex byte token");
                None
            }
        }
    } else {
        None
    }
}

/// Build the [`crate::byte_table::ByteTokenTable`] (bytes without a vocabulary symbol stay missing
/// and resolve to `unk`) and the `id_to_bytes` [`crate::arena::TokenByteArena`] from vocabulary
/// maps.
pub(crate) fn build_byte_mappings(
    vocab: &HashMap<String, u32>,
    id_to_piece_map: &HashMap<u32, String>,
    unk: Option<u32>,
) -> Result<(
    crate::byte_table::ByteTokenTable,
    crate::arena::TokenByteArena,
)> {
    const UTF8_CHAR_MAX_BYTES: usize = 4;
    let is_metaspace = vocab.contains_key("\u{2581}")
        && (vocab.contains_key("<0x20>") || vocab.contains_key("\u{2581}the"));
    let b2u = bytes_to_unicode();
    let mut u2b = HashMap::with_capacity(BYTE_VOCAB_SIZE);
    let mut byte_table = crate::byte_table::ByteTokenTable::new(unk);

    for (b, &ch) in b2u.iter().enumerate() {
        let b_u8 = u8::try_from(b)
            .map_err(|err| Error::Config(format!("byte_to_unicode index {b} exceeds u8: {err}")))?;
        if let Some(prev) = u2b.insert(ch, b_u8) {
            return Err(Error::Config(format!(
                "duplicate unicode char {ch:?} in byte_to_unicode mapping (bytes {prev} and {b_u8})"
            )));
        }
        let resolved_id = if is_metaspace {
            let hex_key = format!("<0x{b_u8:02X}>");
            if b_u8 == b' ' {
                vocab
                    .get("\u{2581}")
                    .or_else(|| vocab.get(&hex_key))
                    .copied()
            } else if b_u8.is_ascii() {
                let ascii_ch = char::from(b_u8);
                let mut buf = [0u8; UTF8_CHAR_MAX_BYTES];
                let s = ascii_ch.encode_utf8(&mut buf);
                vocab.get(s).or_else(|| vocab.get(&hex_key)).copied()
            } else {
                vocab.get(&hex_key).copied()
            }
        } else {
            let mut buf = [0u8; UTF8_CHAR_MAX_BYTES];
            let s = ch.encode_utf8(&mut buf);
            vocab.get(s).copied()
        };
        if let Some(id) = resolved_id {
            byte_table.insert(b_u8, id)?;
        }
    }

    let Some(max_id) = id_to_piece_map.keys().copied().max() else {
        return Ok((byte_table, crate::arena::TokenByteArena::default()));
    };
    let max_id_usize = usize::try_from(max_id).map_err(|err| {
        Error::Config(format!(
            "token byte arena: max token id {max_id} exceeds usize: {err}"
        ))
    })?;
    let Some(vocab_len) = max_id_usize.checked_add(1) else {
        return Err(Error::Config(
            "token byte arena: vocabulary size overflows usize".to_owned(),
        ));
    };
    if vocab_len > MAX_TOKENIZER_VOCAB_SIZE {
        return Err(Error::Config(format!(
            "token byte arena: vocabulary size {vocab_len} exceeds maximum {MAX_TOKENIZER_VOCAB_SIZE}"
        )));
    }

    let rows = id_to_piece_map.iter().map(|(&id, token_str)| {
        if is_metaspace {
            if let Some(hex_byte) = parse_hex_byte_token(token_str) {
                return (id, vec![hex_byte]);
            }
            let replaced = token_str.replace('\u{2581}', " ");
            return (id, replaced.into_bytes());
        }
        let mut raw_bytes = Vec::with_capacity(token_str.len());
        for ch in token_str.chars() {
            if let Some(&b) = u2b.get(&ch) {
                raw_bytes.push(b);
            } else {
                let mut buf = [0u8; UTF8_CHAR_MAX_BYTES];
                raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        (id, raw_bytes)
    });

    let id_to_bytes = crate::arena::TokenByteArena::from_rows(rows, vocab_len)?;
    Ok((byte_table, id_to_bytes))
}
