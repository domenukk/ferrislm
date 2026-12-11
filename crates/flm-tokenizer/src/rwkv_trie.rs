//! RWKV Trie Tokenizer implementation (`L143.D.2`).
//!
//! Provides greedy longest-prefix match tokenization over a byte trie built from the vocabulary.
//! Conforms to `llama.cpp` RWKV tokenizer parity and Hugging Face RWKV World tokenizer.

use std::{collections::HashSet, path::Path, sync::Arc};

use flm_common::{Error, Result};
use serde_json::Value;

use crate::{
    added_tokens::{AddedToken, AddedTokenIndex},
    arena::TokenByteArena,
    bpe_constants::{MAX_TOKENIZER_VOCAB_SIZE, Tokenizer},
    trie::PopcountTrie,
    workspace::{DecodeOptions, EncodeOptions, EncodeScratch},
};

/// GGUF metadata key for tokenizer model family.
pub const GGUF_KEY_TOKENIZER_MODEL: &str = "tokenizer.ggml.model";
/// GGUF metadata key for embedded token strings.
pub const GGUF_KEY_TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";
/// GGUF metadata key for beginning-of-sequence token ID.
pub const GGUF_KEY_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
/// GGUF metadata key for end-of-sequence token ID.
pub const GGUF_KEY_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
/// GGUF metadata key for per-token type array (`3` = CONTROL).
pub const GGUF_KEY_TOKENIZER_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
/// GGUF architecture model tag for RWKV.
pub const GGUF_TOKENIZER_MODEL_RWKV: &str = "rwkv";

/// GGUF `tokenizer.ggml.token_type` value designating a special control token.
const GGUF_TOKEN_TYPE_CONTROL: i32 = 3;

/// Fast greedy longest-prefix byte-trie tokenizer for RWKV architectures.
#[derive(Debug, Clone)]
pub struct RwkvTrieTokenizer {
    trie: Arc<PopcountTrie>,
    plain_trie: Arc<PopcountTrie>,
    arena: Arc<TokenByteArena>,
    vocab_size: usize,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    added_tokens: AddedTokenIndex,
}

impl RwkvTrieTokenizer {
    /// Construct a [`RwkvTrieTokenizer`] from an already built [`PopcountTrie`] and [`TokenByteArena`].
    #[must_use]
    pub fn new(
        trie: PopcountTrie,
        arena: TokenByteArena,
        vocab_size: usize,
        eos_token_id: Option<u32>,
        bos_token_id: Option<u32>,
    ) -> Self {
        let mut special_ids = HashSet::new();
        if let Some(eid) = eos_token_id {
            special_ids.insert(eid);
        }
        if let Some(bid) = bos_token_id {
            special_ids.insert(bid);
        }
        let shared_trie = Arc::new(trie);
        let (plain_trie, added_tokens) = if special_ids.is_empty() {
            (
                Arc::clone(&shared_trie),
                AddedTokenIndex::new(Vec::<AddedToken>::new()),
            )
        } else {
            let mut plain_entries = Vec::with_capacity(vocab_size);
            let mut added_list = Vec::new();
            for idx in 0..vocab_size {
                let Ok(id) = u32::try_from(idx) else {
                    continue;
                };
                let Some(piece) = arena.get(id) else {
                    continue;
                };
                if special_ids.contains(&id) {
                    match std::str::from_utf8(piece) {
                        Ok(tok_str) if !tok_str.is_empty() => {
                            added_list.push((tok_str.to_owned(), id));
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::trace!(error = %err, id, "Non-UTF-8 RWKV special token skipped from added_tokens");
                        }
                    }
                } else {
                    plain_entries.push((piece.to_vec(), id, 0.0f32));
                }
            }
            (
                Arc::new(PopcountTrie::build(plain_entries)),
                AddedTokenIndex::new(added_list),
            )
        };
        Self {
            plain_trie,
            trie: shared_trie,
            arena: Arc::new(arena),
            vocab_size,
            eos_token_id,
            bos_token_id,
            added_tokens,
        }
    }

    /// Construct a [`RwkvTrieTokenizer`] from a raw vocabulary slice of `(token_id, byte_sequence)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `vocab` is empty or building the arena/trie fails.
    pub fn from_vocab(
        vocab: Vec<(u32, Vec<u8>)>,
        eos_id: Option<u32>,
        bos_id: Option<u32>,
    ) -> Result<Self> {
        let mut special_ids = HashSet::new();
        if let Some(eid) = eos_id {
            special_ids.insert(eid);
        }
        if let Some(bid) = bos_id {
            special_ids.insert(bid);
        }
        Self::from_vocab_with_special(vocab, eos_id, bos_id, &special_ids, Vec::new())
    }

    fn from_vocab_with_special(
        vocab: Vec<(u32, Vec<u8>)>,
        eos_id: Option<u32>,
        bos_id: Option<u32>,
        special_ids: &HashSet<u32>,
        extra_added: Vec<(String, u32)>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(Error::Config("RWKV vocabulary cannot be empty".to_owned()));
        }
        let vocab_size = vocab.len();
        if vocab_size > MAX_TOKENIZER_VOCAB_SIZE {
            return Err(Error::Config(format!(
                "RWKV vocabulary size {vocab_size} exceeds maximum {MAX_TOKENIZER_VOCAB_SIZE}"
            )));
        }
        let trie_entries: Vec<(Vec<u8>, u32, f32)> = vocab
            .iter()
            .map(|(id, b)| (b.clone(), *id, 0.0f32))
            .collect();
        let plain_entries: Vec<(Vec<u8>, u32, f32)> = vocab
            .iter()
            .filter(|(id, _)| !special_ids.contains(id))
            .map(|(id, b)| (b.clone(), *id, 0.0f32))
            .collect();

        let mut added_list = extra_added;
        for (id, raw_bytes) in &vocab {
            if special_ids.contains(id)
                && let Ok(tok_str) = std::str::from_utf8(raw_bytes)
                && !tok_str.is_empty()
                && !added_list.iter().any(|(_, eid)| eid == id)
            {
                added_list.push((tok_str.to_owned(), *id));
            }
        }

        let trie = Arc::new(PopcountTrie::build(trie_entries));
        let plain_trie = if special_ids.is_empty() {
            Arc::clone(&trie)
        } else {
            Arc::new(PopcountTrie::build(plain_entries))
        };
        let arena = Arc::new(TokenByteArena::from_rows(vocab, vocab_size)?);
        Ok(Self {
            trie,
            plain_trie,
            arena,
            vocab_size,
            eos_token_id: eos_id,
            bos_token_id: bos_id,
            added_tokens: AddedTokenIndex::new(added_list),
        })
    }

    /// Construct a [`RwkvTrieTokenizer`] from string token pieces and optional special token names.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `tokens` is empty or token construction fails.
    pub fn from_tokens(
        tokens: &[String],
        eos_token: Option<&str>,
        bos_token: Option<&str>,
    ) -> Result<Self> {
        if tokens.is_empty() {
            return Err(Error::Config("RWKV tokens cannot be empty".to_owned()));
        }
        let mut eos_id = None;
        let mut bos_id = None;
        let mut vocab = Vec::with_capacity(tokens.len());
        for (idx, piece) in tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|e| Error::Config(e.to_string()))?;
            if let Some(eos) = eos_token
                && piece == eos
            {
                eos_id = Some(id);
            }
            if let Some(bos) = bos_token
                && piece == bos
            {
                bos_id = Some(id);
            }
            vocab.push((id, piece.as_bytes().to_vec()));
        }
        Self::from_vocab(vocab, eos_id, bos_id)
    }

    /// Construct a [`RwkvTrieTokenizer`] from parsed JSON metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `vocab` map is missing or invalid.
    pub fn from_json(val: &Value) -> Result<Self> {
        let model = val.get("model").unwrap_or(val);
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Config("Missing 'vocab' map in RWKV model".to_owned()))?;

        let mut entries = Vec::with_capacity(vocab_obj.len());
        for (piece, id_val) in vocab_obj {
            let id_u64 = id_val.as_u64().ok_or_else(|| {
                Error::Config(format!("Non-numeric token ID in RWKV vocab: {piece}"))
            })?;
            let id = u32::try_from(id_u64).map_err(|e| Error::Config(e.to_string()))?;
            entries.push((id, piece.as_bytes().to_vec()));
        }
        entries.sort_by_key(|&(id, _)| id);

        let mut eos_id = None;
        let mut bos_id = None;
        let mut special_ids = HashSet::new();
        let mut extra_added = Vec::new();
        if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                if let Some(content) = entry.get("content").and_then(Value::as_str)
                    && let Some(id_u64) = entry.get("id").and_then(Value::as_u64)
                    && let Ok(id) = u32::try_from(id_u64)
                {
                    let is_special = entry
                        .get("special")
                        .and_then(Value::as_bool)
                        .is_some_and(|flag| flag);
                    if is_special {
                        special_ids.insert(id);
                    }
                    if content == "<|endoftext|>" || content == "</s>" {
                        eos_id = Some(id);
                        special_ids.insert(id);
                    } else if content == "<s>" {
                        bos_id = Some(id);
                        special_ids.insert(id);
                    }
                    if !entries.iter().any(|(eid, _)| *eid == id) {
                        entries.push((id, content.as_bytes().to_vec()));
                    }
                    extra_added.push((content.to_owned(), id));
                }
            }
            entries.sort_by_key(|&(id, _)| id);
        }

        Self::from_vocab_with_special(entries, eos_id, bos_id, &special_ids, extra_added)
    }

    /// Construct a [`RwkvTrieTokenizer`] from JSON and an optional companion directory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if JSON parsing or companion reading fails.
    pub fn from_json_in_dir(val: &Value, _dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(val)
    }

    /// Construct a [`RwkvTrieTokenizer`] from raw `tokenizer.json` UTF-8 bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `bytes` cannot be parsed or the vocabulary is invalid.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let val: Value = serde_json::from_slice(bytes)
            .map_err(|err| Error::Config(format!("Failed parsing RWKV tokenizer JSON: {err}")))?;
        Self::from_json(&val)
    }

    /// Construct a [`RwkvTrieTokenizer`] from parsed GGUF header metadata
    /// (`tokenizer.ggml.model == "rwkv"`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `tokenizer.ggml.model` is not `"rwkv"` or required metadata is missing.
    pub fn from_gguf_metadata(meta: &crate::gguf_vocab::GgufTokenizerMetadata) -> Result<Self> {
        let model = meta.model.as_deref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.model' in GGUF metadata".to_owned())
        })?;
        if !crate::gguf_vocab::GgufTokenizerMetadata::is_rwkv_model(model) {
            return Err(Error::Config(format!(
                "Expected GGUF tokenizer model '{GGUF_TOKENIZER_MODEL_RWKV}', got '{model}'"
            )));
        }

        let token_list = meta.tokens.as_ref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.tokens' in GGUF metadata".to_owned())
        })?;

        let mut vocab = Vec::with_capacity(token_list.len());
        let mut special_ids = HashSet::new();
        if let Some(eid) = meta.eos_token_id {
            special_ids.insert(eid);
        }
        if let Some(bid) = meta.bos_token_id {
            special_ids.insert(bid);
        }
        for (idx, piece) in token_list.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|e| Error::Config(e.to_string()))?;
            if meta
                .token_types
                .as_ref()
                .and_then(|types| types.get(idx))
                .copied()
                == Some(GGUF_TOKEN_TYPE_CONTROL)
            {
                special_ids.insert(id);
            }
            vocab.push((id, piece.as_bytes().to_vec()));
        }

        Self::from_vocab_with_special(
            vocab,
            meta.eos_token_id,
            meta.bos_token_id,
            &special_ids,
            Vec::new(),
        )
    }

    /// Construct a [`RwkvTrieTokenizer`] from GGUF binary bytes (`tokenizer.ggml.model == "rwkv"`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if GGUF magic is invalid or model architecture is unrecognized.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_bytes(bytes)?;
        Self::from_gguf_metadata(&meta)
    }

    /// Stream-load a [`RwkvTrieTokenizer`] directly from a `.gguf` file path without reading
    /// tensor weight payloads into RAM.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] or IO error if reading or parsing fails.
    pub fn from_gguf_file(path: impl AsRef<Path>) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_file(path.as_ref())?;
        Self::from_gguf_metadata(&meta)
    }

    /// Encode raw byte slice into token IDs using greedy longest-prefix match.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if any byte offset has no matching prefix in the trie.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let mut pos = 0usize;
        let mut ids = Vec::new();
        while pos < bytes.len() {
            let tail = bytes.get(pos..).unwrap_or(&[]);
            let Some((best_len, best_id)) = self.trie.find_longest_prefix(tail) else {
                return Err(Error::Config(format!(
                    "RWKV trie match failed at byte offset {pos}"
                )));
            };
            ids.push(best_id);
            pos += best_len;
        }
        Ok(ids)
    }

    /// Decode token IDs back into raw byte sequence without lossy UTF-8 conversion.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if an ID is out of vocabulary bounds.
    pub fn decode_bytes_vec(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(piece) = self.arena.get(id) {
                out.extend_from_slice(piece);
            } else {
                return Err(Error::Config(format!(
                    "RWKV token ID {id} out of vocabulary bounds"
                )));
            }
        }
        Ok(out)
    }
}

impl Tokenizer for RwkvTrieTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        _scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let active_plain_trie = &self.plain_trie;
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            if options.parse_special
                && let Some(found) = self.added_tokens.find_from(text, pos)
            {
                if found.start > pos {
                    let slice = bytes.get(pos..found.start).unwrap_or(&[]);
                    let mut sub_pos = 0usize;
                    while sub_pos < slice.len() {
                        let sub_tail = slice.get(sub_pos..).unwrap_or(&[]);
                        let Some((best_len, best_id)) =
                            active_plain_trie.find_longest_prefix(sub_tail)
                        else {
                            return Err(Error::Config(format!(
                                "RWKV trie match failed at byte offset {}",
                                pos + sub_pos
                            )));
                        };
                        out.push(best_id);
                        sub_pos += best_len;
                    }
                }
                out.push(found.id);
                pos = found.end;
                continue;
            }

            let trie_for_lookup = if options.parse_special {
                &self.trie
            } else {
                active_plain_trie
            };
            let tail = bytes.get(pos..).unwrap_or(&[]);
            let Some((best_len, best_id)) = trie_for_lookup.find_longest_prefix(tail) else {
                return Err(Error::Config(format!(
                    "RWKV trie match failed at byte offset {pos}"
                )));
            };
            out.push(best_id);
            pos += best_len;
        }
        Ok(())
    }

    fn decode_into(&self, ids: &[u32], _options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        for &id in ids {
            if let Some(piece) = self.arena.get(id) {
                out.extend_from_slice(piece);
            } else {
                return Err(Error::Config(format!(
                    "RWKV token ID {id} out of vocabulary bounds"
                )));
            }
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }
}
