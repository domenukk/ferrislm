//! Loading, parsing, and initialization of BPE tokenizers from JSON or precompiled `.flmtok`.

use std::{collections::HashMap, path::Path};

use flm_common::{Error, Result};
use serde_json::Value;

use crate::{
    AddedToken, AddedTokenIndex, BpeTokenizer, MetaspaceRule, PopcountTrie, PreTokenizerKind,
    TokenByteArena,
    bpe::{TokenKind, default_tokens, filenames, json_keys},
    bpe_constants::{dummy_tokens, parse_eos_token_ids_from_json},
    byte_table::ByteTokenTable,
    config::TokenizerConfig,
    flmtok, json_io,
    merge_table::{MergeEntry, MergeTable},
    schema::{ModelConfig, TokenizerJson},
    special_tokens::{ResolvedSpecialTokens, SpecialTokenIdSet, SpecialTokenResolver},
    workspace::EncodeScratch,
};

/// Domain struct collecting unpacked precompiled components for constructing [`BpeTokenizer`].
#[derive(Debug)]
pub struct PrecompiledBpeParts {
    /// Initial token per raw byte plus the declared unknown token.
    pub byte_table: ByteTokenTable,
    /// Fast direct lookup table from token ID to its raw UTF-8 byte representation.
    pub id_to_bytes: TokenByteArena,
    /// BPE merge table.
    pub(crate) merges: MergeTable,
    /// Single [`PopcountTrie`] mapping token UTF-8 bytes to token ID and verified pre-token flag.
    pub trie: PopcountTrie,
    /// Dense per-token-ID table mapping each ID to its [`TokenKind`].
    pub token_kinds: Vec<TokenKind>,
    /// Added tokens indexed by Aho-Corasick automaton.
    pub added_tokens: AddedTokenIndex,
    /// Added token entries preserving definition order.
    pub added_token_entries: Vec<AddedToken>,
    /// Primary EOS token ID.
    pub eos_token: Option<u32>,
    /// All recognized EOS token IDs.
    pub eos_tokens: Vec<u32>,
    /// BOS token ID.
    pub bos_token: Option<u32>,
    /// PAD token ID.
    pub pad_token: Option<u32>,
    /// Whether to prepend BOS token when encoding with `add_special`.
    pub add_bos_token: bool,
    /// Whether to append EOS token when encoding with `add_special`.
    pub add_eos_token: bool,
    /// Active pre-tokenizer kind.
    pub pre_tokenizer_kind: PreTokenizerKind,
    /// How `Metaspace` marks word boundaries.
    pub metaspace: MetaspaceRule,
}

/// How a pre-token that is itself a vocabulary entry gets encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WholeWordLookup {
    /// Emit the entry only if the merge rules also arrive at it.
    IfMergesAgree,
    /// Emit the entry whatever the merges say (`ignore_merges` in `tokenizer.json`).
    Always,
}

impl BpeTokenizer {
    /// Load tokenizer from a directory containing `tokenizer.json`, `special_tokens_map.json`,
    /// and `tokenizer_config.json`.
    ///
    /// # Errors
    /// Returns an error if `tokenizer.json` cannot be read or parsed.
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let tok_path = dir.join(filenames::TOKENIZER_JSON);
        if !tok_path.exists() {
            return Err(Error::Config(format!(
                "{} not found in directory: {}",
                filenames::TOKENIZER_JSON,
                dir.display()
            )));
        }

        let json = json_io::read_json(&tok_path)?;
        Self::from_json_in_dir(&json, dir)
    }

    /// Load a BPE tokenizer directly from a precompiled `tokenizer.flmtok` file.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the file cannot be read, format is invalid, or digest mismatches.
    pub fn from_flmtok_file<P: AsRef<Path>>(
        flmtok_path: P,
        expected_digest: Option<[u8; 32]>,
    ) -> Result<Self> {
        let file = std::fs::File::open(flmtok_path).map_err(Error::Io)?;
        let reader = std::io::BufReader::new(file);
        flmtok::deserialize_bpe_from_reader(reader, expected_digest)
    }

    /// Build a tokenizer from an already parsed `tokenizer.json`, applying companion config files in `dir`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the tokenizer JSON or companion config is invalid.
    pub(crate) fn from_json_in_dir(json: &Value, dir: &Path) -> Result<Self> {
        Self::from_json_and_resolver(json, |vocab, specials| {
            SpecialTokenResolver::resolve_from_dir(vocab, dir, specials)
        })
    }

    /// Load a BPE tokenizer directly from a parsed `tokenizer.json` [`Value`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if model type is not BPE, format is invalid, or no EOS token is found.
    pub fn from_json(json: &Value) -> Result<Self> {
        Self::from_json_and_resolver(json, |vocab, specials| {
            SpecialTokenResolver::resolve_without_dir(vocab, specials)
        })
    }

    /// Load a BPE tokenizer directly from raw `tokenizer.json` UTF-8 bytes.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `bytes` cannot be parsed or model schema is invalid.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let json: Value = serde_json::from_slice(bytes)
            .map_err(|err| Error::Config(format!("Failed parsing BPE tokenizer JSON: {err}")))?;
        Self::from_json(&json)
    }

    /// Construct a byte-level [`BpeTokenizer`] from parsed GGUF header metadata
    /// (`tokenizer.ggml.model == "gpt2"` or `"bpe"`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the GGUF tokenizer model is not BPE/GPT-2, required
    /// vocabulary metadata is missing, or merge/pre-tokenizer metadata is invalid.
    pub fn from_gguf_metadata(meta: &crate::gguf_vocab::GgufTokenizerMetadata) -> Result<Self> {
        use crate::gguf_vocab::{
            GGUF_MODEL_GPT2, GGUF_TOKEN_TYPE_CONTROL, GGUF_TOKEN_TYPE_USER_DEFINED,
            GgufTokenizerMetadata,
        };

        let model = meta.model.as_deref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.model' in GGUF metadata".to_owned())
        })?;
        if !GgufTokenizerMetadata::is_bpe_model(model) {
            return Err(Error::Config(format!(
                "GGUF tokenizer model '{model}' != '{GGUF_MODEL_GPT2}'"
            )));
        }
        let token_list = meta.tokens.as_ref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.tokens' array in GGUF metadata".to_owned())
        })?;
        if token_list.is_empty() {
            return Err(Error::Config(
                "GGUF 'tokenizer.ggml.tokens' array cannot be empty".to_owned(),
            ));
        }

        let pre_tokenizer_kind = if let Some(ref pre) = meta.pre {
            PreTokenizerKind::from_ggml_pre(pre)?
        } else {
            default_bpe_pre_tokenizer_for_arch(meta.architecture.as_deref())
        };
        // GGUF has no `ignore_merges` key; llama.cpp implies it from the pre-tokenizer.
        let whole_word_lookup = if pre_tokenizer_kind == PreTokenizerKind::Tekken {
            WholeWordLookup::Always
        } else {
            WholeWordLookup::IfMergesAgree
        };

        let mut vocab_map = HashMap::with_capacity(token_list.len());
        let mut id_to_token_map = HashMap::with_capacity(token_list.len());
        for (idx, piece) in token_list.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|e| Error::Config(format!("GGUF vocab index {idx} exceeds u32: {e}")))?;
            vocab_map.entry(piece.clone()).or_insert(id);
            id_to_token_map.insert(id, piece.clone());
        }

        let (byte_table, id_to_bytes) = crate::bpe_constants::build_byte_mappings(
            &vocab_map,
            &id_to_token_map,
            meta.unk_token_id,
        )?;

        let mut merges = MergeTable::with_capacity(meta.merges.as_ref().map_or(0, Vec::len));
        if let Some(ref merge_rules) = meta.merges {
            for (rank, rule) in merge_rules.iter().enumerate() {
                let Some((left, right)) = rule.split_once(' ') else {
                    return Err(Error::Config(format!(
                        "Malformed GGUF BPE merge rule (missing space delimiter) at rank {rank}: '{rule}'"
                    )));
                };
                let (Some(&id_a), Some(&id_b)) = (vocab_map.get(left), vocab_map.get(right)) else {
                    continue;
                };
                let mut merged_token =
                    String::with_capacity(left.len().saturating_add(right.len()));
                merged_token.push_str(left);
                merged_token.push_str(right);
                let Some(&id_merged) = vocab_map.get(&merged_token) else {
                    continue;
                };
                let rank_u32 = u32::try_from(rank).map_err(|err| {
                    Error::Config(format!("GGUF BPE merge rank {rank} exceeds u32: {err}"))
                })?;
                merges.insert(
                    id_a,
                    id_b,
                    MergeEntry {
                        merged: id_merged,
                        rank: rank_u32,
                    },
                );
            }
        }

        let mut special_token_ids = SpecialTokenIdSet::new();
        let mut added_seen = std::collections::HashSet::new();
        let mut added_token_entries = Vec::new();
        let vocab_len = id_to_bytes.len();

        let register_added = |id: u32,
                              is_special: bool,
                              specials: &mut SpecialTokenIdSet,
                              seen: &mut std::collections::HashSet<u32>,
                              entries: &mut Vec<AddedToken>| {
            if is_special {
                specials.insert(id);
            }
            if let Some(piece) = id_to_token_map.get(&id)
                && !piece.is_empty()
                && seen.insert(id)
            {
                entries.push(AddedToken::new(piece.clone(), id));
            }
        };

        if let Some(ref types) = meta.token_types {
            for (idx, &ty) in types.iter().enumerate() {
                let id = u32::try_from(idx).map_err(|e| {
                    Error::Config(format!("GGUF token_type index {idx} exceeds u32: {e}"))
                })?;
                if ty == GGUF_TOKEN_TYPE_CONTROL {
                    register_added(
                        id,
                        true,
                        &mut special_token_ids,
                        &mut added_seen,
                        &mut added_token_entries,
                    );
                } else if ty == GGUF_TOKEN_TYPE_USER_DEFINED {
                    register_added(
                        id,
                        false,
                        &mut special_token_ids,
                        &mut added_seen,
                        &mut added_token_entries,
                    );
                }
            }
        }

        let mut eos_tokens = Vec::new();
        for sid in [meta.eos_token_id, meta.eot_token_id, meta.eog_token_id]
            .into_iter()
            .flatten()
        {
            if !eos_tokens.contains(&sid) {
                eos_tokens.push(sid);
            }
            register_added(
                sid,
                true,
                &mut special_token_ids,
                &mut added_seen,
                &mut added_token_entries,
            );
        }
        for sid in [meta.bos_token_id, meta.pad_token_id, meta.unk_token_id]
            .into_iter()
            .flatten()
        {
            register_added(
                sid,
                true,
                &mut special_token_ids,
                &mut added_seen,
                &mut added_token_entries,
            );
        }

        append_gguf_secondary_eos_tokens(meta, &vocab_map, &special_token_ids, &mut eos_tokens);

        let primary_eos = eos_tokens.first().copied();
        let added_tokens = AddedTokenIndex::new(added_token_entries.clone());
        let token_kinds =
            Self::build_token_kinds(vocab_len, &added_token_entries, &special_token_ids);
        let trie = build_verified_trie(
            &id_to_bytes,
            &token_kinds,
            &merges,
            &byte_table,
            pre_tokenizer_kind,
            whole_word_lookup,
        );

        Ok(Self {
            byte_table,
            id_to_bytes,
            merges,
            trie,
            token_kinds,
            added_tokens,
            added_token_entries,
            eos_token: primary_eos,
            eos_tokens,
            bos_token: meta.bos_token_id,
            pad_token: meta.pad_token_id,
            add_bos_token: meta.add_bos_token == Some(true),
            add_eos_token: meta.add_eos_token == Some(true),
            pre_tokenizer_kind,
            metaspace: MetaspaceRule::VERBATIM,
        })
    }

    /// Construct a byte-level [`BpeTokenizer`] from raw GGUF v2/v3 bytes.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if GGUF parsing fails or the model is not `"gpt2"` / `"bpe"`.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_bytes(bytes)?;
        Self::from_gguf_metadata(&meta)
    }

    /// Stream-load a byte-level [`BpeTokenizer`] from a `.gguf` file on disk without reading
    /// tensor weight payloads into RAM.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if opening, parsing, or BPE construction fails.
    pub fn from_gguf_file(path: impl AsRef<Path>) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_file(path.as_ref())?;
        Self::from_gguf_metadata(&meta)
    }

    fn from_json_and_resolver<F>(json: &Value, resolve_fn: F) -> Result<Self>
    where
        F: FnOnce(&HashMap<String, u32>, &SpecialTokenIdSet) -> Result<ResolvedSpecialTokens>,
    {
        let schema = TokenizerJson::from_value(json)?;
        let pre_tokenizer_kind = schema.pre_tokenizer_kind()?;
        let metaspace = match schema.pre_tokenizer {
            Some(ref pre_tokenizer) => pre_tokenizer.metaspace_rule()?,
            None => None,
        }
        .unwrap_or(MetaspaceRule::VERBATIM);
        let whole_word_lookup = match schema.model {
            ModelConfig::Bpe(ref bpe) if bpe.ignore_merges == Some(true) => WholeWordLookup::Always,
            _ => WholeWordLookup::IfMergesAgree,
        };

        let (mut vocab_map, mut id_to_token_map) =
            crate::bpe_constants::parse_vocab_from_json(json)?;
        let (special_token_set, added_token_tuples) =
            Self::parse_added_tokens(json, &mut vocab_map, &mut id_to_token_map)?;
        let added_token_entries: Vec<AddedToken> = added_token_tuples
            .iter()
            .map(|(c, id)| AddedToken::new(c.clone(), *id))
            .collect();
        let added_tokens = AddedTokenIndex::new(added_token_tuples);
        let merges = Self::parse_merges(json, &vocab_map)?;
        let unk_token = declared_unk_token_id(&schema, &vocab_map)?;
        let (byte_table, id_to_bytes) =
            crate::bpe_constants::build_byte_mappings(&vocab_map, &id_to_token_map, unk_token)?;

        let resolved = resolve_fn(&vocab_map, &special_token_set)?;

        let vocab_len = id_to_bytes.len();
        let mut token_kinds = vec![TokenKind::Regular; vocab_len];
        for entry in &added_token_entries {
            match usize::try_from(entry.id) {
                Ok(idx) => {
                    if let Some(slot) = token_kinds.get_mut(idx) {
                        *slot = TokenKind::Added;
                    }
                }
                Err(err) => {
                    tracing::trace!("Added token ID {} exceeds usize: {err}", entry.id);
                }
            }
        }
        for &id in &resolved.special_token_ids {
            match usize::try_from(id) {
                Ok(idx) => {
                    if let Some(slot) = token_kinds.get_mut(idx) {
                        *slot = TokenKind::Special;
                    }
                }
                Err(err) => {
                    tracing::trace!("Special token ID {id} exceeds usize: {err}");
                }
            }
        }

        let trie = build_verified_trie(
            &id_to_bytes,
            &token_kinds,
            &merges,
            &byte_table,
            pre_tokenizer_kind,
            whole_word_lookup,
        );

        Ok(Self {
            byte_table,
            id_to_bytes,
            merges,
            trie,
            token_kinds,
            added_tokens,
            added_token_entries,
            eos_token: Some(resolved.primary_eos),
            eos_tokens: resolved.eos_tokens,
            bos_token: resolved.bos_token,
            pad_token: resolved.pad_token,
            add_bos_token: resolved.add_bos_token.unwrap_or_else(|| {
                schema
                    .post_processor
                    .as_ref()
                    .is_some_and(crate::schema::PostProcessorConfig::adds_bos_token)
            }),
            add_eos_token: resolved.add_eos_token.is_some_and(|b| b),
            pre_tokenizer_kind,
            metaspace,
        })
    }

    /// Construct a [`BpeTokenizer`] directly from unpacked precompiled `.flmtok` components.
    #[must_use]
    pub(crate) fn from_precompiled_parts(parts: PrecompiledBpeParts) -> Self {
        Self {
            byte_table: parts.byte_table,
            id_to_bytes: parts.id_to_bytes,
            merges: parts.merges,
            trie: parts.trie,
            token_kinds: parts.token_kinds,
            added_tokens: parts.added_tokens,
            added_token_entries: parts.added_token_entries,
            eos_token: parts.eos_token,
            eos_tokens: parts.eos_tokens,
            bos_token: parts.bos_token,
            pad_token: parts.pad_token,
            add_bos_token: parts.add_bos_token,
            add_eos_token: parts.add_eos_token,
            pre_tokenizer_kind: parts.pre_tokenizer_kind,
            metaspace: parts.metaspace,
        }
    }

    /// Load a BPE tokenizer from a single `tokenizer.json` file.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or IO error if loading fails.
    pub fn from_file<P: AsRef<Path>>(tok_json_path: P) -> Result<Self> {
        Self::from_files(tok_json_path.as_ref(), None::<&Path>, None::<&Path>)
    }

    /// Load a BPE tokenizer from explicit component files.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or IO error if loading fails.
    pub fn from_files<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        tok_json_path: P1,
        tok_config_path: Option<P2>,
        spec_tokens_path: Option<P3>,
    ) -> Result<Self> {
        let json = json_io::read_json(tok_json_path.as_ref())?;
        let tok_config = tok_config_path
            .map(|p| json_io::read_json(p.as_ref()))
            .transpose()?;
        let spec_map = spec_tokens_path
            .map(|p| json_io::read_json(p.as_ref()))
            .transpose()?;

        Self::from_json_and_resolver(&json, |vocab, specials| {
            SpecialTokenResolver::resolve(
                vocab,
                tok_config.as_ref(),
                None,
                None,
                spec_map.as_ref(),
                specials,
            )
        })
    }

    /// Register an additional EOS token ID.
    pub fn add_eos_token(&mut self, token: u32) {
        if !self.eos_tokens.contains(&token) {
            self.eos_tokens.push(token);
        }
        match usize::try_from(token) {
            Ok(idx) => {
                if let Some(slot) = self.token_kinds.get_mut(idx) {
                    *slot = TokenKind::Special;
                }
            }
            Err(err) => {
                tracing::trace!("Token ID {token} exceeds usize: {err}");
            }
        }
    }

    /// Load configuration parameters from `generation_config.json` or `config.json` value.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `eos_token_id` has an invalid schema or overflows `u32`.
    pub fn load_generation_config_json(&mut self, json: &Value) -> Result<()> {
        for id in parse_eos_token_ids_from_json(json)? {
            self.add_eos_token(id);
        }
        Ok(())
    }

    /// Configure special tokens from [`TokenizerConfig`].
    pub fn apply_config(&mut self, config: &TokenizerConfig) {
        let eos_ids = config.resolve_eos_ids(&self.trie);
        if let Some(&first) = eos_ids.first() {
            self.eos_token = Some(first);
        }
        for id in eos_ids {
            self.add_eos_token(id);
        }

        if let Some(ref bos_str) = config.bos_token
            && let Some(id) = self.trie.lookup_exact(bos_str.as_bytes())
        {
            self.bos_token = Some(id);
            match usize::try_from(id) {
                Ok(idx) => {
                    if let Some(slot) = self.token_kinds.get_mut(idx) {
                        *slot = TokenKind::Special;
                    }
                }
                Err(err) => {
                    tracing::trace!("BOS token ID {id} exceeds usize: {err}");
                }
            }
        }
        if let Some(ref pad_str) = config.pad_token
            && let Some(id) = self.trie.lookup_exact(pad_str.as_bytes())
        {
            self.pad_token = Some(id);
            match usize::try_from(id) {
                Ok(idx) => {
                    if let Some(slot) = self.token_kinds.get_mut(idx) {
                        *slot = TokenKind::Special;
                    }
                }
                Err(err) => {
                    tracing::trace!("PAD token ID {id} exceeds usize: {err}");
                }
            }
        }
        if let Some(add_bos) = config.add_bos_token {
            self.add_bos_token = add_bos;
        }
        if let Some(add_eos) = config.add_eos_token {
            self.add_eos_token = add_eos;
        }
    }

    /// Parse merges from JSON.
    fn parse_merges(json: &Value, vocab: &HashMap<String, u32>) -> Result<MergeTable> {
        let Some(model) = json.get(json_keys::MODEL) else {
            return Ok(MergeTable::default());
        };
        let Some(merges_val) = model.get(json_keys::MERGES) else {
            return Ok(MergeTable::default());
        };
        let merges_arr = merges_val.as_array().ok_or_else(|| {
            Error::Config("Invalid non-array 'model.merges' in BPE tokenizer JSON".to_owned())
        })?;

        let mut merges = MergeTable::with_capacity(merges_arr.len());
        for (rank, merge_val) in merges_arr.iter().enumerate() {
            let (a, b) = match merge_val {
                Value::Array(arr) if arr.len() == 2 => {
                    let left = arr.first().and_then(Value::as_str).ok_or_else(|| {
                        Error::Config(format!(
                            "Invalid left token in BPE merge array at rank {rank}: {merge_val}"
                        ))
                    })?;
                    let right = arr.get(1).and_then(Value::as_str).ok_or_else(|| {
                        Error::Config(format!(
                            "Invalid right token in BPE merge array at rank {rank}: {merge_val}"
                        ))
                    })?;
                    (left, right)
                }
                Value::String(s) => s.split_once(' ').ok_or_else(|| {
                    Error::Config(format!(
                        "Malformed BPE merge string (missing space delimiter) at rank {rank}: '{s}'"
                    ))
                })?,
                _ => {
                    return Err(Error::Config(format!(
                        "Malformed BPE merge entry at rank {rank}: {merge_val}"
                    )));
                }
            };

            let (Some(&id_a), Some(&id_b)) = (vocab.get(a), vocab.get(b)) else {
                continue;
            };
            let mut merged_token = String::with_capacity(a.len().saturating_add(b.len()));
            merged_token.push_str(a);
            merged_token.push_str(b);
            let Some(&id_merged) = vocab.get(&merged_token) else {
                continue;
            };
            let rank_u32 = u32::try_from(rank).map_err(|err| {
                Error::Config(format!("BPE merge rank {rank} exceeds u32: {err}"))
            })?;
            merges.insert(
                id_a,
                id_b,
                MergeEntry {
                    merged: id_merged,
                    rank: rank_u32,
                },
            );
        }
        Ok(merges)
    }

    /// Parse added tokens from JSON.
    fn parse_added_tokens(
        json: &Value,
        vocab: &mut HashMap<String, u32>,
        id_to_token_map: &mut HashMap<u32, String>,
    ) -> Result<(SpecialTokenIdSet, Vec<(String, u32)>)> {
        let mut special_token_set = SpecialTokenIdSet::new();
        let mut added_tokens_list = Vec::new();
        if let Some(added_val) = json.get(json_keys::ADDED_TOKENS) {
            let added = added_val.as_array().ok_or_else(|| {
                Error::Config("Invalid non-array 'added_tokens' in BPE tokenizer JSON".to_owned())
            })?;
            for item in added {
                let content = item
                    .get(json_keys::CONTENT)
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::Config(format!(
                            "Missing string 'content' in added_tokens item: {item}"
                        ))
                    })?;
                let id_u64 = item
                    .get(json_keys::ID)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        Error::Config(format!("Missing integer 'id' in added_tokens item: {item}"))
                    })?;
                let id = u32::try_from(id_u64).map_err(|err| {
                    Error::Config(format!("Added token id {id_u64} exceeds u32: {err}"))
                })?;
                let special = match item.get(json_keys::SPECIAL) {
                    None | Some(Value::Null) => false,
                    Some(val) => val.as_bool().ok_or_else(|| {
                        Error::Config(format!(
                            "Invalid non-boolean 'special' flag in added_tokens item: {item}"
                        ))
                    })?,
                };

                if special {
                    special_token_set.insert(id);
                }

                if let Some(prev_id) = vocab.insert(content.to_owned(), id)
                    && prev_id != id
                {
                    tracing::trace!(
                        content,
                        old_id = prev_id,
                        new_id = id,
                        "added_token overrides existing vocab entry"
                    );
                }
                id_to_token_map.insert(id, content.to_owned());
                added_tokens_list.push((content.to_owned(), id));
            }
        }

        Ok((special_token_set, added_tokens_list))
    }

    /// Construct a [`BpeTokenizer`] from raw vocabulary and merges for mocks and tests.
    #[must_use]
    pub fn from_vocab(
        vocab: impl std::borrow::Borrow<HashMap<String, u32>>,
        eos_token: Option<u32>,
        bos_token: Option<u32>,
    ) -> Self {
        Self::from_vocab_and_merges(
            vocab,
            Vec::<((u32, u32), (u32, u32))>::new(),
            eos_token,
            bos_token,
            None,
        )
    }

    /// Construct a [`BpeTokenizer`] from raw vocabulary, merges, and special IDs.
    ///
    /// The vocabulary declares no unknown token: encoding a byte without a symbol fails with
    /// [`Error::UnencodableByte`] unless [`Self::with_unk_token`] declares one.
    #[must_use]
    pub fn from_vocab_and_merges<M>(
        vocab: impl std::borrow::Borrow<HashMap<String, u32>>,
        merges: M,
        eos_token: Option<u32>,
        bos_token: Option<u32>,
        pad_token: Option<u32>,
    ) -> Self
    where
        M: IntoIterator<Item = ((u32, u32), (u32, u32))>,
    {
        Self::from_programmatic_vocab(
            vocab.borrow(),
            merges,
            eos_token,
            bos_token,
            pad_token,
            None,
        )
    }

    /// Declare `unk` as the token emitted for bytes without a vocabulary symbol, the
    /// programmatic counterpart of `tokenizer.json`'s `model.unk_token` (`L149.B.3`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `unk` is outside the vocabulary.
    pub fn with_unk_token(mut self, unk: flm_common::TokenId) -> Result<Self> {
        self.byte_table = ByteTokenTable::from_words(
            *self.byte_table.words(),
            Some(unk.get()),
            &self.id_to_bytes,
        )?;
        Ok(self)
    }

    /// Shared body of the programmatic constructors; `unk` is the declared unknown token.
    fn from_programmatic_vocab<M>(
        vocab: &HashMap<String, u32>,
        merges: M,
        eos_token: Option<u32>,
        bos_token: Option<u32>,
        pad_token: Option<u32>,
        unk: Option<u32>,
    ) -> Self
    where
        M: IntoIterator<Item = ((u32, u32), (u32, u32))>,
    {
        let merges: MergeTable = merges.into_iter().collect();
        let id_to_token_map: HashMap<u32, String> =
            vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let (byte_table, id_to_bytes) =
            match crate::bpe_constants::build_byte_mappings(vocab, &id_to_token_map, unk) {
                Ok(mappings) => mappings,
                Err(err) => {
                    tracing::error!("Failed to build byte mappings: {err}");
                    (ByteTokenTable::new(None), TokenByteArena::default())
                }
            };

        let (special_token_ids, eos_tokens, added_token_entries) =
            Self::collect_programmatic_specials(vocab, eos_token, bos_token, pad_token);
        let added_tokens = AddedTokenIndex::new(added_token_entries.clone());
        let token_kinds =
            Self::build_token_kinds(id_to_bytes.len(), &added_token_entries, &special_token_ids);

        let trie = build_verified_trie(
            &id_to_bytes,
            &token_kinds,
            &merges,
            &byte_table,
            PreTokenizerKind::Cl100k,
            WholeWordLookup::IfMergesAgree,
        );

        Self {
            byte_table,
            id_to_bytes,
            merges,
            trie,
            token_kinds,
            added_tokens,
            added_token_entries,
            eos_token,
            eos_tokens,
            bos_token,
            pad_token,
            add_bos_token: bos_token.is_some(),
            add_eos_token: false,
            pre_tokenizer_kind: PreTokenizerKind::Cl100k,
            metaspace: MetaspaceRule::VERBATIM,
        }
    }

    fn collect_programmatic_specials(
        vocab: &HashMap<String, u32>,
        eos_token: Option<u32>,
        bos_token: Option<u32>,
        pad_token: Option<u32>,
    ) -> (SpecialTokenIdSet, Vec<u32>, Vec<AddedToken>) {
        let mut special_token_ids = SpecialTokenIdSet::new();
        let mut eos_tokens = Vec::new();
        if let Some(eos) = eos_token {
            special_token_ids.insert(eos);
            eos_tokens.push(eos);
        }
        for name in &[
            default_tokens::TOKEN_ROLE_END,
            default_tokens::TOKEN_IM_END,
            default_tokens::TOKEN_END_OF_TEXT,
            default_tokens::TOKEN_EOT_ID,
            default_tokens::TOKEN_LLAMA_END_OF_TEXT,
            default_tokens::TOKEN_SLASH_S,
        ] {
            if let Some(&id) = vocab.get(*name) {
                special_token_ids.insert(id);
                if !eos_tokens.contains(&id) {
                    eos_tokens.push(id);
                }
            }
        }
        if let Some(bos) = bos_token {
            special_token_ids.insert(bos);
        }
        if let Some(pad) = pad_token {
            special_token_ids.insert(pad);
        }

        let mut added_token_entries = Vec::new();
        for (token, &id) in vocab {
            let is_ctrl = (token.starts_with("<|") && token.ends_with("|>"))
                || matches!(
                    token.as_str(),
                    "<tool_call>"
                        | "</tool_call>"
                        | "<tool_response>"
                        | "</tool_response>"
                        | "<think>"
                        | "</think>"
                );
            if is_ctrl {
                special_token_ids.insert(id);
            }
            if special_token_ids.contains(&id) {
                added_token_entries.push(AddedToken::new(token.clone(), id));
            }
        }
        (special_token_ids, eos_tokens, added_token_entries)
    }

    fn build_token_kinds(
        vocab_len: usize,
        added_token_entries: &[AddedToken],
        special_token_ids: &SpecialTokenIdSet,
    ) -> Vec<TokenKind> {
        let mut token_kinds = vec![TokenKind::Regular; vocab_len];
        for entry in added_token_entries {
            match usize::try_from(entry.id) {
                Ok(idx) => {
                    if let Some(slot) = token_kinds.get_mut(idx) {
                        *slot = TokenKind::Added;
                    }
                }
                Err(err) => {
                    tracing::trace!("Added token ID {} exceeds usize: {err}", entry.id);
                }
            }
        }
        for &id in special_token_ids {
            match usize::try_from(id) {
                Ok(idx) => {
                    if let Some(slot) = token_kinds.get_mut(idx) {
                        *slot = TokenKind::Special;
                    }
                }
                Err(err) => {
                    tracing::trace!("Special token ID {id} exceeds usize: {err}");
                }
            }
        }
        token_kinds
    }

    /// Construct a minimal mock tokenizer for compact unit tests.
    ///
    /// The mock vocabulary holds no byte symbols; every byte encodes to its declared
    /// [`dummy_tokens::UNK`] token.
    #[must_use]
    pub fn mock() -> Self {
        Self::from_programmatic_vocab(
            &dummy_tokens::build_mock_vocab(),
            Vec::<((u32, u32), (u32, u32))>::new(),
            Some(dummy_tokens::ROLE_END_ID.get()),
            Some(dummy_tokens::BOS_ID.get()),
            None,
            Some(dummy_tokens::UNK_ID.get()),
        )
    }

    /// Alias of [`Self::mock`].
    #[must_use]
    pub fn dummy() -> Self {
        Self::mock()
    }
}

fn append_gguf_secondary_eos_tokens(
    meta: &crate::gguf_vocab::GgufTokenizerMetadata,
    vocab_map: &HashMap<String, u32>,
    special_token_ids: &SpecialTokenIdSet,
    eos_tokens: &mut Vec<u32>,
) {
    use crate::chat_template::dialects::harmony::{
        HARMONY_CALL, HARMONY_CHANNEL, HARMONY_ENDOFTEXT, HARMONY_RETURN,
    };

    if let Some(&eot_id) = vocab_map.get(HARMONY_ENDOFTEXT)
        && special_token_ids.contains(&eot_id)
        && !eos_tokens.contains(&eot_id)
    {
        eos_tokens.push(eot_id);
    }

    let arch_is_harmony = meta.architecture.as_deref().is_some_and(|arch| {
        let lower = arch.trim().to_ascii_lowercase();
        lower == "gpt-oss" || lower == "gpt_oss" || lower == "harmony"
    });
    let template_is_harmony = meta.chat_template.as_deref().is_some_and(|tpl| {
        crate::ChatTemplateStyle::classify_jinja(tpl) == Some(crate::ChatTemplateStyle::Harmony)
    });
    let vocab_has_harmony_triplet = vocab_map
        .get(HARMONY_RETURN)
        .is_some_and(|id| special_token_ids.contains(id))
        && vocab_map
            .get(HARMONY_CALL)
            .is_some_and(|id| special_token_ids.contains(id))
        && vocab_map
            .get(HARMONY_CHANNEL)
            .is_some_and(|id| special_token_ids.contains(id));

    if arch_is_harmony || template_is_harmony || vocab_has_harmony_triplet {
        for stop_tok in [HARMONY_RETURN, HARMONY_CALL] {
            if let Some(&stop_id) = vocab_map.get(stop_tok)
                && special_token_ids.contains(&stop_id)
                && !eos_tokens.contains(&stop_id)
            {
                eos_tokens.push(stop_id);
            }
        }
    }
}

fn default_bpe_pre_tokenizer_for_arch(arch: Option<&str>) -> PreTokenizerKind {
    match arch.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some(
            "qwen2" | "qwen3" | "qwen3_moe" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen35_moe",
        ) => PreTokenizerKind::Qwen,
        Some("llama" | "llama3") => PreTokenizerKind::Llama3,
        Some("llama4" | "gpt-oss" | "gpt_oss" | "harmony") => PreTokenizerKind::Gpt4o,
        Some("deepseek2" | "deepseek" | "deepseek3") => PreTokenizerKind::DeepSeekV3,
        Some("glm4" | "glm4_moe" | "chatglm") => PreTokenizerKind::ChatGlm,
        _ => PreTokenizerKind::Gpt2,
    }
}

/// Id of the BPE model's declared `unk_token`, which stands in for bytes without a vocabulary
/// symbol (`L149.B.3`). Other model types declare no BPE unknown token.
///
/// # Errors
/// Returns [`Error::Config`] if the declared token is not in the vocabulary.
fn declared_unk_token_id(
    schema: &TokenizerJson,
    vocab: &HashMap<String, u32>,
) -> Result<Option<u32>> {
    let ModelConfig::Bpe(bpe) = &schema.model else {
        return Ok(None);
    };
    bpe.unk_token
        .as_deref()
        .map(|name| {
            vocab.get(name).copied().ok_or_else(|| {
                Error::Config(format!(
                    "tokenizer.json declares unk_token {name:?}, which is not in the vocabulary"
                ))
            })
        })
        .transpose()
}

/// Build the unified [`PopcountTrie`] mapping all token byte sequences to their ID,
/// with score = 1.0 if verified as a single-token pre-token, or 0.0 otherwise.
pub(crate) fn build_verified_trie(
    id_to_bytes: &TokenByteArena,
    token_kinds: &[TokenKind],
    merges: &MergeTable,
    byte_table: &ByteTokenTable,
    pre_tokenizer_kind: PreTokenizerKind,
    whole_word_lookup: WholeWordLookup,
) -> PopcountTrie {
    let vocab_len = id_to_bytes.len();
    let mut ws = EncodeScratch::with_capacity(crate::bpe_constants::MAX_DIRECT_TRIE_TOKEN_BYTES);
    let mut bpe_out = Vec::with_capacity(8);
    let mut entries = Vec::with_capacity(vocab_len);
    let empty_trie = PopcountTrie::default();

    for idx in 0..vocab_len {
        let Ok(id) = u32::try_from(idx) else {
            continue;
        };
        let Some(raw_bytes) = id_to_bytes.get(id) else {
            continue;
        };
        if raw_bytes.is_empty() {
            continue;
        }
        if let [single_byte] = *raw_bytes
            && byte_table.symbol(single_byte) != Some(id)
        {
            continue;
        }

        let kind = token_kinds.get(idx).copied().unwrap_or(TokenKind::Regular);
        let mut is_verified = false;

        if whole_word_lookup == WholeWordLookup::Always {
            is_verified = kind != TokenKind::Special;
        } else if pre_tokenizer_kind != PreTokenizerKind::Metaspace
            && raw_bytes.len() >= 2
            && raw_bytes.len() <= crate::bpe_constants::MAX_DIRECT_TRIE_TOKEN_BYTES
            && kind != TokenKind::Special
            && let Ok(text) = std::str::from_utf8(raw_bytes)
        {
            if merges.is_empty() {
                is_verified = true;
            } else {
                bpe_out.clear();
                match crate::bpe::encode::encode_word_bpe_scratch(
                    text,
                    byte_table,
                    merges,
                    pre_tokenizer_kind,
                    &empty_trie,
                    &mut ws,
                    &mut bpe_out,
                ) {
                    Ok(()) => is_verified = bpe_out.as_slice() == [id],
                    Err(err) => tracing::debug!(
                        id,
                        error = %err,
                        "token stays unverified: BPE cannot re-encode its bytes"
                    ),
                }
            }
        }

        let score = if is_verified { 1.0f32 } else { 0.0f32 };
        entries.push((raw_bytes.to_vec(), id, score));
    }

    PopcountTrie::build(entries)
}
